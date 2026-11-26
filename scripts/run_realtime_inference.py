"""Phase 3 real-time inference daemon & Windows XInput/BLE-Adv UDP telemetry bridge."""

from __future__ import annotations

import argparse
import asyncio
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_synthetic_benchmark import build_aligner
from src.acquisition.bluez_rssi import BlueZHCIRSSIAdapter, DEFAULT_HOST_BT_MAC, StaleRSSIDetector
from src.acquisition.feitcsi_parser import (
    FEITCSI_UDP_PORT_DEFAULT,
    FTM_CLOCK_HZ_DEFAULT,
    FeitCSIBinaryAdapter,
    FeitCSIUDPAdapter,
)
from src.acquisition.hid_logger import XInputGamepadAdapter
from src.acquisition.synthetic_streams import generate_synthetic_session
from src.config import GESTURE_CLASSES, load_config
from src.emulation.postprocessor import GamepadPostprocessor
from src.emulation.udp_telemetry import (
    BLEAdvTelemetryMapper,
    DEVICE_TYPE_GAMEPAD,
    DEVICE_TYPE_MOUSE,
    DualRFTelemetryFrame,
    FLAG_GATE_ACTIVE,
    FLAG_GRPR_CLAMPED,
    FLAG_RAW_WAVES_ONLY,
    UDPTelemetryEmitter,
    matches_ble_adv_target,
)
from src.emulation.virtual_gamepad import VirtualGamepadState, create_gamepad_emitter
from src.models.trainer import load_checkpoint


def _pack_csi_64_preview(csi_complex: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract 64-bin magnitude and unwrapped phase preview slices from stream (0, 0)."""
    vec = np.asarray(csi_complex, dtype=np.complex64)[0, 0]
    mag = np.abs(vec).astype(np.float32)
    phase = np.unwrap(np.angle(vec)).astype(np.float32)
    if len(mag) == 64:
        return mag, phase
    x_src = np.linspace(0.0, 1.0, len(mag))
    x_dst = np.linspace(0.0, 1.0, 64)
    return (
        np.interp(x_dst, x_src, mag).astype(np.float32),
        np.interp(x_dst, x_src, phase).astype(np.float32),
    )


def _make_telemetry_emitter(endpoint: str | None) -> UDPTelemetryEmitter | None:
    if not endpoint or endpoint.strip().lower() in ("none", "off", "disabled"):
        return None
    return UDPTelemetryEmitter(endpoint)


def _run_xinput_preview(
    duration_sec: float,
    device_type_id: int,
    telemetry: UDPTelemetryEmitter | None,
) -> int:
    adapter = XInputGamepadAdapter(user_index=0, poll_hz=60.0)
    prev_axes: np.ndarray | None = None
    prev_ts_ns: int | None = None
    ticks = 0
    latencies_ms: list[float] = []

    with adapter:
        if telemetry is not None:
            telemetry.open()
        try:
            t_stop = time.monotonic() + duration_sec
            while time.monotonic() < t_stop:
                t0 = time.perf_counter_ns()
                frame = adapter.read_frame()
                if frame is None:
                    time.sleep(0.02)
                    continue
                cur_axes = np.array([frame.lx, frame.ly, frame.rx, frame.ry], dtype=np.float32)
                if prev_axes is not None and prev_ts_ns is not None:
                    dt_s = max(1e-3, (frame.ts_ns - prev_ts_ns) * 1e-9)
                    d_ax = (cur_axes - prev_axes) / dt_s
                    v_gyro = (float(d_ax[1]), float(d_ax[0]), float(d_ax[2]))
                else:
                    v_gyro = (0.0, 0.0, 0.0)
                prev_axes = cur_axes
                prev_ts_ns = frame.ts_ns

                gate = 1.0 if float(np.max(np.abs(cur_axes))) > 0.08 else 0.0
                dt_ms = (time.perf_counter_ns() - t0) / 1e6
                latencies_ms.append(dt_ms)
                ticks += 1

                if telemetry is not None:
                    telemetry.send(
                        DualRFTelemetryFrame(
                            ts_ns=frame.ts_ns,
                            device_type=device_type_id,
                            axes=(frame.lx, frame.ly, frame.rx, frame.ry),
                            gt_axes=(frame.lx, frame.ly, frame.rx, frame.ry),
                            virtual_gyro=v_gyro,
                            activity_gate_prob=gate,
                            gesture_id=1 if gate > 0.5 else 0,
                            latency_ms=dt_ms,
                            flags=FLAG_RAW_WAVES_ONLY | (FLAG_GATE_ACTIVE if gate > 0.5 else 0),
                            buttons=frame.buttons_bitmask & 0xFFFF,
                        )
                    )
        finally:
            if telemetry is not None:
                telemetry.close()

    if latencies_ms:
        print(
            f"[xinput] Streamed {ticks} frames | p50={np.percentile(latencies_ms, 50):.2f} ms | "
            f"p95={np.percentile(latencies_ms, 95):.2f} ms"
        )
    return 0


async def _run_ble_adv_loop(
    duration_sec: float,
    device_type_id: int,
    telemetry: UDPTelemetryEmitter | None,
) -> int:
    try:
        from bleak import BleakScanner  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Optional `bleak` package is required for --mode ble-adv (`pip install bleak`)."
        ) from exc

    mapper = BLEAdvTelemetryMapper(device_type=device_type_id)
    count = 0

    def _on_adv(device, adv_data) -> None:
        nonlocal count
        uuids = getattr(adv_data, "service_uuids", ()) or ()
        if not matches_ble_adv_target(device.address, uuids):
            return
        t0 = time.perf_counter_ns()
        rssi = getattr(adv_data, "rssi", None)
        if rssi is None:
            rssi = getattr(device, "rssi", -60)
        pkt = mapper.observe_rssi(float(rssi), ts_ns=time.monotonic_ns())
        pkt.latency_ms = (time.perf_counter_ns() - t0) / 1e6
        if telemetry is not None:
            telemetry.send(pkt)
        count += 1

    if telemetry is not None:
        telemetry.open()
    try:
        async with BleakScanner(detection_callback=_on_adv):
            await asyncio.sleep(duration_sec)
    finally:
        if telemetry is not None:
            telemetry.close()
    print(f"[ble-adv] Streamed {count} matched BLE advertisement telemetry frames.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-time DualRF inference & UDP telemetry daemon.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Trained model checkpoint (.pt).")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    parser.add_argument("--mode", choices=["synthetic", "live", "xinput", "ble-adv"], default="synthetic")
    parser.add_argument("--backend", choices=["auto", "mock", "vgamepad", "uinput"], default="auto")
    parser.add_argument("--duration-sec", type=float, default=15.0)
    parser.add_argument("--csi-file", type=str, default=None, help="Optional FeitCSI binary file/FIFO.")
    parser.add_argument("--udp-port", type=int, default=None, help="FeitCSI UDP port (default 8008).")
    parser.add_argument(
        "--telemetry-udp",
        type=str,
        default="127.0.0.1:9055",
        help="608-byte preview_raylib UDP endpoint host:port (or 'none').",
    )
    parser.add_argument("--device-type", choices=["gamepad", "mouse"], default="gamepad")
    parser.add_argument(
        "--raw-waves-only",
        action="store_true",
        help="Stream raw RF/HID telemetry waves without running neural inference.",
    )
    args = parser.parse_args()

    device_type_id = DEVICE_TYPE_MOUSE if args.device_type == "mouse" else DEVICE_TYPE_GAMEPAD
    telemetry = _make_telemetry_emitter(args.telemetry_udp)

    if args.mode == "xinput":
        return _run_xinput_preview(args.duration_sec, device_type_id, telemetry)
    if args.mode == "ble-adv":
        return asyncio.run(_run_ble_adv_loop(args.duration_sec, device_type_id, telemetry))

    if args.raw_waves_only:
        cfg = load_config(args.config)
        model = None
        norm_stats = None
    else:
        if not args.checkpoint:
            parser.error("--checkpoint is required unless --raw-waves-only, --mode xinput, or --mode ble-adv is set.")
        model, norm_stats, cfg = load_checkpoint(args.checkpoint, device="cpu")

    torch.set_num_threads(int(cfg.get("training", {}).get("num_threads", 1)))
    aligner = build_aligner(cfg)
    postproc = GamepadPostprocessor(
        ema_alpha=float(cfg["emulation"]["ema_alpha"]),
        deadzone_radius=float(cfg["emulation"]["deadzone_radius"]),
        activity_gate_threshold=float(cfg["emulation"]["activity_gate_threshold"]),
    )
    emitter = create_gamepad_emitter(args.backend)

    if model is not None and norm_stats is not None:
        n_sub_comp = int(cfg["dsp"]["subcarrier_compression"]["num_components"])
        dummy_r = torch.zeros(1, aligner.rssi_window_steps, norm_stats.rssi_mean.shape[-1])
        dummy_c = torch.zeros(1, norm_stats.csi_mean.shape[1], aligner.csi_window_steps, n_sub_comp)
        with torch.inference_mode():
            for _ in range(2):
                model(dummy_r, dummy_c)

    latencies_ms: list[float] = []
    stride_sec = float(cfg["dsp"]["stride_sec"])
    win_ns = int(round(float(cfg["dsp"]["window_duration_sec"]) * 1e9))
    stale_det = StaleRSSIDetector(
        stale_run_threshold=int(cfg["acquisition"]["rssi"].get("stale_run_threshold", 5))
    )

    if args.mode == "synthetic":
        csi_hz = 120.0
        rssi_all, csi_all, hid_all = generate_synthetic_session(
            duration_sec=args.duration_sec,
            baseline_sec=float(cfg["dsp"]["baseline_calibration_sec"]),
            seed=99,
            rssi_hz=float(cfg["acquisition"]["rssi"]["target_sampling_hz"]),
            csi_hz=csi_hz,
            num_subcarriers=int(cfg["acquisition"]["csi"]["num_subcarriers"]),
        )
        base_end = int(rssi_all[0].ts_ns) + int(cfg["dsp"]["baseline_calibration_sec"] * 1e9)
        r_cal = [f for f in rssi_all if f.ts_ns <= base_end]
        c_cal = [f for f in csi_all if f.ts_ns <= base_end]
        h_cal = [f for f in hid_all if f.ts_ns <= base_end]
        aligner.build_aligned_dataset(r_cal, c_cal, h_cal, fit=True)
        aligner.reset_streaming_state(streaming_csi_fs_hz=csi_hz)

        r_idx = 0
        c_idx = 0
        h_idx = 0
        t_start = int(rssi_all[0].ts_ns) + win_ns
        t_end = int(min(rssi_all[-1].ts_ns, csi_all[-1].ts_ns))
        step_ns = int(round(stride_sec * 1e9))

        while r_idx < len(rssi_all) and rssi_all[r_idx].ts_ns <= t_start:
            aligner.push_rssi(rssi_all[r_idx])
            r_idx += 1
        while c_idx < len(csi_all) and csi_all[c_idx].ts_ns <= t_start:
            aligner.push_csi(csi_all[c_idx])
            c_idx += 1
        while h_idx < len(hid_all) and hid_all[h_idx].ts_ns <= t_start:
            h_idx += 1
        aligner.sample_latest_window(w_end_ns=t_start)

        prev_axes = np.zeros(4, dtype=np.float32)
        with emitter:
            if telemetry is not None:
                telemetry.open()
            try:
                cur = t_start + step_ns
                while cur <= t_end:
                    t0 = time.perf_counter_ns()
                    is_stale_or_grpr = False
                    last_rssi_val = -58.0
                    last_txp = 0
                    while r_idx < len(rssi_all) and rssi_all[r_idx].ts_ns <= cur:
                        rf = rssi_all[r_idx]
                        aligner.push_rssi(rf)
                        last_rssi_val = rf.rssi_dbm
                        if rf.tx_power_level is not None:
                            last_txp = int(round(rf.tx_power_level))
                        is_stale_or_grpr = stale_det.observe(rf.rssi_dbm) and rf.grpr_clamped
                        r_idx += 1
                    last_csi_frame = csi_all[max(0, c_idx - 1)]
                    while c_idx < len(csi_all) and csi_all[c_idx].ts_ns <= cur:
                        last_csi_frame = csi_all[c_idx]
                        aligner.push_csi(last_csi_frame)
                        c_idx += 1
                    while h_idx < len(hid_all) - 1 and hid_all[h_idx + 1].ts_ns <= cur:
                        h_idx += 1
                    gt_f = hid_all[h_idx]

                    mag64, phase64 = _pack_csi_64_preview(last_csi_frame.csi_complex)
                    if args.raw_waves_only or model is None or norm_stats is None:
                        dt_ms = (time.perf_counter_ns() - t0) / 1e6
                        latencies_ms.append(dt_ms)
                        if telemetry is not None:
                            telemetry.send(
                                DualRFTelemetryFrame(
                                    ts_ns=cur,
                                    device_type=device_type_id,
                                    rssi_val=last_rssi_val,
                                    gt_axes=(gt_f.lx, gt_f.ly, gt_f.rx, gt_f.ry),
                                    latency_ms=dt_ms,
                                    tx_power_dbm=last_txp,
                                    flags=FLAG_RAW_WAVES_ONLY | (FLAG_GRPR_CLAMPED if is_stale_or_grpr else 0),
                                    buttons=gt_f.buttons_bitmask & 0xFFFF,
                                    csi_mag=mag64,
                                    csi_phase=phase64,
                                )
                            )
                    else:
                        r_x, c_x = aligner.sample_latest_window(w_end_ns=cur)
                        r_t = torch.from_numpy((r_x - norm_stats.rssi_mean) / norm_stats.rssi_std)
                        c_t = torch.from_numpy((c_x - norm_stats.csi_mean) / norm_stats.csi_std)
                        with torch.inference_mode():
                            out = model(r_t, c_t, rssi_stale_or_grpr=is_stale_or_grpr)
                        axes = out["axes"][0].numpy()
                        gate = float(out["effective_gate"][0, 0].item())
                        gest_id = int(out["gesture_logits"][0].argmax().item())
                        sm = postproc.step(axes, activity_gate_prob=gate)
                        cur_sm = np.array([sm.lx, sm.ly, sm.rx, sm.ry], dtype=np.float32)
                        d_sm = (cur_sm - prev_axes) / max(1e-3, stride_sec)
                        prev_axes = cur_sm
                        emitter.emit(
                            VirtualGamepadState(
                                lx=sm.lx,
                                ly=sm.ly,
                                rx=sm.rx,
                                ry=sm.ry,
                                gesture=GESTURE_CLASSES[gest_id],
                                activity_gate_prob=gate,
                                ts_ns=cur,
                            )
                        )
                        dt_ms = (time.perf_counter_ns() - t0) / 1e6
                        latencies_ms.append(dt_ms)
                        if telemetry is not None:
                            t_flags = (FLAG_GATE_ACTIVE if sm.gate_active else 0) | (
                                FLAG_GRPR_CLAMPED if is_stale_or_grpr else 0
                            )
                            telemetry.send(
                                DualRFTelemetryFrame(
                                    ts_ns=cur,
                                    device_type=device_type_id,
                                    rssi_val=last_rssi_val,
                                    axes=(sm.lx, sm.ly, sm.rx, sm.ry),
                                    gt_axes=(gt_f.lx, gt_f.ly, gt_f.rx, gt_f.ry),
                                    virtual_gyro=(float(d_sm[1]), float(d_sm[0]), float(d_sm[2])),
                                    activity_gate_prob=gate,
                                    gesture_id=gest_id,
                                    latency_ms=dt_ms,
                                    tx_power_dbm=last_txp,
                                    flags=t_flags,
                                    buttons=gt_f.buttons_bitmask & 0xFFFF,
                                    csi_mag=mag64,
                                    csi_phase=phase64,
                                )
                            )
                    cur += step_ns
            finally:
                if telemetry is not None:
                    telemetry.close()
    else:
        if platform.system() != "Linux":
            raise RuntimeError("Live RF inference mode is strictly restricted to Linux (Debian).")
        ctrl = cfg["hardware"]["controller"]
        band = cfg["hardware"]["band_policy"]
        feit = cfg.get("feitcsi", {})
        ctrl_mac = ctrl.get("controller_bt_mac") or ctrl["bluetooth_mac"]
        host_mac = cfg["hardware"].get("host_bt_radio", {}).get("host_bt_mac", DEFAULT_HOST_BT_MAC)
        rssi_ad = BlueZHCIRSSIAdapter(device_mac=ctrl_mac, host_bt_mac=host_mac)
        if args.csi_file is not None:
            csi_ad = FeitCSIBinaryAdapter(
                source_path=args.csi_file,
                center_freq_mhz=float(band.get("center_freq_mhz", 5180.0)),
                bandwidth_mhz=int(band.get("bandwidth_mhz", 80)),
                clock_mode="host_monotonic",
                ftm_clock_hz=float(cfg["acquisition"]["csi"].get("ftm_clock_hz", FTM_CLOCK_HZ_DEFAULT)),
            )
        else:
            csi_ad = FeitCSIUDPAdapter(
                host=str(feit.get("udp_host", "127.0.0.1")),
                port=args.udp_port or int(feit.get("udp_port", FEITCSI_UDP_PORT_DEFAULT)),
                fmt=str(feit.get("format", "VHT")),
                channel_width=int(feit.get("channel_width", band.get("bandwidth_mhz", 80))),
                center_freq_mhz=float(band.get("center_freq_mhz", 5180.0)),
                clock_mode="host_monotonic",
                ftm_clock_hz=float(cfg["acquisition"]["csi"].get("ftm_clock_hz", FTM_CLOCK_HZ_DEFAULT)),
            )

        aligner.reset_streaming_state(
            streaming_csi_fs_hz=float(cfg["acquisition"]["csi"]["target_sampling_hz"])
        )
        t_stop = time.monotonic() + args.duration_sec
        last_stale = False
        last_rssi_val = -60.0
        last_txp = 0
        last_csi = None
        prev_axes = np.zeros(4, dtype=np.float32)

        with rssi_ad, csi_ad, emitter:
            if telemetry is not None:
                telemetry.open()
            try:
                while time.monotonic() < t_stop:
                    t0 = time.perf_counter_ns()
                    rf = rssi_ad.read_frame()
                    if rf is not None:
                        aligner.push_rssi(rf)
                        last_rssi_val = rf.rssi_dbm
                        if rf.tx_power_level is not None:
                            last_txp = int(round(rf.tx_power_level))
                        last_stale = stale_det.observe(rf.rssi_dbm) and rf.grpr_clamped
                    cf = csi_ad.read_frame()
                    if cf is not None:
                        aligner.push_csi(cf)
                        last_csi = cf

                    mag64, phase64 = (
                        _pack_csi_64_preview(last_csi.csi_complex)
                        if last_csi is not None
                        else (np.zeros(64, dtype=np.float32), np.zeros(64, dtype=np.float32))
                    )
                    if args.raw_waves_only or model is None or norm_stats is None:
                        dt_ms = (time.perf_counter_ns() - t0) / 1e6
                        latencies_ms.append(dt_ms)
                        if telemetry is not None:
                            telemetry.send(
                                DualRFTelemetryFrame(
                                    ts_ns=time.monotonic_ns(),
                                    device_type=device_type_id,
                                    rssi_val=last_rssi_val,
                                    latency_ms=dt_ms,
                                    tx_power_dbm=last_txp,
                                    flags=FLAG_RAW_WAVES_ONLY | (FLAG_GRPR_CLAMPED if last_stale else 0),
                                    csi_mag=mag64,
                                    csi_phase=phase64,
                                )
                            )
                        time.sleep(stride_sec)
                        continue

                    try:
                        r_x, c_x = aligner.sample_latest_window()
                    except RuntimeError:
                        time.sleep(stride_sec)
                        continue

                    r_t = torch.from_numpy((r_x - norm_stats.rssi_mean) / norm_stats.rssi_std)
                    c_t = torch.from_numpy((c_x - norm_stats.csi_mean) / norm_stats.csi_std)
                    with torch.inference_mode():
                        out = model(r_t, c_t, rssi_stale_or_grpr=last_stale)
                    axes = out["axes"][0].numpy()
                    gate = float(out["effective_gate"][0, 0].item())
                    gest_id = int(out["gesture_logits"][0].argmax().item())
                    sm = postproc.step(axes, activity_gate_prob=gate)
                    cur_sm = np.array([sm.lx, sm.ly, sm.rx, sm.ry], dtype=np.float32)
                    d_sm = (cur_sm - prev_axes) / max(1e-3, stride_sec)
                    prev_axes = cur_sm
                    emitter.emit(
                        VirtualGamepadState(
                            lx=sm.lx,
                            ly=sm.ly,
                            rx=sm.rx,
                            ry=sm.ry,
                            gesture=GESTURE_CLASSES[gest_id],
                            activity_gate_prob=gate,
                            ts_ns=time.monotonic_ns(),
                        )
                    )
                    dt_ms = (time.perf_counter_ns() - t0) / 1e6
                    latencies_ms.append(dt_ms)
                    if telemetry is not None:
                        t_flags = (FLAG_GATE_ACTIVE if sm.gate_active else 0) | (
                            FLAG_GRPR_CLAMPED if last_stale else 0
                        )
                        telemetry.send(
                            DualRFTelemetryFrame(
                                ts_ns=time.monotonic_ns(),
                                device_type=device_type_id,
                                rssi_val=last_rssi_val,
                                axes=(sm.lx, sm.ly, sm.rx, sm.ry),
                                virtual_gyro=(float(d_sm[1]), float(d_sm[0]), float(d_sm[2])),
                                activity_gate_prob=gate,
                                gesture_id=gest_id,
                                latency_ms=dt_ms,
                                tx_power_dbm=last_txp,
                                flags=t_flags,
                                csi_mag=mag64,
                                csi_phase=phase64,
                            )
                        )
                    time.sleep(stride_sec)
            finally:
                if telemetry is not None:
                    telemetry.close()

    if latencies_ms:
        print(
            f"Processed {len(latencies_ms)} ticks | p50={np.percentile(latencies_ms, 50):.2f} ms | "
            f"p95={np.percentile(latencies_ms, 95):.2f} ms | max={np.max(latencies_ms):.2f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
