"""Unit tests for virtual gamepad postprocessing, emitters, and <20 ms warm inference latency."""

from __future__ import annotations

import socket
import struct
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from src.acquisition.synthetic_streams import generate_synthetic_session
from src.dsp.alignment import WindowAligner
from src.emulation.postprocessor import GamepadPostprocessor
from src.emulation.udp_telemetry import (
    BLE_HID_SERVICE_UUID,
    DEVICE_TYPE_GAMEPAD,
    DEVICE_TYPE_MOUSE,
    DUALRF_TELEMETRY_MAGIC,
    DUALRF_TELEMETRY_VERSION,
    FLAG_BLE_ADV_MODE,
    FLAG_GATE_ACTIVE,
    FLAG_GRPR_CLAMPED,
    FLAG_RAW_WAVES_ONLY,
    TELEMETRY_PACKET_BYTES,
    TELEMETRY_STRUCT_FMT,
    BLEAdvTelemetryMapper,
    DualRFTelemetryFrame,
    UDPTelemetryEmitter,
    matches_ble_adv_target,
    pack_telemetry_packet,
    unpack_telemetry_packet,
)
from src.emulation.virtual_gamepad import (
    MockVirtualGamepadEmitter,
    VirtualGamepadState,
    create_gamepad_emitter,
)
from src.models.fusion_net import DualBranchRSSIGatedCSINet


def test_gamepad_postprocessor_ema_and_gate_deadzone() -> None:
    pp = GamepadPostprocessor(ema_alpha=0.5, deadzone_radius=0.1, activity_gate_threshold=0.45)

    s1 = pp.step([0.8, -0.6, 0.05, 0.4], activity_gate_prob=0.9)
    assert s1.gate_active is True
    assert s1.lx == pytest.approx(0.8)
    assert s1.rx == 0.0

    s2 = pp.step([0.4, -0.2, 0.0, 0.8], activity_gate_prob=0.8)
    assert s2.lx == pytest.approx(0.6)
    assert s2.ly == pytest.approx(-0.4)

    s3 = pp.step([0.9, 0.9, 0.9, 0.9], activity_gate_prob=0.2)
    assert s3.gate_active is False
    assert (s3.lx, s3.ly, s3.rx, s3.ry) == (0.0, 0.0, 0.0, 0.0)


def test_mock_gamepad_emitter_and_factory() -> None:
    emitter = create_gamepad_emitter("mock")
    assert isinstance(emitter, MockVirtualGamepadEmitter)

    with emitter:
        emitter.emit(VirtualGamepadState(lx=0.5, ly=-0.5, rx=0.0, ry=0.25, gesture="wave"))
        assert len(emitter.emitted_states) == 1
        assert emitter.emitted_states[0].gesture == "wave"
    assert len(emitter.emitted_states) == 2
    assert emitter.emitted_states[-1].lx == 0.0


def test_end_to_end_synthetic_latency_under_50ms() -> None:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _run_latency_check()
    finally:
        torch.set_num_threads(prev_threads)


def _run_latency_check() -> None:
    csi_hz = 120.0
    rssi, csi, hid = generate_synthetic_session(
        duration_sec=10.0, baseline_sec=5.0, seed=123, csi_hz=csi_hz
    )
    aligner = WindowAligner(
        window_duration_sec=1.0,
        stride_sec=0.033,
        baseline_calibration_sec=5.0,
        num_subcarrier_components=32,
        streaming_csi_fs_hz=csi_hz,
    )
    t_cal_end = rssi[0].ts_ns + 5_000_000_000
    aligner.build_aligned_dataset(
        [f for f in rssi if f.ts_ns <= t_cal_end],
        [f for f in csi if f.ts_ns <= t_cal_end],
        [f for f in hid if f.ts_ns <= t_cal_end],
        fit=True,
    )
    aligner.reset_streaming_state(streaming_csi_fs_hz=csi_hz)

    r_idx = 0
    c_idx = 0
    prime_end = rssi[0].ts_ns + 1_500_000_000
    while r_idx < len(rssi) and rssi[r_idx].ts_ns <= prime_end:
        aligner.push_rssi(rssi[r_idx])
        r_idx += 1
    while c_idx < len(csi) and csi[c_idx].ts_ns <= prime_end:
        aligner.push_csi(csi[c_idx])
        c_idx += 1

    model = DualBranchRSSIGatedCSINet()
    model.eval()
    # 2 warm-up ticks to eliminate PyTorch cold-start spike
    with torch.inference_mode():
        dummy_r = torch.zeros(1, 30, 5)
        dummy_c = torch.zeros(1, 10, 64, 32)
        for _ in range(2):
            model(dummy_r, dummy_c)

    pp = GamepadPostprocessor()
    emitter = MockVirtualGamepadEmitter()

    latencies_ms: list[float] = []
    infer_only_ms: list[float] = []
    stride_ns = 33_000_000
    cur = prime_end + stride_ns
    with emitter, torch.inference_mode():
        for _ in range(25):
            t0 = time.perf_counter_ns()
            while r_idx < len(rssi) and rssi[r_idx].ts_ns <= cur:
                aligner.push_rssi(rssi[r_idx])
                r_idx += 1
            while c_idx < len(csi) and csi[c_idx].ts_ns <= cur:
                aligner.push_csi(csi[c_idx])
                c_idx += 1

            t_inf = time.perf_counter_ns()
            r_x, c_x = aligner.sample_latest_window(w_end_ns=cur)
            out = model(torch.from_numpy(r_x), torch.from_numpy(c_x))
            sm = pp.step(
                out["axes"][0].numpy(),
                activity_gate_prob=float(out["effective_gate"][0, 0].item()),
            )
            emitter.emit(VirtualGamepadState(lx=sm.lx, ly=sm.ly, rx=sm.rx, ry=sm.ry, ts_ns=cur))
            now = time.perf_counter_ns()
            infer_only_ms.append((now - t_inf) / 1e6)
            latencies_ms.append((now - t0) / 1e6)
            cur += stride_ns

    infer_p95 = float(np.percentile(infer_only_ms, 95))
    total_p95 = float(np.percentile(latencies_ms, 95))
    assert infer_p95 < 20.0, f"Warm inference-tick p95 {infer_p95:.2f} ms exceeded 20 ms target!"
    assert total_p95 < 50.0, f"Total end-to-end p95 {total_p95:.2f} ms exceeded 50 ms budget!"


def test_udp_telemetry_packet_608_byte_layout_and_roundtrip() -> None:
    """Verify exact 608-byte struct size, little-endian offsets, C header match, and round-trip."""
    assert struct.calcsize(TELEMETRY_STRUCT_FMT) == 608
    assert TELEMETRY_PACKET_BYTES == 608

    header_text = Path("include/dualrf_telemetry.h").read_text(encoding="utf-8")
    assert "0x44524632u" in header_text
    assert "sizeof(DualRFTelemetryPacket) == 608" in header_text

    csi_mag = np.arange(64, dtype=np.float32) * 0.25
    csi_phase = np.linspace(-3.14, 3.14, 64, dtype=np.float32)
    frame = DualRFTelemetryFrame(
        ts_ns=123_456_789_012_345,
        seq=42,
        device_type=DEVICE_TYPE_MOUSE,
        rssi_val=-53.5,
        axes=(0.15, -0.25, 0.35, -0.45),
        gt_axes=(0.1, -0.2, 0.3, -0.4),
        virtual_gyro=(1.25, -2.5, 0.75),
        virtual_accel=(0.5, -0.75, 9.81),
        activity_gate_prob=0.875,
        gesture_id=2,
        latency_ms=3.5,
        tx_power_dbm=-8,
        flags=FLAG_GATE_ACTIVE | FLAG_GRPR_CLAMPED,
        buttons=0x1A2B,
        csi_mag=csi_mag,
        csi_phase=csi_phase,
    )
    payload = pack_telemetry_packet(frame)
    assert len(payload) == 608

    # Check exact field byte offsets defined in include/dualrf_telemetry.h
    assert struct.unpack_from("<IHHQIf", payload, 0) == (
        DUALRF_TELEMETRY_MAGIC,
        DUALRF_TELEMETRY_VERSION,
        DEVICE_TYPE_MOUSE,
        123_456_789_012_345,
        42,
        pytest.approx(-53.5, abs=1e-6),
    )
    assert struct.unpack_from("<4f", payload, 24) == pytest.approx((0.15, -0.25, 0.35, -0.45), abs=1e-6)
    assert struct.unpack_from("<4f", payload, 40) == pytest.approx((0.1, -0.2, 0.3, -0.4), abs=1e-6)
    assert struct.unpack_from("<3f", payload, 56) == pytest.approx((1.25, -2.5, 0.75), abs=1e-6)
    assert struct.unpack_from("<3f", payload, 68) == pytest.approx((0.5, -0.75, 9.81), abs=1e-6)
    assert struct.unpack_from("<fifbBH", payload, 80) == (
        pytest.approx(0.875, abs=1e-6),
        2,
        pytest.approx(3.5, abs=1e-6),
        -8,
        FLAG_GATE_ACTIVE | FLAG_GRPR_CLAMPED,
        0x1A2B,
    )
    assert np.allclose(struct.unpack_from("<64f", payload, 96), csi_mag, atol=1e-6)
    assert np.allclose(struct.unpack_from("<64f", payload, 352), csi_phase, atol=1e-6)

    decoded = unpack_telemetry_packet(payload)
    assert decoded.magic == DUALRF_TELEMETRY_MAGIC
    assert decoded.version == DUALRF_TELEMETRY_VERSION
    assert decoded.device_type == DEVICE_TYPE_MOUSE
    assert decoded.ts_ns == 123_456_789_012_345
    assert decoded.seq == 42
    assert decoded.tx_power_dbm == -8
    assert decoded.flags == (FLAG_GATE_ACTIVE | FLAG_GRPR_CLAMPED)
    assert decoded.buttons == 0x1A2B
    assert np.allclose(decoded.csi_mag, csi_mag, atol=1e-6)
    assert np.allclose(decoded.csi_phase, csi_phase, atol=1e-6)


def test_udp_telemetry_emitter_loopback_latency_and_closed_port() -> None:
    """Loopback UDP send+recv stays < 0.5 ms and closed ports fail safely without blocking."""
    # Closed-port check: must never raise on send when preview_raylib isn't running
    probe_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe_sock.bind(("127.0.0.1", 0))
    closed_port = probe_sock.getsockname()[1]
    probe_sock.close()

    with UDPTelemetryEmitter(f"127.0.0.1:{closed_port}") as closed_emitter:
        for i in range(5):
            closed_emitter.send(DualRFTelemetryFrame(ts_ns=1_000 + i, rssi_val=-65.0))

    # Active loopback latency benchmark (< 0.5 ms median delivery)
    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.bind(("127.0.0.1", 0))
    recv_sock.settimeout(1.0)
    port = recv_sock.getsockname()[1]

    lat_ms: list[float] = []
    try:
        with UDPTelemetryEmitter(f"127.0.0.1:{port}") as emitter:
            for i in range(110):
                frame = DualRFTelemetryFrame(
                    ts_ns=10_000_000 + i * 20_000_000,
                    device_type=DEVICE_TYPE_GAMEPAD,
                    rssi_val=-58.0 + (i % 5),
                    axes=(0.1, -0.2, 0.3, -0.4),
                    flags=FLAG_GATE_ACTIVE,
                )
                t0 = time.perf_counter_ns()
                sent = emitter.send(frame)
                raw, _ = recv_sock.recvfrom(1024)
                t1 = time.perf_counter_ns()
                assert sent == 608
                assert len(raw) == 608
                decoded = unpack_telemetry_packet(raw)
                assert decoded.seq == i + 1
                if i >= 10:  # skip warm-up
                    lat_ms.append((t1 - t0) / 1e6)
    finally:
        recv_sock.close()

    p50_ms = float(np.percentile(lat_ms, 50))
    assert p50_ms < 0.5, f"Loopback UDP delivery median p50 {p50_ms:.4f} ms exceeded 0.5 ms limit"


def test_ble_adv_telemetry_mapper_and_target_matching() -> None:
    """Validate BLE HID/MAC filter matching, 3-tap median outlier rejection, auto-ranging, and coarse gestures."""
    assert matches_ble_adv_target("13:08:AC:00:54:D3", ())
    assert matches_ble_adv_target("13:08:ac:00:53:cc", ())
    assert matches_ble_adv_target("AA:BB:CC:DD:EE:FF", [BLE_HID_SERVICE_UUID])
    assert not matches_ble_adv_target("AA:BB:CC:DD:EE:FF", ["0000180f-0000-1000-8000-00805f9b34fb"])

    # 1) Single-packet Ch 37/38/39 hop spike must be rejected cleanly by 3-sample median filter
    mapper = BLEAdvTelemetryMapper(device_type=DEVICE_TYPE_GAMEPAD)
    ts = 1_000_000_000
    f0 = mapper.observe_rssi(-68.0, ts_ns=ts)
    assert f0.rssi_val == pytest.approx(-68.0)
    assert f0.virtual_gyro == (0.0, 0.0, 0.0)
    assert f0.gesture_id == 0
    assert (f0.flags & (FLAG_RAW_WAVES_ONLY | FLAG_BLE_ADV_MODE)) == (
        FLAG_RAW_WAVES_ONLY | FLAG_BLE_ADV_MODE
    )

    mapper.observe_rssi(-68.0, ts_ns=ts + 50_000_000)
    f_spike = mapper.observe_rssi(-44.0, ts_ns=ts + 100_000_000)  # single-packet +24 dB hop spike
    f_post = mapper.observe_rssi(-68.0, ts_ns=ts + 150_000_000)
    for f in (f_spike, f_post):
        assert f.rssi_val == pytest.approx(-68.0)
        assert f.axes == (0.0, 0.0, 0.0, 0.0)
        assert f.virtual_gyro == (0.0, 0.0, 0.0)
        assert f.activity_gate_prob == pytest.approx(0.0)
        assert f.gesture_id == 0
        assert (f.flags & FLAG_GATE_ACTIVE) == 0

    # 2) Sharp positive swipe -> TILT_RIGHT (id=2), drives roll and axes[0] > 0
    for k in range(2):
        f_right = mapper.observe_rssi(-54.0, ts_ns=ts + (4 + k) * 50_000_000, latency_ms=1.1)
    assert f_right.csi_phase.shape == (64,)
    assert f_right.csi_mag.shape == (64,)
    assert f_right.axes[0] > 0.5
    assert f_right.virtual_gyro[1] > 0.35  # roll > 0
    assert f_right.activity_gate_prob >= 0.45
    assert (f_right.flags & FLAG_GATE_ACTIVE) == FLAG_GATE_ACTIVE
    assert f_right.gesture_id == 2  # TILT_RIGHT

    # 3) Sharp negative swipe -> TILT_LEFT (id=1), drives roll and axes[0] < 0
    mapper_neg = BLEAdvTelemetryMapper(device_type=DEVICE_TYPE_GAMEPAD)
    for j in range(4):
        mapper_neg.observe_rssi(-55.0, ts_ns=ts + j * 50_000_000)
    for j in range(2):
        f_left = mapper_neg.observe_rssi(-69.0, ts_ns=ts + (4 + j) * 50_000_000)
    assert f_left.axes[0] < -0.5
    assert f_left.virtual_gyro[1] < -0.35
    assert f_left.activity_gate_prob >= 0.45
    assert f_left.gesture_id == 1  # TILT_LEFT

    # 4) Sustained oscillating RSSI variance -> SHAKE (id=6)
    shake_mapper = BLEAdvTelemetryMapper(device_type=DEVICE_TYPE_GAMEPAD)
    seq_vals = [-65.0, -65.0, -52.0, -52.0, -75.0, -75.0, -52.0, -52.0, -75.0, -75.0]
    for idx, val in enumerate(seq_vals):
        f_shake = shake_mapper.observe_rssi(val, ts_ns=ts + idx * 50_000_000)
    assert f_shake.activity_gate_prob >= 0.45
    assert f_shake.gesture_id == 6  # SHAKE

    # 5) Auto-ranging resting baseline at close range (-45 dBm) stays unclamped
    close_mapper = BLEAdvTelemetryMapper(device_type=DEVICE_TYPE_GAMEPAD)
    for idx in range(150):
        # Step from -65 dBm and rest at -45 dBm so alpha=0.02 adapts baseline cleanly
        val = -65.0 if idx < 5 else -45.0
        f_close = close_mapper.observe_rssi(val, ts_ns=ts + idx * 50_000_000)
    assert close_mapper.baseline_ema is not None
    assert close_mapper.baseline_ema > -47.0
    assert abs(f_close.axes[1]) < 0.25  # not flat-topped at 1.0
    assert f_close.gesture_id == 0  # IDLE when resting

    # Small +/- 4 dB moves around -45 dBm stay smoothly inside (-1.0, 1.0) and drive pitch + axes[1]
    for k in range(2):
        f_near = close_mapper.observe_rssi(-41.0, ts_ns=ts + (150 + k) * 50_000_000)
    assert 0.1 < f_near.axes[1] < 0.9
    assert f_near.virtual_gyro[0] == pytest.approx(f_near.axes[1] * 0.7, abs=1e-5)
    for k in range(2):
        f_far = close_mapper.observe_rssi(-49.0, ts_ns=ts + (152 + k) * 50_000_000)
    assert -0.9 < f_far.axes[1] < -0.1
    assert f_far.virtual_gyro[0] == pytest.approx(f_far.axes[1] * 0.7, abs=1e-5)
