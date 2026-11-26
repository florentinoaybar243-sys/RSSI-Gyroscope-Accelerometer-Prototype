"""Phase 1 Windows CLI: Synthetic session benchmark, RSSI vs CSI vs Fused ablation, & latency check."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.acquisition.session_store import save_session_bundle
from src.acquisition.synthetic_streams import generate_synthetic_session
from src.config import GESTURE_CLASSES, load_config
from src.dsp.alignment import WindowAligner
from src.emulation.postprocessor import GamepadPostprocessor
from src.emulation.virtual_gamepad import VirtualGamepadState, create_gamepad_emitter
from src.models.dataset import concat_aligned_datasets
from src.models.trainer import run_ablation_benchmark, save_checkpoint


def build_aligner(cfg: dict) -> WindowAligner:
    dsp = cfg["dsp"]
    ratio_cfg = dsp.get("csi_ratio", {})
    band_cfg = cfg["hardware"]["band_policy"]
    bw = float(band_cfg.get("bandwidth_mhz", band_cfg.get("allowed_bandwidths_mhz", [80])[0]))
    return WindowAligner(
        window_duration_sec=dsp["window_duration_sec"],
        stride_sec=dsp["stride_sec"],
        baseline_calibration_sec=dsp["baseline_calibration_sec"],
        csi_resample_hz=dsp["csi_resample_hz"],
        kalman_q=dsp["kalman"]["process_variance"],
        kalman_r=dsp["kalman"]["measurement_variance"],
        rssi_ema_tau_sec=float(dsp.get("rssi_ema_tau_sec", 3.0)),
        hampel_half_window=dsp["hampel"]["window_half_width"],
        hampel_n_sigma=dsp["hampel"]["n_sigma"],
        bandpass_order=dsp["bandpass"]["order"],
        lowcut_hz=dsp["bandpass"]["lowcut_hz"],
        highcut_hz=dsp["bandpass"]["highcut_hz"],
        compression_method=dsp["subcarrier_compression"]["method"],
        num_subcarrier_components=dsp["subcarrier_compression"]["num_components"],
        bandwidth_mhz=bw,
        enable_delay_gating=bool(ratio_cfg.get("enable_delay_gating", False)),
        max_excess_delay_m=float(ratio_cfg.get("max_excess_delay_m", 3.0)),
        lambda_reg_scale=float(ratio_cfg.get("lambda_reg_scale", 0.03)),
        clutter_ema_tau_sec=float(ratio_cfg.get("clutter_ema_tau_sec", 1.5)),
        role_hysteresis_ms=float(ratio_cfg.get("role_hysteresis_ms", 200.0)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 synthetic ablation & latency benchmark.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--output-dir", type=str, default="artifacts/phase1_benchmark")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--duration-sec", type=float, default=28.0)
    parser.add_argument("--backend", type=str, default="mock", choices=["mock", "auto", "vgamepad", "uinput"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aligner = build_aligner(cfg)
    csi_hz = 120.0
    n_sub = int(cfg["acquisition"]["csi"]["num_subcarriers"])

    print("[1/4] Generating synchronized synthetic multi-session RF + HID streams...")
    train_datasets = []
    for idx, seed in enumerate((11, 22, 33)):
        rssi, csi, hid = generate_synthetic_session(
            duration_sec=args.duration_sec,
            baseline_sec=cfg["dsp"]["baseline_calibration_sec"],
            seed=seed,
            rssi_hz=cfg["acquisition"]["rssi"]["target_sampling_hz"],
            csi_hz=csi_hz,
            hid_hz=60.0,
            num_subcarriers=n_sub,
            include_ambient_noise=True,
        )
        if idx == 0:
            save_session_bundle(
                out_dir / "sample_synthetic_session",
                rssi,
                csi,
                hid,
                metadata={"mode": "synthetic", "seed": seed},
            )
        train_datasets.append(aligner.build_aligned_dataset(rssi, csi, hid, fit=(idx == 0)))
    train_aligned = concat_aligned_datasets(train_datasets)

    v_rssi, v_csi, v_hid = generate_synthetic_session(
        duration_sec=args.duration_sec,
        baseline_sec=cfg["dsp"]["baseline_calibration_sec"],
        seed=44,
        rssi_hz=cfg["acquisition"]["rssi"]["target_sampling_hz"],
        csi_hz=csi_hz,
        hid_hz=60.0,
        num_subcarriers=n_sub,
        include_ambient_noise=True,
    )
    val_aligned = aligner.build_aligned_dataset(v_rssi, v_csi, v_hid, fit=False)

    t_rssi, t_csi, t_hid = generate_synthetic_session(
        duration_sec=args.duration_sec,
        baseline_sec=cfg["dsp"]["baseline_calibration_sec"],
        seed=55,
        rssi_hz=cfg["acquisition"]["rssi"]["target_sampling_hz"],
        csi_hz=csi_hz,
        hid_hz=60.0,
        num_subcarriers=n_sub,
        include_ambient_noise=True,
    )
    test_aligned = aligner.build_aligned_dataset(t_rssi, t_csi, t_hid, fit=False)

    print(
        f"[2/4] Aligned 30 Hz windows -> train={len(train_aligned.ts_ns)}, "
        f"val={len(val_aligned.ts_ns)}, test={len(test_aligned.ts_ns)}"
    )

    print("[3/4] Running RSSI-only vs CSI-only vs Fused DualBranchRSSIGatedCSINet ablation...")
    metrics, fused_model, norm_stats = run_ablation_benchmark(
        train_aligned=train_aligned,
        val_aligned=val_aligned,
        test_aligned=test_aligned,
        epochs=args.epochs,
        batch_size=cfg["training"]["batch_size"],
        learning_rate=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
        smooth_l1_beta=float(cfg["training"].get("smooth_l1_beta", 0.05)),
        loss_weights=cfg["training"].get("loss_weights"),
        csi_backbone=cfg["model"]["csi_branch"]["backbone"],
        device=str(cfg["training"].get("device", "cpu")),
        seed=cfg["training"]["seed"],
    )

    ckpt_path = out_dir / "dualrf_synthetic_fused.pt"
    save_checkpoint(str(ckpt_path), fused_model, norm_stats, cfg, metrics=metrics)

    print("\n=== Ablation Benchmark Results (Held-out Test Session with Ambient Noise) ===")
    for name, m in metrics.items():
        print(
            f"  {name:20s} | Axis RMSE={m.axis_rmse:.4f} | "
            f"Gesture F1={m.gesture_macro_f1:.4f} (Acc={m.gesture_accuracy:.4f}) | "
            f"Ambient-Idle RMSE={m.ambient_idle_rmse:.4f} | "
            f"Ambient-Idle FalseTrig={m.ambient_idle_false_trigger_rate:.2%}"
        )

    print("\n[4/4] Verifying stateful causal end-to-end latency + virtual gamepad output...")
    torch.set_num_threads(int(cfg["training"].get("num_threads", 1)))
    postproc = GamepadPostprocessor(
        ema_alpha=cfg["emulation"]["ema_alpha"],
        deadzone_radius=cfg["emulation"]["deadzone_radius"],
        activity_gate_threshold=cfg["emulation"]["activity_gate_threshold"],
    )
    emitter = create_gamepad_emitter(args.backend)

    aligner.reset_streaming_state(streaming_csi_fs_hz=csi_hz)
    fused_model.eval()

    # 2 warm-up ticks to eliminate PyTorch + DSP cold-start allocator spikes
    dummy_r = torch.zeros(1, aligner.rssi_window_steps, norm_stats.rssi_mean.shape[-1])
    dummy_c = torch.zeros(1, norm_stats.csi_mean.shape[1], aligner.csi_window_steps, test_aligned.csi_windows.shape[-1])
    with torch.inference_mode():
        for _ in range(2):
            fused_model(dummy_r, dummy_c)

    latencies_ms: list[float] = []
    infer_latencies_ms: list[float] = []
    n_test = min(60, len(test_aligned.ts_ns))
    r_idx = 0
    c_idx = 0
    # Prime first 1.0s window before timing steady-state 30 Hz ticks
    prime_end = int(test_aligned.ts_ns[0])
    while r_idx < len(t_rssi) and t_rssi[r_idx].ts_ns <= prime_end:
        aligner.push_rssi(t_rssi[r_idx])
        r_idx += 1
    while c_idx < len(t_csi) and t_csi[c_idx].ts_ns <= prime_end:
        aligner.push_csi(t_csi[c_idx])
        c_idx += 1
    aligner.sample_latest_window(w_end_ns=prime_end)

    with emitter, torch.inference_mode():
        for i in range(1, n_test):
            w_end = int(test_aligned.ts_ns[i])
            t0 = time.perf_counter_ns()
            while r_idx < len(t_rssi) and t_rssi[r_idx].ts_ns <= w_end:
                aligner.push_rssi(t_rssi[r_idx])
                r_idx += 1
            while c_idx < len(t_csi) and t_csi[c_idx].ts_ns <= w_end:
                aligner.push_csi(t_csi[c_idx])
                c_idx += 1

            t_inf = time.perf_counter_ns()
            r_win, c_win = aligner.sample_latest_window(w_end_ns=w_end)
            r_norm = torch.from_numpy((r_win - norm_stats.rssi_mean) / norm_stats.rssi_std)
            c_norm = torch.from_numpy((c_win - norm_stats.csi_mean) / norm_stats.csi_std)
            out = fused_model(r_norm, c_norm)
            axes_raw = out["axes"][0].numpy()
            gate_prob = float(out["effective_gate"][0, 0].item())
            gest_id = int(out["gesture_logits"][0].argmax().item())
            smooth = postproc.step(axes_raw, activity_gate_prob=gate_prob)
            emitter.emit(
                VirtualGamepadState(
                    lx=smooth.lx,
                    ly=smooth.ly,
                    rx=smooth.rx,
                    ry=smooth.ry,
                    gesture=GESTURE_CLASSES[gest_id],
                    activity_gate_prob=gate_prob,
                    ts_ns=w_end,
                )
            )
            now = time.perf_counter_ns()
            infer_latencies_ms.append((now - t_inf) / 1e6)
            latencies_ms.append((now - t0) / 1e6)

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    max_ms = float(np.max(latencies_ms))
    inf_p50 = float(np.percentile(infer_latencies_ms, 50))
    inf_p95 = float(np.percentile(infer_latencies_ms, 95))
    budget_ms = float(cfg["emulation"]["target_end_to_end_latency_ms"])
    print(
        f"  Inference-tick latency: p50={inf_p50:.2f} ms, p95={inf_p95:.2f} ms | "
        f"Total (ingest+infer): p50={p50:.2f} ms, p95={p95:.2f} ms, max={max_ms:.2f} ms "
        f"(budget={budget_ms:.1f} ms)"
    )

    report = {
        "ablation_metrics": {k: asdict(v) for k, v in metrics.items()},
        "latency_ms": {
            "infer_p50": inf_p50,
            "infer_p95": inf_p95,
            "p50": p50,
            "p95": p95,
            "max": max_ms,
            "budget": budget_ms,
            "within_budget": p95 <= budget_ms,
        },
        "checkpoint": str(ckpt_path),
    }
    report_path = out_dir / "ablation_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Saved report -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
