"""Phase 3 offline trainer & strict session-split ablation runner on saved sessions."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_synthetic_benchmark import build_aligner
from src.config import load_config
from src.models.dataset import load_sessions_list, split_sessions_strict
from src.models.trainer import run_ablation_benchmark, save_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description="Train DualBranchRSSIGatedCSINet offline on saved sessions.")
    parser.add_argument("--sessions", nargs="+", required=True, help="Session bundle directories.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default="artifacts/dualrf_fused.pt")
    parser.add_argument("--report", type=str, default="artifacts/offline_ablation_report.json")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    torch.set_num_threads(int(cfg["training"].get("num_threads", 1)))
    aligner = build_aligner(cfg)
    session_list = load_sessions_list(args.sessions, aligner=aligner, fit_on_first=True)
    train_aligned, val_aligned, test_aligned = split_sessions_strict(session_list)

    epochs = args.epochs or int(cfg["training"]["epochs"])
    metrics, fused_model, norm_stats = run_ablation_benchmark(
        train_aligned=train_aligned,
        val_aligned=val_aligned,
        test_aligned=test_aligned,
        epochs=epochs,
        batch_size=int(cfg["training"]["batch_size"]),
        learning_rate=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        smooth_l1_beta=float(cfg["training"].get("smooth_l1_beta", 0.05)),
        loss_weights=cfg["training"].get("loss_weights"),
        csi_backbone=str(cfg["model"]["csi_branch"]["backbone"]),
        device=str(cfg["training"].get("device", "cpu")),
        seed=int(cfg["training"]["seed"]),
    )

    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(str(ckpt_path), fused_model, norm_stats, cfg, metrics=metrics)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump({k: asdict(v) for k, v in metrics.items()}, fh, indent=2)

    for name, m in metrics.items():
        print(
            f"{name:20s} | RMSE={m.axis_rmse:.4f} | Gesture F1={m.gesture_macro_f1:.4f} | "
            f"Ambient-Idle FalseTrig={m.ambient_idle_false_trigger_rate:.2%}"
        )
    print(f"Checkpoint saved to {ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
