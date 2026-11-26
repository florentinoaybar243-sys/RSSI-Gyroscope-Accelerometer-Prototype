"""Training loop with SmoothL1(beta=0.05), jerk & stationary zero penalties, and ablation runner."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import GESTURE_CLASSES
from src.dsp.alignment import AlignedDataset
from src.models.dataset import (
    ContiguousBlockBatchSampler,
    DualRFWindowDataset,
    FeatureNormStats,
    fit_norm_stats,
)
from src.models.fusion_net import CSIOnlyNet, DualBranchRSSIGatedCSINet, RSSIOnlyNet


@dataclass(slots=True)
class ModelEvalMetrics:
    """Comprehensive ablation metrics for regression, gesture classification, and noise immunity."""

    model_name: str
    axis_rmse: float
    per_axis_rmse: list[float]
    gesture_accuracy: float
    gesture_macro_f1: float
    ambient_idle_rmse: float
    ambient_idle_false_trigger_rate: float


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Compute unweighted macro-F1 across classes present in y_true."""
    f1_scores: list[float] = []
    for cls_id in range(num_classes):
        support = int(np.sum(y_true == cls_id))
        if support == 0:
            continue
        tp = int(np.sum((y_true == cls_id) & (y_pred == cls_id)))
        fp = int(np.sum((y_true != cls_id) & (y_pred == cls_id)))
        fn = int(np.sum((y_true == cls_id) & (y_pred != cls_id)))
        denom = 2 * tp + fp + fn
        f1_scores.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1_scores)) if f1_scores else 0.0


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    model_name: str,
    device: torch.device,
) -> ModelEvalMetrics:
    """Evaluate trained model on axis RMSE, gesture F1, and ambient-idle false triggers."""
    model.eval()
    pred_axes_all: list[np.ndarray] = []
    true_axes_all: list[np.ndarray] = []
    pred_gest_all: list[np.ndarray] = []
    true_gest_all: list[np.ndarray] = []
    ambient_all: list[np.ndarray] = []

    for batch in loader:
        rssi = batch["rssi"].to(device)
        csi = batch["csi"].to(device)
        out = model(rssi, csi)
        pred_axes_all.append(out["axes"].cpu().numpy())
        true_axes_all.append(batch["axes"].numpy())
        pred_gest_all.append(out["gesture_logits"].argmax(dim=-1).cpu().numpy())
        true_gest_all.append(batch["gesture"].numpy())
        ambient_all.append(batch["ambient"].numpy())

    pred_axes = np.concatenate(pred_axes_all, axis=0)
    true_axes = np.concatenate(true_axes_all, axis=0)
    pred_gest = np.concatenate(pred_gest_all, axis=0)
    true_gest = np.concatenate(true_gest_all, axis=0)
    ambient = np.concatenate(ambient_all, axis=0)

    sq_err = (pred_axes - true_axes) ** 2
    axis_rmse = float(np.sqrt(np.mean(sq_err)))
    per_axis_rmse = [float(x) for x in np.sqrt(np.mean(sq_err, axis=0))]
    gesture_accuracy = float(np.mean(pred_gest == true_gest))
    gesture_macro_f1 = compute_macro_f1(true_gest, pred_gest, num_classes=len(GESTURE_CLASSES))

    amb_idle_mask = (true_gest == 0) & ambient
    if np.any(amb_idle_mask):
        ambient_idle_rmse = float(np.sqrt(np.mean(sq_err[amb_idle_mask])))
        ambient_idle_false_trigger_rate = float(np.mean(pred_gest[amb_idle_mask] != 0))
    else:
        ambient_idle_rmse = 0.0
        ambient_idle_false_trigger_rate = 0.0

    return ModelEvalMetrics(
        model_name=model_name,
        axis_rmse=axis_rmse,
        per_axis_rmse=per_axis_rmse,
        gesture_accuracy=gesture_accuracy,
        gesture_macro_f1=gesture_macro_f1,
        ambient_idle_rmse=ambient_idle_rmse,
        ambient_idle_false_trigger_rate=ambient_idle_false_trigger_rate,
    )


def _compute_second_diff_jerk(pred_axes: torch.Tensor, block_size: int) -> torch.Tensor:
    """Compute second-difference jerk penalty over contiguous temporal sub-blocks."""
    n = pred_axes.shape[0]
    usable = (n // block_size) * block_size
    if block_size < 3 or usable < block_size:
        return pred_axes.new_tensor(0.0)
    blocks = pred_axes[:usable].view(-1, block_size, pred_axes.shape[1])
    d2 = blocks[:, 2:, :] - 2.0 * blocks[:, 1:-1, :] + blocks[:, :-2, :]
    return torch.mean(d2 ** 2)


def train_single_model(
    model: nn.Module,
    train_ds: DualRFWindowDataset,
    val_ds: DualRFWindowDataset,
    epochs: int = 25,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    smooth_l1_beta: float = 0.05,
    loss_weights: dict[str, float] | None = None,
    block_size: int = 8,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> tuple[nn.Module, list[dict[str, float]]]:
    """Train one model with SmoothL1(beta=0.05), jerk penalty, and stationary zero penalty."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    model = model.to(dev)

    weights = loss_weights or {
        "kinematics": 1.0,
        "gesture": 1.0,
        "activity_gate": 0.8,
        "jerk": 0.05,
        "stationary_zero": 0.5,
    }
    w_kin = float(weights.get("kinematics", 1.0))
    w_gest = float(weights.get("gesture", 1.0))
    w_gate = float(weights.get("activity_gate", 0.8))
    w_jerk = float(weights.get("jerk", 0.05))
    w_zero = float(weights.get("stationary_zero", 0.5))

    batch_sampler = ContiguousBlockBatchSampler(
        num_samples=len(train_ds),
        batch_size=batch_size,
        block_size=block_size,
        seed=seed,
    )
    train_loader = DataLoader(train_ds, batch_sampler=batch_sampler)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    # Match ~44-level (~0.045 normalized step) iPega PG-9023 ADC quantization
    smooth_l1 = nn.SmoothL1Loss(beta=float(smooth_l1_beta))
    num_classes = (
        int(model.heads.gesture_head[-1].out_features)
        if hasattr(model, "heads")
        else len(GESTURE_CLASSES)
    )
    ce_weights = torch.ones(num_classes, dtype=torch.float32, device=dev)
    ce_weights[0] = 2.2
    ce_loss = nn.CrossEntropyLoss(weight=ce_weights)
    bce_loss = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for batch in train_loader:
            rssi = batch["rssi"].to(dev)
            csi = batch["csi"].to(dev)
            axes_tgt = batch["axes"].to(dev)
            gest_tgt = batch["gesture"].to(dev)
            act_tgt = batch["activity"].to(dev).unsqueeze(-1)

            optimizer.zero_grad(set_to_none=True)
            out = model(rssi, csi)
            loss = w_kin * smooth_l1(out["axes"], axes_tgt) + w_gest * ce_loss(
                out["gesture_logits"], gest_tgt
            )
            if "activity_gate_logits" in out:
                loss = loss + w_gate * bce_loss(out["activity_gate_logits"], act_tgt)
            if w_jerk > 0.0:
                loss = loss + w_jerk * _compute_second_diff_jerk(out["axes"], block_size=block_size)
            if w_zero > 0.0:
                idle_l = out["gesture_logits"][:, :1]
                max_act_l = out["gesture_logits"][:, 1:].max(dim=-1, keepdim=True).values
                idle_margin_loss = F.softplus(1.5 + max_act_l - idle_l)
                loss = loss + w_zero * (
                    torch.mean(((1.0 - act_tgt) * out["axes"]) ** 2)
                    + 2.8 * torch.mean((1.0 - act_tgt) * idle_margin_loss)
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * len(gest_tgt)

        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                rssi = batch["rssi"].to(dev)
                csi = batch["csi"].to(dev)
                axes_tgt = batch["axes"].to(dev)
                gest_tgt = batch["gesture"].to(dev)
                act_tgt = batch["activity"].to(dev).unsqueeze(-1)
                if hasattr(model, "idle_log_odds_bias"):
                    out = model(rssi, csi, apply_idle_prior=False)
                else:
                    out = model(rssi, csi)
                vloss = w_kin * smooth_l1(out["axes"], axes_tgt) + w_gest * ce_loss(
                    out["gesture_logits"], gest_tgt
                )
                if "activity_gate_logits" in out:
                    vloss = vloss + w_gate * bce_loss(out["activity_gate_logits"], act_tgt)
                if w_zero > 0.0:
                    idle_l = out["gesture_logits"][:, :1]
                    max_act_l = out["gesture_logits"][:, 1:].max(dim=-1, keepdim=True).values
                    idle_margin_loss = F.softplus(1.5 + max_act_l - idle_l)
                    vloss = vloss + w_zero * (
                        torch.mean(((1.0 - act_tgt) * out["axes"]) ** 2)
                        + 2.8 * torch.mean((1.0 - act_tgt) * idle_margin_loss)
                    )
                val_loss_sum += float(vloss.item()) * len(gest_tgt)

        train_loss = train_loss_sum / max(1, len(train_ds))
        val_loss = val_loss_sum / max(1, len(val_ds))
        history.append({"epoch": float(epoch), "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history


def run_ablation_benchmark(
    train_aligned: AlignedDataset,
    val_aligned: AlignedDataset,
    test_aligned: AlignedDataset,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    smooth_l1_beta: float = 0.05,
    loss_weights: dict[str, float] | None = None,
    csi_backbone: str = "spectral_tcn_gru",
    device: str = "cpu",
    seed: int = 42,
) -> tuple[dict[str, ModelEvalMetrics], DualBranchRSSIGatedCSINet, FeatureNormStats]:
    """Train & benchmark RSSI-only, CSI-only, and Fused DualBranchRSSIGatedCSINet with equal budgets."""
    torch.manual_seed(seed)
    norm_stats = fit_norm_stats(train_aligned)
    train_ds = DualRFWindowDataset(train_aligned, norm_stats)
    val_ds = DualRFWindowDataset(val_aligned, norm_stats)
    test_ds = DualRFWindowDataset(test_aligned, norm_stats)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    rssi_feat_dim = train_aligned.rssi_windows.shape[-1]
    csi_channels = train_aligned.csi_windows.shape[1]
    num_gestures = len(GESTURE_CLASSES)
    dev = torch.device(device)

    models: dict[str, nn.Module] = {
        "rssi_only": RSSIOnlyNet(
            rssi_features=rssi_feat_dim,
            num_gestures=num_gestures,
        ),
        "csi_only": CSIOnlyNet(
            csi_channels=csi_channels,
            num_gestures=num_gestures,
            csi_backbone=csi_backbone,
        ),
        "fused_dual_branch": DualBranchRSSIGatedCSINet(
            rssi_features=rssi_feat_dim,
            csi_channels=csi_channels,
            num_gestures=num_gestures,
            csi_backbone=csi_backbone,
        ),
    }

    results: dict[str, ModelEvalMetrics] = {}
    trained_fused: DualBranchRSSIGatedCSINet | None = None

    for idx, (name, model) in enumerate(models.items()):
        trained_model, _ = train_single_model(
            model,
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            smooth_l1_beta=smooth_l1_beta,
            loss_weights=loss_weights,
            device=dev,
            seed=seed + idx,
        )
        metrics = evaluate_model(trained_model, test_loader, model_name=name, device=dev)
        results[name] = metrics
        if name == "fused_dual_branch":
            assert isinstance(trained_model, DualBranchRSSIGatedCSINet)
            trained_fused = trained_model

    assert trained_fused is not None
    return results, trained_fused, norm_stats


def save_checkpoint(
    path: str,
    model: DualBranchRSSIGatedCSINet,
    norm_stats: FeatureNormStats,
    config: dict[str, Any],
    metrics: dict[str, ModelEvalMetrics] | None = None,
) -> None:
    """Persist trained DualBranchRSSIGatedCSINet weights, normalization stats, and config."""
    payload = {
        "state_dict": model.state_dict(),
        "norm_stats": norm_stats.to_dict(),
        "config": config,
        "csi_channels": int(norm_stats.csi_mean.shape[1]),
        "rssi_features": int(norm_stats.rssi_mean.shape[-1]),
        "ablation_metrics": {k: asdict(v) for k, v in metrics.items()} if metrics else {},
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str, device: str = "cpu"
) -> tuple[DualBranchRSSIGatedCSINet, FeatureNormStats, dict[str, Any]]:
    """Restore DualBranchRSSIGatedCSINet and FeatureNormStats from checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model_cfg = cfg.get("model", {})
    fusion_cfg = model_cfg.get("fusion", {})
    csi_cfg = model_cfg.get("csi_branch", {})
    rssi_cfg = model_cfg.get("rssi_branch", {})
    model = DualBranchRSSIGatedCSINet(
        rssi_features=int(ckpt["rssi_features"]),
        csi_channels=int(ckpt["csi_channels"]),
        num_gestures=len(model_cfg.get("gestures", GESTURE_CLASSES)),
        rssi_conv_channels=int(rssi_cfg.get("conv_channels", 24)),
        rssi_gru_hidden=int(rssi_cfg.get("gru_hidden_dim", 32)),
        csi_hidden_dim=int(csi_cfg.get("hidden_dim", 32)),
        tcn_dilations=tuple(int(d) for d in csi_cfg.get("tcn_dilations", [1, 2, 4])),
        csi_backbone=str(csi_cfg.get("backbone", "spectral_tcn_gru")),
        latent_dim=int(fusion_cfg.get("latent_dim", 48)),
        film_scale_range=float(fusion_cfg.get("film_scale_range", 0.5)),
        gate_floor=float(fusion_cfg.get("gate_floor", 0.0)),
        grpr_stale_gate_floor=float(fusion_cfg.get("grpr_stale_gate_floor", 0.50)),
        idle_log_odds_bias=float(fusion_cfg.get("idle_log_odds_bias", 1.3)),
        dropout=float(fusion_cfg.get("dropout", 0.15)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    norm_stats = FeatureNormStats.from_dict(ckpt["norm_stats"])
    return model, norm_stats, cfg
