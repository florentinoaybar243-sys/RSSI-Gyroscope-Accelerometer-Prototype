"""Unit tests for Spectral-TCN + Lipschitz FiLM, single joint gate, GRPR/DC probes, & ablation."""

from __future__ import annotations

import numpy as np
import torch

from src.acquisition.schemas import RSSIFrame
from src.acquisition.synthetic_streams import generate_synthetic_session
from src.dsp.alignment import WindowAligner
from src.dsp.rssi_features import extract_rssi_features
from src.models.dataset import concat_aligned_datasets, split_sessions_strict
from src.models.fusion_net import CSIOnlyNet, DualBranchRSSIGatedCSINet, RSSIOnlyNet
from src.models.trainer import run_ablation_benchmark


@torch.no_grad()
def test_spectral_tcn_film_bounds_and_single_joint_gate() -> None:
    rssi = torch.randn(4, 30, 5)
    csi = torch.randn(4, 10, 64, 32)

    for backbone in ("spectral_tcn_gru", "transformer"):
        net = DualBranchRSSIGatedCSINet(csi_backbone=backbone)
        net.eval()
        out = net(rssi, csi)
        assert out["axes"].shape == (4, 4)
        assert torch.all(out["axes"] >= -1.0) and torch.all(out["axes"] <= 1.0)
        assert out["gesture_logits"].shape == (4, 7)
        assert out["activity_gate_prob"].shape == (4, 1)
        assert torch.all(out["activity_gate_prob"] >= 0.0) and torch.all(out["activity_gate_prob"] <= 1.0)
        # Lipschitz FiLM scale strictly bounded in [0.5, 1.5]
        assert torch.all(out["film_scale"] >= 0.5 - 1e-5) and torch.all(out["film_scale"] <= 1.5 + 1e-5)

    # Single gate at output level: zero override cleanly zeros axes without double-gating latent
    net = DualBranchRSSIGatedCSINet()
    net.eval()
    zero_gate = torch.zeros(4, 1)
    csi_wild = csi + 500.0 * torch.randn_like(csi)
    out_wild = net(rssi, csi_wild, gate_override=zero_gate)
    torch.testing.assert_close(out_wild["axes"], torch.zeros(4, 4))

    r_net = RSSIOnlyNet()
    c_net = CSIOnlyNet()
    assert r_net(rssi)["axes"].shape == (4, 4)
    assert c_net(None, csi)["axes"].shape == (4, 4)


def test_strict_session_split_prevents_overlap() -> None:
    aligner = WindowAligner(window_duration_sec=1.0, stride_sec=0.05, num_subcarrier_components=16)
    sess_list = []
    for idx, seed in enumerate((1, 2, 3, 4)):
        r, c, h = generate_synthetic_session(duration_sec=10.0, baseline_sec=2.0, seed=seed, csi_hz=110.0)
        sess_list.append(aligner.build_aligned_dataset(r, c, h, fit=(idx == 0)))
    tr, va, te = split_sessions_strict(sess_list)
    assert len(tr.ts_ns) == len(sess_list[0].ts_ns) + len(sess_list[1].ts_ns)
    assert len(va.ts_ns) == len(sess_list[2].ts_ns)
    assert len(te.ts_ns) == len(sess_list[3].ts_ns)


def test_ablation_and_flat_grpr_static_dc_probes() -> None:
    aligner = WindowAligner(
        window_duration_sec=1.0,
        stride_sec=0.05,
        baseline_calibration_sec=5.0,
        num_subcarrier_components=24,
    )
    train_parts = []
    for idx, seed in enumerate((10, 20)):
        r, c, h = generate_synthetic_session(
            duration_sec=22.0, baseline_sec=5.0, seed=seed, csi_hz=110.0, include_ambient_noise=True
        )
        train_parts.append(aligner.build_aligned_dataset(r, c, h, fit=(idx == 0)))
    train_aligned = concat_aligned_datasets(train_parts)

    vr, vc, vh = generate_synthetic_session(
        duration_sec=20.0, baseline_sec=5.0, seed=30, csi_hz=110.0, include_ambient_noise=True
    )
    val_aligned = aligner.build_aligned_dataset(vr, vc, vh, fit=False)

    tr, tc, th = generate_synthetic_session(
        duration_sec=22.0, baseline_sec=5.0, seed=40, csi_hz=110.0, include_ambient_noise=True
    )
    test_aligned = aligner.build_aligned_dataset(tr, tc, th, fit=False)

    metrics, fused_model, norm_stats = run_ablation_benchmark(
        train_aligned=train_aligned,
        val_aligned=val_aligned,
        test_aligned=test_aligned,
        epochs=12,
        batch_size=64,
        learning_rate=2e-3,
        seed=42,
    )

    fused = metrics["fused_dual_branch"]
    rssi_only = metrics["rssi_only"]
    csi_only = metrics["csi_only"]

    assert fused.gesture_macro_f1 > rssi_only.gesture_macro_f1
    assert fused.axis_rmse < rssi_only.axis_rmse
    assert fused.ambient_idle_rmse <= csi_only.ambient_idle_rmse + 0.015
    assert fused.ambient_idle_false_trigger_rate <= csi_only.ambient_idle_false_trigger_rate + 0.02

    # Probe A: Flat GRPR=0 RSSI + active CSI motion must NOT false-mute active CSI
    fused_model.eval()
    active_idxs = np.where((test_aligned.gesture_targets != 0) & (np.linalg.norm(test_aligned.axes_targets, axis=1) > 0.55))[0]
    active_csi_np = (test_aligned.csi_windows[active_idxs[:8]] - norm_stats.csi_mean) / norm_stats.csi_std
    grpr_rssi_raw = np.zeros((len(active_csi_np), 30, 5), dtype=np.float32)
    grpr_rssi_raw[:, :, 3] = np.log1p(50.0)
    grpr_rssi_raw[:, :, 4] = 1.0  # grpr_clamped = True
    grpr_rssi_norm = (grpr_rssi_raw - norm_stats.rssi_mean) / norm_stats.rssi_std

    with torch.no_grad():
        out_grpr = fused_model(
            torch.from_numpy(grpr_rssi_norm),
            torch.from_numpy(active_csi_np),
            rssi_stale_or_grpr=True,
        )
    assert torch.all(out_grpr["effective_gate"] >= 0.49)
    assert float(torch.mean(torch.linalg.norm(out_grpr["axes"], dim=-1)).item()) > 0.12

    # Probe B: Static +23 dB DC RSSI offset + stationary idle CSI must NOT latch gate open
    n_dc = 240
    ts_dc = 1_000_000_000 + np.arange(n_dc, dtype=np.int64) * 50_000_000
    rssi_dc = np.full(n_dc, -58.0, dtype=np.float32)
    rssi_dc[60:] = -35.0  # +23 dB static step
    dc_feats, _ = extract_rssi_features(ts_dc, rssi_dc, ema_tau_sec=1.5)
    dc_win = dc_feats[-30:][None, ...]
    dc_win_norm = (dc_win - norm_stats.rssi_mean) / norm_stats.rssi_std

    idle_idx = int(np.where((test_aligned.gesture_targets == 0) & (~test_aligned.ambient_flags))[0][0])
    idle_csi_np = (test_aligned.csi_windows[idle_idx : idle_idx + 1] - norm_stats.csi_mean) / norm_stats.csi_std
    with torch.no_grad():
        out_dc = fused_model(torch.from_numpy(dc_win_norm), torch.from_numpy(idle_csi_np))
    assert float(out_dc["activity_gate_prob"][0, 0].item()) < 0.45
    assert float(torch.max(torch.abs(out_dc["axes"][0])).item()) < 0.10
