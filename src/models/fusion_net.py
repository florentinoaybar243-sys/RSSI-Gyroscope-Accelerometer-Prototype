"""PyTorch v2.0.0 Causal Spectral-TCN + Lipschitz FiLM + Single Joint Gate fusion architecture."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalDilatedTCNBlock(nn.Module):
    """Left-padded strictly causal dilated 1D residual TCN block."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.pad_left = (int(kernel_size) - 1) * int(dilation)
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad_left, 0))
        h = self.drop(self.act(self.conv(h)))
        return x + h


class RSSIEncoder(nn.Module):
    """Branch A: Causal 1D-CNN + unidirectional GRU producing async context & Lipschitz FiLM params."""

    def __init__(
        self,
        in_features: int = 5,
        conv_channels: int = 24,
        gru_hidden_dim: int = 32,
        latent_dim: int = 48,
        film_dim: int = 32,
        film_scale_range: float = 0.5,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.film_scale_range = float(film_scale_range)
        self.conv1 = nn.Conv1d(in_features, conv_channels, kernel_size=3)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=conv_channels,
            hidden_size=gru_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.proj = nn.Sequential(
            nn.Linear(gru_hidden_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        # Bounded FiLM projection: scale = 1 + 0.5 * tanh(gamma), shift = 0.5 * tanh(beta)
        self.film_gamma = nn.Linear(latent_dim, film_dim)
        self.film_beta = nn.Linear(latent_dim, film_dim)
        self.gate_head = nn.Sequential(
            nn.Linear(latent_dim, max(16, latent_dim // 2)),
            nn.GELU(),
            nn.Linear(max(16, latent_dim // 2), 1),
        )

    def forward(
        self, rssi: torch.Tensor, compute_gate: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Encode async RSSI context [B, T_rssi, 5] causally."""
        x = self.drop(self.act(self.conv1(F.pad(rssi.transpose(1, 2), (2, 0)))))
        if x.shape[-1] >= 6:
            x = F.avg_pool1d(x, kernel_size=3, stride=3)
        seq_out, h_n = self.gru(x.transpose(1, 2))
        tail_steps = max(1, seq_out.shape[1] // 3)
        latent = self.proj(torch.cat([h_n[-1], seq_out[:, -tail_steps:, :].mean(dim=1)], dim=-1))

        film_scale = 1.0 + self.film_scale_range * torch.tanh(self.film_gamma(latent))
        film_shift = self.film_scale_range * torch.tanh(self.film_beta(latent))
        if compute_gate:
            gate_logits = self.gate_head(latent)
            gate_prob = torch.sigmoid(gate_logits)
        else:
            gate_logits = None
            gate_prob = None
        return latent, film_scale, film_shift, gate_logits, gate_prob


class CSIEncoder(nn.Module):
    """Branch B: Causal Spectral Conv1d stem + 3-block Causal Dilated TCN + FiLM + unidirectional GRU."""

    def __init__(
        self,
        in_channels: int = 10,
        hidden_dim: int = 32,
        latent_dim: int = 48,
        dilations: tuple[int, ...] = (1, 2, 4),
        backbone: str = "spectral_tcn_gru",
        gru_temporal_pool: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.backbone_type = backbone
        self.hidden_dim = int(hidden_dim)
        self.gru_temporal_pool = max(1, int(gru_temporal_pool))

        # True 1D Conv stem across subcarrier axis per time frame (zero temporal leakage)
        self.spectral_stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )

        self.tcn_blocks = nn.ModuleList(
            [
                CausalDilatedTCNBlock(hidden_dim, kernel_size=3, dilation=d, dropout=dropout)
                for d in dilations
            ]
        )

        if backbone in ("spectral_tcn_gru", "spatiotemporal_cnn"):
            self.gru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=latent_dim,
                num_layers=1,
                batch_first=True,
            )
            self.transformer = None
        elif backbone == "transformer":
            self.temporal_proj = nn.Linear(hidden_dim, latent_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=latent_dim,
                nhead=4,
                dim_feedforward=latent_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.gru = None
        else:
            raise ValueError(f"Unknown CSI backbone {backbone!r}.")

        self.norm = nn.LayerNorm(latent_dim)

    def forward(
        self,
        csi: torch.Tensor,
        film_scale: torch.Tensor | None = None,
        film_shift: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode sanitized CSI ratio + log-amp tensor [B, C, T_csi, K]."""
        b, c, t_len, k_len = csi.shape
        spec_in = csi.permute(0, 2, 1, 3).reshape(b * t_len, c, k_len)
        spec_out = self.spectral_stem(spec_in).mean(dim=-1)  # [B*T, hidden_dim]
        tcn_out = spec_out.reshape(b, t_len, self.hidden_dim).transpose(1, 2)  # [B, H, T_csi]

        for block in self.tcn_blocks:
            tcn_out = block(tcn_out)

        if film_scale is not None and film_shift is not None:
            tcn_out = tcn_out * film_scale.unsqueeze(-1) + film_shift.unsqueeze(-1)

        if self.gru_temporal_pool > 1 and tcn_out.shape[-1] >= self.gru_temporal_pool:
            # Causal aligned temporal downsampling after TCN before GRU
            tcn_out = F.avg_pool1d(tcn_out, kernel_size=self.gru_temporal_pool, stride=self.gru_temporal_pool)

        seq_in = tcn_out.transpose(1, 2)  # [B, T', H]
        if self.gru is not None:
            seq_out, h_n = self.gru(seq_in)
            tokens = self.norm(seq_out)
            pooled = self.norm(0.74 * h_n[-1] + 0.26 * seq_out.mean(dim=1))
        else:
            assert self.transformer is not None
            tokens = self.norm(self.transformer(self.temporal_proj(seq_in)))
            pooled = tokens.mean(dim=1)

        return tokens, pooled


class PredictionHeads(nn.Module):
    """Shared dual prediction heads for continuous [lx, ly, rx, ry] and 7 discrete gestures."""

    def __init__(self, latent_dim: int = 48, num_gestures: int = 7) -> None:
        super().__init__()
        mid = max(32, latent_dim // 2)
        self.kinematics_head = nn.Sequential(
            nn.Linear(latent_dim, mid),
            nn.GELU(),
            nn.Linear(mid, 4),
            nn.Tanh(),
        )
        self.gesture_head = nn.Sequential(
            nn.Linear(latent_dim, mid),
            nn.GELU(),
            nn.Linear(mid, num_gestures),
        )

    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.kinematics_head(latent), self.gesture_head(latent)


class DualBranchRSSIGatedCSINet(nn.Module):
    """Fused v2.0.0 Dual-Link model with Spectral-TCN + Lipschitz FiLM + Single Joint Gate."""

    def __init__(
        self,
        rssi_features: int = 5,
        csi_channels: int = 10,
        num_gestures: int = 7,
        rssi_conv_channels: int = 24,
        rssi_gru_hidden: int = 32,
        csi_hidden_dim: int = 32,
        tcn_dilations: tuple[int, ...] = (1, 2, 4),
        csi_backbone: str = "spectral_tcn_gru",
        latent_dim: int = 48,
        film_scale_range: float = 0.5,
        gate_floor: float = 0.0,
        grpr_stale_gate_floor: float = 0.50,
        idle_log_odds_bias: float = 1.3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.gate_floor = float(gate_floor)
        self.grpr_stale_gate_floor = float(grpr_stale_gate_floor)
        self.idle_log_odds_bias = float(idle_log_odds_bias)

        self.branch_a = RSSIEncoder(
            in_features=rssi_features,
            conv_channels=rssi_conv_channels,
            gru_hidden_dim=rssi_gru_hidden,
            latent_dim=latent_dim,
            film_dim=latent_dim,
            film_scale_range=film_scale_range,
            dropout=dropout,
        )
        self.branch_b = CSIEncoder(
            in_channels=csi_channels,
            hidden_dim=csi_hidden_dim,
            latent_dim=latent_dim,
            dilations=tcn_dilations,
            backbone=csi_backbone,
            dropout=dropout,
        )

        self.joint_gate_head = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 1),
        )
        self.heads = PredictionHeads(latent_dim=latent_dim, num_gestures=num_gestures)

    def forward(
        self,
        rssi: torch.Tensor,
        csi: torch.Tensor,
        gate_override: torch.Tensor | None = None,
        gate_floor: float | None = None,
        rssi_stale_or_grpr: bool = False,
        apply_idle_prior: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        rssi_latent, film_scale, film_shift, _, _ = self.branch_a(rssi, compute_gate=False)
        # Keep CSIEncoder's TCN->GRU pass unshifted by RSSI FiLM so right-edge stop transitions stay sharp.
        _, csi_clean = self.branch_b(csi, film_scale=None, film_shift=None)

        joint_cat = torch.cat([rssi_latent, csi_clean], dim=-1)
        gate_logits = self.joint_gate_head(joint_cat)
        gate_prob = torch.sigmoid(gate_logits)

        base_floor = self.gate_floor if gate_floor is None else float(gate_floor)
        if not self.training and rssi_stale_or_grpr:
            # Raise floor ONLY when explicit multi-tick GRPR / stale RSSI flag is asserted at inference
            effective_floor = torch.full_like(
                gate_prob, max(base_floor, self.grpr_stale_gate_floor)
            )
        else:
            effective_floor = torch.full_like(gate_prob, base_floor)

        effective_gate = gate_override if gate_override is not None else torch.maximum(gate_prob, effective_floor)

        # Apply bounded FiLM directly on already LayerNorm'd csi_clean (a 2nd LayerNorm erases FiLM shift/scale)
        csi_mod = csi_clean * film_scale + film_shift
        raw_axes, mod_gesture_logits = self.heads(csi_mod)
        clean_idle_logit = self.heads.gesture_head(csi_clean)[:, :1]
        # Score class 0 (idle) from unshifted csi_clean while preserving FiLM-enhanced active classes 1..K.
        # Never multiply raw signed gesture_logits by effective_gate.
        raw_gesture_logits = torch.cat(
            [clean_idle_logit, mod_gesture_logits[:, 1:]],
            dim=-1,
        )
        axes = raw_axes * effective_gate
        # Apply non-multiplicative additive idle log-odds bias strictly to class 0
        idle_bias = 2.0 * torch.clamp(0.55 - effective_gate, min=0.0)
        use_prior = (not self.training) if apply_idle_prior is None else bool(apply_idle_prior)
        if use_prior:
            ax_rms_det = torch.sqrt(torch.mean(axes.detach() ** 2, dim=-1, keepdim=True) + 1e-8)
            if self.idle_log_odds_bias > 0.0:
                idle_bias = idle_bias + self.idle_log_odds_bias
            idle_bias = (
                idle_bias
                + 1.5 * torch.clamp(0.65 - effective_gate, min=0.0)
                + 20.0 * torch.clamp(0.10 - ax_rms_det, min=0.0)
            )
        gesture_logits = raw_gesture_logits + F.pad(
            idle_bias, (0, raw_gesture_logits.shape[-1] - 1)
        )
        return {
            "axes": axes,
            "gesture_logits": gesture_logits,
            "activity_gate_logits": gate_logits,
            "activity_gate_prob": gate_prob,
            "effective_gate": effective_gate,
            "film_scale": film_scale,
        }


class RSSIOnlyNet(nn.Module):
    """Single-modality ablation baseline using only Bluetooth Classic RSSI context."""

    def __init__(
        self,
        rssi_features: int = 5,
        num_gestures: int = 7,
        rssi_conv_channels: int = 24,
        rssi_gru_hidden: int = 32,
        latent_dim: int = 48,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.branch_a = RSSIEncoder(
            in_features=rssi_features,
            conv_channels=rssi_conv_channels,
            gru_hidden_dim=rssi_gru_hidden,
            latent_dim=latent_dim,
            film_dim=latent_dim,
            dropout=dropout,
        )
        self.heads = PredictionHeads(latent_dim=latent_dim, num_gestures=num_gestures)

    def forward(self, rssi: torch.Tensor, csi: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        del csi
        latent, _, _, gate_logits, gate_prob = self.branch_a(rssi)
        axes, gesture_logits = self.heads(latent)
        return {
            "axes": axes,
            "gesture_logits": gesture_logits,
            "activity_gate_logits": gate_logits,
            "activity_gate_prob": gate_prob,
        }


class CSIOnlyNet(nn.Module):
    """Single-modality ablation baseline using only 5 GHz Wi-Fi CSI."""

    def __init__(
        self,
        csi_channels: int = 10,
        num_gestures: int = 7,
        csi_hidden_dim: int = 32,
        tcn_dilations: tuple[int, ...] = (1, 2, 4),
        csi_backbone: str = "spectral_tcn_gru",
        latent_dim: int = 48,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.branch_b = CSIEncoder(
            in_channels=csi_channels,
            hidden_dim=csi_hidden_dim,
            latent_dim=latent_dim,
            dilations=tcn_dilations,
            backbone=csi_backbone,
            dropout=dropout,
        )
        self.heads = PredictionHeads(latent_dim=latent_dim, num_gestures=num_gestures)

    def forward(self, rssi: torch.Tensor | None, csi: torch.Tensor) -> dict[str, torch.Tensor]:
        del rssi
        _, pooled = self.branch_b(csi)
        axes, gesture_logits = self.heads(pooled)
        return {
            "axes": axes,
            "gesture_logits": gesture_logits,
        }
