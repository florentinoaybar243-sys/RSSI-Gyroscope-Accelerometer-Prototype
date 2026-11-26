"""EMA smoothing and RSSI-gated deadzone clamp postprocessor for virtual gamepad output."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class PostprocessedAxes:
    """Smoothed and deadzone-clamped analog axes ready for virtual HID emission."""

    lx: float
    ly: float
    rx: float
    ry: float
    gate_active: bool


class GamepadPostprocessor:
    """Applies EMA smoothing and activity-gate-aware deadzone clamping to [lx, ly, rx, ry]."""

    def __init__(
        self,
        ema_alpha: float = 0.35,
        deadzone_radius: float = 0.08,
        activity_gate_threshold: float = 0.45,
    ) -> None:
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if not (0.0 <= deadzone_radius < 1.0):
            raise ValueError(f"deadzone_radius must be in [0, 1), got {deadzone_radius}")
        if not (0.0 <= activity_gate_threshold <= 1.0):
            raise ValueError(
                f"activity_gate_threshold must be in [0, 1], got {activity_gate_threshold}"
            )
        self.ema_alpha = float(ema_alpha)
        self.deadzone_radius = float(deadzone_radius)
        self.activity_gate_threshold = float(activity_gate_threshold)
        self._state = np.zeros(4, dtype=np.float32)
        self._initialized = False

    def reset(self) -> None:
        self._state.fill(0.0)
        self._initialized = False

    def step(
        self,
        raw_axes: np.ndarray | list[float] | tuple[float, float, float, float],
        activity_gate_prob: float = 1.0,
    ) -> PostprocessedAxes:
        """Process one inference frame of predicted [lx, ly, rx, ry] and gate probability."""
        raw = np.clip(np.asarray(raw_axes, dtype=np.float32).reshape(4), -1.0, 1.0)
        gate_active = float(activity_gate_prob) >= self.activity_gate_threshold

        if not gate_active:
            # Controller stationary: clamp output and reset EMA state to prevent idle drift
            self._state.fill(0.0)
            self._initialized = True
            return PostprocessedAxes(lx=0.0, ly=0.0, rx=0.0, ry=0.0, gate_active=False)

        if not self._initialized:
            self._state = raw.copy()
            self._initialized = True
        else:
            self._state = self.ema_alpha * raw + (1.0 - self.ema_alpha) * self._state

        out = np.where(np.abs(self._state) < self.deadzone_radius, 0.0, self._state)
        out = np.clip(out, -1.0, 1.0)
        return PostprocessedAxes(
            lx=float(out[0]),
            ly=float(out[1]),
            rx=float(out[2]),
            ry=float(out[3]),
            gate_active=True,
        )

    def resolve_gesture(self, predicted_gesture: str, activity_gate_prob: float) -> str:
        """Clamp discrete gesture to 'idle' when gate falls below activity threshold."""
        if float(activity_gate_prob) < self.activity_gate_threshold:
            return "idle"
        return predicted_gesture
