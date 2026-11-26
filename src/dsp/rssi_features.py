"""Async relative Bluetooth Classic RSSI context extraction (no raw dBm power or frozen DC offset)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from src.acquisition.schemas import RSSIFrame
from src.dsp.kalman import KalmanFilter1D


@dataclass(frozen=True, slots=True)
class RSSICalibrationBaseline:
    """Optional diagnostic statistics from startup window (kept out of activity gate features)."""

    baseline_mean: float
    baseline_std: float
    num_samples: int


def calibrate_rssi_baseline(
    ts_ns: np.ndarray,
    filtered_rssi: np.ndarray,
    baseline_calibration_sec: float = 5.0,
) -> RSSICalibrationBaseline:
    """Estimate startup RSSI stats for diagnostics only."""
    if len(filtered_rssi) == 0:
        raise ValueError("Cannot calibrate RSSI baseline on empty stream.")
    t0 = int(ts_ns[0])
    cutoff = t0 + int(baseline_calibration_sec * 1e9)
    mask = ts_ns <= cutoff
    if not np.any(mask):
        mask = np.ones(len(filtered_rssi), dtype=bool)
    cal_vals = filtered_rssi[mask]
    return RSSICalibrationBaseline(
        baseline_mean=float(np.median(cal_vals)),
        baseline_std=float(max(1e-4, np.std(cal_vals))),
        num_samples=int(np.sum(mask)),
    )


def _time_window_variance(ts_ns: np.ndarray, values: np.ndarray, window_ms: float) -> np.ndarray:
    """Compute causal trailing variance over samples within the last `window_ms` milliseconds."""
    n = len(values)
    out = np.zeros(n, dtype=np.float32)
    win_ns = int(round(float(window_ms) * 1e6))
    left = 0
    for i in range(n):
        cutoff = int(ts_ns[i]) - win_ns
        while left < i and int(ts_ns[left]) < cutoff:
            left += 1
        seg = values[left : i + 1]
        out[i] = float(np.var(seg)) if len(seg) > 1 else 0.0
    return out


class StreamingRSSIProcessor:
    """Stateful O(1) async RSSI context builder emitting 5-channel relative dynamics."""

    def __init__(
        self,
        kalman_q: float = 0.08,
        kalman_r: float = 1.2,
        ema_tau_sec: float = 3.0,
    ) -> None:
        self.kf = KalmanFilter1D(process_variance=kalman_q, measurement_variance=kalman_r)
        self.ema_tau_sec = max(0.2, float(ema_tau_sec))
        self._slow_ema: float | None = None
        self._prev_ts_ns: int | None = None
        self._prev_tx_power: float | None = None
        self._hist: deque[tuple[int, float]] = deque(maxlen=64)

    def reset(self) -> None:
        self.kf.reset()
        self._slow_ema = None
        self._prev_ts_ns = None
        self._prev_tx_power = None
        self._hist.clear()

    def step(self, frame: RSSIFrame) -> np.ndarray:
        """Process one RSSIFrame -> [delta_rssi_ema, var_150ms, var_500ms, log1p_age_ms, tpl_or_grpr]."""
        filtered = self.kf.update(frame.rssi_dbm)
        if self._slow_ema is None or self._prev_ts_ns is None:
            self._slow_ema = filtered
            dt_ms = 0.0
        else:
            dt_sec = max(1e-4, (frame.ts_ns - self._prev_ts_ns) * 1e-9)
            dt_ms = dt_sec * 1e3
            alpha = min(0.5, dt_sec / self.ema_tau_sec)
            self._slow_ema = (1.0 - alpha) * self._slow_ema + alpha * filtered

        self._prev_ts_ns = frame.ts_ns
        delta_ema = float(filtered - self._slow_ema)
        self._hist.append((frame.ts_ns, delta_ema))

        c_150 = frame.ts_ns - 150_000_000
        c_500 = frame.ts_ns - 500_000_000
        vals_150 = [v for t, v in self._hist if t >= c_150]
        vals_500 = [v for t, v in self._hist if t >= c_500]
        var_150 = float(np.var(vals_150)) if len(vals_150) > 1 else 0.0
        var_500 = float(np.var(vals_500)) if len(vals_500) > 1 else 0.0

        log1p_age = float(np.log1p(max(0.0, dt_ms)))

        tpl_grpr = 0.0
        if frame.grpr_clamped or abs(frame.rssi_dbm) < 1e-6:
            tpl_grpr = 1.0
        elif frame.tx_power_level is not None:
            if self._prev_tx_power is not None:
                tpl_grpr = float(np.clip((frame.tx_power_level - self._prev_tx_power) / 10.0, -1.0, 1.0))
            self._prev_tx_power = frame.tx_power_level
        elif frame.link_quality is not None:
            tpl_grpr = float(1.0 - frame.link_quality / 255.0)

        return np.array([delta_ema, var_150, var_500, log1p_age, tpl_grpr], dtype=np.float32)


def extract_rssi_features(
    ts_ns: np.ndarray,
    rssi_raw: np.ndarray,
    baseline: RSSICalibrationBaseline | None = None,
    baseline_calibration_sec: float = 5.0,
    kalman_q: float = 0.08,
    kalman_r: float = 1.2,
    ema_tau_sec: float = 3.0,
    tx_power_levels: np.ndarray | None = None,
    link_qualities: np.ndarray | None = None,
    grpr_flags: np.ndarray | None = None,
) -> tuple[np.ndarray, RSSICalibrationBaseline]:
    """Compute 5-channel relative async RSSI context stack without frozen startup DC offset:
        [delta_rssi_ema, rolling_var_150ms, rolling_var_500ms, log1p_age_ms, tpl_or_grpr_signal].
    """
    ts = np.asarray(ts_ns, dtype=np.int64)
    raw = np.asarray(rssi_raw, dtype=np.float32)
    if len(ts) != len(raw):
        raise ValueError("ts_ns and rssi_raw must have identical lengths.")
    if len(raw) == 0:
        raise ValueError("RSSI stream is empty.")

    kf = KalmanFilter1D(process_variance=kalman_q, measurement_variance=kalman_r)
    filtered = kf.filter_series(raw)

    resolved_baseline = (
        baseline
        if baseline is not None
        else calibrate_rssi_baseline(ts, filtered, baseline_calibration_sec=baseline_calibration_sec)
    )

    # Causal slow EMA adapts away any constant distance / DC offset (e.g. +23 dB close-range sit)
    n = len(filtered)
    slow_ema = np.empty(n, dtype=np.float32)
    slow_ema[0] = filtered[0]
    tau = max(0.2, float(ema_tau_sec))
    dt_ms_arr = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        dt_sec = max(1e-4, (int(ts[i]) - int(ts[i - 1])) * 1e-9)
        dt_ms_arr[i] = float(dt_sec * 1e3)
        alpha = min(0.5, dt_sec / tau)
        slow_ema[i] = np.float32((1.0 - alpha) * float(slow_ema[i - 1]) + alpha * float(filtered[i]))

    delta_ema = (filtered - slow_ema).astype(np.float32)
    var_150 = _time_window_variance(ts, delta_ema, window_ms=150.0)
    var_500 = _time_window_variance(ts, delta_ema, window_ms=500.0)
    log1p_age = np.log1p(np.maximum(0.0, dt_ms_arr)).astype(np.float32)

    tpl_grpr = np.zeros(n, dtype=np.float32)
    if grpr_flags is not None:
        tpl_grpr = np.where(np.asarray(grpr_flags, dtype=bool), 1.0, tpl_grpr).astype(np.float32)
    else:
        tpl_grpr = np.where(np.abs(raw) < 1e-6, 1.0, tpl_grpr).astype(np.float32)

    if tx_power_levels is not None:
        txp = np.asarray(tx_power_levels, dtype=np.float32)
        valid = ~np.isnan(txp)
        if np.any(valid):
            d_txp = np.zeros(n, dtype=np.float32)
            d_txp[1:] = np.where(valid[1:] & valid[:-1], (txp[1:] - txp[:-1]) / 10.0, 0.0)
            tpl_grpr = np.where(tpl_grpr == 0.0, np.clip(d_txp, -1.0, 1.0), tpl_grpr)
    elif link_qualities is not None:
        lq = np.asarray(link_qualities, dtype=np.float32)
        valid = ~np.isnan(lq)
        tpl_grpr = np.where((tpl_grpr == 0.0) & valid, 1.0 - lq / 255.0, tpl_grpr).astype(np.float32)

    stack = np.stack([delta_ema, var_150, var_500, log1p_age, tpl_grpr], axis=-1).astype(np.float32)
    return stack, resolved_baseline
