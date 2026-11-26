"""Monotonic-clock sliding-window resampling and alignment at 30 Hz target fusion rate."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.acquisition.schemas import CSIFrame, HIDFrame, RSSIFrame
from src.config import GESTURE_TO_ID
from src.dsp.csi_sanitization import (
    CSIRatioProcessor,
    StatefulCSIBandpassFilter,
    StatefulHampelFilter,
    SubcarrierCompressor,
    butterworth_bandpass_time,
    hampel_filter_time,
)
from src.dsp.rssi_features import (
    RSSICalibrationBaseline,
    StreamingRSSIProcessor,
    extract_rssi_features,
)


@dataclass(slots=True)
class AlignedDataset:
    """Synchronized windowed tensors ready for DualBranchRSSIGatedCSINet or baselines."""

    ts_ns: np.ndarray            # [N] window end monotonic timestamps
    rssi_windows: np.ndarray     # [N, T_rssi, 5] float32
    csi_windows: np.ndarray      # [N, C, T_csi, K_comp] float32
    axes_targets: np.ndarray     # [N, 4] float32 -> [lx, ly, rx, ry]
    gesture_targets: np.ndarray  # [N] int64
    activity_targets: np.ndarray # [N] float32 -> 1.0 if moving, 0.0 if idle
    ambient_flags: np.ndarray    # [N] bool


def _interp_2d(target_t: np.ndarray, src_t: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    """Fast vectorized linear interpolation of [T_src, ...] onto target_t."""
    orig_trailing = src_y.shape[1:]
    flat = src_y.reshape(len(src_t), -1)
    n_t = len(target_t)

    hi = np.searchsorted(src_t, target_t, side="right")
    hi = np.clip(hi, 1, len(src_t) - 1) if len(src_t) > 1 else np.zeros(n_t, dtype=np.int64)
    lo = np.maximum(0, hi - 1)

    t_lo = src_t[lo]
    t_hi = src_t[hi]
    denom = np.maximum(t_hi - t_lo, 1e-9)
    alpha = np.clip((target_t - t_lo) / denom, 0.0, 1.0).astype(np.float32)[:, None]

    if len(src_t) == 1:
        out = np.repeat(flat[:1], n_t, axis=0).astype(np.float32)
    else:
        out = ((1.0 - alpha) * flat[lo] + alpha * flat[hi]).astype(np.float32)
    return out.reshape(n_t, *orig_trailing)


class WindowAligner:
    """Aligns asynchronous BT RSSI context and 5 GHz 2x2 CSI Ratio features onto 30 Hz windows."""

    def __init__(
        self,
        window_duration_sec: float = 1.0,
        stride_sec: float = 0.033,
        baseline_calibration_sec: float = 5.0,
        csi_resample_hz: float = 100.0,
        rssi_window_steps: int = 30,
        csi_window_steps: int = 64,
        kalman_q: float = 0.08,
        kalman_r: float = 1.2,
        rssi_ema_tau_sec: float = 3.0,
        hampel_half_window: int = 5,
        hampel_n_sigma: float = 3.0,
        bandpass_order: int = 4,
        lowcut_hz: float = 0.5,
        highcut_hz: float = 15.0,
        compression_method: str = "top_variance",
        num_subcarrier_components: int = 32,
        streaming_csi_fs_hz: float = 120.0,
        bandwidth_mhz: float = 80.0,
        enable_delay_gating: bool = False,
        max_excess_delay_m: float = 3.0,
        lambda_reg_scale: float = 0.03,
        clutter_ema_tau_sec: float = 1.5,
        role_hysteresis_ms: float = 200.0,
    ) -> None:
        self.window_duration_sec = float(window_duration_sec)
        self.stride_sec = float(stride_sec)
        self.baseline_calibration_sec = float(baseline_calibration_sec)
        self.csi_resample_hz = float(csi_resample_hz)
        self.rssi_window_steps = int(rssi_window_steps)
        self.csi_window_steps = int(csi_window_steps)
        self.kalman_q = float(kalman_q)
        self.kalman_r = float(kalman_r)
        self.rssi_ema_tau_sec = float(rssi_ema_tau_sec)
        self.hampel_half_window = int(hampel_half_window)
        self.hampel_n_sigma = float(hampel_n_sigma)
        self.bandpass_order = int(bandpass_order)
        self.lowcut_hz = float(lowcut_hz)
        self.highcut_hz = float(highcut_hz)
        self.streaming_csi_fs_hz = float(streaming_csi_fs_hz)

        self.bandwidth_mhz = float(bandwidth_mhz)
        self.enable_delay_gating = bool(enable_delay_gating)
        self.max_excess_delay_m = float(max_excess_delay_m)
        self.lambda_reg_scale = float(lambda_reg_scale)
        self.clutter_ema_tau_sec = float(clutter_ema_tau_sec)
        self.role_hysteresis_ms = float(role_hysteresis_ms)

        self.csi_compressor = SubcarrierCompressor(
            method=compression_method, num_components=num_subcarrier_components
        )
        self.rssi_baseline: RSSICalibrationBaseline | None = None
        self._fitted = False

        # Stateful real-time streaming state
        self._stream_rssi = StreamingRSSIProcessor(
            kalman_q=self.kalman_q,
            kalman_r=self.kalman_r,
            ema_tau_sec=self.rssi_ema_tau_sec,
        )
        self._stream_rssi_ts: deque[int] = deque(maxlen=256)
        self._stream_rssi_feats: deque[np.ndarray] = deque(maxlen=256)

        self._stream_ratio = CSIRatioProcessor(
            num_streams=4,
            bandwidth_mhz=self.bandwidth_mhz,
            enable_delay_gating=self.enable_delay_gating,
            max_excess_delay_m=self.max_excess_delay_m,
            lambda_reg_scale=self.lambda_reg_scale,
            clutter_ema_tau_sec=self.clutter_ema_tau_sec,
            role_hysteresis_ms=self.role_hysteresis_ms,
        )
        self._stream_csi_hampel = StatefulHampelFilter(
            window_len=2 * self.hampel_half_window + 1, n_sigma=self.hampel_n_sigma
        )
        self._stream_csi_bp = StatefulCSIBandpassFilter(
            fs_hz=self.streaming_csi_fs_hz,
            lowcut_hz=self.lowcut_hz,
            highcut_hz=self.highcut_hz,
            order=self.bandpass_order,
        )
        self._stream_csi_ts: deque[int] = deque(maxlen=1024)
        self._stream_csi_feats: deque[np.ndarray] = deque(maxlen=1024)

    def reset_streaming_state(self, streaming_csi_fs_hz: float | None = None) -> None:
        """Reset stateful streaming Kalman, CSI Ratio clutter EMA, Hampel, and sosfilt `zi`."""
        if streaming_csi_fs_hz is not None:
            self.streaming_csi_fs_hz = float(streaming_csi_fs_hz)
            self._stream_csi_bp = StatefulCSIBandpassFilter(
                fs_hz=self.streaming_csi_fs_hz,
                lowcut_hz=self.lowcut_hz,
                highcut_hz=self.highcut_hz,
                order=self.bandpass_order,
            )
        else:
            self._stream_csi_bp.reset()

        self._stream_rssi.reset()
        self._stream_rssi_ts.clear()
        self._stream_rssi_feats.clear()
        self._stream_ratio.reset()
        self._stream_csi_hampel.reset()
        self._stream_csi_ts.clear()
        self._stream_csi_feats.clear()

    def push_rssi(self, frame: RSSIFrame) -> None:
        """Ingest one live BT Classic RSSI packet using stateful O(1) async context."""
        feat = self._stream_rssi.step(frame)
        self._stream_rssi_ts.append(frame.ts_ns)
        self._stream_rssi_feats.append(feat)

    def push_csi(self, frame: CSIFrame) -> None:
        """Ingest one live CSI packet through 2x2 CSI Ratio + Hampel + stateful `sosfilt` (`zi`)."""
        ratio_feats = self._stream_ratio.process_frame(frame.csi_complex, ts_ns=frame.ts_ns)  # [C, K_raw]
        if not self._fitted:
            self.csi_compressor.fit(ratio_feats[None, ...])
            self._fitted = True

        if self.csi_compressor.method == "top_variance":
            comp_in = self.csi_compressor.transform(ratio_feats)
            clean = self._stream_csi_hampel.step(comp_in)
            feat = self._stream_csi_bp.step(clean)
        else:
            clean = self._stream_csi_hampel.step(ratio_feats)
            bp = self._stream_csi_bp.step(clean)
            feat = self.csi_compressor.transform(bp)

        self._stream_csi_ts.append(frame.ts_ns)
        self._stream_csi_feats.append(feat)

    def sample_latest_window(self, w_end_ns: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Slice & resample latest 1.0s streaming window from stateful ring buffers (< 1 ms)."""
        if len(self._stream_rssi_ts) < 2 or len(self._stream_csi_ts) < 2:
            raise RuntimeError("Insufficient buffered RSSI/CSI frames in streaming state.")

        if w_end_ns is None:
            w_end_ns = min(int(self._stream_rssi_ts[-1]), int(self._stream_csi_ts[-1]))
        win_ns = int(round(self.window_duration_sec * 1e9))
        w_start_ns = int(w_end_ns) - win_ns
        margin_ns = 150_000_000

        r_lo = bisect_left(self._stream_rssi_ts, w_start_ns - margin_ns)
        r_hi = bisect_right(self._stream_rssi_ts, w_end_ns + margin_ns)
        if r_hi - r_lo < 2:
            r_lo = max(0, len(self._stream_rssi_ts) - 30)
            r_hi = len(self._stream_rssi_ts)

        c_lo = bisect_left(self._stream_csi_ts, w_start_ns - margin_ns)
        c_hi = bisect_right(self._stream_csi_ts, w_end_ns + margin_ns)
        if c_hi - c_lo < 2:
            c_lo = max(0, len(self._stream_csi_ts) - 64)
            c_hi = len(self._stream_csi_ts)

        r_ts_list = [self._stream_rssi_ts[i] for i in range(r_lo, r_hi)]
        r_ft_list = [self._stream_rssi_feats[i] for i in range(r_lo, r_hi)]
        c_ts_list = [self._stream_csi_ts[i] for i in range(c_lo, c_hi)]
        c_ft_list = [self._stream_csi_feats[i] for i in range(c_lo, c_hi)]

        rssi_ts = np.asarray(r_ts_list, dtype=np.int64)
        csi_ts = np.asarray(c_ts_list, dtype=np.int64)

        t_base = float(min(int(rssi_ts[0]), int(csi_ts[0])))
        w_end_s = (float(w_end_ns) - t_base) * 1e-9
        w_start_s = w_end_s - self.window_duration_sec

        rssi_feats = np.stack(r_ft_list, axis=0)
        csi_feats = np.stack(c_ft_list, axis=0)

        rssi_sec = (rssi_ts - t_base) * 1e-9
        csi_sec = (csi_ts - t_base) * 1e-9

        rssi_grid = np.linspace(w_start_s, w_end_s, self.rssi_window_steps, dtype=np.float64)
        rssi_win = _interp_2d(rssi_grid, rssi_sec, rssi_feats)[None, ...]

        csi_grid = np.linspace(w_start_s, w_end_s, self.csi_window_steps, dtype=np.float64)
        csi_interp = _interp_2d(csi_grid, csi_sec, csi_feats)
        csi_win = np.transpose(csi_interp, (1, 0, 2))[None, ...]
        return rssi_win.astype(np.float32), csi_win.astype(np.float32)

    def _preprocess_streams(
        self,
        rssi_frames: list[RSSIFrame],
        csi_frames: list[CSIFrame],
        fit_compressors: bool,
        causal: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run modality-specific DSP on RSSI and CSI streams prior to window slicing."""
        if not rssi_frames or not csi_frames:
            raise ValueError("Both RSSI and CSI frame lists must be non-empty.")

        rssi_ts = np.array([f.ts_ns for f in rssi_frames], dtype=np.int64)
        rssi_vals = np.array([f.rssi_dbm for f in rssi_frames], dtype=np.float32)
        txp_arr = np.array(
            [f.tx_power_level if f.tx_power_level is not None else np.nan for f in rssi_frames],
            dtype=np.float32,
        )
        lq_arr = np.array(
            [float(f.link_quality) if f.link_quality is not None else np.nan for f in rssi_frames],
            dtype=np.float32,
        )
        grpr_arr = np.array([bool(f.grpr_clamped) for f in rssi_frames], dtype=bool)
        rssi_feats, baseline = extract_rssi_features(
            rssi_ts,
            rssi_vals,
            baseline=None if fit_compressors else self.rssi_baseline,
            baseline_calibration_sec=self.baseline_calibration_sec,
            kalman_q=self.kalman_q,
            kalman_r=self.kalman_r,
            ema_tau_sec=self.rssi_ema_tau_sec,
            tx_power_levels=txp_arr,
            link_qualities=lq_arr,
            grpr_flags=grpr_arr,
        )
        if fit_compressors or self.rssi_baseline is None:
            self.rssi_baseline = baseline

        csi_ts = np.array([f.ts_ns for f in csi_frames], dtype=np.int64)
        csi_complex = np.stack([f.csi_complex for f in csi_frames]).astype(np.complex64)
        n_streams = int(csi_complex.shape[1] * csi_complex.shape[2])

        ratio_proc = CSIRatioProcessor(
            num_streams=n_streams,
            bandwidth_mhz=self.bandwidth_mhz,
            enable_delay_gating=self.enable_delay_gating,
            max_excess_delay_m=self.max_excess_delay_m,
            lambda_reg_scale=self.lambda_reg_scale,
            clutter_ema_tau_sec=self.clutter_ema_tau_sec,
            role_hysteresis_ms=self.role_hysteresis_ms,
        )
        ratio_seq = ratio_proc.process_sequence(csi_complex, csi_ts)  # [T, C_out, K_raw]

        t0_ns = int(csi_ts[0])
        t_end_ns = int(csi_ts[-1])
        dur_sec = max(1e-3, (t_end_ns - t0_ns) / 1e9)
        n_uni = max(8, int(round(dur_sec * self.csi_resample_hz)) + 1)
        uni_ts_sec = np.linspace(0.0, dur_sec, n_uni, dtype=np.float64)
        src_ts_sec = (csi_ts - t0_ns).astype(np.float64) * 1e-9

        ratio_uni = _interp_2d(uni_ts_sec, src_ts_sec, ratio_seq)
        ratio_clean = hampel_filter_time(
            ratio_uni, half_window=self.hampel_half_window, n_sigma=self.hampel_n_sigma
        )
        actual_fs = (n_uni - 1) / dur_sec
        ratio_bp = butterworth_bandpass_time(
            ratio_clean,
            fs_hz=actual_fs,
            lowcut_hz=self.lowcut_hz,
            highcut_hz=self.highcut_hz,
            order=self.bandpass_order,
            causal=causal,
        )

        if fit_compressors or not self._fitted:
            csi_feat_uni = self.csi_compressor.fit_transform(ratio_bp)
            self._fitted = True
        else:
            csi_feat_uni = self.csi_compressor.transform(ratio_bp)

        uni_ts_ns = t0_ns + np.round(uni_ts_sec * 1e9).astype(np.int64)
        return rssi_ts, rssi_feats, uni_ts_ns, csi_feat_uni

    def build_aligned_dataset(
        self,
        rssi_frames: list[RSSIFrame],
        csi_frames: list[CSIFrame],
        hid_frames: list[HIDFrame],
        fit: bool = True,
        causal: bool = True,
    ) -> AlignedDataset:
        """Align asynchronous RSSI, CSI, and HID streams into 30 Hz right-edge labeled windows."""
        if not hid_frames:
            raise ValueError("hid_frames cannot be empty when building labeled dataset.")

        rssi_ts, rssi_feats, csi_ts, csi_feats = self._preprocess_streams(
            rssi_frames, csi_frames, fit_compressors=fit, causal=causal
        )

        hid_ts = np.array([f.ts_ns for f in hid_frames], dtype=np.int64)
        hid_axes = np.array([[f.lx, f.ly, f.rx, f.ry] for f in hid_frames], dtype=np.float32)
        hid_gestures = np.array(
            [GESTURE_TO_ID.get(f.gesture_label or "idle", 0) for f in hid_frames], dtype=np.int64
        )
        hid_ambient = np.array([bool(f.ambient_motion) for f in hid_frames], dtype=bool)

        window_ns = int(round(self.window_duration_sec * 1e9))
        stride_ns = int(round(self.stride_sec * 1e9))

        start_ns = max(int(rssi_ts[0]), int(csi_ts[0]), int(hid_ts[0])) + window_ns
        end_ns = min(int(rssi_ts[-1]), int(csi_ts[-1]), int(hid_ts[-1]))
        if end_ns <= start_ns:
            raise ValueError(
                "Overlapping duration across RSSI, CSI, and HID streams is shorter than window_duration_sec."
            )

        grid_ends = np.arange(start_ns, end_ns + 1, stride_ns, dtype=np.int64)
        t_base = float(min(int(rssi_ts[0]), int(csi_ts[0]), int(hid_ts[0])))
        rssi_sec = (rssi_ts - t_base) * 1e-9
        csi_sec = (csi_ts - t_base) * 1e-9
        hid_sec = (hid_ts - t_base) * 1e-9

        rssi_windows = np.empty(
            (len(grid_ends), self.rssi_window_steps, rssi_feats.shape[1]), dtype=np.float32
        )
        csi_windows = np.empty(
            (len(grid_ends), csi_feats.shape[1], self.csi_window_steps, csi_feats.shape[2]),
            dtype=np.float32,
        )
        axes_targets = np.empty((len(grid_ends), 4), dtype=np.float32)
        gesture_targets = np.empty((len(grid_ends),), dtype=np.int64)
        activity_targets = np.empty((len(grid_ends),), dtype=np.float32)
        ambient_flags = np.empty((len(grid_ends),), dtype=bool)

        for idx, w_end_ns in enumerate(grid_ends):
            w_end_s = (float(w_end_ns) - t_base) * 1e-9
            w_start_s = w_end_s - self.window_duration_sec

            rssi_grid = np.linspace(w_start_s, w_end_s, self.rssi_window_steps, dtype=np.float64)
            rssi_windows[idx] = _interp_2d(rssi_grid, rssi_sec, rssi_feats)

            csi_grid = np.linspace(w_start_s, w_end_s, self.csi_window_steps, dtype=np.float64)
            csi_interp = _interp_2d(csi_grid, csi_sec, csi_feats)
            csi_windows[idx] = np.transpose(csi_interp, (1, 0, 2))

            right_edge_idx = max(0, int(np.searchsorted(hid_sec, w_end_s, side="right")) - 1)
            axes_targets[idx] = hid_axes[right_edge_idx]
            g_id = int(hid_gestures[right_edge_idx])
            gesture_targets[idx] = g_id
            activity_targets[idx] = 0.0 if g_id == 0 else 1.0
            ambient_flags[idx] = bool(hid_ambient[right_edge_idx])

        return AlignedDataset(
            ts_ns=grid_ends,
            rssi_windows=rssi_windows,
            csi_windows=csi_windows,
            axes_targets=axes_targets,
            gesture_targets=gesture_targets,
            activity_targets=activity_targets,
            ambient_flags=ambient_flags,
        )

    def align_single_window(
        self,
        rssi_frames: list[RSSIFrame],
        csi_frames: list[CSIFrame],
        w_end_ns: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Causal single-window extraction from bounded buffers."""
        rssi_ts, rssi_feats, csi_ts, csi_feats = self._preprocess_streams(
            rssi_frames, csi_frames, fit_compressors=not self._fitted, causal=True
        )
        if w_end_ns is None:
            w_end_ns = min(int(rssi_ts[-1]), int(csi_ts[-1]))
        t_base = float(min(int(rssi_ts[0]), int(csi_ts[0])))
        w_end_s = (float(w_end_ns) - t_base) * 1e-9
        w_start_s = w_end_s - self.window_duration_sec

        rssi_sec = (rssi_ts - t_base) * 1e-9
        csi_sec = (csi_ts - t_base) * 1e-9

        rssi_grid = np.linspace(w_start_s, w_end_s, self.rssi_window_steps, dtype=np.float64)
        rssi_win = _interp_2d(rssi_grid, rssi_sec, rssi_feats)[None, ...]

        csi_grid = np.linspace(w_start_s, w_end_s, self.csi_window_steps, dtype=np.float64)
        csi_interp = _interp_2d(csi_grid, csi_sec, csi_feats)
        csi_win = np.transpose(csi_interp, (1, 0, 2))[None, ...]
        return rssi_win.astype(np.float32), csi_win.astype(np.float32)
