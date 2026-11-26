"""5 GHz Wi-Fi CSI 2x2 Ratio, delay-gating, pilot interpolation, hysteresis, and causal filtering."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

_SPEED_OF_LIGHT_MPS = 2.99792458e8


def decompose_csi(csi_complex: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose complex64 CSI tensor into (amplitude, raw_phase)."""
    csi = np.asarray(csi_complex, dtype=np.complex64)
    amplitude = np.abs(csi).astype(np.float32)
    phase = np.angle(csi).astype(np.float32)
    return amplitude, phase


def sanitize_csi_phase(raw_phase: np.ndarray) -> np.ndarray:
    """Unwrap phase along subcarrier axis and remove linear SFO slope & CFO offset."""
    phase_f64 = np.asarray(raw_phase, dtype=np.float64)
    unwrapped = np.unwrap(phase_f64, axis=-1)
    k_len = unwrapped.shape[-1]
    if k_len <= 1:
        return np.zeros_like(unwrapped, dtype=np.float32)

    k = np.arange(k_len, dtype=np.float64)
    k_centered = k - k.mean()
    denom = float(np.sum(k_centered ** 2))

    mean_phase = np.mean(unwrapped, axis=-1, keepdims=True)
    slope = np.sum((unwrapped - mean_phase) * k_centered, axis=-1, keepdims=True) / denom
    sanitized = unwrapped - mean_phase - slope * k_centered
    return sanitized.astype(np.float32)


def interpolate_pilot_subcarriers(
    csi_complex: np.ndarray,
    zero_threshold_ratio: float = 0.05,
    min_abs_floor: float = 1e-6,
) -> np.ndarray:
    """Interpolate near-zero pilot/null subcarriers along the last axis (`subcarriers`)."""
    arr = np.asarray(csi_complex, dtype=np.complex64)
    k_len = arr.shape[-1]
    if k_len < 3:
        return arr

    mag = np.abs(arr)
    med_mag = np.median(mag, axis=-1, keepdims=True)
    thresh = np.maximum(zero_threshold_ratio * med_mag, min_abs_floor)
    invalid = mag <= thresh
    if not np.any(invalid):
        return arr

    arr = arr.copy()

    k_grid = np.arange(k_len, dtype=np.float32)
    flat = arr.reshape(-1, k_len)
    flat_inv = invalid.reshape(-1, k_len)

    for idx in range(flat.shape[0]):
        bad = flat_inv[idx]
        if not np.any(bad):
            continue
        good = ~bad
        if not np.any(good):
            continue
        xk = k_grid[good]
        real_interp = np.interp(k_grid, xk, flat[idx, good].real)
        imag_interp = np.interp(k_grid, xk, flat[idx, good].imag)
        flat[idx] = (real_interp + 1j * imag_interp).astype(np.complex64)

    return flat.reshape(arr.shape).astype(np.complex64)


def agc_rescale_csi(csi_complex: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-packet RMS power rescaling (`H_tilde`) to remove Wi-Fi AGC step jumps."""
    arr = np.asarray(csi_complex, dtype=np.complex64)
    if arr.ndim == 3:
        # Single packet [tx, rx, K]
        rms = np.sqrt(np.mean(np.abs(arr) ** 2)) + np.float32(eps)
        return (arr / rms).astype(np.complex64)
    # Batch [T, tx, rx, K] or [..., M, K]
    reduce_axes = tuple(range(1, arr.ndim))
    rms = np.sqrt(np.mean(np.abs(arr) ** 2, axis=reduce_axes, keepdims=True)) + np.float32(eps)
    return (arr / rms).astype(np.complex64)


def delay_gate_csi_cir(
    csi_complex: np.ndarray,
    bandwidth_mhz: float = 80.0,
    max_excess_delay_m: float = 3.0,
) -> np.ndarray:
    """LoS-aligned 1D IFFT near-field excess-delay truncation (<= max_excess_delay_m) before division."""
    arr = np.asarray(csi_complex, dtype=np.complex64)
    k_len = arr.shape[-1]
    if k_len < 4 or bandwidth_mhz <= 0.0:
        return arr

    bw_hz = float(bandwidth_mhz) * 1e6
    max_bins = max(1, int(np.round((float(max_excess_delay_m) * bw_hz) / _SPEED_OF_LIGHT_MPS)))
    if max_bins >= k_len // 2:
        return arr

    cir = np.fft.ifft(arr, axis=-1)
    los_idx = np.argmax(np.abs(cir), axis=-1)

    flat_cir = cir.reshape(-1, k_len)
    flat_los = los_idx.reshape(-1)
    gated = np.zeros_like(flat_cir)

    # Keep [0..max_bins] excess delay after LoS peak plus bin K-1 for sub-bin LoS leakage
    keep_mask = np.zeros(k_len, dtype=bool)
    keep_mask[: max_bins + 1] = True
    keep_mask[-1] = True

    for i in range(flat_cir.shape[0]):
        shift = int(flat_los[i])
        aligned = np.roll(flat_cir[i], -shift)
        aligned_gated = np.where(keep_mask, aligned, 0.0 + 0.0j)
        gated[i] = np.roll(aligned_gated, shift)

    return np.fft.fft(gated.reshape(arr.shape), axis=-1).astype(np.complex64)


class AntennaRoleSelector:
    """Hysteresis-protected denominator reference antenna selector (`m_ref`).

    Switches `m_ref` only when a candidate stream outperforms the active reference
    persistently for > `hysteresis_ms` (default 200 ms) during low-motion intervals.
    """

    def __init__(
        self,
        num_streams: int = 4,
        hysteresis_ms: float = 200.0,
        min_gap_ratio: float = 0.15,
        low_motion_threshold: float = 0.25,
    ) -> None:
        self.num_streams = max(1, int(num_streams))
        self.hysteresis_ns = int(round(float(hysteresis_ms) * 1e6))
        self.min_gap_ratio = float(min_gap_ratio)
        self.low_motion_threshold = float(low_motion_threshold)

        self.current_ref: int = 0
        self._prev_streams: np.ndarray | None = None
        self._candidate_ref: int | None = None
        self._candidate_since_ns: int | None = None

    def reset(self) -> None:
        self.current_ref = 0
        self._prev_streams = None
        self._candidate_ref = None
        self._candidate_since_ns = None

    def update(self, streams_mk: np.ndarray, ts_ns: int) -> int:
        """Observe one frame [M, K] at monotonic timestamp `ts_ns` and return active `m_ref`."""
        arr = np.asarray(streams_mk, dtype=np.complex64)
        m_cnt = arr.shape[0]
        if m_cnt <= 1:
            self.current_ref = 0
            return 0
        if self.current_ref >= m_cnt:
            self.current_ref = 0

        energies = np.mean(np.abs(arr) ** 2, axis=-1)
        if self._prev_streams is None or self._prev_streams.shape != arr.shape:
            rel_motion = np.zeros(m_cnt, dtype=np.float32)
        else:
            rel_motion = np.mean(np.abs(arr - self._prev_streams) ** 2, axis=-1) / (energies + 1e-6)
        self._prev_streams = arr.copy()

        # Reference antenna prefers high SNR and low temporal fading
        stability_scores = energies / (1.0 + 4.0 * rel_motion)
        best_idx = int(np.argmax(stability_scores))
        global_motion = float(np.mean(rel_motion))

        if (
            best_idx != self.current_ref
            and global_motion <= self.low_motion_threshold
            and stability_scores[best_idx] > stability_scores[self.current_ref] * (1.0 + self.min_gap_ratio)
        ):
            if self._candidate_ref == best_idx and self._candidate_since_ns is not None:
                if (int(ts_ns) - self._candidate_since_ns) >= self.hysteresis_ns:
                    self.current_ref = best_idx
                    self._candidate_ref = None
                    self._candidate_since_ns = None
            else:
                self._candidate_ref = best_idx
                self._candidate_since_ns = int(ts_ns)
        else:
            self._candidate_ref = None
            self._candidate_since_ns = None

        return self.current_ref


def compute_regularized_csi_ratio(
    streams_mk: np.ndarray,
    ref_idx: int = 0,
    lambda_scale: float = 0.03,
) -> np.ndarray:
    """Tikhonov-regularized complex CSI Ratio: R_reg = (H_tgt * conj(H_ref)) / (|H_ref|^2 + lambda_reg)."""
    arr = np.asarray(streams_mk, dtype=np.complex64)
    m_cnt = arr.shape[-2]
    if m_cnt <= 1:
        return np.empty((*arr.shape[:-2], 0, arr.shape[-1]), dtype=np.complex64)

    h_ref = arr[..., ref_idx : ref_idx + 1, :]
    h_tgt = np.delete(arr, ref_idx, axis=-2)

    ref_pow = (h_ref.real ** 2 + h_ref.imag ** 2).astype(np.float32)
    med_pow = np.median(ref_pow, axis=-1, keepdims=True)
    lambda_reg = np.maximum(np.float32(lambda_scale) * med_pow, np.float32(1e-8))
    return ((h_tgt * np.conj(h_ref)) / (ref_pow + lambda_reg)).astype(np.complex64)


class CausalStaticClutterSubtractor:
    """Motion-gated causal EMA static clutter subtraction (`tau = 1.5 s`)."""

    def __init__(
        self,
        tau_sec: float = 1.5,
        motion_gate_threshold: float = 0.12,
    ) -> None:
        self.tau_sec = max(0.05, float(tau_sec))
        self.motion_gate_threshold = float(motion_gate_threshold)
        self._bg: np.ndarray | None = None
        self._last_ts_ns: int | None = None

    def reset(self) -> None:
        self._bg = None
        self._last_ts_ns = None

    def step(self, ratio_tensor: np.ndarray, ts_ns: int) -> np.ndarray:
        """Update background clutter EMA causally and return `dR = R_reg - R_bg`."""
        r = np.asarray(ratio_tensor, dtype=np.complex64)
        if r.size == 0:
            return r.copy()
        if self._bg is None or self._bg.shape != r.shape:
            self._bg = r.copy()
            self._last_ts_ns = int(ts_ns)
            return np.zeros_like(r, dtype=np.complex64)

        dt_sec = 0.01 if self._last_ts_ns is None else max(1e-4, (int(ts_ns) - self._last_ts_ns) * 1e-9)
        self._last_ts_ns = int(ts_ns)

        diff = r - self._bg
        motion_level = float(np.mean(np.abs(diff)))
        # Motion-gated decay: fast adaptation when stationary, strongly frozen during movement
        gate = float(np.exp(-((motion_level / max(1e-4, self.motion_gate_threshold)) ** 2)))
        alpha = min(0.5, (dt_sec / self.tau_sec) * gate)
        self._bg = ((1.0 - alpha) * self._bg + alpha * r).astype(np.complex64)
        return diff.astype(np.complex64)


class CSIRatioProcessor:
    """Stateful 2x2 CSI Ratio + log-amplitude extractor preserving Möbius conditioning."""

    def __init__(
        self,
        num_streams: int = 4,
        bandwidth_mhz: float = 80.0,
        enable_delay_gating: bool = False,
        max_excess_delay_m: float = 3.0,
        lambda_reg_scale: float = 0.03,
        clutter_ema_tau_sec: float = 1.5,
        role_hysteresis_ms: float = 200.0,
    ) -> None:
        self.bandwidth_mhz = float(bandwidth_mhz)
        self.enable_delay_gating = bool(enable_delay_gating)
        self.max_excess_delay_m = float(max_excess_delay_m)
        self.lambda_reg_scale = float(lambda_reg_scale)
        self.role_selector = AntennaRoleSelector(
            num_streams=num_streams, hysteresis_ms=role_hysteresis_ms
        )
        self.clutter_sub = CausalStaticClutterSubtractor(tau_sec=clutter_ema_tau_sec)

    def reset(self) -> None:
        self.role_selector.reset()
        self.clutter_sub.reset()

    def process_frame(self, csi_complex: np.ndarray, ts_ns: int) -> np.ndarray:
        """Process one CSI packet [tx, rx, K] -> feature tensor [C_out, K] float32.

        Outputs [Re(dR), Im(dR)] for target streams plus per-antenna log(|H_tilde| + eps).
        """
        clean = interpolate_pilot_subcarriers(csi_complex)
        h_tilde = agc_rescale_csi(clean)
        if self.enable_delay_gating:
            h_tilde = delay_gate_csi_cir(
                h_tilde,
                bandwidth_mhz=self.bandwidth_mhz,
                max_excess_delay_m=self.max_excess_delay_m,
            )

        n_tx, n_rx, k_len = h_tilde.shape
        streams = h_tilde.reshape(n_tx * n_rx, k_len)
        log_amp = np.log(np.abs(streams) + 1e-4).astype(np.float32)

        if streams.shape[0] <= 1:
            san_phase = sanitize_csi_phase(np.angle(streams))
            return np.concatenate([san_phase, log_amp], axis=0).astype(np.float32)

        ref_idx = self.role_selector.update(streams, ts_ns=ts_ns)
        r_reg = compute_regularized_csi_ratio(
            streams, ref_idx=ref_idx, lambda_scale=self.lambda_reg_scale
        )
        dr = self.clutter_sub.step(r_reg, ts_ns=ts_ns)
        return np.concatenate([dr.real, dr.imag, log_amp], axis=0).astype(np.float32)

    def process_sequence(self, csi_sequence: np.ndarray, ts_ns_seq: np.ndarray) -> np.ndarray:
        """Process a temporal sequence [T, tx, rx, K] causally -> [T, C_out, K] float32."""
        self.reset()
        out_list = [
            self.process_frame(csi_sequence[i], int(ts_ns_seq[i]))
            for i in range(len(csi_sequence))
        ]
        return np.stack(out_list, axis=0).astype(np.float32)


def hampel_filter_time(
    values: np.ndarray,
    half_window: int = 5,
    n_sigma: float = 3.0,
    min_scale: float = 1e-4,
) -> np.ndarray:
    """Vectorized Hampel outlier filter along the time axis (axis=0) for impulse spike removal."""
    arr = np.asarray(values, dtype=np.float32)
    t_len = arr.shape[0]
    if t_len < 3 or half_window <= 0:
        return arr.copy()

    w = min(int(half_window), (t_len - 1) // 2 if t_len >= 3 else 1)
    if w <= 0:
        return arr.copy()

    pad_spec = [(w, w)] + [(0, 0)] * (arr.ndim - 1)
    padded = np.pad(arr, pad_spec, mode="edge")
    windows = sliding_window_view(padded, window_shape=2 * w + 1, axis=0)
    median = np.median(windows, axis=-1)
    mad = np.median(np.abs(windows - median[..., None]), axis=-1)
    sigma = np.maximum(np.float32(1.4826) * mad, np.float32(min_scale))
    outlier_mask = np.abs(arr - median) > (np.float32(n_sigma) * sigma)
    return np.where(outlier_mask, median, arr).astype(np.float32)


class StatefulHampelFilter:
    """Causal O(window) Hampel filter using a preallocated ring buffer for live streaming."""

    def __init__(self, window_len: int = 7, n_sigma: float = 3.0, min_scale: float = 1e-4) -> None:
        self.window_len = max(3, int(window_len))
        self.n_sigma = float(n_sigma)
        self.min_scale = float(min_scale)
        self._buf: np.ndarray | None = None
        self._count: int = 0
        self._cursor: int = 0

    def reset(self) -> None:
        self._buf = None
        self._count = 0
        self._cursor = 0

    def step(self, sample: np.ndarray) -> np.ndarray:
        """Process one incoming sample [C, K] (or arbitrary trailing shape) causally."""
        arr = np.asarray(sample, dtype=np.float32)
        if self._buf is None:
            self._buf = np.empty((self.window_len, *arr.shape), dtype=np.float32)
        self._buf[self._cursor] = arr
        self._cursor = (self._cursor + 1) % self.window_len
        self._count = min(self.window_len, self._count + 1)

        if self._count < 3:
            return arr.copy()
        view = self._buf[: self._count]
        mid = self._count // 2
        # O(N) selection via np.partition instead of full sort in np.median
        median = np.partition(view, mid, axis=0)[mid]
        abs_dev = np.abs(view - median)
        mad = np.partition(abs_dev, mid, axis=0)[mid]
        sigma = np.maximum(np.float32(1.4826) * mad, np.float32(self.min_scale))
        outlier_mask = np.abs(arr - median) > (np.float32(self.n_sigma) * sigma)
        return np.where(outlier_mask, median, arr).astype(np.float32)


def butterworth_bandpass_time(
    values: np.ndarray,
    fs_hz: float,
    lowcut_hz: float = 0.5,
    highcut_hz: float = 15.0,
    order: int = 4,
    causal: bool = False,
) -> np.ndarray:
    """Apply an Nth-order Butterworth bandpass filter along axis=0 (time)."""
    arr = np.asarray(values, dtype=np.float32)
    nyquist = 0.5 * float(fs_hz)
    if not (0.0 < lowcut_hz < highcut_hz < nyquist):
        raise ValueError(
            f"Invalid bandpass range [{lowcut_hz}, {highcut_hz}] Hz for fs={fs_hz} Hz (Nyquist={nyquist} Hz)."
        )
    if arr.shape[0] < 4:
        return arr.copy()

    sos = signal.butter(
        int(order),
        [float(lowcut_hz), float(highcut_hz)],
        btype="bandpass",
        fs=float(fs_hz),
        output="sos",
    )
    if causal or arr.shape[0] <= 3 * (2 * int(order) + 1):
        filtered = signal.sosfilt(sos, arr.astype(np.float64), axis=0)
    else:
        filtered = signal.sosfiltfilt(sos, arr.astype(np.float64), axis=0)
    return filtered.astype(np.float32)


class StatefulCSIBandpassFilter:
    """Stateful causal Butterworth bandpass filter preserving `zi` across streaming packets."""

    def __init__(
        self,
        fs_hz: float,
        lowcut_hz: float = 0.5,
        highcut_hz: float = 15.0,
        order: int = 4,
    ) -> None:
        nyquist = 0.5 * float(fs_hz)
        if not (0.0 < lowcut_hz < highcut_hz < nyquist):
            raise ValueError(
                f"Invalid bandpass range [{lowcut_hz}, {highcut_hz}] Hz for fs={fs_hz} Hz (Nyquist={nyquist} Hz)."
            )
        self.fs_hz = float(fs_hz)
        self.lowcut_hz = float(lowcut_hz)
        self.highcut_hz = float(highcut_hz)
        self.order = int(order)
        self.sos = signal.butter(
            self.order,
            [self.lowcut_hz, self.highcut_hz],
            btype="bandpass",
            fs=self.fs_hz,
            output="sos",
        )
        self._zi_template = signal.sosfilt_zi(self.sos)
        self._zi: np.ndarray | None = None

    def reset(self) -> None:
        self._zi = None

    def _ensure_zi(self, first_sample: np.ndarray) -> None:
        trailing_shape = first_sample.shape
        expand_axes = (slice(None), slice(None)) + (None,) * len(trailing_shape)
        self._zi = self._zi_template[expand_axes] * first_sample[None, None, ...]

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Filter a temporal chunk [T, ...] causally while advancing internal `zi` state."""
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.shape[0] == 0:
            return arr.astype(np.float32)
        if self._zi is None:
            self._ensure_zi(arr[0])
        filtered, self._zi = signal.sosfilt(self.sos, arr, axis=0, zi=self._zi)
        return filtered.astype(np.float32)

    def step(self, sample: np.ndarray) -> np.ndarray:
        """Filter a single packet sample [...] causally while preserving `zi` across packets."""
        arr = np.asarray(sample, dtype=np.float64)[None, ...]
        return self.process_chunk(arr)[0]


@dataclass
class SubcarrierCompressor:
    """Compresses subcarriers via top-variance selection or PCA projection."""

    method: str = "top_variance"
    num_components: int = 32
    _selected_indices: np.ndarray | None = None
    _pca_mean: np.ndarray | None = None
    _pca_components: np.ndarray | None = None

    def fit(self, csi_tensor: np.ndarray) -> "SubcarrierCompressor":
        """Fit compressor on sanitized CSI tensor [T, ..., K]."""
        arr = np.asarray(csi_tensor, dtype=np.float32)
        k_in = arr.shape[-1]
        target_k = min(int(self.num_components), k_in)
        flat = arr.reshape(-1, k_in)

        if self.method == "top_variance":
            variances = np.var(flat, axis=0)
            top_idx = np.argsort(variances)[::-1][:target_k]
            self._selected_indices = np.sort(top_idx)
        elif self.method == "pca":
            mean = np.mean(flat, axis=0, keepdims=True)
            centered = flat - mean
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            self._pca_mean = mean.reshape(k_in).astype(np.float32)
            self._pca_components = vt[:target_k].T.astype(np.float32)
        else:
            raise ValueError(f"Unknown subcarrier compression method: {self.method!r}")
        return self

    def transform(self, tensor: np.ndarray) -> np.ndarray:
        """Apply fitted subcarrier compression along the last axis."""
        arr = np.asarray(tensor, dtype=np.float32)
        if self.method == "top_variance":
            if self._selected_indices is None:
                raise RuntimeError("SubcarrierCompressor must be fitted before transform().")
            return np.take(arr, self._selected_indices, axis=-1).astype(np.float32)
        if self.method == "pca":
            if self._pca_mean is None or self._pca_components is None:
                raise RuntimeError("SubcarrierCompressor must be fitted before transform().")
            orig_shape = arr.shape[:-1]
            flat = arr.reshape(-1, arr.shape[-1])
            proj = (flat - self._pca_mean) @ self._pca_components
            return proj.reshape(*orig_shape, self._pca_components.shape[1]).astype(np.float32)
        raise ValueError(f"Unknown subcarrier compression method: {self.method!r}")

    def fit_transform(self, csi_tensor: np.ndarray) -> np.ndarray:
        return self.fit(csi_tensor).transform(csi_tensor)


def sanitize_csi_tensor(
    csi_complex: np.ndarray,
    fs_hz: float,
    ts_ns: np.ndarray | None = None,
    bandwidth_mhz: float = 80.0,
    enable_delay_gating: bool = False,
    hampel_half_window: int = 5,
    hampel_n_sigma: float = 3.0,
    bandpass_order: int = 4,
    lowcut_hz: float = 0.5,
    highcut_hz: float = 15.0,
    causal: bool = True,
) -> np.ndarray:
    """Run full 2x2 CSI Ratio + log-amp sanitization on uniformly sampled [T, tx, rx, K] CSI."""
    t_len = csi_complex.shape[0]
    if ts_ns is None:
        ts_ns = np.arange(t_len, dtype=np.int64) * int(round(1e9 / max(1.0, fs_hz)))
    num_streams = int(csi_complex.shape[1] * csi_complex.shape[2])
    proc = CSIRatioProcessor(
        num_streams=num_streams,
        bandwidth_mhz=bandwidth_mhz,
        enable_delay_gating=enable_delay_gating,
    )
    feats = proc.process_sequence(csi_complex, ts_ns)
    feats_clean = hampel_filter_time(feats, half_window=hampel_half_window, n_sigma=hampel_n_sigma)
    return butterworth_bandpass_time(
        feats_clean,
        fs_hz=fs_hz,
        lowcut_hz=lowcut_hz,
        highcut_hz=highcut_hz,
        order=bandpass_order,
        causal=causal,
    )
