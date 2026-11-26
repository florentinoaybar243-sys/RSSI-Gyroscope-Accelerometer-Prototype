"""Unit tests for 2x2 CSI Ratio, pilot interpolation, delay-gating, hysteresis, & async RSSI DSP."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from src.acquisition.schemas import CSIFrame, HIDFrame, RSSIFrame
from src.acquisition.synthetic_streams import generate_synthetic_session
from src.dsp.alignment import WindowAligner
from src.dsp.csi_sanitization import (
    AntennaRoleSelector,
    CSIRatioProcessor,
    StatefulCSIBandpassFilter,
    StatefulHampelFilter,
    SubcarrierCompressor,
    butterworth_bandpass_time,
    compute_regularized_csi_ratio,
    delay_gate_csi_cir,
    hampel_filter_time,
    interpolate_pilot_subcarriers,
    sanitize_csi_phase,
)
from src.dsp.kalman import KalmanFilter1D
from src.dsp.rssi_features import extract_rssi_features


def test_kalman_filter_suppresses_multipath_spikes() -> None:
    rng = np.random.default_rng(12)
    t = np.arange(200)
    clean = -58.0 + 1.5 * np.sin(2.0 * np.pi * t / 40.0)
    noisy = clean + rng.normal(0.0, 0.8, size=len(t))
    noisy[50] += 14.0
    noisy[120] -= 15.0

    kf = KalmanFilter1D(process_variance=0.08, measurement_variance=1.2)
    filtered = kf.filter_series(noisy)

    assert abs(filtered[50] - clean[50]) < 4.0
    assert abs(filtered[120] - clean[120]) < 4.0
    assert np.std(filtered - clean) < np.std(noisy - clean)


def test_async_rssi_context_decays_static_dc_shift() -> None:
    """Verify 5-channel async RSSI context adapts away static +23 dB DC steps without raw dBm."""
    n = 300
    ts_ns = 1_000_000_000 + np.arange(n, dtype=np.int64) * 50_000_000  # 20 Hz, 15s
    rssi = np.full(n, -58.0, dtype=np.float32)
    # Static step +23 dB at t=3s (controller sits motionless close to laptop at -35 dBm)
    rssi[60:] = -35.0

    feats, _ = extract_rssi_features(ts_ns, rssi, ema_tau_sec=1.5)
    assert feats.shape == (n, 5)
    assert feats.dtype == np.float32
    # After slow EMA adapts (~8s later), delta_ema and both variances return to ~0
    assert abs(feats[-1, 0]) < 0.25
    assert feats[-1, 1] < 0.01
    assert feats[-1, 2] < 0.01
    assert feats[-1, 3] > 3.5  # log1p(50 ms)


def test_csi_ratio_pilots_deep_fade_delay_gating_and_hysteresis() -> None:
    # 1. Pilot interpolation across near-zero null subcarriers
    k = np.arange(56, dtype=np.float32)
    smooth = (100.0 + 10.0 * np.cos(0.1 * k) + 1j * (20.0 + 5.0 * np.sin(0.1 * k))).astype(np.complex64)
    with_nulls = smooth[None, None, :].copy()
    with_nulls[0, 0, [7, 21, 35, 49]] = 0.0 + 0.0j
    interp = interpolate_pilot_subcarriers(with_nulls)
    assert np.all(np.abs(interp[0, 0, [7, 21, 35, 49]]) > 50.0)

    # 2. Tikhonov-regularized 2x2 CSI Ratio deep-fade stability
    streams = np.ones((4, 56), dtype=np.complex64) * (1.0 + 0.5j)
    streams[0, 10] = 1e-6 + 0.0j  # severe deep fade on reference antenna m_ref=0 at sc=10
    ratio = compute_regularized_csi_ratio(streams, ref_idx=0, lambda_scale=0.03)
    assert ratio.shape == (3, 56)
    assert np.all(np.isfinite(ratio))
    assert np.max(np.abs(ratio)) < 50.0

    # 3. Wideband 160 MHz LoS-aligned 1D IFFT near-field excess-delay truncation (<= 3.0 m)
    sc = np.arange(128, dtype=np.float64)
    df = 160e6 / 128.0
    tau_los = 5e-9
    tau_far = 85e-9  # ~24 m excess path -> well past 3.0 m truncation gate
    h_los = 1.0 * np.exp(-1j * 2.0 * np.pi * sc * df * tau_los)
    h_far = 0.8 * np.exp(-1j * 2.0 * np.pi * sc * df * tau_far)
    h_combined = (h_los + h_far)[None, None, :].astype(np.complex64)
    h_gated = delay_gate_csi_cir(h_combined, bandwidth_mhz=160.0, max_excess_delay_m=3.0)
    # Far echo energy should be strongly suppressed relative to LoS
    err_vs_los = np.mean(np.abs(h_gated[0, 0] - h_los))
    assert err_vs_los < 0.30

    # 4. Antenna-role hysteresis (> 200 ms low-motion gap required before switching m_ref)
    selector = AntennaRoleSelector(num_streams=4, hysteresis_ms=200.0, min_gap_ratio=0.15)
    t0 = 1_000_000_000
    base = np.ones((4, 16), dtype=np.complex64)
    base[2] *= 2.0  # candidate stream 2 has higher stable SNR
    assert selector.update(base, t0) == 0
    assert selector.update(base, t0 + 100_000_000) == 0  # < 200 ms -> holds ref=0
    assert selector.update(base, t0 + 250_000_000) == 2  # > 200 ms -> switches to ref=2

    # 5. CSIRatioProcessor end-to-end 2x2 output shape (3*M - 2 = 10 channels for M=4)
    proc = CSIRatioProcessor(num_streams=4, enable_delay_gating=True, bandwidth_mhz=80.0)
    feat = proc.process_frame(np.ones((2, 2, 56), dtype=np.complex64), ts_ns=t0)
    assert feat.shape == (10, 56)


def test_csi_linear_phase_sanitization_removes_sfo_cfo() -> None:
    k = np.arange(56, dtype=np.float64)
    nonlinear = 0.45 * np.sin(0.15 * k)
    corrupted = nonlinear + 0.38 * k + 2.4
    wrapped = np.angle(np.exp(1j * corrupted))[None, None, None, :]

    sanitized = sanitize_csi_phase(wrapped)[0, 0, 0]
    corrupted2 = nonlinear - 0.62 * k - 1.9
    wrapped2 = np.angle(np.exp(1j * corrupted2))[None, None, None, :]
    sanitized2 = sanitize_csi_phase(wrapped2)[0, 0, 0]
    np.testing.assert_allclose(sanitized, sanitized2, atol=1e-4)


def test_hampel_and_butterworth_bandpass() -> None:
    fs = 100.0
    t = np.arange(500) / fs
    sig_3hz = np.sin(2.0 * np.pi * 3.0 * t)[:, None]
    sig_drift = 5.0 * np.sin(2.0 * np.pi * 0.1 * t)[:, None]
    sig_hf = 3.0 * np.sin(2.0 * np.pi * 35.0 * t)[:, None]

    with_spike = sig_3hz.copy()
    with_spike[250, 0] = 25.0
    hampel_out = hampel_filter_time(with_spike, half_window=5, n_sigma=3.0)
    assert abs(hampel_out[250, 0]) < 1.5

    combined = sig_drift + sig_3hz + sig_hf
    bp = butterworth_bandpass_time(combined, fs_hz=fs, lowcut_hz=0.5, highcut_hz=15.0, order=4)
    interior = slice(100, 400)
    rms_err = float(np.sqrt(np.mean((bp[interior] - sig_3hz[interior]) ** 2)))
    assert rms_err < 0.25


def test_stateful_causal_sosfilt_matches_continuous_stream() -> None:
    rng = np.random.default_rng(9)
    fs = 100.0
    x = rng.normal(0.0, 1.0, size=(80, 10, 16)).astype(np.float64) + 5.0

    sos = signal.butter(4, [0.5, 15.0], btype="bandpass", fs=fs, output="sos")
    zi0 = signal.sosfilt_zi(sos)[:, :, None, None] * x[0:1]
    ref_out, _ = signal.sosfilt(sos, x, axis=0, zi=zi0)

    sf = StatefulCSIBandpassFilter(fs_hz=fs, lowcut_hz=0.5, highcut_hz=15.0, order=4)
    stream_out = np.stack([sf.step(x[t]) for t in range(len(x))], axis=0)
    np.testing.assert_allclose(stream_out, ref_out.astype(np.float32), atol=1e-5)

    sh = StatefulHampelFilter(window_len=5, n_sigma=3.0)
    for t in range(10):
        val = np.ones((10, 4), dtype=np.float32) * (20.0 if t == 7 else 1.0)
        res = sh.step(val)
        if t == 7:
            assert np.all(res < 2.0)


def test_right_edge_target_alignment_zero_lag() -> None:
    start_ns = 10_000_000_000
    rssi = [
        RSSIFrame(ts_ns=start_ns + i * 50_000_000, device_mac="83:34:03:14:2A:09", rssi_dbm=-58.0)
        for i in range(60)
    ]
    csi = [
        CSIFrame(
            ts_ns=start_ns + i * 10_000_000,
            num_tx=2,
            num_rx=2,
            num_subcarriers=16,
            wifi_rssi_chains=np.array([-42.0, -44.0], dtype=np.float32),
            csi_complex=np.ones((2, 2, 16), dtype=np.complex64),
        )
        for i in range(300)
    ]
    hid = []
    for i in range(180):
        t_sec = i / 60.0
        active = t_sec >= 1.8
        hid.append(
            HIDFrame(
                ts_ns=start_ns + int(round(t_sec * 1e9)),
                lx=0.95 if active else 0.0,
                ly=0.0,
                rx=0.0,
                ry=0.0,
                gesture_label="push" if active else "idle",
            )
        )

    aligner = WindowAligner(window_duration_sec=1.0, stride_sec=0.05, num_subcarrier_components=8)
    ds = aligner.build_aligned_dataset(rssi, csi, hid, fit=True)

    t_rel = (ds.ts_ns - start_ns) / 1e9
    idx_19 = int(np.argmin(np.abs(t_rel - 1.9)))
    assert abs(t_rel[idx_19] - 1.9) < 0.06
    assert ds.axes_targets[idx_19, 0] == pytest.approx(0.95, abs=1e-4)
    assert ds.gesture_targets[idx_19] != 0


def test_subcarrier_compression_and_window_aligner() -> None:
    rng = np.random.default_rng(5)
    amp = rng.normal(0.0, 1.0, size=(120, 10, 56)).astype(np.float32)
    for method in ("top_variance", "pca"):
        comp = SubcarrierCompressor(method=method, num_components=24)
        out = comp.fit_transform(amp)
        assert out.shape == (120, 10, 24)

    rssi, csi, hid = generate_synthetic_session(duration_sec=14.0, baseline_sec=5.0, seed=77, csi_hz=120.0)
    aligner = WindowAligner(
        window_duration_sec=1.0,
        stride_sec=0.033,
        baseline_calibration_sec=5.0,
        num_subcarrier_components=24,
    )
    aligned = aligner.build_aligned_dataset(rssi, csi, hid, fit=True)
    assert aligned.rssi_windows.shape[1:] == (30, 5)
    assert aligned.csi_windows.shape[1:] == (10, 64, 24)
    assert aligned.axes_targets.shape[1] == 4
    assert len(aligned.ts_ns) > 300
