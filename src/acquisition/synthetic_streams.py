"""Synthetic correlated multi-modal RF + HID generators for Phase 1 Windows verification.

Architectural invariant:
    Bluetooth Classic RSSI and 5 GHz Wi-Fi CSI are generated from strictly separate,
    asynchronous physical propagation forward models driven by a shared kinematic state.
    CSI phase and subcarriers are NEVER derived from scalar RSSI.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from src.acquisition.interfaces import (
    CSISourceAdapter,
    HIDGroundTruthAdapter,
    RSSISourceAdapter,
)
from src.acquisition.schemas import CSIFrame, HIDFrame, RSSIFrame
from src.config import DEFAULT_CONTROLLER_MAC, GESTURE_CLASSES


@dataclass(frozen=True, slots=True)
class KinematicSegment:
    """One scheduled ground-truth activity interval."""

    start_sec: float
    end_sec: float
    gesture: str
    ambient_motion: bool


@dataclass(frozen=True, slots=True)
class KinematicSample:
    """Instantaneous physical controller pose and room disturbance state."""

    t_sec: float
    lx: float
    ly: float
    rx: float
    ry: float
    lt: float
    rt: float
    buttons_bitmask: int
    gesture: str
    is_moving: bool
    ambient_motion: bool


class SyntheticKinematicScenario:
    """Deterministic physical trajectory and bystander-motion schedule."""

    def __init__(
        self,
        duration_sec: float = 45.0,
        baseline_sec: float = 5.0,
        seed: int = 42,
        include_ambient_noise: bool = True,
    ) -> None:
        self.duration_sec = float(duration_sec)
        self.baseline_sec = float(baseline_sec)
        self.seed = int(seed)
        self.include_ambient_noise = bool(include_ambient_noise)
        self.rng = np.random.default_rng(self.seed)
        self.segments = self._build_schedule()

    def _build_schedule(self) -> list[KinematicSegment]:
        segments: list[KinematicSegment] = []
        t = 0.0
        if self.baseline_sec > 0.0:
            end_base = min(self.duration_sec, self.baseline_sec)
            segments.append(
                KinematicSegment(start_sec=0.0, end_sec=end_base, gesture="idle", ambient_motion=False)
            )
            t = end_base

        active_gestures = [g for g in GESTURE_CLASSES if g != "idle"]
        # Balanced cycle so every gesture + idle+ambient appears reliably in short runs
        pattern = [
            ("wave", False),
            ("idle", True),
            ("tilt_left", False),
            ("tilt_right", False),
            ("idle", True),
            ("push", False),
            ("pull", False),
            ("shake", True),
            ("idle", False),
        ]
        idx = 0
        while t < self.duration_sec - 1e-6:
            seg_len = float(self.rng.uniform(2.2, 3.4))
            end_t = min(self.duration_sec, t + seg_len)
            if idx < len(pattern):
                gesture, amb = pattern[idx]
            else:
                if self.rng.random() < 0.30:
                    gesture = "idle"
                    amb = bool(self.rng.random() < 0.70)
                else:
                    gesture = str(active_gestures[int(self.rng.integers(0, len(active_gestures)))])
                    amb = bool(self.rng.random() < 0.25)
            segments.append(
                KinematicSegment(
                    start_sec=t,
                    end_sec=end_t,
                    gesture=gesture,
                    ambient_motion=bool(amb and self.include_ambient_noise),
                )
            )
            t = end_t
            idx += 1
        return segments

    def sample_at(self, t_sec: float) -> KinematicSample:
        """Evaluate controller pose and ambient bystander flag at time t_sec."""
        seg = self.segments[-1]
        for candidate in self.segments:
            if candidate.start_sec <= t_sec < candidate.end_sec:
                seg = candidate
                break

        dur = max(1e-3, seg.end_sec - seg.start_sec)
        u = float(np.clip((t_sec - seg.start_sec) / dur, 0.0, 1.0))
        env = float(np.sin(np.pi * u) ** 0.75)
        tau = t_sec - seg.start_sec

        lx = ly = rx = ry = lt = rt = 0.0
        buttons = 0
        gesture = seg.gesture

        if gesture == "wave":
            lx = 0.85 * np.sin(2.0 * np.pi * 2.1 * tau) * env
            ly = 0.30 * np.cos(2.0 * np.pi * 2.1 * tau) * env
            rx = 0.45 * np.sin(2.0 * np.pi * 2.1 * tau) * env
            buttons = 0x0001
        elif gesture == "tilt_left":
            lx = -0.88 * env
            rx = -0.42 * env
            ry = 0.28 * env
            lt = 0.65 * env
            buttons = 0x0002
        elif gesture == "tilt_right":
            lx = 0.88 * env
            rx = 0.42 * env
            ry = -0.28 * env
            rt = 0.65 * env
            buttons = 0x0004
        elif gesture == "push":
            ly = 0.90 * env
            ry = 0.55 * env
            rt = 0.40 * env
            buttons = 0x0008
        elif gesture == "pull":
            ly = -0.90 * env
            ry = -0.55 * env
            lt = 0.40 * env
            buttons = 0x0010
        elif gesture == "shake":
            lx = 0.78 * np.sin(2.0 * np.pi * 5.8 * tau) * env
            ly = -0.35 * np.cos(2.0 * np.pi * 5.8 * tau) * env
            rx = -0.62 * np.sin(2.0 * np.pi * 5.8 * tau) * env
            ry = 0.74 * np.cos(2.0 * np.pi * 5.8 * tau) * env
            buttons = 0x0020

        is_moving = gesture != "idle"
        return KinematicSample(
            t_sec=t_sec,
            lx=float(lx),
            ly=float(ly),
            rx=float(rx),
            ry=float(ry),
            lt=float(lt),
            rt=float(rt),
            buttons_bitmask=buttons,
            gesture=gesture,
            is_moving=is_moving,
            ambient_motion=seg.ambient_motion,
        )


def _generate_async_timestamps_ns(
    start_ns: int,
    duration_sec: float,
    nominal_hz: float,
    jitter_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create strictly increasing monotonic timestamps with realistic jitter."""
    dt_nom = 1.0 / nominal_hz
    t = 0.0
    times_sec = []
    while t <= duration_sec:
        times_sec.append(t)
        step = dt_nom * float(1.0 + rng.uniform(-jitter_frac, jitter_frac))
        t += max(0.1 * dt_nom, step)
    return start_ns + np.round(np.asarray(times_sec) * 1e9).astype(np.int64)


class SyntheticRSSIAdapter(RSSISourceAdapter):
    """Simulates Bluetooth Classic 20 Hz RSSI bound to controller 83:34:03:14:2A:09."""

    def __init__(
        self,
        scenario: SyntheticKinematicScenario,
        start_ts_ns: int | None = None,
        sampling_hz: float = 20.0,
        device_mac: str = DEFAULT_CONTROLLER_MAC,
        baseline_dbm: float = -58.0,
        seed: int = 101,
        spike_prob: float = 0.015,
    ) -> None:
        self.scenario = scenario
        self.start_ts_ns = int(start_ts_ns) if start_ts_ns is not None else time.monotonic_ns()
        self.sampling_hz = float(sampling_hz)
        self.device_mac = device_mac
        self.baseline_dbm = float(baseline_dbm)
        self.seed = int(seed)
        self.spike_prob = float(spike_prob)
        self._frames: list[RSSIFrame] = []
        self._idx = 0

    def open(self) -> None:
        rng = np.random.default_rng(self.seed)
        ts_list = _generate_async_timestamps_ns(
            self.start_ts_ns, self.scenario.duration_sec, self.sampling_hz, jitter_frac=0.12, rng=rng
        )
        frames: list[RSSIFrame] = []
        for ts_ns in ts_list:
            t_sec = (int(ts_ns) - self.start_ts_ns) / 1e9
            state = self.scenario.sample_at(t_sec)

            # Controller-specific BT Classic RSSI propagation model:
            # Stationary controller maintains tight link variance even when a bystander walks across room.
            if state.is_moving:
                kin_energy = abs(state.lx) + abs(state.ly) + 0.5 * abs(state.rx) + 0.5 * abs(state.ry)
                # Macro distance/orientation modulation + active body-hand fading
                macro_shift = -2.2 * state.ly + 1.1 * state.lx
                motion_osc = 1.65 * np.sin(2.0 * np.pi * 2.8 * t_sec + state.rx) * (0.4 + 0.6 * kin_energy)
                noise_std = 1.15 + 0.6 * kin_energy
            else:
                macro_shift = 0.0
                motion_osc = 0.0
                # Tiny ambient perturbation (insufficient to falsely gate idle as active controller motion)
                noise_std = 0.35 if state.ambient_motion else 0.25

            rssi = self.baseline_dbm + macro_shift + motion_osc + float(rng.normal(0.0, noise_std))

            # Occasional indoor multipath spike (tests 1D Kalman filter suppression)
            if rng.random() < self.spike_prob:
                rssi += float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 8.0))

            frames.append(RSSIFrame(ts_ns=int(ts_ns), device_mac=self.device_mac, rssi_dbm=rssi))

        self._frames = frames
        self._idx = 0

    def close(self) -> None:
        self._frames = []
        self._idx = 0

    def read_frame(self) -> RSSIFrame | None:
        if self._idx >= len(self._frames):
            return None
        frame = self._frames[self._idx]
        self._idx += 1
        return frame


class SyntheticCSIAdapter(CSISourceAdapter):
    """Simulates 5 GHz 2x2 MIMO Wi-Fi CSI with controller multipath kinematics + ambient room noise."""

    def __init__(
        self,
        scenario: SyntheticKinematicScenario,
        start_ts_ns: int | None = None,
        sampling_hz: float = 150.0,
        num_tx: int = 2,
        num_rx: int = 2,
        num_subcarriers: int = 56,
        seed: int = 202,
        impulse_prob: float = 0.01,
    ) -> None:
        self.scenario = scenario
        self.start_ts_ns = int(start_ts_ns) if start_ts_ns is not None else time.monotonic_ns()
        self.sampling_hz = float(sampling_hz)
        self.num_tx = int(num_tx)
        self.num_rx = int(num_rx)
        self.num_subcarriers = int(num_subcarriers)
        self.seed = int(seed)
        self.impulse_prob = float(impulse_prob)
        self._frames: list[CSIFrame] = []
        self._idx = 0

    def open(self) -> None:
        rng = np.random.default_rng(self.seed)
        ts_list = _generate_async_timestamps_ns(
            self.start_ts_ns, self.scenario.duration_sec, self.sampling_hz, jitter_frac=0.08, rng=rng
        )

        sc_idx = np.linspace(-1.0, 1.0, self.num_subcarriers, dtype=np.float32)
        # Spatial antenna steering signatures for 2x2 MIMO streams
        tx_rx_weights = rng.uniform(0.75, 1.25, size=(self.num_tx, self.num_rx, 1)).astype(np.float32)
        spatial_phase_bias = np.array(
            [[0.0, 0.55], [-0.55, 1.1]], dtype=np.float32
        )[: self.num_tx, : self.num_rx, None]
        static_base = (
            120.0
            * tx_rx_weights
            * np.exp(1j * (-0.35 * sc_idx[None, None, :] + spatial_phase_bias))
        ).astype(np.complex64)

        frames: list[CSIFrame] = []
        for ts_ns in ts_list:
            t_sec = (int(ts_ns) - self.start_ts_ns) / 1e9
            state = self.scenario.sample_at(t_sec)

            # Controller multipath scattering: distinct amplitude & spatial-differential phase
            # across subcarriers and 2x2 TX/RX antenna pairs (preserves CSI-Ratio differential Doppler).
            amp_mod = (
                28.0 * state.lx * np.cos(1.4 * np.pi * sc_idx[None, None, :] + spatial_phase_bias)
                + 28.0 * state.ly * np.sin(1.1 * np.pi * sc_idx[None, None, :] - 0.5 * spatial_phase_bias)
                + 20.0 * state.rx * sc_idx[None, None, :] * (1.0 + 0.5 * spatial_phase_bias)
                + 20.0 * state.ry * (1.0 - sc_idx[None, None, :] ** 2) * (1.0 - 0.4 * spatial_phase_bias)
            )
            phase_mod = (
                0.85 * state.lx * (0.6 + 0.7 * spatial_phase_bias + 0.4 * sc_idx[None, None, :])
                + 0.90 * state.ly * (0.5 - 0.8 * spatial_phase_bias + 0.3 * sc_idx[None, None, :])
                + 0.55 * state.rx * (sc_idx[None, None, :] + 0.9 * spatial_phase_bias)
                + 0.55 * state.ry * (np.cos(np.pi * sc_idx[None, None, :]) - 0.7 * spatial_phase_bias)
            )
            ctrl_component = (1.0 + amp_mod / 140.0) * np.exp(1j * phase_mod)

            # Uncorrelated ambient bystander room movement (randomized Doppler frequencies and
            # spatial signatures overlapping the human controller motion band so CSI-only cannot
            # distinguish room movement from controller motion without BT RSSI attribution).
            ambient_component = np.zeros_like(static_base)
            if state.ambient_motion:
                bystander_lx = np.sin(2.0 * np.pi * 1.9 * t_sec + 0.7)
                bystander_ly = np.cos(2.0 * np.pi * 2.6 * t_sec - 0.4)
                bystander_amp = (
                    28.0 * bystander_lx * np.cos(1.4 * np.pi * sc_idx[None, None, :] + spatial_phase_bias)
                    + 26.0 * bystander_ly * np.sin(1.1 * np.pi * sc_idx[None, None, :])
                )
                bystander_phase = (
                    0.80 * bystander_lx * (1.0 + 0.5 * sc_idx[None, None, :])
                    + 0.85 * bystander_ly * (1.0 - 0.4 * spatial_phase_bias)
                )
                ambient_component = static_base * (bystander_amp / 140.0) * np.exp(1j * bystander_phase) + (
                    24.0 * np.sin(2.0 * np.pi * 2.3 * t_sec + 1.5 * sc_idx[None, None, :])
                ) * np.exp(1j * bystander_phase)

            csi = static_base * ctrl_component + ambient_component

            # Hardware SFO slope + CFO offset per packet (must be sanitized by DSP layer)
            sfo_slope = float(rng.uniform(-1.8, 1.8))
            cfo_offset = float(rng.uniform(-np.pi, np.pi))
            sfo_cfo_phasor = np.exp(1j * (sfo_slope * sc_idx + cfo_offset))[None, None, :]
            csi = csi * sfo_cfo_phasor

            # Receiver thermal noise
            thermal = rng.normal(0.0, 1.8, size=csi.shape) + 1j * rng.normal(0.0, 1.8, size=csi.shape)
            csi = (csi + thermal).astype(np.complex64)

            # Occasional impulse outlier packet (tests Hampel filter)
            if rng.random() < self.impulse_prob:
                csi = (csi * rng.uniform(2.5, 4.0)).astype(np.complex64)

            # Simulated 5 GHz Wi-Fi chain RSSI (independent from BT Classic RSSI)
            wifi_chains = np.array(
                [
                    -42.0 + float(rng.normal(0.0, 0.8)),
                    -44.5 + float(rng.normal(0.0, 0.8)),
                ],
                dtype=np.float32,
            )

            frames.append(
                CSIFrame(
                    ts_ns=int(ts_ns),
                    num_tx=self.num_tx,
                    num_rx=self.num_rx,
                    num_subcarriers=self.num_subcarriers,
                    wifi_rssi_chains=wifi_chains,
                    csi_complex=csi,
                )
            )

        self._frames = frames
        self._idx = 0

    def close(self) -> None:
        self._frames = []
        self._idx = 0

    def read_frame(self) -> CSIFrame | None:
        if self._idx >= len(self._frames):
            return None
        frame = self._frames[self._idx]
        self._idx += 1
        return frame


class SyntheticHIDAdapter(HIDGroundTruthAdapter):
    """Generates synchronized ground-truth HID labels matching the kinematic scenario."""

    def __init__(
        self,
        scenario: SyntheticKinematicScenario,
        start_ts_ns: int | None = None,
        sampling_hz: float = 60.0,
        seed: int = 303,
    ) -> None:
        self.scenario = scenario
        self.start_ts_ns = int(start_ts_ns) if start_ts_ns is not None else time.monotonic_ns()
        self.sampling_hz = float(sampling_hz)
        self.seed = int(seed)
        self._frames: list[HIDFrame] = []
        self._idx = 0

    def open(self) -> None:
        rng = np.random.default_rng(self.seed)
        ts_list = _generate_async_timestamps_ns(
            self.start_ts_ns, self.scenario.duration_sec, self.sampling_hz, jitter_frac=0.04, rng=rng
        )
        frames: list[HIDFrame] = []
        for ts_ns in ts_list:
            t_sec = (int(ts_ns) - self.start_ts_ns) / 1e9
            state = self.scenario.sample_at(t_sec)
            frames.append(
                HIDFrame(
                    ts_ns=int(ts_ns),
                    lx=state.lx,
                    ly=state.ly,
                    rx=state.rx,
                    ry=state.ry,
                    lt=state.lt,
                    rt=state.rt,
                    buttons_bitmask=state.buttons_bitmask,
                    gesture_label=state.gesture,
                    ambient_motion=state.ambient_motion,
                )
            )
        self._frames = frames
        self._idx = 0

    def close(self) -> None:
        self._frames = []
        self._idx = 0

    def read_frame(self) -> HIDFrame | None:
        if self._idx >= len(self._frames):
            return None
        frame = self._frames[self._idx]
        self._idx += 1
        return frame


def generate_synthetic_session(
    duration_sec: float = 45.0,
    baseline_sec: float = 5.0,
    seed: int = 42,
    rssi_hz: float = 20.0,
    csi_hz: float = 150.0,
    hid_hz: float = 60.0,
    num_subcarriers: int = 56,
    include_ambient_noise: bool = True,
) -> tuple[list[RSSIFrame], list[CSIFrame], list[HIDFrame]]:
    """Convenience helper returning synchronized asynchronous synthetic streams on a shared clock."""
    start_ns = 1_000_000_000_000  # deterministic synthetic monotonic epoch
    scenario = SyntheticKinematicScenario(
        duration_sec=duration_sec,
        baseline_sec=baseline_sec,
        seed=seed,
        include_ambient_noise=include_ambient_noise,
    )
    with (
        SyntheticRSSIAdapter(scenario, start_ts_ns=start_ns, sampling_hz=rssi_hz, seed=seed + 1) as rssi_ad,
        SyntheticCSIAdapter(
            scenario,
            start_ts_ns=start_ns,
            sampling_hz=csi_hz,
            num_subcarriers=num_subcarriers,
            seed=seed + 2,
        ) as csi_ad,
        SyntheticHIDAdapter(scenario, start_ts_ns=start_ns, sampling_hz=hid_hz, seed=seed + 3) as hid_ad,
    ):
        return rssi_ad.read_all(), csi_ad.read_all(), hid_ad.read_all()
