"""Normalized acquisition frame schemas and batch tensor/DataFrame converters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd


def _clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


@dataclass(slots=True)
class RSSIFrame:
    """Normalized Bluetooth Classic RSSI + link-budget telemetry sample."""

    ts_ns: int
    device_mac: str
    rssi_dbm: float
    tx_power_level: float | None = None
    link_quality: int | None = None
    l2cap_rtt_ms: float | None = None
    grpr_clamped: bool = False

    def __post_init__(self) -> None:
        self.ts_ns = int(np.int64(self.ts_ns))
        self.device_mac = str(self.device_mac).upper()
        self.rssi_dbm = float(np.float32(self.rssi_dbm))
        if self.tx_power_level is not None:
            self.tx_power_level = float(np.float32(self.tx_power_level))
        if self.link_quality is not None:
            self.link_quality = int(max(0, min(255, int(self.link_quality))))
        if self.l2cap_rtt_ms is not None:
            self.l2cap_rtt_ms = float(np.float32(self.l2cap_rtt_ms))
        self.grpr_clamped = bool(self.grpr_clamped or (abs(self.rssi_dbm) < 1e-6))


@dataclass(slots=True)
class CSIFrame:
    """Normalized 5 GHz Wi-Fi CSI packet frame."""

    ts_ns: int
    num_tx: int
    num_rx: int
    num_subcarriers: int
    wifi_rssi_chains: np.ndarray
    csi_complex: np.ndarray
    ftm_rtt_ns: float | None = None

    def __post_init__(self) -> None:
        self.ts_ns = int(np.int64(self.ts_ns))
        self.num_tx = int(np.int32(self.num_tx))
        self.num_rx = int(np.int32(self.num_rx))
        self.num_subcarriers = int(np.int32(self.num_subcarriers))

        chains = np.asarray(self.wifi_rssi_chains, dtype=np.float32).reshape(-1)
        if chains.shape != (2,):
            raise ValueError(f"wifi_rssi_chains must have shape (2,), got {chains.shape}")
        self.wifi_rssi_chains = chains

        expected_shape = (self.num_tx, self.num_rx, self.num_subcarriers)
        csi = np.asarray(self.csi_complex, dtype=np.complex64)
        if csi.shape != expected_shape:
            raise ValueError(f"csi_complex shape {csi.shape} != expected {expected_shape}")
        self.csi_complex = np.ascontiguousarray(csi, dtype=np.complex64)

        if self.ftm_rtt_ns is not None:
            self.ftm_rtt_ns = float(self.ftm_rtt_ns)


@dataclass(slots=True)
class HIDFrame:
    """Normalized gamepad HID ground-truth frame."""

    ts_ns: int
    lx: float
    ly: float
    rx: float
    ry: float
    lt: float = 0.0
    rt: float = 0.0
    buttons_bitmask: int = 0
    gesture_label: str | None = field(default=None)
    ambient_motion: bool = field(default=False)

    def __post_init__(self) -> None:
        self.ts_ns = int(np.int64(self.ts_ns))
        self.lx = float(np.float32(_clamp(self.lx, -1.0, 1.0)))
        self.ly = float(np.float32(_clamp(self.ly, -1.0, 1.0)))
        self.rx = float(np.float32(_clamp(self.rx, -1.0, 1.0)))
        self.ry = float(np.float32(_clamp(self.ry, -1.0, 1.0)))
        self.lt = float(np.float32(_clamp(self.lt, 0.0, 1.0)))
        self.rt = float(np.float32(_clamp(self.rt, 0.0, 1.0)))
        self.buttons_bitmask = int(np.uint32(self.buttons_bitmask))
        self.ambient_motion = bool(self.ambient_motion)


def rssi_frames_to_dataframe(frames: Iterable[RSSIFrame]) -> pd.DataFrame:
    """Convert RSSIFrame sequence to a typed pandas DataFrame for Parquet persistence."""
    frame_list = list(frames)
    if not frame_list:
        return pd.DataFrame(
            {
                "ts_ns": pd.Series(dtype="int64"),
                "device_mac": pd.Series(dtype="string"),
                "rssi_dbm": pd.Series(dtype="float32"),
                "tx_power_level": pd.Series(dtype="float32"),
                "link_quality": pd.Series(dtype="float32"),
                "l2cap_rtt_ms": pd.Series(dtype="float32"),
                "grpr_clamped": pd.Series(dtype="bool"),
            }
        )
    df = pd.DataFrame(
        {
            "ts_ns": np.array([f.ts_ns for f in frame_list], dtype=np.int64),
            "device_mac": pd.Series([f.device_mac for f in frame_list], dtype="string"),
            "rssi_dbm": np.array([f.rssi_dbm for f in frame_list], dtype=np.float32),
            "tx_power_level": np.array(
                [f.tx_power_level if f.tx_power_level is not None else np.nan for f in frame_list],
                dtype=np.float32,
            ),
            "link_quality": np.array(
                [float(f.link_quality) if f.link_quality is not None else np.nan for f in frame_list],
                dtype=np.float32,
            ),
            "l2cap_rtt_ms": np.array(
                [f.l2cap_rtt_ms if f.l2cap_rtt_ms is not None else np.nan for f in frame_list],
                dtype=np.float32,
            ),
            "grpr_clamped": np.array([f.grpr_clamped for f in frame_list], dtype=bool),
        }
    )
    return df


def dataframe_to_rssi_frames(df: pd.DataFrame) -> list[RSSIFrame]:
    """Reconstruct RSSIFrame instances from a DataFrame (backward compatible with legacy 3-col files)."""
    has_txp = "tx_power_level" in df.columns
    has_lq = "link_quality" in df.columns
    has_rtt = "l2cap_rtt_ms" in df.columns
    has_grpr = "grpr_clamped" in df.columns
    frames: list[RSSIFrame] = []
    for row in df.itertuples(index=False):
        txp_raw = getattr(row, "tx_power_level", np.nan) if has_txp else np.nan
        lq_raw = getattr(row, "link_quality", np.nan) if has_lq else np.nan
        rtt_raw = getattr(row, "l2cap_rtt_ms", np.nan) if has_rtt else np.nan
        grpr_raw = bool(getattr(row, "grpr_clamped", False)) if has_grpr else False
        frames.append(
            RSSIFrame(
                ts_ns=int(row.ts_ns),
                device_mac=str(row.device_mac),
                rssi_dbm=float(row.rssi_dbm),
                tx_power_level=None if pd.isna(txp_raw) else float(txp_raw),
                link_quality=None if pd.isna(lq_raw) else int(round(float(lq_raw))),
                l2cap_rtt_ms=None if pd.isna(rtt_raw) else float(rtt_raw),
                grpr_clamped=grpr_raw,
            )
        )
    return frames


def hid_frames_to_dataframe(frames: Iterable[HIDFrame]) -> pd.DataFrame:
    """Convert HIDFrame sequence to a typed pandas DataFrame for Parquet persistence."""
    frame_list = list(frames)
    if not frame_list:
        return pd.DataFrame(
            {
                "ts_ns": pd.Series(dtype="int64"),
                "lx": pd.Series(dtype="float32"),
                "ly": pd.Series(dtype="float32"),
                "rx": pd.Series(dtype="float32"),
                "ry": pd.Series(dtype="float32"),
                "lt": pd.Series(dtype="float32"),
                "rt": pd.Series(dtype="float32"),
                "buttons_bitmask": pd.Series(dtype="uint32"),
                "gesture_label": pd.Series(dtype="string"),
                "ambient_motion": pd.Series(dtype="bool"),
            }
        )
    df = pd.DataFrame(
        {
            "ts_ns": np.array([f.ts_ns for f in frame_list], dtype=np.int64),
            "lx": np.array([f.lx for f in frame_list], dtype=np.float32),
            "ly": np.array([f.ly for f in frame_list], dtype=np.float32),
            "rx": np.array([f.rx for f in frame_list], dtype=np.float32),
            "ry": np.array([f.ry for f in frame_list], dtype=np.float32),
            "lt": np.array([f.lt for f in frame_list], dtype=np.float32),
            "rt": np.array([f.rt for f in frame_list], dtype=np.float32),
            "buttons_bitmask": np.array([f.buttons_bitmask for f in frame_list], dtype=np.uint32),
            "gesture_label": pd.Series(
                [f.gesture_label if f.gesture_label is not None else pd.NA for f in frame_list],
                dtype="string",
            ),
            "ambient_motion": np.array([f.ambient_motion for f in frame_list], dtype=bool),
        }
    )
    return df


def dataframe_to_hid_frames(df: pd.DataFrame) -> list[HIDFrame]:
    """Reconstruct HIDFrame instances from a DataFrame."""
    has_gesture = "gesture_label" in df.columns
    has_ambient = "ambient_motion" in df.columns
    frames: list[HIDFrame] = []
    for row in df.itertuples(index=False):
        gesture = getattr(row, "gesture_label", None) if has_gesture else None
        if pd.isna(gesture):
            gesture = None
        ambient = bool(getattr(row, "ambient_motion", False)) if has_ambient else False
        frames.append(
            HIDFrame(
                ts_ns=int(row.ts_ns),
                lx=float(row.lx),
                ly=float(row.ly),
                rx=float(row.rx),
                ry=float(row.ry),
                lt=float(row.lt),
                rt=float(row.rt),
                buttons_bitmask=int(row.buttons_bitmask),
                gesture_label=str(gesture) if gesture is not None else None,
                ambient_motion=ambient,
            )
        )
    return frames


def csi_frames_to_arrays(frames: Iterable[CSIFrame]) -> dict[str, np.ndarray]:
    """Pack CSIFrame sequence into contiguous typed NumPy arrays for NPZ/HDF5 storage."""
    frame_list = list(frames)
    if not frame_list:
        return {
            "ts_ns": np.empty((0,), dtype=np.int64),
            "num_tx": np.int32(0),
            "num_rx": np.int32(0),
            "num_subcarriers": np.int32(0),
            "wifi_rssi_chains": np.empty((0, 2), dtype=np.float32),
            "csi_complex": np.empty((0, 0, 0, 0), dtype=np.complex64),
        }
    first = frame_list[0]
    for f in frame_list[1:]:
        if (f.num_tx, f.num_rx, f.num_subcarriers) != (
            first.num_tx,
            first.num_rx,
            first.num_subcarriers,
        ):
            raise ValueError("All CSI frames in a session tensor must share (num_tx, num_rx, num_subcarriers).")

    ts_ns = np.array([f.ts_ns for f in frame_list], dtype=np.int64)
    wifi_rssi_chains = np.stack([f.wifi_rssi_chains for f in frame_list]).astype(np.float32)
    csi_complex = np.stack([f.csi_complex for f in frame_list]).astype(np.complex64)
    out: dict[str, np.ndarray] = {
        "ts_ns": ts_ns,
        "num_tx": np.int32(first.num_tx),
        "num_rx": np.int32(first.num_rx),
        "num_subcarriers": np.int32(first.num_subcarriers),
        "wifi_rssi_chains": wifi_rssi_chains,
        "csi_complex": csi_complex,
    }
    if any(f.ftm_rtt_ns is not None for f in frame_list):
        out["ftm_rtt_ns"] = np.array(
            [f.ftm_rtt_ns if f.ftm_rtt_ns is not None else np.nan for f in frame_list],
            dtype=np.float32,
        )
    return out


def arrays_to_csi_frames(arrays: dict[str, np.ndarray]) -> list[CSIFrame]:
    """Reconstruct CSIFrame sequence from stored NumPy arrays."""
    ts_ns = arrays["ts_ns"]
    num_tx = int(arrays["num_tx"])
    num_rx = int(arrays["num_rx"])
    num_subcarriers = int(arrays["num_subcarriers"])
    chains = arrays["wifi_rssi_chains"]
    csi_complex = arrays["csi_complex"]
    ftm = arrays.get("ftm_rtt_ns", None)

    frames: list[CSIFrame] = []
    for idx in range(len(ts_ns)):
        ftm_val = None
        if ftm is not None and not np.isnan(ftm[idx]):
            ftm_val = float(ftm[idx])
        frames.append(
            CSIFrame(
                ts_ns=int(ts_ns[idx]),
                num_tx=num_tx,
                num_rx=num_rx,
                num_subcarriers=num_subcarriers,
                wifi_rssi_chains=chains[idx],
                csi_complex=csi_complex[idx],
                ftm_rtt_ns=ftm_val,
            )
        )
    return frames
