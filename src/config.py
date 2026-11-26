"""Configuration loader and hardware/protocol constants for DualRF-Joystick-Pose."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

GESTURE_CLASSES: tuple[str, ...] = (
    "idle",
    "wave",
    "tilt_left",
    "tilt_right",
    "push",
    "pull",
    "shake",
)
GESTURE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(GESTURE_CLASSES)}
ID_TO_GESTURE: dict[int, str] = {idx: name for idx, name in enumerate(GESTURE_CLASSES)}

DEFAULT_CONTROLLER_MAC = "83:34:03:14:2A:09"
DEFAULT_CONTROLLER_VID = 0x045E
DEFAULT_CONTROLLER_PID = 0x02E0
DEFAULT_AX211_PCI_ID = "8086:51F0"

ALLOWED_5GHZ_RANGE_MHZ = (5150.0, 5895.0)
ALLOWED_CSI_BANDWIDTHS_MHZ = (80, 160)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override mapping into a copy of base."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def get_default_config_path() -> Path:
    """Return path to config/default.yaml relative to repository root."""
    return Path(__file__).resolve().parent.parent / "config" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration, resolving optional single-parent `extends` inheritance."""
    cfg_path = Path(path) if path is not None else get_default_config_path()
    with cfg_path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}

    extends = data.pop("extends", None)
    if extends:
        parent_path = (cfg_path.parent / extends).resolve()
        parent_cfg = load_config(parent_path)
        data = _deep_merge(parent_cfg, data)
    return data


def validate_wifi_band(
    center_freq_mhz: float,
    bandwidth_mhz: int | None = None,
    strict_bandwidth: bool = False,
) -> None:
    """Enforce the 5 GHz Wi-Fi CSI band policy (no 2.4 GHz BT contention, no 6 GHz AX211 failure).

    Args:
        center_freq_mhz: Channel center frequency in MHz.
        bandwidth_mhz: Optional channel bandwidth in MHz (80 or 160 recommended).
        strict_bandwidth: If True, reject bandwidths outside {80, 160}.
    """
    if 2400.0 <= center_freq_mhz <= 2500.0:
        raise ValueError(
            f"Forbidden 2.4 GHz band ({center_freq_mhz} MHz): shares RF front-end with "
            "Bluetooth Classic BR/EDR on AX211 (8087:0033); lock Wi-Fi CSI to 5 GHz."
        )
    if center_freq_mhz >= 5925.0:
        raise ValueError(
            f"Forbidden 6 GHz band ({center_freq_mhz} MHz): known AX211 (8086:51F0) "
            "channel-switch failure in CSI drivers; lock Wi-Fi CSI to 5 GHz."
        )
    low, high = ALLOWED_5GHZ_RANGE_MHZ
    if not (low <= center_freq_mhz <= high):
        raise ValueError(
            f"Frequency {center_freq_mhz} MHz is outside allowed 5 GHz UNII range [{low}, {high}] MHz."
        )
    if bandwidth_mhz is not None and strict_bandwidth and bandwidth_mhz not in ALLOWED_CSI_BANDWIDTHS_MHZ:
        raise ValueError(
            f"Bandwidth {bandwidth_mhz} MHz not in recommended 5 GHz policy {ALLOWED_CSI_BANDWIDTHS_MHZ}."
        )
