"""Synchronized session bundle persistence (Parquet for RSSI/HID + compressed NPZ/HDF5 for CSI)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.acquisition.schemas import (
    CSIFrame,
    HIDFrame,
    RSSIFrame,
    arrays_to_csi_frames,
    csi_frames_to_arrays,
    dataframe_to_hid_frames,
    dataframe_to_rssi_frames,
    hid_frames_to_dataframe,
    rssi_frames_to_dataframe,
)


@dataclass(slots=True)
class SessionBundle:
    """In-memory representation of a synchronized DualRF capture session."""

    rssi_frames: list[RSSIFrame]
    csi_frames: list[CSIFrame]
    hid_frames: list[HIDFrame]
    metadata: dict[str, Any]


def save_session_bundle(
    session_dir: str | Path,
    rssi_frames: list[RSSIFrame],
    csi_frames: list[CSIFrame],
    hid_frames: list[HIDFrame],
    metadata: dict[str, Any] | None = None,
    csi_format: str = "npz",
) -> Path:
    """Save synchronized session streams to Parquet + compressed NPZ (or HDF5)."""
    out_dir = Path(session_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rssi_df = rssi_frames_to_dataframe(rssi_frames)
    hid_df = hid_frames_to_dataframe(hid_frames)
    rssi_df.to_parquet(out_dir / "rssi.parquet", index=False)
    hid_df.to_parquet(out_dir / "hid_labels.parquet", index=False)

    csi_arrays = csi_frames_to_arrays(csi_frames)
    fmt = csi_format.lower()
    if fmt == "npz":
        np.savez_compressed(out_dir / "csi.npz", **csi_arrays)
    elif fmt in ("hdf5", "h5"):
        try:
            import h5py  # type: ignore
        except ImportError as exc:
            raise RuntimeError("h5py is required to save CSI in HDF5 format.") from exc
        with h5py.File(out_dir / "csi.h5", "w") as h5f:
            for key, arr in csi_arrays.items():
                if np.ndim(arr) == 0:
                    h5f.attrs[key] = arr.item()
                else:
                    h5f.create_dataset(key, data=arr, compression="gzip")
    else:
        raise ValueError(f"Unsupported csi_format {csi_format!r}; use 'npz' or 'hdf5'.")

    meta = dict(metadata or {})
    meta.update(
        {
            "csi_format": fmt,
            "num_rssi_frames": len(rssi_frames),
            "num_csi_frames": len(csi_frames),
            "num_hid_frames": len(hid_frames),
        }
    )
    with (out_dir / "session_meta.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return out_dir


def load_session_bundle(session_dir: str | Path) -> SessionBundle:
    """Load a synchronized session bundle from Parquet + NPZ/HDF5."""
    in_dir = Path(session_dir)
    meta_path = in_dir / "session_meta.json"
    metadata: dict[str, Any] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)

    rssi_df = pd.read_parquet(in_dir / "rssi.parquet")
    hid_df = pd.read_parquet(in_dir / "hid_labels.parquet")
    rssi_frames = dataframe_to_rssi_frames(rssi_df)
    hid_frames = dataframe_to_hid_frames(hid_df)

    npz_path = in_dir / "csi.npz"
    h5_path = in_dir / "csi.h5"
    if npz_path.exists():
        with np.load(npz_path, allow_pickle=False) as npz:
            csi_arrays = {k: npz[k] for k in npz.files}
    elif h5_path.exists():
        import h5py  # type: ignore

        csi_arrays = {}
        with h5py.File(h5_path, "r") as h5f:
            for k, v in h5f.attrs.items():
                csi_arrays[k] = np.array(v)
            for k in h5f.keys():
                csi_arrays[k] = h5f[k][...]
    else:
        raise FileNotFoundError(f"Neither csi.npz nor csi.h5 found in {in_dir}")

    csi_frames = arrays_to_csi_frames(csi_arrays)
    return SessionBundle(
        rssi_frames=rssi_frames,
        csi_frames=csi_frames,
        hid_frames=hid_frames,
        metadata=metadata,
    )
