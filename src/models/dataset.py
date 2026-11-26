"""PyTorch Dataset wrapper, feature norm stats, contiguous block sampling, and strict session splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.acquisition.session_store import load_session_bundle
from src.dsp.alignment import AlignedDataset, WindowAligner


@dataclass(frozen=True, slots=True)
class FeatureNormStats:
    """Per-channel standardization statistics fitted strictly on training windows."""

    rssi_mean: np.ndarray  # [1, 1, 5]
    rssi_std: np.ndarray   # [1, 1, 5]
    csi_mean: np.ndarray   # [1, C, 1, 1]
    csi_std: np.ndarray    # [1, C, 1, 1]

    def to_dict(self) -> dict[str, list]:
        return {
            "rssi_mean": self.rssi_mean.tolist(),
            "rssi_std": self.rssi_std.tolist(),
            "csi_mean": self.csi_mean.tolist(),
            "csi_std": self.csi_std.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, list]) -> "FeatureNormStats":
        return cls(
            rssi_mean=np.asarray(payload["rssi_mean"], dtype=np.float32),
            rssi_std=np.asarray(payload["rssi_std"], dtype=np.float32),
            csi_mean=np.asarray(payload["csi_mean"], dtype=np.float32),
            csi_std=np.asarray(payload["csi_std"], dtype=np.float32),
        )


def fit_norm_stats(dataset: AlignedDataset) -> FeatureNormStats:
    """Compute channel-wise mean and std from training AlignedDataset."""
    rssi_mean = np.mean(dataset.rssi_windows, axis=(0, 1), keepdims=True).astype(np.float32)
    rssi_std = np.maximum(
        np.std(dataset.rssi_windows, axis=(0, 1), keepdims=True), 1e-4
    ).astype(np.float32)
    # Keep GRPR/TPL indicator channel (index 4) unshifted around 0 so 0/1 flags remain clean
    if rssi_mean.shape[-1] >= 5:
        rssi_mean[..., 4] = 0.0
        rssi_std[..., 4] = 1.0

    csi_mean = np.mean(dataset.csi_windows, axis=(0, 2, 3), keepdims=True).astype(np.float32)
    csi_std = np.maximum(
        np.std(dataset.csi_windows, axis=(0, 2, 3), keepdims=True), 1e-4
    ).astype(np.float32)
    return FeatureNormStats(
        rssi_mean=rssi_mean,
        rssi_std=rssi_std,
        csi_mean=csi_mean,
        csi_std=csi_std,
    )


def concat_aligned_datasets(datasets: list[AlignedDataset]) -> AlignedDataset:
    """Concatenate multiple AlignedDataset instances along the sample axis."""
    if not datasets:
        raise ValueError("Cannot concatenate empty list of AlignedDataset.")
    return AlignedDataset(
        ts_ns=np.concatenate([d.ts_ns for d in datasets], axis=0),
        rssi_windows=np.concatenate([d.rssi_windows for d in datasets], axis=0),
        csi_windows=np.concatenate([d.csi_windows for d in datasets], axis=0),
        axes_targets=np.concatenate([d.axes_targets for d in datasets], axis=0),
        gesture_targets=np.concatenate([d.gesture_targets for d in datasets], axis=0),
        activity_targets=np.concatenate([d.activity_targets for d in datasets], axis=0),
        ambient_flags=np.concatenate([d.ambient_flags for d in datasets], axis=0),
    )


def slice_aligned_dataset(dataset: AlignedDataset, indices: np.ndarray) -> AlignedDataset:
    """Index an AlignedDataset safely."""
    return AlignedDataset(
        ts_ns=dataset.ts_ns[indices],
        rssi_windows=dataset.rssi_windows[indices],
        csi_windows=dataset.csi_windows[indices],
        axes_targets=dataset.axes_targets[indices],
        gesture_targets=dataset.gesture_targets[indices],
        activity_targets=dataset.activity_targets[indices],
        ambient_flags=dataset.ambient_flags[indices],
    )


def split_aligned_dataset_with_gap(
    dataset: AlignedDataset,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
    gap_windows: int = 35,
) -> tuple[AlignedDataset, AlignedDataset, AlignedDataset]:
    """Split a chronological dataset into train/val/test with non-overlapping guard gaps."""
    n = len(dataset.ts_ns)
    if n < 10:
        raise ValueError(f"Dataset too small to split: {n} windows.")
    train_end = int(n * train_frac)
    val_start = min(n - 2, train_end + gap_windows)
    val_end = min(n - 1, val_start + max(1, int(n * val_frac)))
    test_start = min(n - 1, val_end + gap_windows)

    train_idx = np.arange(0, train_end)
    val_idx = np.arange(val_start, val_end)
    test_idx = np.arange(test_start, n)
    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        train_end = max(1, int(n * train_frac))
        val_end = max(train_end + 1, int(n * (train_frac + val_frac)))
        train_idx = np.arange(0, train_end)
        val_idx = np.arange(train_end, val_end)
        test_idx = np.arange(val_end, n)

    return (
        slice_aligned_dataset(dataset, train_idx),
        slice_aligned_dataset(dataset, val_idx),
        slice_aligned_dataset(dataset, test_idx),
    )


def load_sessions_list(
    session_dirs: list[str | Path],
    aligner: WindowAligner,
    fit_on_first: bool = True,
) -> list[AlignedDataset]:
    """Load saved Parquet/NPZ session bundles into per-session AlignedDataset objects."""
    aligned_list: list[AlignedDataset] = []
    for idx, sdir in enumerate(session_dirs):
        bundle = load_session_bundle(sdir)
        aligned = aligner.build_aligned_dataset(
            bundle.rssi_frames,
            bundle.csi_frames,
            bundle.hid_frames,
            fit=(fit_on_first and idx == 0),
        )
        aligned_list.append(aligned)
    return aligned_list


def split_sessions_strict(
    session_datasets: list[AlignedDataset],
    gap_windows: int = 35,
) -> tuple[AlignedDataset, AlignedDataset, AlignedDataset]:
    """Strict session-level train/val/test split (zero cross-split overlapping window leakage)."""
    n_sess = len(session_datasets)
    if n_sess >= 3:
        n_val = max(1, n_sess // 5)
        n_test = max(1, n_sess // 5)
        n_train = n_sess - n_val - n_test
        if n_train < 1:
            n_train = n_sess - 2
            n_val = 1
            n_test = 1
        train_ds = concat_aligned_datasets(session_datasets[:n_train])
        val_ds = concat_aligned_datasets(session_datasets[n_train : n_train + n_val])
        test_ds = concat_aligned_datasets(session_datasets[n_train + n_val :])
        return train_ds, val_ds, test_ds
    if n_sess == 2:
        tr, va, _ = split_aligned_dataset_with_gap(
            session_datasets[0], train_frac=0.78, val_frac=0.22, gap_windows=gap_windows
        )
        return tr, va, session_datasets[1]
    return split_aligned_dataset_with_gap(session_datasets[0], gap_windows=gap_windows)


def load_sessions_to_aligned(
    session_dirs: list[str | Path],
    aligner: WindowAligner,
    fit_on_first: bool = True,
) -> AlignedDataset:
    """Load saved Parquet/NPZ session bundles and concatenate into one AlignedDataset."""
    return concat_aligned_datasets(
        load_sessions_list(session_dirs, aligner=aligner, fit_on_first=fit_on_first)
    )


class ContiguousBlockBatchSampler(Sampler[list[int]]):
    """Yields batches composed of shuffled contiguous temporal blocks for physical jerk estimation."""

    def __init__(
        self,
        num_samples: int,
        batch_size: int = 32,
        block_size: int = 8,
        seed: int = 42,
    ) -> None:
        self.num_samples = int(num_samples)
        self.block_size = max(1, int(block_size))
        self.batch_size = max(self.block_size, int(batch_size))
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[list[int]]:
        blocks = [
            list(range(start, min(self.num_samples, start + self.block_size)))
            for start in range(0, self.num_samples, self.block_size)
        ]
        order = self.rng.permutation(len(blocks))
        batch: list[int] = []
        for b_idx in order:
            blk = blocks[int(b_idx)]
            if batch and len(batch) + len(blk) > self.batch_size:
                yield batch
                batch = []
            batch.extend(blk)
        if batch:
            yield batch

    def __len__(self) -> int:
        return max(1, (self.num_samples + self.batch_size - 1) // self.batch_size)


class DualRFWindowDataset(Dataset):
    """PyTorch Dataset yielding standardized RSSI/CSI windows and multi-task targets."""

    def __init__(self, aligned: AlignedDataset, norm_stats: FeatureNormStats) -> None:
        self.rssi = (
            (aligned.rssi_windows - norm_stats.rssi_mean) / norm_stats.rssi_std
        ).astype(np.float32)
        self.csi = (
            (aligned.csi_windows - norm_stats.csi_mean) / norm_stats.csi_std
        ).astype(np.float32)
        self.axes = aligned.axes_targets.astype(np.float32)
        self.gestures = aligned.gesture_targets.astype(np.int64)
        self.activity = aligned.activity_targets.astype(np.float32)
        self.ambient = aligned.ambient_flags.astype(bool)

    def __len__(self) -> int:
        return len(self.gestures)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "rssi": torch.from_numpy(self.rssi[idx]),
            "csi": torch.from_numpy(self.csi[idx]),
            "axes": torch.from_numpy(self.axes[idx]),
            "gesture": torch.tensor(self.gestures[idx], dtype=torch.long),
            "activity": torch.tensor(self.activity[idx], dtype=torch.float32),
            "ambient": torch.tensor(self.ambient[idx], dtype=torch.bool),
        }
