"""OS-agnostic acquisition adapter interfaces for asynchronous RF and HID streams."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

from src.acquisition.schemas import CSIFrame, HIDFrame, RSSIFrame


class PlatformNotSupportedError(RuntimeError):
    """Raised when a platform-specific live RF/HID adapter is invoked on an unsupported OS."""


class RSSISourceAdapter(ABC):
    """Abstract interface for Bluetooth Classic device-bound RSSI acquisition."""

    @abstractmethod
    def open(self) -> None:
        """Initialize the adapter or underlying transport."""

    @abstractmethod
    def close(self) -> None:
        """Release adapter resources."""

    @abstractmethod
    def read_frame(self) -> RSSIFrame | None:
        """Read the next normalized RSSI frame, or None when exhausted/unavailable."""

    def read_all(self) -> list[RSSIFrame]:
        """Drain all available frames into a list (primarily for offline/synthetic batches)."""
        frames: list[RSSIFrame] = []
        while (frame := self.read_frame()) is not None:
            frames.append(frame)
        return frames

    def stream(self) -> Iterator[RSSIFrame]:
        """Yield frames sequentially until exhausted."""
        while (frame := self.read_frame()) is not None:
            yield frame

    def __enter__(self) -> "RSSISourceAdapter":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class CSISourceAdapter(ABC):
    """Abstract interface for 5 GHz Wi-Fi CSI acquisition."""

    @abstractmethod
    def open(self) -> None:
        """Initialize CSI stream source."""

    @abstractmethod
    def close(self) -> None:
        """Close CSI stream source."""

    @abstractmethod
    def read_frame(self) -> CSIFrame | None:
        """Read the next normalized CSI frame, or None when exhausted/unavailable."""

    def read_all(self) -> list[CSIFrame]:
        """Drain all available frames into a list."""
        frames: list[CSIFrame] = []
        while (frame := self.read_frame()) is not None:
            frames.append(frame)
        return frames

    def stream(self) -> Iterator[CSIFrame]:
        """Yield CSI frames sequentially until exhausted."""
        while (frame := self.read_frame()) is not None:
            yield frame

    def __enter__(self) -> "CSISourceAdapter":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class HIDGroundTruthAdapter(ABC):
    """Abstract interface for controller HID ground-truth logging."""

    @abstractmethod
    def open(self) -> None:
        """Open HID input source."""

    @abstractmethod
    def close(self) -> None:
        """Close HID input source."""

    @abstractmethod
    def read_frame(self) -> HIDFrame | None:
        """Read the next normalized HID ground-truth frame, or None when exhausted."""

    def read_all(self) -> list[HIDFrame]:
        """Drain all available frames into a list."""
        frames: list[HIDFrame] = []
        while (frame := self.read_frame()) is not None:
            frames.append(frame)
        return frames

    def stream(self) -> Iterator[HIDFrame]:
        """Yield HID frames sequentially until exhausted."""
        while (frame := self.read_frame()) is not None:
            yield frame

    def __enter__(self) -> "HIDGroundTruthAdapter":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
