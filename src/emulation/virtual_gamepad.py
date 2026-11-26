"""OS-agnostic virtual HID gamepad emitters (Mock, Windows vgamepad/ViGEmBus, Linux uinput)."""

from __future__ import annotations

import logging
import platform
from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.acquisition.interfaces import PlatformNotSupportedError

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class VirtualGamepadState:
    """Normalized virtual gamepad frame emitted to OS virtual HID backend."""

    lx: float
    ly: float
    rx: float
    ry: float
    lt: float = 0.0
    rt: float = 0.0
    buttons_bitmask: int = 0
    gesture: str = "idle"
    activity_gate_prob: float = 1.0
    ts_ns: int = 0


class VirtualGamepadEmitter(ABC):
    """Abstract virtual HID gamepad emitter."""

    @abstractmethod
    def open(self) -> None:
        """Acquire virtual HID device handle."""

    @abstractmethod
    def emit(self, state: VirtualGamepadState) -> None:
        """Push one gamepad state update to the OS."""

    def reset(self) -> None:
        """Center all sticks and release triggers/buttons."""
        self.emit(VirtualGamepadState(lx=0.0, ly=0.0, rx=0.0, ry=0.0))

    @abstractmethod
    def close(self) -> None:
        """Disconnect virtual HID device."""

    def __enter__(self) -> "VirtualGamepadEmitter":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.reset()
        except Exception:
            pass
        self.close()


class MockVirtualGamepadEmitter(VirtualGamepadEmitter):
    """In-memory virtual gamepad emitter for Phase 1 unit tests and headless dry-runs."""

    def __init__(self) -> None:
        self.opened = False
        self.emitted_states: list[VirtualGamepadState] = []

    def open(self) -> None:
        self.opened = True

    def emit(self, state: VirtualGamepadState) -> None:
        if not self.opened:
            raise RuntimeError("MockVirtualGamepadEmitter must be opened before emit().")
        self.emitted_states.append(state)

    def close(self) -> None:
        self.opened = False


class VGamepadEmitter(VirtualGamepadEmitter):
    """Windows ViGEmBus Xbox 360 virtual controller emitter via `vgamepad`."""

    def __init__(self) -> None:
        self._pad = None

    def open(self) -> None:
        if platform.system() != "Windows":
            raise PlatformNotSupportedError("VGamepadEmitter requires Windows + ViGEmBus.")
        try:
            import vgamepad as vg  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The `vgamepad` package is not installed. Install ViGEmBus driver and `pip install vgamepad`."
            ) from exc
        try:
            self._pad = vg.VX360Gamepad()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize ViGEmBus VX360Gamepad (ensure ViGEmBus driver is installed): {exc}"
            ) from exc

    def emit(self, state: VirtualGamepadState) -> None:
        if self._pad is None:
            raise RuntimeError("VGamepadEmitter must be opened before emit().")
        self._pad.left_joystick_float(x_value_float=state.lx, y_value_float=state.ly)
        self._pad.right_joystick_float(x_value_float=state.rx, y_value_float=state.ry)
        self._pad.left_trigger_float(value_float=state.lt)
        self._pad.right_trigger_float(value_float=state.rt)
        self._pad.update()

    def close(self) -> None:
        self._pad = None


class UInputGamepadEmitter(VirtualGamepadEmitter):
    """Linux `python-uinput` / `evdev` virtual gamepad emitter."""

    def __init__(self, device_name: str = "DualRF-Virtual-Gamepad") -> None:
        self.device_name = device_name
        self._uinput = None
        self._device = None

    def open(self) -> None:
        if platform.system() != "Linux":
            raise PlatformNotSupportedError("UInputGamepadEmitter requires Linux uinput.")
        try:
            import uinput  # type: ignore
        except ImportError as exc:
            raise RuntimeError("`python-uinput` is required on Linux for UInputGamepadEmitter.") from exc
        self._uinput = uinput
        events = (
            uinput.ABS_X + (-32768, 32767, 0, 0),
            uinput.ABS_Y + (-32768, 32767, 0, 0),
            uinput.ABS_RX + (-32768, 32767, 0, 0),
            uinput.ABS_RY + (-32768, 32767, 0, 0),
            uinput.ABS_Z + (0, 255, 0, 0),
            uinput.ABS_RZ + (0, 255, 0, 0),
            uinput.BTN_SOUTH,
            uinput.BTN_EAST,
            uinput.BTN_NORTH,
            uinput.BTN_WEST,
        )
        self._device = uinput.Device(events, name=self.device_name)

    def emit(self, state: VirtualGamepadState) -> None:
        if self._device is None or self._uinput is None:
            raise RuntimeError("UInputGamepadEmitter must be opened before emit().")
        u = self._uinput
        self._device.emit(u.ABS_X, int(round(state.lx * 32767)), syn=False)
        self._device.emit(u.ABS_Y, int(round(-state.ly * 32767)), syn=False)
        self._device.emit(u.ABS_RX, int(round(state.rx * 32767)), syn=False)
        self._device.emit(u.ABS_RY, int(round(-state.ry * 32767)), syn=False)
        self._device.emit(u.ABS_Z, int(round(state.lt * 255)), syn=False)
        self._device.emit(u.ABS_RZ, int(round(state.rt * 255)), syn=True)

    def close(self) -> None:
        if self._device is not None:
            self._device.destroy()
            self._device = None


def create_gamepad_emitter(backend: str = "auto") -> VirtualGamepadEmitter:
    """Instantiate virtual gamepad backend with graceful fallback for `auto`."""
    choice = backend.lower()
    if choice == "mock":
        return MockVirtualGamepadEmitter()
    if choice == "vgamepad":
        return VGamepadEmitter()
    if choice == "uinput":
        return UInputGamepadEmitter()
    if choice != "auto":
        raise ValueError(f"Unknown virtual gamepad backend: {backend!r}")

    system = platform.system()
    if system == "Windows":
        try:
            emitter = VGamepadEmitter()
            emitter.open()
            emitter.close()
            return VGamepadEmitter()
        except Exception as exc:
            logger.warning("VGamepad/ViGEmBus unavailable (%s); falling back to MockVirtualGamepadEmitter.", exc)
            return MockVirtualGamepadEmitter()
    if system == "Linux":
        try:
            emitter = UInputGamepadEmitter()
            emitter.open()
            emitter.close()
            return UInputGamepadEmitter()
        except Exception as exc:
            logger.warning("Linux uinput unavailable (%s); falling back to MockVirtualGamepadEmitter.", exc)
            return MockVirtualGamepadEmitter()
    return MockVirtualGamepadEmitter()
