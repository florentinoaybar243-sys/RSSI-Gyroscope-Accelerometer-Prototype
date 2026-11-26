"""HID ground-truth controller adapters (Evdev on Linux with dynamic absinfo; XInput on Windows)."""

from __future__ import annotations

import ctypes
import platform
import time
from dataclasses import dataclass

from src.acquisition.interfaces import HIDGroundTruthAdapter, PlatformNotSupportedError
from src.acquisition.schemas import HIDFrame
from src.config import DEFAULT_CONTROLLER_PID, DEFAULT_CONTROLLER_VID


@dataclass(frozen=True, slots=True)
class AbsAxisCalibration:
    """Dynamic axis limits read from Linux evdev `ioctl absinfo`."""

    minimum: int
    maximum: int
    flat: int = 0
    fuzz: int = 0
    invert: bool = False


def normalize_abs_axis(
    raw_value: int | float,
    minimum: int,
    maximum: int,
    flat: int = 0,
    invert: bool = False,
) -> float:
    """Dynamically normalize a clone HID analog axis using ioctl absinfo (min, max, flat).

    Avoids hardcoded signed 16-bit [-32768, 32767] assumptions since iPega PG-9023
    clone descriptors may report [0, 255], [-127, 127], or asymmetric ranges.
    """
    if maximum <= minimum:
        raise ValueError(f"Invalid absinfo range: min={minimum}, max={maximum}")
    center = 0.5 * (minimum + maximum)
    half_span = 0.5 * (maximum - minimum)
    delta = float(raw_value) - center

    if abs(delta) <= float(flat):
        return 0.0

    # Smoothly rescale post-deadzone region to [-1.0, 1.0]
    usable_span = max(1e-6, half_span - float(flat))
    sign = 1.0 if delta >= 0.0 else -1.0
    norm = sign * ((abs(delta) - float(flat)) / usable_span)
    norm = max(-1.0, min(1.0, norm))
    return -norm if invert else norm


def normalize_trigger(raw_value: int | float, minimum: int, maximum: int) -> float:
    """Dynamically normalize a trigger axis into [0.0, 1.0]."""
    if maximum <= minimum:
        raise ValueError(f"Invalid trigger absinfo range: min={minimum}, max={maximum}")
    norm = (float(raw_value) - float(minimum)) / float(maximum - minimum)
    return max(0.0, min(1.0, norm))


_EVDEV_NAME_FALLBACKS = (
    "xbox bluetooth gamepad",
    "xbox wireless controller",
    "xbox wireless",
    "ipega",
    "9023",
)


def matches_evdev_gamepad(
    vendor: int,
    product: int,
    name: str | None,
    target_vid: int = DEFAULT_CONTROLLER_VID,
    target_pid: int = DEFAULT_CONTROLLER_PID,
) -> bool:
    """Match physical iPega PG-9023 (045E:02E0) by VID/PID or known Xbox BT HID names."""
    if int(vendor) == int(target_vid) and int(product) == int(target_pid):
        return True
    name_low = (name or "").lower()
    return any(tok in name_low for tok in _EVDEV_NAME_FALLBACKS)


class EvdevGamepadAdapter(HIDGroundTruthAdapter):
    """Linux `/dev/input/event*` HID ground-truth logger for iPega PG-9023 (VID 045E / PID 02E0).

    Uses dynamic `ioctl absinfo` normalization and does NOT assume onboard IMU channels.
    """

    def __init__(
        self,
        vid: int = DEFAULT_CONTROLLER_VID,
        pid: int = DEFAULT_CONTROLLER_PID,
        poll_hz: float = 60.0,
    ) -> None:
        self.vid = int(vid)
        self.pid = int(pid)
        self.poll_hz = float(poll_hz)
        self._device = None
        self._axis_cal: dict[int, AbsAxisCalibration] = {}
        self._trigger_cal: dict[int, tuple[int, int]] = {}
        self._state = {
            "lx": 0.0,
            "ly": 0.0,
            "rx": 0.0,
            "ry": 0.0,
            "lt": 0.0,
            "rt": 0.0,
            "buttons": 0,
        }
        self._btn_bits: dict[int, int] = {}

    def open(self) -> None:
        if platform.system() != "Linux":
            raise PlatformNotSupportedError(
                "EvdevGamepadAdapter requires Linux `/dev/input/event*`; "
                "use SyntheticHIDAdapter or XInputGamepadAdapter on Windows."
            )
        try:
            import evdev  # type: ignore
            from evdev import ecodes  # type: ignore
        except ImportError as exc:
            raise RuntimeError("python-evdev is required on Linux for EvdevGamepadAdapter.") from exc

        matched = None
        for path in evdev.list_devices():
            dev = evdev.InputDevice(path)
            info = dev.info
            if matches_evdev_gamepad(info.vendor, info.product, dev.name, self.vid, self.pid):
                matched = dev
                break

        if matched is None:
            raise RuntimeError(
                f"No evdev gamepad found matching VID=0x{self.vid:04X} PID=0x{self.pid:04X}."
            )
        self._device = matched

        # Query dynamic absinfo via ioctl for sticks and triggers (no IMU channels assumed)
        stick_codes = {
            ecodes.ABS_X: False,
            ecodes.ABS_Y: True,
            ecodes.ABS_RX: False,
            ecodes.ABS_RY: True,
        }
        for code, invert in stick_codes.items():
            try:
                absinfo = matched.absinfo(code)
                self._axis_cal[code] = AbsAxisCalibration(
                    minimum=int(absinfo.min),
                    maximum=int(absinfo.max),
                    flat=int(absinfo.flat),
                    fuzz=int(absinfo.fuzz),
                    invert=invert,
                )
            except OSError:
                pass

        for trig_code in (ecodes.ABS_Z, ecodes.ABS_RZ, ecodes.ABS_BRAKE, ecodes.ABS_GAS):
            try:
                absinfo = matched.absinfo(trig_code)
                self._trigger_cal[trig_code] = (int(absinfo.min), int(absinfo.max))
            except OSError:
                pass

        key_caps = matched.capabilities().get(ecodes.EV_KEY, [])
        self._btn_bits = {code: (1 << idx) for idx, code in enumerate(key_caps[:32])}

    def close(self) -> None:
        if self._device is not None:
            self._device.close()
            self._device = None

    def read_frame(self) -> HIDFrame | None:
        if self._device is None:
            raise RuntimeError("EvdevGamepadAdapter must be opened before read_frame().")
        from evdev import ecodes  # type: ignore

        # Drain pending non-blocking events to capture current snapshot
        while True:
            ev = self._device.read_one()
            if ev is None:
                break
            if ev.type == ecodes.EV_ABS:
                if ev.code in self._axis_cal:
                    cal = self._axis_cal[ev.code]
                    norm = normalize_abs_axis(
                        ev.value, cal.minimum, cal.maximum, cal.flat, cal.invert
                    )
                    if ev.code == ecodes.ABS_X:
                        self._state["lx"] = norm
                    elif ev.code == ecodes.ABS_Y:
                        self._state["ly"] = norm
                    elif ev.code == ecodes.ABS_RX:
                        self._state["rx"] = norm
                    elif ev.code == ecodes.ABS_RY:
                        self._state["ry"] = norm
                elif ev.code in self._trigger_cal:
                    lo, hi = self._trigger_cal[ev.code]
                    norm_t = normalize_trigger(ev.value, lo, hi)
                    if ev.code in (ecodes.ABS_Z, ecodes.ABS_BRAKE):
                        self._state["lt"] = norm_t
                    else:
                        self._state["rt"] = norm_t
            elif ev.type == ecodes.EV_KEY and ev.code in self._btn_bits:
                bit = self._btn_bits[ev.code]
                if ev.value:
                    self._state["buttons"] |= bit
                else:
                    self._state["buttons"] &= ~bit

        time.sleep(1.0 / max(1.0, self.poll_hz))
        return HIDFrame(
            ts_ns=time.monotonic_ns(),
            lx=self._state["lx"],
            ly=self._state["ly"],
            rx=self._state["rx"],
            ry=self._state["ry"],
            lt=self._state["lt"],
            rt=self._state["rt"],
            buttons_bitmask=self._state["buttons"],
        )


class _XINPUT_GAMEPAD(ctypes.Structure):
    _fields_ = [
        ("wButtons", ctypes.c_ushort),
        ("bLeftTrigger", ctypes.c_ubyte),
        ("bRightTrigger", ctypes.c_ubyte),
        ("sThumbLX", ctypes.c_short),
        ("sThumbLY", ctypes.c_short),
        ("sThumbRX", ctypes.c_short),
        ("sThumbRY", ctypes.c_short),
    ]


class _XINPUT_STATE(ctypes.Structure):
    _fields_ = [
        ("dwPacketNumber", ctypes.c_ulong),
        ("Gamepad", _XINPUT_GAMEPAD),
    ]


class XInputGamepadAdapter(HIDGroundTruthAdapter):
    """Windows XInput HID ground-truth adapter (no RF polling; pure Xbox HID state)."""

    def __init__(self, user_index: int = 0, poll_hz: float = 60.0) -> None:
        self.user_index = int(user_index)
        self.poll_hz = float(poll_hz)
        self._xinput = None

    def open(self) -> None:
        if platform.system() != "Windows":
            raise PlatformNotSupportedError("XInputGamepadAdapter is only supported on Windows.")
        for dll_name in ("xinput1_4.dll", "xinput9_1_0.dll", "xinput1_3.dll"):
            try:
                self._xinput = ctypes.windll.LoadLibrary(dll_name)
                return
            except OSError:
                continue
        raise RuntimeError("Could not load any XInput DLL (xinput1_4.dll / xinput9_1_0.dll).")

    def close(self) -> None:
        self._xinput = None

    def read_frame(self) -> HIDFrame | None:
        if self._xinput is None:
            raise RuntimeError("XInputGamepadAdapter must be opened before read_frame().")

        state = _XINPUT_STATE()
        res = self._xinput.XInputGetState(self.user_index, ctypes.byref(state))
        if res != 0:
            return None

        gp = state.Gamepad
        frame = HIDFrame(
            ts_ns=time.monotonic_ns(),
            lx=normalize_abs_axis(gp.sThumbLX, -32768, 32767, flat=2400, invert=False),
            ly=normalize_abs_axis(gp.sThumbLY, -32768, 32767, flat=2400, invert=False),
            rx=normalize_abs_axis(gp.sThumbRX, -32768, 32767, flat=2400, invert=False),
            ry=normalize_abs_axis(gp.sThumbRY, -32768, 32767, flat=2400, invert=False),
            lt=normalize_trigger(gp.bLeftTrigger, 0, 255),
            rt=normalize_trigger(gp.bRightTrigger, 0, 255),
            buttons_bitmask=int(gp.wButtons),
        )
        time.sleep(1.0 / max(1.0, self.poll_hz))
        return frame
