"""Native 608-byte UDP telemetry bridge for `preview_raylib` and BLE-Adv preview mapper."""

from __future__ import annotations

import errno
import socket
import struct
from collections import deque
from dataclasses import dataclass, field

import numpy as np

DUALRF_TELEMETRY_MAGIC = 0x44524632
DUALRF_TELEMETRY_VERSION = 2

DEVICE_TYPE_GAMEPAD = 0
DEVICE_TYPE_MOUSE = 1

FLAG_GATE_ACTIVE = 1 << 0
FLAG_GRPR_CLAMPED = 1 << 1
FLAG_RAW_WAVES_ONLY = 1 << 2
FLAG_BLE_ADV_MODE = 1 << 3

TELEMETRY_STRUCT_FMT = "<IHHQIf4f4f3f3ffifbBH64f64f"
TELEMETRY_PACKET_BYTES = struct.calcsize(TELEMETRY_STRUCT_FMT)  # 608 bytes

BLE_HID_SERVICE_UUID = "00001812-0000-1000-8000-00805f9b34fb"
BLE_TARGET_MACS = frozenset({"13:08:AC:00:54:D3", "13:08:AC:00:53:CC"})


def parse_udp_endpoint(endpoint: str) -> tuple[str, int]:
    """Parse `host:port` string into `(host, port)`."""
    if ":" not in endpoint:
        raise ValueError(f"Expected host:port UDP endpoint, got {endpoint!r}")
    host, port_str = endpoint.rsplit(":", 1)
    return (host.strip() or "127.0.0.1"), int(port_str)


@dataclass(slots=True)
class DualRFTelemetryFrame:
    """608-byte binary telemetry payload mirroring `include/dualrf_telemetry.h`."""

    ts_ns: int
    seq: int = 0
    device_type: int = DEVICE_TYPE_GAMEPAD
    rssi_val: float = -60.0
    axes: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    gt_axes: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    virtual_gyro: tuple[float, float, float] = (0.0, 0.0, 0.0)
    virtual_accel: tuple[float, float, float] = (0.0, 0.0, 0.0)
    activity_gate_prob: float = 0.0
    gesture_id: int = 0
    latency_ms: float = 0.0
    tx_power_dbm: int = 0
    flags: int = 0
    buttons: int = 0
    csi_mag: np.ndarray = field(default_factory=lambda: np.zeros(64, dtype=np.float32))
    csi_phase: np.ndarray = field(default_factory=lambda: np.zeros(64, dtype=np.float32))
    magic: int = DUALRF_TELEMETRY_MAGIC
    version: int = DUALRF_TELEMETRY_VERSION


_HEADER_FMT = "<IHHQIf4f4f3f3ffifbBH"
_HEADER_STRUCT = struct.Struct(_HEADER_FMT)
_ZERO_64_BYTES = b"\x00" * (64 * 4)


def _fit_64_bytes(arr: np.ndarray | list[float]) -> bytes:
    vec = np.asarray(arr, dtype="<f4").reshape(-1)
    n = len(vec)
    if n == 64:
        return vec.tobytes()
    if n > 64:
        return vec[:64].tobytes()
    if n == 0:
        return _ZERO_64_BYTES
    return vec.tobytes() + _ZERO_64_BYTES[: (64 - n) * 4]


def pack_telemetry_packet(frame: DualRFTelemetryFrame) -> bytes:
    """Pack a `DualRFTelemetryFrame` into an exact 608-byte little-endian struct."""
    txp = max(-128, min(127, int(frame.tx_power_dbm)))
    ax = frame.axes
    gt = frame.gt_axes
    vg = frame.virtual_gyro
    va = frame.virtual_accel
    header = _HEADER_STRUCT.pack(
        int(frame.magic) & 0xFFFFFFFF,
        int(frame.version) & 0xFFFF,
        int(frame.device_type) & 0xFFFF,
        int(frame.ts_ns) & 0xFFFFFFFFFFFFFFFF,
        int(frame.seq) & 0xFFFFFFFF,
        float(frame.rssi_val),
        float(ax[0]), float(ax[1]), float(ax[2]), float(ax[3]),
        float(gt[0]), float(gt[1]), float(gt[2]), float(gt[3]),
        float(vg[0]), float(vg[1]), float(vg[2]),
        float(va[0]), float(va[1]), float(va[2]),
        float(frame.activity_gate_prob),
        int(frame.gesture_id),
        float(frame.latency_ms),
        txp,
        int(frame.flags) & 0xFF,
        int(frame.buttons) & 0xFFFF,
    )
    return header + _fit_64_bytes(frame.csi_mag) + _fit_64_bytes(frame.csi_phase)


def unpack_telemetry_packet(payload: bytes) -> DualRFTelemetryFrame:
    """Unpack and validate a 608-byte little-endian `DualRFTelemetryPacket`."""
    if len(payload) != TELEMETRY_PACKET_BYTES:
        raise ValueError(
            f"Expected {TELEMETRY_PACKET_BYTES}-byte telemetry packet, got {len(payload)} bytes."
        )
    vals = _HEADER_STRUCT.unpack_from(payload, 0)
    magic, version, device_type, ts_ns, seq, rssi_val = vals[0:6]
    if magic != DUALRF_TELEMETRY_MAGIC:
        raise ValueError(f"Invalid telemetry magic 0x{magic:08X} != 0x{DUALRF_TELEMETRY_MAGIC:08X}")
    if version != DUALRF_TELEMETRY_VERSION:
        raise ValueError(f"Unsupported telemetry version {version} != {DUALRF_TELEMETRY_VERSION}")

    axes = (float(vals[6]), float(vals[7]), float(vals[8]), float(vals[9]))
    gt_axes = (float(vals[10]), float(vals[11]), float(vals[12]), float(vals[13]))
    virtual_gyro = (float(vals[14]), float(vals[15]), float(vals[16]))
    virtual_accel = (float(vals[17]), float(vals[18]), float(vals[19]))
    gate_prob = float(vals[20])
    gesture_id = int(vals[21])
    latency_ms = float(vals[22])
    tx_power_dbm = int(vals[23])
    flags = int(vals[24])
    buttons = int(vals[25])
    csi_mag = np.frombuffer(payload, dtype="<f4", count=64, offset=96).copy()
    csi_phase = np.frombuffer(payload, dtype="<f4", count=64, offset=352).copy()
    return DualRFTelemetryFrame(
        ts_ns=int(ts_ns),
        seq=int(seq),
        device_type=int(device_type),
        rssi_val=float(rssi_val),
        axes=axes,
        gt_axes=gt_axes,
        virtual_gyro=virtual_gyro,
        virtual_accel=virtual_accel,
        activity_gate_prob=gate_prob,
        gesture_id=gesture_id,
        latency_ms=latency_ms,
        tx_power_dbm=tx_power_dbm,
        flags=flags,
        buttons=buttons,
        csi_mag=csi_mag,
        csi_phase=csi_phase,
        magic=int(magic),
        version=int(version),
    )


class UDPTelemetryEmitter:
    """Non-blocking UDP emitter sending 608-byte telemetry packets (`ECONNREFUSED`-safe)."""

    def __init__(self, endpoint: str = "127.0.0.1:9055") -> None:
        self.host, self.port = parse_udp_endpoint(endpoint)
        self._sock: socket.socket | None = None
        self._seq: int = 0

    def open(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        self._sock = sock

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def send(self, frame: DualRFTelemetryFrame) -> int:
        """Pack and transmit 608-byte telemetry packet without blocking; returns bytes sent or 0."""
        if self._sock is None:
            self.open()
        assert self._sock is not None

        self._seq += 1
        if frame.seq == 0:
            frame.seq = self._seq
        payload = pack_telemetry_packet(frame)
        try:
            return self._sock.sendto(payload, (self.host, self.port))
        except ConnectionRefusedError:
            return 0
        except BlockingIOError:
            return 0
        except OSError as exc:
            # Ignore ECONNREFUSED / EAGAIN / Windows WSAECONNRESET (10054) when receiver is closed
            if exc.errno in (errno.ECONNREFUSED, errno.EAGAIN, errno.EWOULDBLOCK, 10054):
                return 0
            raise

    def __enter__(self) -> "UDPTelemetryEmitter":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def matches_ble_adv_target(
    address: str,
    service_uuids: list[str] | tuple[str, ...] = (),
) -> bool:
    """Match BLE advertisements by HID UUID `00001812-...` or known target controller MACs."""
    addr_norm = address.strip().replace("-", ":").upper()
    if addr_norm in BLE_TARGET_MACS:
        return True
    for uuid in service_uuids:
        if uuid.strip().lower() == BLE_HID_SERVICE_UUID:
            return True
    return False


class BLEAdvTelemetryMapper:
    """Maps live BLE advertisement RSSI bursts into median-filtered waves, proximity, and coarse gestures."""

    def __init__(
        self,
        device_type: int = DEVICE_TYPE_GAMEPAD,
        fast_alpha: float = 0.35,
        baseline_alpha: float = 0.02,
    ) -> None:
        self.device_type = int(device_type)
        self.fast_alpha = float(fast_alpha)
        self.baseline_alpha = float(baseline_alpha)
        self._raw_median_win: deque[float] = deque(maxlen=3)
        self._rssi_ring: deque[float] = deque(maxlen=64)
        self._delta_ring: deque[float] = deque(maxlen=64)
        self._mag_ring: deque[float] = deque(maxlen=64)
        self._fast_ema: float | None = None
        self._baseline_ema: float | None = None

    @property
    def fast_ema(self) -> float | None:
        """Current fast EMA level (dBm)."""
        return self._fast_ema

    @property
    def baseline_ema(self) -> float | None:
        """Current slow auto-ranging resting baseline (dBm)."""
        return self._baseline_ema

    def observe_rssi(
        self,
        rssi_dbm: float,
        ts_ns: int,
        latency_ms: float = 0.0,
    ) -> DualRFTelemetryFrame:
        """Filter channel-hop spikes with a 3-sample median and emit coarse kinematics/gestures."""
        self._raw_median_win.append(float(rssi_dbm))
        rssi_med = float(np.median(np.asarray(self._raw_median_win, dtype=np.float32)))

        if self._fast_ema is None or self._baseline_ema is None:
            self._fast_ema = rssi_med
            self._baseline_ema = rssi_med
            delta = 0.0
        else:
            delta = rssi_med - self._fast_ema
            self._fast_ema = (
                self.fast_alpha * rssi_med + (1.0 - self.fast_alpha) * self._fast_ema
            )

        self._delta_ring.append(float(delta))
        self._mag_ring.append(float(min(1.0, abs(delta) / 6.0)))

        recent_deltas = list(self._delta_ring)[-8:]
        delta_std = float(np.std(np.asarray(recent_deltas, dtype=np.float32))) if len(recent_deltas) > 1 else 0.0

        # Adapt slow resting baseline only when motion energy is low so close-range signals never flat-top
        assert self._baseline_ema is not None
        if delta_std < 1.2 and abs(delta) < 1.5:
            self._baseline_ema = (
                self.baseline_alpha * rssi_med + (1.0 - self.baseline_alpha) * self._baseline_ema
            )

        prox = float(np.clip((rssi_med - self._baseline_ema) / 12.0, -1.0, 1.0))
        self._rssi_ring.append(prox)

        phase_wave = np.zeros(64, dtype=np.float32)
        mag_wave = np.zeros(64, dtype=np.float32)
        n = len(self._rssi_ring)
        phase_wave[64 - n :] = np.asarray(self._rssi_ring, dtype=np.float32)
        mag_wave[64 - n :] = np.asarray(self._mag_ring, dtype=np.float32)

        swipe_norm = float(np.clip(delta / 5.0, -1.0, 1.0))
        pitch = float(prox * 0.7)
        roll = float(swipe_norm * 0.7)

        gate_prob = float(np.clip((delta_std - 0.35) / 2.2, 0.0, 1.0))
        recent_active_count = sum(1 for d in list(self._delta_ring)[-6:] if abs(d) >= 1.5)
        if delta_std >= 2.1 and recent_active_count >= 3:
            gesture_id = 6  # SHAKE
        elif gate_prob >= 0.45 and delta <= -2.0:
            gesture_id = 1  # TILT_LEFT
        elif gate_prob >= 0.45 and delta >= 2.0:
            gesture_id = 2  # TILT_RIGHT
        else:
            gesture_id = 0  # IDLE

        return DualRFTelemetryFrame(
            ts_ns=int(ts_ns),
            device_type=self.device_type,
            rssi_val=rssi_med,
            axes=(swipe_norm, prox, 0.0, 0.0),
            virtual_gyro=(pitch, roll, 0.0),
            activity_gate_prob=gate_prob,
            gesture_id=gesture_id,
            latency_ms=float(latency_ms),
            flags=FLAG_RAW_WAVES_ONLY | FLAG_BLE_ADV_MODE | (FLAG_GATE_ACTIVE if gate_prob >= 0.45 else 0),
            csi_mag=mag_wave,
            csi_phase=phase_wave,
        )
