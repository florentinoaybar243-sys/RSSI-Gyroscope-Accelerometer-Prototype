"""FeitCSI 272-byte little-endian binary parser, writer, 320 MHz clock unwrapper, and UDP/File CSI adapters."""

from __future__ import annotations

import platform
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np

from src.acquisition.interfaces import CSISourceAdapter, PlatformNotSupportedError
from src.acquisition.schemas import CSIFrame
from src.config import validate_wifi_band

FEITCSI_HEADER_BYTES = 272
FTM_CLOCK_HZ_DEFAULT = 320_000_000.0
FTM_CLOCK_TICK_NS = 3.125  # 1 / 320 MHz = 3.125 ns/tick; 32-bit rollover every ~13.42 s
FEITCSI_UDP_PORT_DEFAULT = 8008
FEITCSI_UDP_SO_RCVBUF = 8 * 1024 * 1024
FEITCSI_UDP_STOP_CMD = b"stop"

# Exact little-endian header field byte offsets per FeitCSI binary format
OFFSET_CSI_PAYLOAD_BYTES = 0   # uint32 (4 bytes): 4 * num_rx * num_tx * num_subcarriers
OFFSET_FTM_CLOCK = 8           # uint32 (4 bytes): bytes 8..11 @ 320 MHz (3.125 ns/tick)
OFFSET_HOST_TIMESTAMP_US = 12  # uint64 (8 bytes): bytes 12..19 (may be 0 or non-monotonic in Linux captures)
OFFSET_NUM_RX = 46             # uint8  (1 byte)
OFFSET_NUM_TX = 47             # uint8  (1 byte)
OFFSET_NUM_SUBCARRIERS = 52    # uint32 (4 bytes)
OFFSET_RSSI_TX1 = 60           # uint32 (4 bytes)
OFFSET_RSSI_TX2 = 64           # uint32 (4 bytes)
OFFSET_SOURCE_MAC = 68         # bytes[6] (6 bytes)
OFFSET_RATE_FLAGS = 92         # uint32 (4 bytes)


def _uint32_to_signed_float(raw_val: int) -> float:
    """Interpret a uint32 bit pattern as signed int32 when high bit is set (dBm) or unsigned."""
    return float(np.uint32(raw_val).view(np.int32))


def _float_to_uint32_bits(val: float) -> int:
    """Encode signed/unsigned integer RSSI value into uint32 bit representation."""
    return int(np.int32(round(float(val))).view(np.uint32))


def compute_ftm_clock_delta_ns(
    curr_ftm_clock: int,
    prev_ftm_clock: int,
    tick_ns: float = FTM_CLOCK_TICK_NS,
) -> int:
    """Compute elapsed nanoseconds from 32-bit uint32 ftm_clock with rollover unwrap.

    FeitCSI's 32-bit `ftm_clock` increments at 320 MHz (3.125 ns/tick) and wraps
    every 2^32 * 3.125 ns ≈ 13.4217728 s.
    """
    delta_ticks = (int(curr_ftm_clock) - int(prev_ftm_clock)) & 0xFFFFFFFF
    return int(round(delta_ticks * float(tick_ns)))


def build_feitcsi_udp_start_command(
    fmt: str = "VHT",
    channel_width: int = 80,
    mac: str | None = None,
    frequency_mhz: float | None = None,
    extra_args: str | None = None,
) -> bytes:
    """Build FeitCSI `--udp-socket` UTF-8 start command string."""
    parts = [f"--format {fmt}", f"--channel-width {int(channel_width)}"]
    if frequency_mhz is not None:
        parts.append(f"--frequency {int(round(float(frequency_mhz)))}")
    if mac:
        parts.append(f"--mac {mac.strip()}")
    if extra_args:
        parts.append(extra_args.strip())
    return " ".join(parts).encode("utf-8")


@dataclass(slots=True)
class FeitCSIPacket:
    """Raw parsed FeitCSI frame preserving exact 272-byte header fields."""

    csi_payload_bytes: int
    host_timestamp_us: int
    num_rx: int
    num_tx: int
    num_subcarriers: int
    rssi_tx1: int
    rssi_tx2: int
    source_mac: bytes
    rate_flags: int
    csi_complex: np.ndarray
    ftm_clock: int = 0
    raw_header: bytes = field(default_factory=lambda: b"\x00" * FEITCSI_HEADER_BYTES)

    def __post_init__(self) -> None:
        if len(self.source_mac) != 6:
            raise ValueError(f"source_mac must be 6 bytes, got {len(self.source_mac)}")
        if len(self.raw_header) != FEITCSI_HEADER_BYTES:
            raise ValueError(
                f"raw_header must be {FEITCSI_HEADER_BYTES} bytes, got {len(self.raw_header)}"
            )
        expected_bytes = 4 * int(self.num_rx) * int(self.num_tx) * int(self.num_subcarriers)
        if int(self.csi_payload_bytes) != expected_bytes:
            raise ValueError(
                f"csi_payload_bytes ({self.csi_payload_bytes}) != 4*rx*tx*sc ({expected_bytes})"
            )
        expected_shape = (int(self.num_tx), int(self.num_rx), int(self.num_subcarriers))
        csi = np.asarray(self.csi_complex, dtype=np.complex64)
        if csi.shape != expected_shape:
            raise ValueError(f"csi_complex shape {csi.shape} != expected {expected_shape}")
        self.csi_complex = np.ascontiguousarray(csi, dtype=np.complex64)
        self.ftm_clock = int(self.ftm_clock) & 0xFFFFFFFF

    @property
    def source_mac_str(self) -> str:
        return ":".join(f"{b:02X}" for b in self.source_mac)

    def to_csi_frame(self, ts_ns: int | None = None, ftm_rtt_ns: float | None = None) -> CSIFrame:
        """Convert raw FeitCSI packet into normalized CSIFrame."""
        if ts_ns is not None:
            resolved_ts = int(ts_ns)
        elif self.host_timestamp_us > 0:
            resolved_ts = int(self.host_timestamp_us) * 1000
        else:
            resolved_ts = time.monotonic_ns()
        chains = np.array(
            [
                _uint32_to_signed_float(self.rssi_tx1),
                _uint32_to_signed_float(self.rssi_tx2),
            ],
            dtype=np.float32,
        )
        return CSIFrame(
            ts_ns=resolved_ts,
            num_tx=self.num_tx,
            num_rx=self.num_rx,
            num_subcarriers=self.num_subcarriers,
            wifi_rssi_chains=chains,
            csi_complex=self.csi_complex,
            ftm_rtt_ns=ftm_rtt_ns,
        )

    @classmethod
    def from_csi_frame(
        cls,
        frame: CSIFrame,
        source_mac: bytes = b"\x00\x00\x00\x00\x00\x00",
        rate_flags: int = 0,
        host_timestamp_us: int | None = None,
        ftm_clock: int = 0,
    ) -> "FeitCSIPacket":
        """Build a FeitCSIPacket from a normalized CSIFrame."""
        ts_us = int(frame.ts_ns // 1000) if host_timestamp_us is None else int(host_timestamp_us)
        payload_bytes = 4 * frame.num_rx * frame.num_tx * frame.num_subcarriers
        return cls(
            csi_payload_bytes=payload_bytes,
            host_timestamp_us=ts_us,
            num_rx=frame.num_rx,
            num_tx=frame.num_tx,
            num_subcarriers=frame.num_subcarriers,
            rssi_tx1=_float_to_uint32_bits(frame.wifi_rssi_chains[0]),
            rssi_tx2=_float_to_uint32_bits(frame.wifi_rssi_chains[1]),
            source_mac=source_mac,
            rate_flags=rate_flags,
            csi_complex=frame.csi_complex,
            ftm_clock=ftm_clock,
        )


def parse_feitcsi_header(header_bytes: bytes) -> dict[str, int | bytes]:
    """Parse the 272-byte little-endian FeitCSI packet header."""
    if len(header_bytes) != FEITCSI_HEADER_BYTES:
        raise ValueError(
            f"Expected {FEITCSI_HEADER_BYTES}-byte FeitCSI header, got {len(header_bytes)} bytes."
        )

    (csi_payload_bytes,) = struct.unpack_from("<I", header_bytes, OFFSET_CSI_PAYLOAD_BYTES)
    (ftm_clock,) = struct.unpack_from("<I", header_bytes, OFFSET_FTM_CLOCK)
    (host_timestamp_us,) = struct.unpack_from("<Q", header_bytes, OFFSET_HOST_TIMESTAMP_US)
    (num_rx,) = struct.unpack_from("<B", header_bytes, OFFSET_NUM_RX)
    (num_tx,) = struct.unpack_from("<B", header_bytes, OFFSET_NUM_TX)
    (num_subcarriers,) = struct.unpack_from("<I", header_bytes, OFFSET_NUM_SUBCARRIERS)
    (rssi_tx1,) = struct.unpack_from("<I", header_bytes, OFFSET_RSSI_TX1)
    (rssi_tx2,) = struct.unpack_from("<I", header_bytes, OFFSET_RSSI_TX2)
    source_mac = bytes(header_bytes[OFFSET_SOURCE_MAC : OFFSET_SOURCE_MAC + 6])
    (rate_flags,) = struct.unpack_from("<I", header_bytes, OFFSET_RATE_FLAGS)

    expected_bytes = 4 * num_rx * num_tx * num_subcarriers
    if csi_payload_bytes != expected_bytes:
        raise ValueError(
            f"Corrupt FeitCSI header: csi_payload_bytes={csi_payload_bytes} "
            f"!= 4*num_rx({num_rx})*num_tx({num_tx})*num_subcarriers({num_subcarriers})={expected_bytes}"
        )

    return {
        "csi_payload_bytes": csi_payload_bytes,
        "ftm_clock": ftm_clock,
        "host_timestamp_us": host_timestamp_us,
        "num_rx": num_rx,
        "num_tx": num_tx,
        "num_subcarriers": num_subcarriers,
        "rssi_tx1": rssi_tx1,
        "rssi_tx2": rssi_tx2,
        "source_mac": source_mac,
        "rate_flags": rate_flags,
    }


def parse_feitcsi_payload(
    payload_bytes: bytes,
    num_tx: int,
    num_rx: int,
    num_subcarriers: int,
) -> np.ndarray:
    """Decode FeitCSI interleaved int16 IQ wire payload into complex64[num_tx, num_rx, num_subcarriers].

    Official FeitCSI `parseCsiData` stores payload bytes in `(num_rx, num_tx, num_subcarriers)` order
    (RX outer, TX middle, subcarriers inner). Unpack in wire order first, then transpose `(1, 0, 2)`
    into normalized `[num_tx, num_rx, num_subcarriers]`.
    """
    expected_len = 4 * num_rx * num_tx * num_subcarriers
    if len(payload_bytes) != expected_len:
        raise ValueError(
            f"Truncated or oversized FeitCSI payload: expected {expected_len} bytes, got {len(payload_bytes)}"
        )
    if expected_len == 0:
        return np.empty((num_tx, num_rx, num_subcarriers), dtype=np.complex64)

    iq_wire = np.frombuffer(payload_bytes, dtype="<i2").reshape(num_rx, num_tx, num_subcarriers, 2)
    real = iq_wire[..., 0].astype(np.float32)
    imag = iq_wire[..., 1].astype(np.float32)
    csi_rx_tx_sc = (real + 1j * imag).astype(np.complex64)
    return np.ascontiguousarray(np.transpose(csi_rx_tx_sc, (1, 0, 2)), dtype=np.complex64)


def serialize_feitcsi_packet(packet: FeitCSIPacket) -> bytes:
    """Serialize a FeitCSIPacket back to exact 272-byte little-endian header + FeitCSI wire IQ payload."""
    header = bytearray(packet.raw_header)
    struct.pack_into("<I", header, OFFSET_CSI_PAYLOAD_BYTES, int(packet.csi_payload_bytes))
    struct.pack_into("<I", header, OFFSET_FTM_CLOCK, int(packet.ftm_clock) & 0xFFFFFFFF)
    struct.pack_into("<Q", header, OFFSET_HOST_TIMESTAMP_US, int(packet.host_timestamp_us))
    struct.pack_into("<B", header, OFFSET_NUM_RX, int(packet.num_rx))
    struct.pack_into("<B", header, OFFSET_NUM_TX, int(packet.num_tx))
    struct.pack_into("<I", header, OFFSET_NUM_SUBCARRIERS, int(packet.num_subcarriers))
    struct.pack_into("<I", header, OFFSET_RSSI_TX1, int(packet.rssi_tx1) & 0xFFFFFFFF)
    struct.pack_into("<I", header, OFFSET_RSSI_TX2, int(packet.rssi_tx2) & 0xFFFFFFFF)
    header[OFFSET_SOURCE_MAC : OFFSET_SOURCE_MAC + 6] = packet.source_mac
    struct.pack_into("<I", header, OFFSET_RATE_FLAGS, int(packet.rate_flags) & 0xFFFFFFFF)

    csi_wire = np.transpose(packet.csi_complex, (1, 0, 2))
    real_i16 = np.clip(np.rint(csi_wire.real), -32768, 32767).astype("<i2")
    imag_i16 = np.clip(np.rint(csi_wire.imag), -32768, 32767).astype("<i2")
    iq_wire = np.stack([real_i16, imag_i16], axis=-1)
    return bytes(header) + iq_wire.tobytes(order="C")


def parse_feitcsi_packet(buffer: bytes, offset: int = 0) -> tuple[FeitCSIPacket, int]:
    """Parse one FeitCSI packet from buffer starting at offset; returns (packet, next_offset)."""
    if offset + FEITCSI_HEADER_BYTES > len(buffer):
        raise ValueError(
            f"Buffer too short for FeitCSI header at offset {offset}: "
            f"need {FEITCSI_HEADER_BYTES}, have {len(buffer) - offset}"
        )
    raw_header = bytes(buffer[offset : offset + FEITCSI_HEADER_BYTES])
    fields = parse_feitcsi_header(raw_header)
    payload_len = int(fields["csi_payload_bytes"])
    payload_start = offset + FEITCSI_HEADER_BYTES
    payload_end = payload_start + payload_len
    if payload_end > len(buffer):
        raise ValueError(
            f"Truncated FeitCSI payload at offset {offset}: "
            f"need {payload_len} bytes, have {len(buffer) - payload_start}"
        )

    csi_complex = parse_feitcsi_payload(
        buffer[payload_start:payload_end],
        num_tx=int(fields["num_tx"]),
        num_rx=int(fields["num_rx"]),
        num_subcarriers=int(fields["num_subcarriers"]),
    )
    pkt = FeitCSIPacket(
        csi_payload_bytes=payload_len,
        ftm_clock=int(fields["ftm_clock"]),
        host_timestamp_us=int(fields["host_timestamp_us"]),
        num_rx=int(fields["num_rx"]),
        num_tx=int(fields["num_tx"]),
        num_subcarriers=int(fields["num_subcarriers"]),
        rssi_tx1=int(fields["rssi_tx1"]),
        rssi_tx2=int(fields["rssi_tx2"]),
        source_mac=bytes(fields["source_mac"]),
        rate_flags=int(fields["rate_flags"]),
        csi_complex=csi_complex,
        raw_header=raw_header,
    )
    return pkt, payload_end


def parse_feitcsi_stream(buffer: bytes) -> list[FeitCSIPacket]:
    """Parse all consecutive FeitCSI packets from an in-memory binary buffer."""
    packets: list[FeitCSIPacket] = []
    offset = 0
    while offset < len(buffer):
        pkt, offset = parse_feitcsi_packet(buffer, offset)
        packets.append(pkt)
    return packets


def iter_feitcsi_file_stream(fh: BinaryIO) -> Iterator[FeitCSIPacket]:
    """Incrementally read FeitCSI packets from an open binary file/pipe."""
    while True:
        raw_header = fh.read(FEITCSI_HEADER_BYTES)
        if not raw_header:
            break
        if len(raw_header) < FEITCSI_HEADER_BYTES:
            raise EOFError(
                f"Unexpected EOF reading FeitCSI header: got {len(raw_header)}/{FEITCSI_HEADER_BYTES} bytes."
            )
        fields = parse_feitcsi_header(raw_header)
        payload_len = int(fields["csi_payload_bytes"])
        payload = fh.read(payload_len)
        if len(payload) < payload_len:
            raise EOFError(
                f"Unexpected EOF reading FeitCSI payload: got {len(payload)}/{payload_len} bytes."
            )
        csi = parse_feitcsi_payload(
            payload,
            num_tx=int(fields["num_tx"]),
            num_rx=int(fields["num_rx"]),
            num_subcarriers=int(fields["num_subcarriers"]),
        )
        yield FeitCSIPacket(
            csi_payload_bytes=payload_len,
            ftm_clock=int(fields["ftm_clock"]),
            host_timestamp_us=int(fields["host_timestamp_us"]),
            num_rx=int(fields["num_rx"]),
            num_tx=int(fields["num_tx"]),
            num_subcarriers=int(fields["num_subcarriers"]),
            rssi_tx1=int(fields["rssi_tx1"]),
            rssi_tx2=int(fields["rssi_tx2"]),
            source_mac=bytes(fields["source_mac"]),
            rate_flags=int(fields["rate_flags"]),
            csi_complex=csi,
            raw_header=raw_header,
        )


class _FeitCSITimestampResolver:
    """Monotonic timestamp resolver handling timestamp==0 and 32-bit 320 MHz ftm_clock rollover."""

    def __init__(self, clock_mode: str = "file_ts", ftm_clock_hz: float = FTM_CLOCK_HZ_DEFAULT) -> None:
        self.clock_mode = clock_mode
        self.tick_ns = 1e9 / float(ftm_clock_hz)
        self._last_ts_ns: int | None = None
        self._last_valid_host_ts_us: int | None = None
        self._last_ftm_clock: int | None = None

    def reset(self) -> None:
        self._last_ts_ns = None
        self._last_valid_host_ts_us = None
        self._last_ftm_clock = None

    def resolve(self, pkt: FeitCSIPacket, arrival_ns: int | None = None) -> int:
        now_ns = int(arrival_ns) if arrival_ns is not None else time.monotonic_ns()
        if self.clock_mode == "host_monotonic":
            ts_ns = now_ns if self._last_ts_ns is None else max(now_ns, self._last_ts_ns + 1)
        else:
            host_us = int(pkt.host_timestamp_us)
            host_is_valid = host_us > 0 and (
                self._last_valid_host_ts_us is None or host_us > self._last_valid_host_ts_us
            )
            if host_is_valid:
                ts_ns = host_us * 1000
                self._last_valid_host_ts_us = host_us
            elif self._last_ftm_clock is not None and pkt.ftm_clock != self._last_ftm_clock:
                delta_ns = max(
                    1,
                    compute_ftm_clock_delta_ns(pkt.ftm_clock, self._last_ftm_clock, tick_ns=self.tick_ns),
                )
                base_ns = self._last_ts_ns if self._last_ts_ns is not None else now_ns
                ts_ns = base_ns + delta_ns
            else:
                ts_ns = now_ns if self._last_ts_ns is None else max(now_ns, self._last_ts_ns + 1)

        self._last_ts_ns = ts_ns
        self._last_ftm_clock = pkt.ftm_clock
        return ts_ns


class FeitCSIBinaryAdapter(CSISourceAdapter):
    """CSISourceAdapter reading FeitCSI 272-byte binary frames from file, pipe, or UDP socket."""

    def __init__(
        self,
        source_path: str | Path | None = None,
        udp_port: int | None = None,
        center_freq_mhz: float = 5180.0,
        bandwidth_mhz: int = 80,
        clock_mode: str = "file_ts",
        ftm_clock_hz: float = FTM_CLOCK_HZ_DEFAULT,
        require_linux_for_live: bool = True,
    ) -> None:
        if source_path is None and udp_port is None:
            raise ValueError("Provide either source_path or udp_port for FeitCSIBinaryAdapter.")
        validate_wifi_band(center_freq_mhz=center_freq_mhz, bandwidth_mhz=bandwidth_mhz)
        self.source_path = Path(source_path) if source_path is not None else None
        self.udp_port = udp_port
        self.center_freq_mhz = center_freq_mhz
        self.bandwidth_mhz = bandwidth_mhz
        self.clock_mode = clock_mode
        self.ftm_clock_hz = float(ftm_clock_hz)
        self.require_linux_for_live = require_linux_for_live

        self._fh: BinaryIO | None = None
        self._iter: Iterator[FeitCSIPacket] | None = None
        self._sock: socket.socket | None = None
        self._ts_resolver = _FeitCSITimestampResolver(clock_mode=clock_mode, ftm_clock_hz=ftm_clock_hz)

    def open(self) -> None:
        self._ts_resolver.reset()

        if self.udp_port is not None:
            if self.require_linux_for_live and platform.system() != "Linux":
                raise PlatformNotSupportedError(
                    "Live FeitCSI UDP capture is restricted to Linux (Debian) adapters."
                )
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, FEITCSI_UDP_SO_RCVBUF)
            self._sock.bind(("127.0.0.1", int(self.udp_port)))
            self._sock.settimeout(1.0)
            return

        assert self.source_path is not None
        self._fh = self.source_path.open("rb")
        self._iter = iter_feitcsi_file_stream(self._fh)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._iter = None
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def read_frame(self) -> CSIFrame | None:
        if self._sock is not None:
            try:
                data, _ = self._sock.recvfrom(65535)
            except TimeoutError:
                return None
            pkt, _ = parse_feitcsi_packet(data, 0)
            return pkt.to_csi_frame(ts_ns=self._ts_resolver.resolve(pkt))

        if self._iter is None:
            raise RuntimeError("FeitCSIBinaryAdapter must be opened before read_frame().")
        try:
            pkt = next(self._iter)
        except StopIteration:
            return None
        return pkt.to_csi_frame(ts_ns=self._ts_resolver.resolve(pkt))


class FeitCSIUDPAdapter(CSISourceAdapter):
    """Live FeitCSI `--udp-socket` client adapter on UDP port 8008.

    Binds UDP socket with SO_RCVBUF = 8 MiB, transmits UTF-8 start command
    (`--format VHT --channel-width 80` + optional `--mac`), buffers incoming
    datagrams asynchronously in a bounded ring queue, and sends `"stop"` on close.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = FEITCSI_UDP_PORT_DEFAULT,
        bind_host: str = "127.0.0.1",
        bind_port: int = 0,
        fmt: str = "VHT",
        channel_width: int = 80,
        center_freq_mhz: float = 5180.0,
        mac: str | None = None,
        rcvbuf_bytes: int = FEITCSI_UDP_SO_RCVBUF,
        max_queue_size: int = 2048,
        clock_mode: str = "host_monotonic",
        ftm_clock_hz: float = FTM_CLOCK_HZ_DEFAULT,
        require_linux_for_live: bool = True,
    ) -> None:
        validate_wifi_band(center_freq_mhz=center_freq_mhz, bandwidth_mhz=channel_width)
        self.host = str(host)
        self.port = int(port)
        self.bind_host = str(bind_host)
        self.bind_port = int(bind_port)
        self.fmt = str(fmt)
        self.channel_width = int(channel_width)
        self.center_freq_mhz = float(center_freq_mhz)
        self.mac = mac
        self.rcvbuf_bytes = int(rcvbuf_bytes)
        self.max_queue_size = int(max_queue_size)
        self.require_linux_for_live = bool(require_linux_for_live)

        self._sock: socket.socket | None = None
        self._rx_queue: deque[tuple[bytes, int]] = deque(maxlen=self.max_queue_size)
        self._queue_cond = threading.Condition()
        self._stop_event = threading.Event()
        self._rx_thread: threading.Thread | None = None
        self._ts_resolver = _FeitCSITimestampResolver(clock_mode=clock_mode, ftm_clock_hz=ftm_clock_hz)
        self.last_start_command: bytes = b""

    def open(self) -> None:
        if self.require_linux_for_live and platform.system() != "Linux":
            raise PlatformNotSupportedError(
                "FeitCSIUDPAdapter is strictly reserved for Linux (Debian) live capture."
            )

        self._ts_resolver.reset()
        self._rx_queue.clear()
        self._stop_event.clear()

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.rcvbuf_bytes)
        sock.bind((self.bind_host, self.bind_port))
        sock.settimeout(0.25)
        self._sock = sock

        self._rx_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._rx_thread.start()

        cmd = build_feitcsi_udp_start_command(
            fmt=self.fmt,
            channel_width=self.channel_width,
            mac=self.mac,
            frequency_mhz=self.center_freq_mhz,
        )
        self.last_start_command = cmd
        sock.sendto(cmd, (self.host, self.port))

    def _recv_loop(self) -> None:
        assert self._sock is not None
        while not self._stop_event.is_set():
            try:
                data, _ = self._sock.recvfrom(65535)
            except TimeoutError:
                continue
            except OSError:
                break
            arrival_ns = time.monotonic_ns()
            with self._queue_cond:
                self._rx_queue.append((data, arrival_ns))
                self._queue_cond.notify()

    def read_frame(self, timeout_sec: float = 0.1) -> CSIFrame | None:
        if self._sock is None:
            raise RuntimeError("FeitCSIUDPAdapter must be opened before read_frame().")
        with self._queue_cond:
            if not self._rx_queue:
                self._queue_cond.wait(timeout=timeout_sec)
            if not self._rx_queue:
                return None
            raw_datagram, arrival_ns = self._rx_queue.popleft()
        pkt, _ = parse_feitcsi_packet(raw_datagram, 0)
        return pkt.to_csi_frame(ts_ns=self._ts_resolver.resolve(pkt, arrival_ns=arrival_ns))

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.sendto(FEITCSI_UDP_STOP_CMD, (self.host, self.port))
            except OSError:
                pass
        self._stop_event.set()
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=1.0)
            self._rx_thread = None
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        with self._queue_cond:
            self._queue_cond.notify_all()


class OptionalPicoScenesAdapter(CSISourceAdapter):
    """Optional Linux-only adapter stub for PicoScenes 5 GHz CSI capture."""

    def __init__(self, interface: str = "wlp0s20f3", center_freq_mhz: float = 5180.0) -> None:
        validate_wifi_band(center_freq_mhz=center_freq_mhz)
        self.interface = interface
        self.center_freq_mhz = center_freq_mhz
        self._opened = False

    def open(self) -> None:
        if platform.system() != "Linux":
            raise PlatformNotSupportedError(
                "PicoScenes live CSI capture is only supported on Linux (Debian)."
            )
        try:
            import picoscenes  # type: ignore  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "OptionalPicoScenesAdapter requires the `picoscenes` Python package on Linux; "
                "use FeitCSIBinaryAdapter / FeitCSIUDPAdapter as the primary AX211 backend."
            ) from exc
        self._opened = True

    def close(self) -> None:
        self._opened = False

    def read_frame(self) -> CSIFrame | None:
        if not self._opened:
            raise RuntimeError("OptionalPicoScenesAdapter is not open.")
        return None
