"""Unit tests for FeitCSI 272-byte parser, 320 MHz ftm_clock rollover, and FeitCSIUDPAdapter."""

from __future__ import annotations

import platform
import socket
import struct
import threading
from pathlib import Path

import numpy as np
import pytest

from src.acquisition.feitcsi_parser import (
    FEITCSI_HEADER_BYTES,
    FEITCSI_UDP_STOP_CMD,
    OFFSET_CSI_PAYLOAD_BYTES,
    OFFSET_FTM_CLOCK,
    OFFSET_HOST_TIMESTAMP_US,
    OFFSET_NUM_RX,
    OFFSET_NUM_SUBCARRIERS,
    OFFSET_NUM_TX,
    OFFSET_RATE_FLAGS,
    OFFSET_RSSI_TX1,
    OFFSET_RSSI_TX2,
    OFFSET_SOURCE_MAC,
    FeitCSIBinaryAdapter,
    FeitCSIPacket,
    FeitCSIUDPAdapter,
    build_feitcsi_udp_start_command,
    compute_ftm_clock_delta_ns,
    parse_feitcsi_packet,
    parse_feitcsi_stream,
    serialize_feitcsi_packet,
)
from src.acquisition.interfaces import PlatformNotSupportedError
from src.acquisition.schemas import CSIFrame
from src.config import validate_wifi_band


def _build_raw_feitcsi_bytes(
    num_tx: int = 2,
    num_rx: int = 2,
    num_subcarriers: int = 56,
    host_ts_us: int = 1234567890,
    ftm_clock: int = 42_000_000,
    rssi_tx1: int = 0xFFFFFFD8,
    rssi_tx2: int = 0xFFFFFFD5,
    source_mac: bytes = b"\xAA\xBB\xCC\xDD\xEE\xFF",
    rate_flags: int = 0x00001234,
    extra_ftm_marker: bytes = b"FTM_TEST_BYTES",
    seed: int = 7,
) -> tuple[bytes, np.ndarray]:
    """Construct raw FeitCSI binary bytes with exact (num_rx, num_tx, num_subcarriers) wire order."""
    rng = np.random.default_rng(seed)
    payload_bytes = 4 * num_rx * num_tx * num_subcarriers
    header = bytearray(FEITCSI_HEADER_BYTES)
    struct.pack_into("<I", header, OFFSET_CSI_PAYLOAD_BYTES, payload_bytes)
    struct.pack_into("<I", header, OFFSET_FTM_CLOCK, ftm_clock)
    struct.pack_into("<Q", header, OFFSET_HOST_TIMESTAMP_US, host_ts_us)
    struct.pack_into("<B", header, OFFSET_NUM_RX, num_rx)
    struct.pack_into("<B", header, OFFSET_NUM_TX, num_tx)
    struct.pack_into("<I", header, OFFSET_NUM_SUBCARRIERS, num_subcarriers)
    struct.pack_into("<I", header, OFFSET_RSSI_TX1, rssi_tx1)
    struct.pack_into("<I", header, OFFSET_RSSI_TX2, rssi_tx2)
    header[OFFSET_SOURCE_MAC : OFFSET_SOURCE_MAC + 6] = source_mac
    struct.pack_into("<I", header, OFFSET_RATE_FLAGS, rate_flags)
    header[120 : 120 + len(extra_ftm_marker)] = extra_ftm_marker

    iq_wire = rng.integers(-2000, 2000, size=(num_rx, num_tx, num_subcarriers, 2), dtype=np.int16)
    raw = bytes(header) + iq_wire.astype("<i2").tobytes(order="C")
    csi_rx_tx_sc = (iq_wire[..., 0].astype(np.float32) + 1j * iq_wire[..., 1].astype(np.float32)).astype(
        np.complex64
    )
    expected_tx_rx_sc = np.ascontiguousarray(np.transpose(csi_rx_tx_sc, (1, 0, 2)), dtype=np.complex64)
    return raw, expected_tx_rx_sc


def test_feitcsi_roundtrip_byte_exact() -> None:
    raw_bytes, expected_csi = _build_raw_feitcsi_bytes()
    pkt, next_off = parse_feitcsi_packet(raw_bytes)
    assert next_off == len(raw_bytes)
    assert pkt.csi_payload_bytes == 4 * 2 * 2 * 56
    assert pkt.ftm_clock == 42_000_000
    assert pkt.host_timestamp_us == 1234567890
    assert pkt.num_rx == 2
    assert pkt.num_tx == 2
    assert pkt.num_subcarriers == 56
    assert pkt.rssi_tx1 == 0xFFFFFFD8
    assert pkt.rssi_tx2 == 0xFFFFFFD5
    assert pkt.source_mac == b"\xAA\xBB\xCC\xDD\xEE\xFF"
    assert pkt.source_mac_str == "AA:BB:CC:DD:EE:FF"
    assert pkt.rate_flags == 0x00001234
    assert pkt.csi_complex.dtype == np.complex64
    assert pkt.csi_complex.shape == (2, 2, 56)
    np.testing.assert_array_equal(pkt.csi_complex, expected_csi)
    assert serialize_feitcsi_packet(pkt) == raw_bytes


def test_feitcsi_asymmetric_rx_tx_wire_order() -> None:
    """Verify FeitCSI wire order (num_rx=2, num_tx=1, num_subcarriers=16) transposes cleanly."""
    num_rx, num_tx, num_sc = 2, 1, 16
    iq_wire = np.zeros((num_rx, num_tx, num_sc, 2), dtype="<i2")
    for rx in range(num_rx):
        for tx in range(num_tx):
            for sc in range(num_sc):
                iq_wire[rx, tx, sc, 0] = 1000 * (rx + 1) + 100 * (tx + 1) + sc
                iq_wire[rx, tx, sc, 1] = -(500 * (rx + 1) + sc)

    header = bytearray(FEITCSI_HEADER_BYTES)
    struct.pack_into("<I", header, OFFSET_CSI_PAYLOAD_BYTES, 4 * num_rx * num_tx * num_sc)
    struct.pack_into("<I", header, OFFSET_FTM_CLOCK, 12345)
    struct.pack_into("<Q", header, OFFSET_HOST_TIMESTAMP_US, 5000)
    struct.pack_into("<B", header, OFFSET_NUM_RX, num_rx)
    struct.pack_into("<B", header, OFFSET_NUM_TX, num_tx)
    struct.pack_into("<I", header, OFFSET_NUM_SUBCARRIERS, num_sc)
    raw = bytes(header) + iq_wire.tobytes(order="C")

    pkt, _ = parse_feitcsi_packet(raw)
    assert pkt.csi_complex.shape == (num_tx, num_rx, num_sc)
    for rx in range(num_rx):
        for sc in range(num_sc):
            expected_val = np.complex64((1000 * (rx + 1) + 100 + sc) - 1j * (500 * (rx + 1) + sc))
            assert pkt.csi_complex[0, rx, sc] == expected_val
    assert serialize_feitcsi_packet(pkt) == raw


def test_ftm_clock_32bit_rollover_unwrap_and_zero_ts(tmp_path: Path) -> None:
    """Verify 320 MHz (3.125 ns/tick) 32-bit ftm_clock rollover (~13.42s) unwraps monotonically."""
    # Direct math check across 2^32 wrap boundary
    delta_ns = compute_ftm_clock_delta_ns(curr_ftm_clock=0x00010000, prev_ftm_clock=0xFFFF0000)
    assert delta_ns == round(0x20000 * 3.125)  # 409_600 ns

    # 3,200,000 ticks @ 320 MHz == 10 ms; include rollover past 0xFFFFFFFF
    raw0, _ = _build_raw_feitcsi_bytes(host_ts_us=0, ftm_clock=0xFFDF3B00, seed=10)
    raw1, _ = _build_raw_feitcsi_bytes(host_ts_us=0, ftm_clock=(0xFFDF3B00 + 3_200_000) & 0xFFFFFFFF, seed=11)
    raw2, _ = _build_raw_feitcsi_bytes(host_ts_us=0, ftm_clock=(0xFFDF3B00 + 6_400_000) & 0xFFFFFFFF, seed=12)
    raw3, _ = _build_raw_feitcsi_bytes(host_ts_us=0, ftm_clock=(0xFFDF3B00 + 6_400_000) & 0xFFFFFFFF, seed=13)

    csi_file = tmp_path / "zero_ts_rollover.csi"
    csi_file.write_bytes(raw0 + raw1 + raw2 + raw3)

    with FeitCSIBinaryAdapter(
        source_path=csi_file, center_freq_mhz=5180.0, bandwidth_mhz=80, clock_mode="file_ts"
    ) as adapter:
        frames = adapter.read_all()

    assert len(frames) == 4
    ts_list = [f.ts_ns for f in frames]
    assert all(ts > 0 for ts in ts_list)
    assert np.all(np.diff(ts_list) > 0)
    assert frames[1].ts_ns - frames[0].ts_ns == pytest.approx(10_000_000, abs=10)
    assert frames[2].ts_ns - frames[1].ts_ns == pytest.approx(10_000_000, abs=10)


def test_feitcsi_udp_adapter_loopback_and_commands() -> None:
    cmd = build_feitcsi_udp_start_command(fmt="VHT", channel_width=80, mac="83:34:03:14:2a:09", frequency_mhz=5180)
    assert cmd == b"--format VHT --channel-width 80 --frequency 5180 --mac 83:34:03:14:2a:09"

    if platform.system() != "Linux":
        with pytest.raises(PlatformNotSupportedError):
            FeitCSIUDPAdapter(require_linux_for_live=True).open()

    raw_pkt, expected_csi = _build_raw_feitcsi_bytes(host_ts_us=0, ftm_clock=123_456)
    received_cmds: list[bytes] = []

    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    srv.settimeout(2.0)
    srv_port = srv.getsockname()[1]

    def _mock_feitcsi_daemon() -> None:
        data, client_addr = srv.recvfrom(1024)
        received_cmds.append(data)
        srv.sendto(raw_pkt, client_addr)
        stop_msg, _ = srv.recvfrom(1024)
        received_cmds.append(stop_msg)

    th = threading.Thread(target=_mock_feitcsi_daemon, daemon=True)
    th.start()
    try:
        adapter = FeitCSIUDPAdapter(
            host="127.0.0.1",
            port=srv_port,
            fmt="VHT",
            channel_width=80,
            center_freq_mhz=5180.0,
            require_linux_for_live=False,
        )
        with adapter:
            frame = adapter.read_frame(timeout_sec=1.0)
            assert frame is not None
            np.testing.assert_array_equal(frame.csi_complex, expected_csi)
    finally:
        th.join(timeout=2.0)
        srv.close()

    assert len(received_cmds) == 2
    assert received_cmds[0].startswith(b"--format VHT --channel-width 80")
    assert received_cmds[1] == FEITCSI_UDP_STOP_CMD


def test_feitcsi_stream_and_file_adapter(tmp_path: Path) -> None:
    raw1, _ = _build_raw_feitcsi_bytes(host_ts_us=1000, seed=1)
    raw2, _ = _build_raw_feitcsi_bytes(host_ts_us=6000, seed=2)
    packets = parse_feitcsi_stream(raw1 + raw2)
    assert len(packets) == 2

    csi_file = tmp_path / "capture_5ghz.csi"
    csi_file.write_bytes(raw1 + raw2)

    with FeitCSIBinaryAdapter(source_path=csi_file, center_freq_mhz=5180.0, bandwidth_mhz=80) as adapter:
        frames = adapter.read_all()

    assert len(frames) == 2
    assert frames[0].ts_ns == 1_000_000
    assert frames[1].ts_ns == 6_000_000
    np.testing.assert_allclose(frames[0].wifi_rssi_chains, np.array([-40.0, -43.0], dtype=np.float32))

    rebuilt = FeitCSIPacket.from_csi_frame(frames[0], source_mac=b"\x11\x22\x33\x44\x55\x66")
    reparsed, _ = parse_feitcsi_packet(serialize_feitcsi_packet(rebuilt))
    rebuilt_frame = reparsed.to_csi_frame()
    np.testing.assert_array_equal(rebuilt_frame.csi_complex, frames[0].csi_complex)
    np.testing.assert_allclose(rebuilt_frame.wifi_rssi_chains, frames[0].wifi_rssi_chains)


def test_feitcsi_corrupt_header_and_truncated_payload() -> None:
    raw_bytes, _ = _build_raw_feitcsi_bytes()
    with pytest.raises(ValueError, match="Truncated FeitCSI payload"):
        parse_feitcsi_packet(raw_bytes[:-10])

    bad_hdr = bytearray(raw_bytes)
    struct.pack_into("<I", bad_hdr, OFFSET_CSI_PAYLOAD_BYTES, 999)
    with pytest.raises(ValueError, match="Corrupt FeitCSI header"):
        parse_feitcsi_packet(bytes(bad_hdr))


def test_wifi_band_policy_enforces_5ghz_only() -> None:
    validate_wifi_band(5180.0, 80, strict_bandwidth=True)
    validate_wifi_band(5500.0, 160, strict_bandwidth=True)

    with pytest.raises(ValueError, match="2.4 GHz"):
        validate_wifi_band(2437.0, 40)
    with pytest.raises(ValueError, match="6 GHz"):
        validate_wifi_band(6115.0, 160)
