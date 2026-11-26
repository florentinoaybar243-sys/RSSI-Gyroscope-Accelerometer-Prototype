"""BlueZ Bluetooth Classic BR/EDR RSSI adapter with dynamic dev_id, GRPR, and idle-gated keep-alive."""

from __future__ import annotations

import platform
import re
import socket
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from src.acquisition.interfaces import PlatformNotSupportedError, RSSISourceAdapter
from src.acquisition.schemas import RSSIFrame
from src.config import DEFAULT_CONTROLLER_MAC, DEFAULT_CONTROLLER_PID, DEFAULT_CONTROLLER_VID

_MAC_RE = re.compile(r"^[0-9A-Fa-f]{2}(:[0-9A-Fa-f]{2}){5}$")
DEFAULT_HOST_BT_MAC = "74:13:EA:B8:51:D6"
HCI_CHANNEL_RAW = 0

# Bluetooth Core Spec Vol 4, Part E: HCI commands
HCI_OGF_HOST_CONTROL = 0x03
HCI_OCF_READ_TX_POWER = 0x002D
HCI_OPCODE_READ_TX_POWER = (HCI_OGF_HOST_CONTROL << 10) | HCI_OCF_READ_TX_POWER  # 0x0C2D

HCI_OGF_STATUS_PARAM = 0x05
HCI_OCF_GET_LINK_QUALITY = 0x0003
HCI_OPCODE_GET_LINK_QUALITY = (HCI_OGF_STATUS_PARAM << 10) | HCI_OCF_GET_LINK_QUALITY  # 0x1403
HCI_OCF_READ_RSSI = 0x0005
HCI_OPCODE_READ_RSSI = (HCI_OGF_STATUS_PARAM << 10) | HCI_OCF_READ_RSSI  # 0x1405

HCI_PKT_COMMAND = 0x01
HCI_PKT_EVENT = 0x04
HCI_EVT_CMD_COMPLETE = 0x0E

# L2CAP Signaling Echo Request / Response (CID 0x0001 only; never send HID Control PSM 0x11 probes)
L2CAP_CID_SIGNALING = 0x0001
L2CAP_CODE_ECHO_REQ = 0x08
L2CAP_CODE_ECHO_RSP = 0x09


def normalize_bt_mac(mac: str) -> str:
    """Validate and normalize a Bluetooth MAC address without rejecting non-IEEE MACs.

    The iPega PG-9023 uses factory MAC 83:34:03:14:2A:09 where octet 0x83 has both the
    locally-administered (bit 1) and multicast (bit 0) bits set. Strict unicast OUI
    validation MUST NOT be enforced.
    """
    cleaned = mac.strip().replace("-", ":").upper()
    if not _MAC_RE.match(cleaned):
        raise ValueError(f"Invalid Bluetooth MAC address format: {mac!r}")
    return cleaned


def resolve_hci_dev_id(
    host_bt_mac: str = DEFAULT_HOST_BT_MAC,
    sysfs_root: Path = Path("/sys/class/bluetooth"),
) -> int:
    """Resolve dynamic local HCI device index (`dev_id`) matching `host_bt_mac`.

    Avoids hardcoding `hci0` because `btusb` reloads or CNVi PLDR resets can
    increment the interface index (`hci0 -> hci1`).
    """
    target = normalize_bt_mac(host_bt_mac)
    if sysfs_root.exists():
        for entry in sorted(sysfs_root.glob("hci*")):
            addr_file = entry / "address"
            if not addr_file.exists():
                continue
            try:
                addr = normalize_bt_mac(addr_file.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            if addr == target:
                suffix = entry.name.replace("hci", "")
                if suffix.isdigit():
                    return int(suffix)

    try:
        out = subprocess.check_output(["hciconfig", "-a"], text=True, timeout=2.0)
        cur_id: int | None = None
        for line in out.splitlines():
            hdr = re.match(r"^hci(\d+):", line.strip())
            if hdr:
                cur_id = int(hdr.group(1))
            elif cur_id is not None and "BD Address:" in line:
                m = re.search(r"([0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5})", line)
                if m and normalize_bt_mac(m.group(1)) == target:
                    return cur_id
    except (OSError, subprocess.SubprocessError):
        pass

    return 0


def bind_hci_raw_socket(sock: object, dev_id: int, channel: int = HCI_CHANNEL_RAW) -> None:
    """Bind raw HCI socket with `(dev_id, HCI_CHANNEL_RAW)` and `<3.14` 1-tuple fallback."""
    try:
        sock.bind((int(dev_id), int(channel)))  # type: ignore[attr-defined]
    except TypeError:
        sock.bind((int(dev_id),))  # type: ignore[attr-defined]


def build_hci_read_rssi_command(acl_handle: int) -> bytes:
    """Build an HCI_Read_RSSI command packet (including 0x01 HCI command H4 packet type)."""
    if not (0 <= acl_handle <= 0x0FFF):
        raise ValueError(f"ACL handle out of 12-bit range: {acl_handle}")
    return struct.pack("<BHBH", HCI_PKT_COMMAND, HCI_OPCODE_READ_RSSI, 2, acl_handle)


def parse_hci_read_rssi_complete_event(packet: bytes) -> tuple[int, int, int]:
    """Parse HCI Command Complete Event for HCI_Read_RSSI -> (status, acl_handle, rssi_dbm)."""
    buf = packet[1:] if packet and packet[0] == HCI_PKT_EVENT else packet
    if len(buf) < 9:
        raise ValueError(f"Truncated HCI Command Complete event: {len(buf)} bytes")
    evt_code, param_len, _num_cmd_pkts, opcode, status, handle, rssi = struct.unpack_from(
        "<BBBHBHb", buf, 0
    )
    if evt_code != HCI_EVT_CMD_COMPLETE:
        raise ValueError(f"Expected HCI Command Complete (0x0E), got 0x{evt_code:02X}")
    if opcode != HCI_OPCODE_READ_RSSI:
        raise ValueError(f"Unexpected opcode 0x{opcode:04X}, expected 0x{HCI_OPCODE_READ_RSSI:04X}")
    if param_len < 7:
        raise ValueError(f"Invalid parameter length {param_len} for HCI_Read_RSSI response")
    return int(status), int(handle & 0x0FFF), int(rssi)


def build_hci_read_tx_power_command(acl_handle: int, power_type: int = 0) -> bytes:
    """Build HCI_Read_Transmit_Power_Level (0=current, 1=max) H4 command packet."""
    if not (0 <= acl_handle <= 0x0FFF):
        raise ValueError(f"ACL handle out of 12-bit range: {acl_handle}")
    return struct.pack("<BHBHB", HCI_PKT_COMMAND, HCI_OPCODE_READ_TX_POWER, 3, acl_handle, int(power_type))


def parse_hci_read_tx_power_complete_event(packet: bytes) -> tuple[int, int, int]:
    """Parse HCI Command Complete Event for HCI_Read_Transmit_Power_Level -> (status, handle, tx_power_dbm)."""
    buf = packet[1:] if packet and packet[0] == HCI_PKT_EVENT else packet
    if len(buf) < 9:
        raise ValueError(f"Truncated HCI Command Complete event: {len(buf)} bytes")
    evt_code, param_len, _num_cmd_pkts, opcode, status, handle, tx_power = struct.unpack_from(
        "<BBBHBHb", buf, 0
    )
    if evt_code != HCI_EVT_CMD_COMPLETE or opcode != HCI_OPCODE_READ_TX_POWER or param_len < 7:
        raise ValueError("Invalid HCI_Read_Transmit_Power_Level Command Complete response")
    return int(status), int(handle & 0x0FFF), int(tx_power)


def build_hci_get_link_quality_command(acl_handle: int) -> bytes:
    """Build HCI_Get_Link_Quality H4 command packet."""
    if not (0 <= acl_handle <= 0x0FFF):
        raise ValueError(f"ACL handle out of 12-bit range: {acl_handle}")
    return struct.pack("<BHBH", HCI_PKT_COMMAND, HCI_OPCODE_GET_LINK_QUALITY, 2, acl_handle)


def parse_hci_get_link_quality_complete_event(packet: bytes) -> tuple[int, int, int]:
    """Parse HCI Command Complete Event for HCI_Get_Link_Quality -> (status, handle, link_quality)."""
    buf = packet[1:] if packet and packet[0] == HCI_PKT_EVENT else packet
    if len(buf) < 9:
        raise ValueError(f"Truncated HCI Command Complete event: {len(buf)} bytes")
    evt_code, param_len, _num_cmd_pkts, opcode, status, handle, lq = struct.unpack_from(
        "<BBBHBHB", buf, 0
    )
    if evt_code != HCI_EVT_CMD_COMPLETE or opcode != HCI_OPCODE_GET_LINK_QUALITY or param_len < 7:
        raise ValueError("Invalid HCI_Get_Link_Quality Command Complete response")
    return int(status), int(handle & 0x0FFF), int(lq)


def build_l2cap_echo_request(identifier: int, payload: bytes = b"DUALRF") -> bytes:
    """Build an L2CAP signaling Echo Request command frame (code 0x08)."""
    ident = int(identifier) & 0xFF
    if ident == 0:
        ident = 1
    return struct.pack("<BBH", L2CAP_CODE_ECHO_REQ, ident, len(payload)) + payload


def parse_l2cap_echo_response(packet: bytes) -> tuple[int, bytes]:
    """Parse an L2CAP signaling Echo Response command frame (code 0x09)."""
    if len(packet) < 4:
        raise ValueError(f"Truncated L2CAP signaling packet: {len(packet)} bytes")
    code, ident, length = struct.unpack_from("<BBH", packet, 0)
    if code != L2CAP_CODE_ECHO_RSP:
        raise ValueError(f"Expected L2CAP Echo Response (0x09), got 0x{code:02X}")
    payload = packet[4 : 4 + length]
    return int(ident), payload


@dataclass
class StaleRSSIDetector:
    """Detects frozen RSSI runs caused by BT Classic Sniff Mode idle silence or GRPR clamping."""

    stale_run_threshold: int = 5
    _last_rssi: float | None = None
    _consecutive_equal: int = 0

    def observe(self, rssi_dbm: float) -> bool:
        """Record an RSSI sample; return True if stream appears frozen or GRPR-clamped."""
        if self._last_rssi is not None and abs(rssi_dbm - self._last_rssi) < 1e-6:
            self._consecutive_equal += 1
        else:
            self._last_rssi = rssi_dbm
            self._consecutive_equal = 1
        return self._consecutive_equal >= self.stale_run_threshold

    def reset(self) -> None:
        self._last_rssi = None
        self._consecutive_equal = 0


def parse_hcitool_con_output(output: str, target_mac: str) -> int | None:
    """Extract ACL connection handle for target_mac from `hcitool con` output."""
    target = normalize_bt_mac(target_mac)
    for line in output.splitlines():
        if target in line.upper():
            match = re.search(r"handle\s+(\d+)", line, re.IGNORECASE)
            if match:
                return int(match.group(1))
    return None


def parse_hcitool_rssi_output(output: str) -> float:
    """Parse integer dBm value from `hcitool rssi <mac>` output."""
    match = re.search(r"RSSI return value:\s*(-?\d+)", output, re.IGNORECASE)
    if not match:
        raise ValueError(f"Could not parse RSSI from hcitool output: {output!r}")
    return float(int(match.group(1)))


class BlueZHCIRSSIAdapter(RSSISourceAdapter):
    """Linux-only BlueZ BR/EDR RSSI adapter with dynamic dev_id, GRPR telemetry, and HID-idle keep-alive."""

    def __init__(
        self,
        device_mac: str = DEFAULT_CONTROLLER_MAC,
        host_bt_mac: str = DEFAULT_HOST_BT_MAC,
        hci_device: str = "auto",
        poll_hz: float = 20.0,
        vid: int = DEFAULT_CONTROLLER_VID,
        pid: int = DEFAULT_CONTROLLER_PID,
        stale_run_threshold: int = 5,
        enable_l2cap_keepalive: bool = True,
        keepalive_hz: float = 15.0,
        hid_idle_threshold_ms: float = 45.0,
    ) -> None:
        self.device_mac = normalize_bt_mac(device_mac)
        self.host_bt_mac = normalize_bt_mac(host_bt_mac)
        self.hci_device = hci_device
        self.poll_hz = float(poll_hz)
        self.vid = int(vid)
        self.pid = int(pid)
        self.enable_l2cap_keepalive = bool(enable_l2cap_keepalive)
        self.keepalive_hz = float(keepalive_hz)
        self.hid_idle_threshold_ns = int(round(float(hid_idle_threshold_ms) * 1e6))

        self._stale_detector = StaleRSSIDetector(stale_run_threshold=stale_run_threshold)
        self._hci_sock: socket.socket | None = None
        self._l2cap_sock: socket.socket | None = None
        self._acl_handle: int | None = None
        self._dev_id: int = 0
        self._use_subprocess_fallback: bool = False
        self._last_poll_ns: int = 0
        self._last_keepalive_ns: int = 0
        self._last_hid_event_ns: int | None = None
        self._last_l2cap_rtt_ms: float | None = None
        self._echo_ident: int = 1
        self._opened: bool = False

    def notify_hid_activity(self, ts_ns: int | None = None) -> None:
        """Record timestamp of last physical HID input event for idle-gated L2CAP keep-alive."""
        self._last_hid_event_ns = int(ts_ns) if ts_ns is not None else time.monotonic_ns()

    def is_hid_idle(self, now_ns: int | None = None) -> bool:
        """Return True iff no HID event arrived within `hid_idle_threshold_ms` (33-67 ms gate)."""
        if self._last_hid_event_ns is None:
            return True
        cur = int(now_ns) if now_ns is not None else time.monotonic_ns()
        return (cur - self._last_hid_event_ns) >= self.hid_idle_threshold_ns

    def should_send_keepalive(self, now_ns: int | None = None, force: bool = False) -> bool:
        """Gate L2CAP_ECHO_REQ (0x08) strictly on HID idleness and keepalive cadence."""
        if not self.enable_l2cap_keepalive:
            return False
        cur = int(now_ns) if now_ns is not None else time.monotonic_ns()
        if not self.is_hid_idle(cur):
            return False
        interval_ns = int(1e9 / max(1.0, self.keepalive_hz))
        return bool(force or (cur - self._last_keepalive_ns) >= interval_ns)

    def _discover_mac_and_handle(self) -> tuple[str, int | None]:
        """Resolve ACL handle for configured MAC or discover connected 045E:02E0 HID peer."""
        hci_flag = f"hci{self._dev_id}"
        try:
            out = subprocess.check_output(["hcitool", "-i", hci_flag, "con"], text=True, timeout=2.0)
        except (OSError, subprocess.SubprocessError):
            out = subprocess.check_output(["hcitool", "con"], text=True, timeout=2.0)

        handle = parse_hcitool_con_output(out, self.device_mac)
        if handle is not None:
            return self.device_mac, handle

        try:
            bt_out = subprocess.check_output(
                ["bluetoothctl", "devices", "Connected"], text=True, timeout=2.0
            )
            for line in bt_out.splitlines():
                parts = line.split(maxsplit=2)
                if len(parts) >= 2 and _MAC_RE.match(parts[1]):
                    candidate_mac = normalize_bt_mac(parts[1])
                    label = parts[2].lower() if len(parts) > 2 else ""
                    if any(tok in label for tok in ("xbox", "ipega", "9023", "gamepad")):
                        cand_handle = parse_hcitool_con_output(out, candidate_mac)
                        if cand_handle is not None:
                            return candidate_mac, cand_handle
        except (OSError, subprocess.SubprocessError):
            pass

        raise RuntimeError(
            f"Controller {self.device_mac} (or fallback 045E:02E0) has no active BR/EDR ACL link on {hci_flag}. "
            "Pair in R1+Home mode (boot with bluetooth.disable_ertm=1 if unstable)."
        )

    def open(self) -> None:
        if platform.system() != "Linux":
            raise PlatformNotSupportedError(
                "BlueZHCIRSSIAdapter is strictly reserved for Linux (Debian) live capture; "
                "use SyntheticRSSIAdapter on Windows."
            )

        if self.hci_device.lower() == "auto":
            self._dev_id = resolve_hci_dev_id(self.host_bt_mac)
        elif self.hci_device.startswith("hci") and self.hci_device[3:].isdigit():
            self._dev_id = int(self.hci_device[3:])
        else:
            self._dev_id = resolve_hci_dev_id(self.host_bt_mac)

        self.device_mac, self._acl_handle = self._discover_mac_and_handle()

        try:
            btproto_hci = getattr(socket, "BTPROTO_HCI")
            sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_RAW, btproto_hci)
            bind_hci_raw_socket(sock, self._dev_id, HCI_CHANNEL_RAW)
            sock.settimeout(0.25)
            hci_filter = struct.pack("<IIII", 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
            sock.setsockopt(socket.SOL_HCI if hasattr(socket, "SOL_HCI") else 0, 2, hci_filter)
            self._hci_sock = sock
            self._use_subprocess_fallback = False
        except (OSError, AttributeError):
            self._hci_sock = None
            self._use_subprocess_fallback = True

        if self.enable_l2cap_keepalive:
            self._try_open_l2cap_keepalive()

        self._stale_detector.reset()
        self._opened = True

    def _try_open_l2cap_keepalive(self) -> None:
        try:
            btproto_l2cap = getattr(socket, "BTPROTO_L2CAP")
            l2sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_SEQPACKET, btproto_l2cap)
            l2sock.settimeout(0.05)
            # Connect to L2CAP signaling/SDP only; never probe HID Control PSM 0x11
            l2sock.connect((self.device_mac, 1))
            self._l2cap_sock = l2sock
        except (OSError, AttributeError):
            self._l2cap_sock = None

    def _send_keepalive_if_due(self, force: bool = False) -> None:
        now_ns = time.monotonic_ns()
        if not self.should_send_keepalive(now_ns=now_ns, force=force):
            return
        self._last_keepalive_ns = now_ns

        if self._l2cap_sock is not None:
            try:
                t0 = time.perf_counter_ns()
                self._l2cap_sock.send(build_l2cap_echo_request(self._echo_ident))
                self._echo_ident = (self._echo_ident % 254) + 1
                try:
                    rsp = self._l2cap_sock.recv(64)
                    if rsp:
                        self._last_l2cap_rtt_ms = (time.perf_counter_ns() - t0) / 1e6
                except OSError:
                    pass
                return
            except OSError:
                pass

        try:
            t0 = time.perf_counter_ns()
            res = subprocess.run(
                ["l2ping", "-i", f"hci{self._dev_id}", "-c", "1", "-s", "8", "-t", "1", self.device_mac],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=0.3,
                check=False,
            )
            if res.returncode == 0:
                self._last_l2cap_rtt_ms = (time.perf_counter_ns() - t0) / 1e6
        except (OSError, subprocess.SubprocessError):
            pass

    def close(self) -> None:
        if self._hci_sock is not None:
            self._hci_sock.close()
            self._hci_sock = None
        if self._l2cap_sock is not None:
            self._l2cap_sock.close()
            self._l2cap_sock = None
        self._opened = False

    def _query_hci_opcode(self, cmd_bytes: bytes, parser_fn) -> tuple[int, int, int] | None:
        if self._hci_sock is None or self._acl_handle is None:
            return None
        try:
            self._hci_sock.send(cmd_bytes)
            deadline = time.monotonic() + 0.15
            while time.monotonic() < deadline:
                pkt = self._hci_sock.recv(260)
                if len(pkt) >= 9 and (
                    pkt[0] == HCI_EVT_CMD_COMPLETE
                    or (pkt[0] == HCI_PKT_EVENT and pkt[1] == HCI_EVT_CMD_COMPLETE)
                ):
                    try:
                        status, handle, val = parser_fn(pkt)
                    except ValueError:
                        continue
                    if handle == self._acl_handle and status == 0:
                        return status, handle, val
        except (OSError, TimeoutError):
            return None
        return None

    def _read_rssi_via_hci_socket(self) -> float:
        assert self._hci_sock is not None and self._acl_handle is not None
        res = self._query_hci_opcode(
            build_hci_read_rssi_command(self._acl_handle),
            parse_hci_read_rssi_complete_event,
        )
        if res is None:
            raise TimeoutError("Timed out waiting for HCI_Read_RSSI Command Complete event.")
        return float(res[2])

    def _read_rssi_via_hcitool(self) -> float:
        out = subprocess.check_output(
            ["hcitool", "-i", f"hci{self._dev_id}", "rssi", self.device_mac],
            text=True,
            timeout=1.0,
        )
        return parse_hcitool_rssi_output(out)

    def read_frame(self) -> RSSIFrame | None:
        if not self._opened:
            raise RuntimeError("BlueZHCIRSSIAdapter must be opened before read_frame().")

        period_ns = int(1e9 / max(1.0, self.poll_hz))
        now_ns = time.monotonic_ns()
        if self._last_poll_ns and (now_ns - self._last_poll_ns) < period_ns:
            time.sleep((period_ns - (now_ns - self._last_poll_ns)) / 1e9)

        self._send_keepalive_if_due(force=False)

        if self._hci_sock is not None and not self._use_subprocess_fallback:
            try:
                rssi = self._read_rssi_via_hci_socket()
            except (OSError, TimeoutError):
                rssi = self._read_rssi_via_hcitool()
        else:
            rssi = self._read_rssi_via_hcitool()

        tx_power: float | None = None
        link_quality: int | None = None
        if self._hci_sock is not None and self._acl_handle is not None and not self._use_subprocess_fallback:
            txp_res = self._query_hci_opcode(
                build_hci_read_tx_power_command(self._acl_handle, power_type=0),
                parse_hci_read_tx_power_complete_event,
            )
            if txp_res is not None:
                tx_power = float(txp_res[2])
            lq_res = self._query_hci_opcode(
                build_hci_get_link_quality_command(self._acl_handle),
                parse_hci_get_link_quality_complete_event,
            )
            if lq_res is not None:
                link_quality = int(lq_res[2])

        ts_ns = time.monotonic_ns()
        self._last_poll_ns = ts_ns

        grpr_clamped = abs(rssi) < 1e-6
        if self._stale_detector.observe(rssi):
            self._send_keepalive_if_due(force=True)

        return RSSIFrame(
            ts_ns=ts_ns,
            device_mac=self.device_mac,
            rssi_dbm=rssi,
            tx_power_level=tx_power,
            link_quality=link_quality,
            l2cap_rtt_ms=self._last_l2cap_rtt_ms,
            grpr_clamped=grpr_clamped,
        )
