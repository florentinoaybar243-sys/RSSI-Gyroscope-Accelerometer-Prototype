"""Phase 2 Debian Live USB synchronized recorder with stall watchdog & rotating chunked writer."""

from __future__ import annotations

import argparse
import platform
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.acquisition.bluez_rssi import (
    BlueZHCIRSSIAdapter,
    DEFAULT_HOST_BT_MAC,
    normalize_bt_mac,
    resolve_hci_dev_id,
)
from src.acquisition.feitcsi_parser import (
    FEITCSI_UDP_PORT_DEFAULT,
    FTM_CLOCK_HZ_DEFAULT,
    FeitCSIBinaryAdapter,
    FeitCSIUDPAdapter,
)
from src.acquisition.hid_logger import EvdevGamepadAdapter
from src.acquisition.schemas import CSIFrame, HIDFrame, RSSIFrame
from src.acquisition.session_store import save_session_bundle
from src.config import load_config, validate_wifi_band

_AUDIO_PROFILE_MARKERS = (
    "0000110a",
    "0000110b",
    "0000110c",
    "0000110e",
    "0000111e",
    "00001108",
    "audio sink",
    "audio source",
    "a2dp",
    "handsfree",
    "headset",
    "earbud",
    "airpod",
)
_BT_MAC_RE = re.compile(r"([0-9A-Fa-f]{2}(?::[0-9A-Fa-f]{2}){5})")


@dataclass
class StallWatchdog:
    """Monitors zero-packet CSI/RF stalls (e.g. iwlwifi Microcode SW error / CNVi PLDR reset)."""

    timeout_sec: float = 3.0
    _last_packet_ns: int = field(default_factory=time.monotonic_ns)

    def pet(self, now_ns: int | None = None) -> None:
        self._last_packet_ns = int(now_ns) if now_ns is not None else time.monotonic_ns()

    def is_stalled(self, now_ns: int | None = None) -> bool:
        cur = int(now_ns) if now_ns is not None else time.monotonic_ns()
        return (cur - self._last_packet_ns) >= int(round(self.timeout_sec * 1e9))


class RotatingChunkedSessionWriter:
    """Rotates synchronized session bundles into clean numbered chunks on schedule or stall reset."""

    def __init__(
        self,
        base_dir: str | Path,
        metadata: dict | None = None,
        csi_format: str = "npz",
        chunk_duration_sec: float = 60.0,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = dict(metadata or {})
        self.csi_format = csi_format
        self.chunk_duration_ns = int(round(float(chunk_duration_sec) * 1e9))

        self.rssi_buf: list[RSSIFrame] = []
        self.csi_buf: list[CSIFrame] = []
        self.hid_buf: list[HIDFrame] = []
        self._chunk_index: int = 0
        self._chunk_start_ns: int = time.monotonic_ns()
        self.saved_chunks: list[Path] = []
        self._lock = threading.Lock()

    def add_rssi(self, frame: RSSIFrame) -> None:
        with self._lock:
            self.rssi_buf.append(frame)

    def add_csi(self, frame: CSIFrame) -> None:
        with self._lock:
            self.csi_buf.append(frame)

    def add_hid(self, frame: HIDFrame) -> None:
        with self._lock:
            self.hid_buf.append(frame)

    def should_rotate(self, now_ns: int | None = None) -> bool:
        cur = int(now_ns) if now_ns is not None else time.monotonic_ns()
        return (cur - self._chunk_start_ns) >= self.chunk_duration_ns

    def flush_chunk(self, reason: str = "scheduled") -> Path | None:
        with self._lock:
            if not self.rssi_buf and not self.csi_buf and not self.hid_buf:
                self._chunk_start_ns = time.monotonic_ns()
                return None
            chunk_dir = self.base_dir / f"chunk_{self._chunk_index:04d}"
            meta = dict(self.metadata)
            meta["chunk_index"] = self._chunk_index
            meta["flush_reason"] = reason
            saved = save_session_bundle(
                chunk_dir,
                rssi_frames=self.rssi_buf,
                csi_frames=self.csi_buf,
                hid_frames=self.hid_buf,
                metadata=meta,
                csi_format=self.csi_format,
            )
            self.saved_chunks.append(saved)
            self._chunk_index += 1
            self.rssi_buf.clear()
            self.csi_buf.clear()
            self.hid_buf.clear()
            self._chunk_start_ns = time.monotonic_ns()
            return saved


def detect_active_bt_audio_devices(
    controller_mac: str,
    hci_device: str = "hci0",
) -> list[str]:
    """Detect non-controller BR/EDR audio peers (e.g. A2DP earbuds) actively connected to HCI."""
    target_mac = normalize_bt_mac(controller_mac)
    connected_peers: dict[str, str] = {}

    try:
        bt_out = subprocess.check_output(
            ["bluetoothctl", "devices", "Connected"], text=True, timeout=2.0
        )
        for line in bt_out.splitlines():
            match = _BT_MAC_RE.search(line)
            if not match:
                continue
            mac = normalize_bt_mac(match.group(1))
            if mac == target_mac:
                continue
            name = line[match.end() :].strip() or mac
            connected_peers[mac] = name
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        con_out = subprocess.check_output(
            ["hcitool", "-i", hci_device, "con"], text=True, timeout=2.0
        )
        for line in con_out.splitlines():
            match = _BT_MAC_RE.search(line)
            if not match:
                continue
            mac = normalize_bt_mac(match.group(1))
            if mac != target_mac and mac not in connected_peers:
                connected_peers[mac] = mac
    except (OSError, subprocess.SubprocessError):
        pass

    audio_warnings: list[str] = []
    for mac, label in connected_peers.items():
        info_txt = label.lower()
        try:
            dev_info = subprocess.check_output(
                ["bluetoothctl", "info", mac], text=True, timeout=2.0
            )
            info_txt = f"{info_txt}\n{dev_info.lower()}"
        except (OSError, subprocess.SubprocessError):
            pass

        if any(marker in info_txt for marker in _AUDIO_PROFILE_MARKERS):
            audio_warnings.append(f"{label} ({mac})")
    return audio_warnings


def inspect_linux_tuning_paths(
    iwlwifi_params_dir: Path = Path("/sys/module/iwlwifi/parameters"),
    usb_devices_dir: Path = Path("/sys/bus/usb/devices"),
    xpadneo_module_dir: Path = Path("/sys/module/hid_xpadneo"),
    bt_input_conf: Path = Path("/etc/bluetooth/input.conf"),
    rmem_max_path: Path = Path("/proc/sys/net/core/rmem_max"),
) -> list[str]:
    """Check Debian kernel/module/sysctl tuning required for stable AX211 CSI + 8087:0033 BT capture."""
    warnings: list[str] = []

    if iwlwifi_params_dir.exists():
        expected = {
            "power_scheme": ("1", "iwlwifi.power_scheme=1"),
            "power_save": ("N", "iwlwifi.power_save=0"),
            "bt_coex_active": ("Y", "iwlwifi.bt_coex_active=1"),
        }
        for param, (want, hint) in expected.items():
            pfile = iwlwifi_params_dir / param
            if pfile.exists():
                val = pfile.read_text(encoding="utf-8").strip().upper()
                if val != want and not (want == "N" and val == "0") and not (want == "Y" and val == "1"):
                    warnings.append(f"iwlwifi parameter {param}={val!r}; recommend {hint} to avoid CNVi resets.")

    if usb_devices_dir.exists():
        for dev_dir in usb_devices_dir.iterdir():
            vid_file = dev_dir / "idVendor"
            pid_file = dev_dir / "idProduct"
            if vid_file.exists() and pid_file.exists():
                try:
                    vid = vid_file.read_text(encoding="utf-8").strip().lower()
                    pid = pid_file.read_text(encoding="utf-8").strip().lower()
                    if vid == "8087" and pid == "0033":
                        autosuspend = (dev_dir / "power" / "autosuspend").read_text(encoding="utf-8").strip()
                        if autosuspend != "-1":
                            warnings.append(
                                f"Intel BT 8087:0033 ({dev_dir.name}) power/autosuspend={autosuspend}; "
                                "set -1 (usbcore.autosuspend=-1 or power/control=on) to prevent BT dropouts."
                            )
                except OSError:
                    pass

    if xpadneo_module_dir.exists():
        warnings.append(
            "hid_xpadneo module is loaded; stick to stock hid-generic for iPega PG-9023 (045E:02E0)."
        )

    if bt_input_conf.exists():
        try:
            conf_txt = bt_input_conf.read_text(encoding="utf-8")
            if re.search(r"^\s*UserspaceHID\s*=\s*true\b", conf_txt, re.IGNORECASE | re.MULTILINE):
                warnings.append(
                    "UserspaceHID=true in /etc/bluetooth/input.conf; set UserspaceHID=false if 15s HID freezes occur."
                )
        except OSError:
            pass

    if rmem_max_path.exists():
        try:
            rmem_max = int(rmem_max_path.read_text(encoding="utf-8").strip())
            if rmem_max < 16777216:
                warnings.append(
                    f"net.core.rmem_max={rmem_max} < 16777216; run `sudo sysctl -w net.core.rmem_max=16777216` for FeitCSI UDP SO_RCVBUF."
                )
        except (OSError, ValueError):
            pass

    return warnings


def check_debian_capture_preflight(cfg: dict) -> list[str]:
    """Verify kernel, Secure Boot MOK, disable_ertm, BR/EDR audio contention, Linux tuning, and 5 GHz band."""
    warnings: list[str] = []
    if platform.system() != "Linux":
        raise RuntimeError("live_capture_debian.py must be executed on Linux (Debian Live USB).")

    band = cfg["hardware"]["band_policy"]
    validate_wifi_band(
        center_freq_mhz=float(band.get("center_freq_mhz", 5180.0)),
        bandwidth_mhz=int(band.get("bandwidth_mhz", 80)),
        strict_bandwidth=True,
    )

    rel = platform.release()
    try:
        parts = rel.split(".")
        major, minor = int(parts[0]), int(parts[1])
        if (major, minor) >= (6, 17):
            warnings.append(
                f"Kernel {rel} >= 6.17 detected: known 8086:51F0 AX211 iwlwifi firmware reset loops possible."
            )
    except Exception:
        pass

    ertm_path = Path("/sys/module/bluetooth/parameters/disable_ertm")
    if ertm_path.exists():
        val = ertm_path.read_text(encoding="utf-8").strip().upper()
        if val not in ("Y", "1"):
            warnings.append(
                "bluetooth.disable_ertm is not enabled; iPega PG-9023 (045E:02E0) BR/EDR HID may disconnect."
            )

    try:
        sb = subprocess.check_output(["mokutil", "--sb-state"], text=True, timeout=1.5)
        if "SecureBoot enabled" in sb:
            warnings.append(
                "Secure Boot enabled: out-of-tree feitcsi-iwlwifi requires MOK enrollment or validation disabled."
            )
    except (OSError, subprocess.SubprocessError):
        pass

    ctrl_cfg = cfg["hardware"]["controller"]
    linux_cfg = cfg["acquisition"]["linux"]
    ctrl_mac = ctrl_cfg.get("controller_bt_mac") or ctrl_cfg["bluetooth_mac"]
    host_mac = cfg["hardware"].get("host_bt_radio", {}).get("host_bt_mac", DEFAULT_HOST_BT_MAC)
    hci_cfg = str(linux_cfg.get("hci_device", "auto"))
    hci_dev = f"hci{resolve_hci_dev_id(host_mac)}" if hci_cfg == "auto" else hci_cfg

    audio_peers = detect_active_bt_audio_devices(controller_mac=ctrl_mac, hci_device=hci_dev)
    if audio_peers:
        warnings.append(
            f"Active BR/EDR audio device(s) on {hci_dev} ({', '.join(audio_peers)}) share "
            "ACL/RF airtime with controller RSSI polling; disconnect A2DP earbuds during capture."
        )

    warnings.extend(inspect_linux_tuning_paths())
    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Record synchronized BT RSSI, 5 GHz CSI, and HID labels on Debian.")
    parser.add_argument("--config", type=str, default="config/debian_capture.yaml")
    parser.add_argument("--session-dir", type=str, required=True)
    parser.add_argument("--duration-sec", type=float, default=600.0)
    parser.add_argument("--csi-file", type=str, default=None, help="Override FeitCSI binary file/FIFO path.")
    parser.add_argument("--udp-port", type=int, default=None, help="FeitCSI UDP socket port (default 8008).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    warnings = check_debian_capture_preflight(cfg)
    for w in warnings:
        print(f"[PREFLIGHT WARNING] {w}", file=sys.stderr)

    linux_cfg = cfg["acquisition"]["linux"]
    feit_cfg = cfg.get("feitcsi", {})
    band_cfg = cfg["hardware"]["band_policy"]
    ctrl_cfg = cfg["hardware"]["controller"]
    ctrl_mac = ctrl_cfg.get("controller_bt_mac") or ctrl_cfg["bluetooth_mac"]
    host_mac = cfg["hardware"].get("host_bt_radio", {}).get("host_bt_mac", DEFAULT_HOST_BT_MAC)

    def _make_rssi_adapter() -> BlueZHCIRSSIAdapter:
        return BlueZHCIRSSIAdapter(
            device_mac=ctrl_mac,
            host_bt_mac=host_mac,
            hci_device=str(linux_cfg.get("hci_device", "auto")),
            poll_hz=float(linux_cfg.get("rssi_poll_hz", 20.0)),
            vid=int(ctrl_cfg["usb_vid"]),
            pid=int(ctrl_cfg["usb_pid"]),
            stale_run_threshold=int(cfg["acquisition"]["rssi"]["stale_run_threshold"]),
            enable_l2cap_keepalive=bool(cfg["acquisition"]["rssi"]["enable_l2cap_keepalive"]),
            keepalive_hz=float(cfg["acquisition"]["rssi"]["keepalive_hz"]),
            hid_idle_threshold_ms=float(cfg["acquisition"]["rssi"].get("hid_idle_threshold_ms", 45.0)),
        )

    def _make_csi_adapter():
        if args.csi_file is not None:
            return FeitCSIBinaryAdapter(
                source_path=args.csi_file,
                center_freq_mhz=float(band_cfg.get("center_freq_mhz", 5180.0)),
                bandwidth_mhz=int(band_cfg.get("bandwidth_mhz", 80)),
                clock_mode="host_monotonic",
                ftm_clock_hz=float(cfg["acquisition"]["csi"].get("ftm_clock_hz", FTM_CLOCK_HZ_DEFAULT)),
            )
        udp_port = args.udp_port or int(feit_cfg.get("udp_port", FEITCSI_UDP_PORT_DEFAULT))
        return FeitCSIUDPAdapter(
            host=str(feit_cfg.get("udp_host", "127.0.0.1")),
            port=udp_port,
            fmt=str(feit_cfg.get("format", "VHT")),
            channel_width=int(feit_cfg.get("channel_width", band_cfg.get("bandwidth_mhz", 80))),
            center_freq_mhz=float(band_cfg.get("center_freq_mhz", 5180.0)),
            rcvbuf_bytes=int(feit_cfg.get("udp_rcvbuf_bytes", 8 * 1024 * 1024)),
            clock_mode="host_monotonic",
            ftm_clock_hz=float(cfg["acquisition"]["csi"].get("ftm_clock_hz", FTM_CLOCK_HZ_DEFAULT)),
        )

    writer = RotatingChunkedSessionWriter(
        args.session_dir,
        metadata={
            "platform": platform.platform(),
            "kernel": platform.release(),
            "controller_bt_mac": ctrl_mac,
            "host_bt_mac": host_mac,
            "enable_ftm": bool(feit_cfg.get("enable_ftm", False)),
            "center_freq_mhz": band_cfg.get("center_freq_mhz", 5180.0),
            "bandwidth_mhz": band_cfg.get("bandwidth_mhz", 80),
        },
        csi_format=cfg["acquisition"]["storage"]["csi_format"],
        chunk_duration_sec=float(linux_cfg.get("chunk_duration_sec", 60.0)),
    )

    watchdog = StallWatchdog(timeout_sec=float(linux_cfg.get("stall_watchdog_sec", 3.0)))
    stop_event = threading.Event()
    recovery_event = threading.Event()
    rssi_adapter = _make_rssi_adapter()
    csi_adapter = _make_csi_adapter()
    hid_adapter = EvdevGamepadAdapter(vid=int(ctrl_cfg["usb_vid"]), pid=int(ctrl_cfg["usb_pid"]))

    def _run_rssi() -> None:
        while not stop_event.is_set():
            try:
                with rssi_adapter:
                    while not stop_event.is_set() and not recovery_event.is_set():
                        frame = rssi_adapter.read_frame()
                        if frame is not None:
                            writer.add_rssi(frame)
            except Exception as exc:
                print(f"[RSSI RECOVERY] {exc}", file=sys.stderr)
                time.sleep(0.5)

    def _run_csi() -> None:
        while not stop_event.is_set():
            try:
                with csi_adapter:
                    watchdog.pet()
                    while not stop_event.is_set() and not recovery_event.is_set():
                        frame = csi_adapter.read_frame()
                        if frame is not None:
                            watchdog.pet()
                            writer.add_csi(frame)
            except Exception as exc:
                print(f"[CSI RECOVERY] {exc}", file=sys.stderr)
                time.sleep(0.5)

    def _run_hid() -> None:
        while not stop_event.is_set():
            try:
                with hid_adapter:
                    while not stop_event.is_set() and not recovery_event.is_set():
                        frame = hid_adapter.read_frame()
                        if frame is not None:
                            rssi_adapter.notify_hid_activity(frame.ts_ns)
                            writer.add_hid(frame)
            except Exception as exc:
                print(f"[HID RECOVERY] {exc}", file=sys.stderr)
                time.sleep(0.5)

    threads = [
        threading.Thread(target=_run_rssi, daemon=True),
        threading.Thread(target=_run_csi, daemon=True),
        threading.Thread(target=_run_hid, daemon=True),
    ]
    print(f"Starting synchronized chunked live capture for {args.duration_sec:.1f}s -> {args.session_dir}")
    for th in threads:
        th.start()

    t_end = time.monotonic() + args.duration_sec
    try:
        while time.monotonic() < t_end:
            time.sleep(0.25)
            if watchdog.is_stalled():
                print("[WATCHDOG] 3s CSI stall detected (possible iwlwifi/CNVi PLDR reset); rotating chunk...", file=sys.stderr)
                writer.flush_chunk(reason="stall_recovery")
                recovery_event.set()
                time.sleep(0.5)
                recovery_event.clear()
                watchdog.pet()
            elif writer.should_rotate():
                writer.flush_chunk(reason="scheduled")
    except KeyboardInterrupt:
        print("\nCapture interrupted by user; flushing active chunk...")
    finally:
        stop_event.set()
        for th in threads:
            th.join(timeout=2.0)
        writer.flush_chunk(reason="shutdown")

    print(f"Saved {len(writer.saved_chunks)} chunk(s) under {args.session_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
