"""Unit tests for synthetic adapters, GRPR telemetry, dynamic dev_id, watchdog, and quirks."""

from __future__ import annotations

import platform
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.acquisition.bluez_rssi import (
    BlueZHCIRSSIAdapter,
    HCI_EVT_CMD_COMPLETE,
    HCI_OPCODE_GET_LINK_QUALITY,
    HCI_OPCODE_READ_RSSI,
    HCI_OPCODE_READ_TX_POWER,
    HCI_PKT_EVENT,
    L2CAP_CODE_ECHO_RSP,
    StaleRSSIDetector,
    bind_hci_raw_socket,
    build_hci_get_link_quality_command,
    build_hci_read_rssi_command,
    build_hci_read_tx_power_command,
    build_l2cap_echo_request,
    normalize_bt_mac,
    parse_hci_get_link_quality_complete_event,
    parse_hci_read_rssi_complete_event,
    parse_hci_read_tx_power_complete_event,
    parse_hcitool_con_output,
    parse_hcitool_rssi_output,
    parse_l2cap_echo_response,
    resolve_hci_dev_id,
)
from src.acquisition.hid_logger import (
    EvdevGamepadAdapter,
    matches_evdev_gamepad,
    normalize_abs_axis,
    normalize_trigger,
)
from src.acquisition.interfaces import PlatformNotSupportedError
from src.acquisition.schemas import RSSIFrame, dataframe_to_rssi_frames, rssi_frames_to_dataframe
from src.acquisition.session_store import load_session_bundle, save_session_bundle
from src.acquisition.synthetic_streams import generate_synthetic_session
from src.config import DEFAULT_CONTROLLER_MAC


def test_synthetic_session_correlation_and_decoupling(tmp_path: Path) -> None:
    rssi, csi, hid = generate_synthetic_session(
        duration_sec=20.0,
        baseline_sec=5.0,
        seed=42,
        rssi_hz=20.0,
        csi_hz=120.0,
        hid_hz=60.0,
        num_subcarriers=56,
        include_ambient_noise=True,
    )
    assert len(rssi) > 300
    assert len(csi) > 2000
    assert len(hid) > 1000

    assert np.all(np.diff([f.ts_ns for f in rssi]) > 0)
    assert np.all(np.diff([f.ts_ns for f in csi]) > 0)
    assert np.all(np.diff([f.ts_ns for f in hid]) > 0)

    assert rssi[0].device_mac == DEFAULT_CONTROLLER_MAC
    assert csi[0].csi_complex.shape == (2, 2, 56)
    assert csi[0].csi_complex.dtype == np.complex64

    save_dir = save_session_bundle(tmp_path / "sess_01", rssi, csi, hid, metadata={"test": True})
    loaded = load_session_bundle(save_dir)
    assert len(loaded.rssi_frames) == len(rssi)
    assert len(loaded.csi_frames) == len(csi)
    assert len(loaded.hid_frames) == len(hid)
    np.testing.assert_allclose(loaded.rssi_frames[5].rssi_dbm, rssi[5].rssi_dbm)
    np.testing.assert_array_equal(loaded.csi_frames[5].csi_complex, csi[5].csi_complex)
    assert loaded.hid_frames[5].gesture_label == hid[5].gesture_label


def test_rssi_extended_grpr_schema_and_legacy_compat() -> None:
    frames = [
        RSSIFrame(
            ts_ns=1000,
            device_mac="83:34:03:14:2a:09",
            rssi_dbm=0.0,
            tx_power_level=4.0,
            link_quality=255,
            l2cap_rtt_ms=6.5,
        ),
        RSSIFrame(
            ts_ns=2000,
            device_mac="83:34:03:14:2a:09",
            rssi_dbm=-58.0,
        ),
    ]
    assert frames[0].grpr_clamped is True
    assert frames[1].grpr_clamped is False

    df = rssi_frames_to_dataframe(frames)
    restored = dataframe_to_rssi_frames(df)
    assert restored[0].grpr_clamped is True
    assert restored[0].tx_power_level == pytest.approx(4.0)
    assert restored[0].link_quality == 255
    assert restored[0].l2cap_rtt_ms == pytest.approx(6.5)
    assert restored[1].tx_power_level is None

    # Legacy 3-column compatibility
    legacy_df = df[["ts_ns", "device_mac", "rssi_dbm"]]
    legacy_restored = dataframe_to_rssi_frames(legacy_df)
    assert legacy_restored[0].grpr_clamped is True
    assert legacy_restored[1].rssi_dbm == pytest.approx(-58.0)


def test_ipega_non_ieee_mac_and_hci_grpr_l2cap_packets(tmp_path: Path) -> None:
    assert normalize_bt_mac("83-34-03-14-2a-09") == "83:34:03:14:2A:09"
    assert normalize_bt_mac(DEFAULT_CONTROLLER_MAC) == "83:34:03:14:2A:09"

    with pytest.raises(ValueError):
        normalize_bt_mac("invalid-mac")

    # Dynamic dev_id lookup from sysfs matching host_bt_mac (e.g. hci2 after btusb reload)
    (tmp_path / "hci0").mkdir()
    (tmp_path / "hci0" / "address").write_text("00:11:22:33:44:55\n", encoding="utf-8")
    (tmp_path / "hci2").mkdir()
    (tmp_path / "hci2" / "address").write_text("74:13:ea:b8:51:d6\n", encoding="utf-8")
    assert resolve_hci_dev_id("74:13:ea:b8:51:d6", sysfs_root=tmp_path) == 2

    # Python <3.14 bind((dev_id,)) TypeError fallback
    bound_args: list[tuple[int, ...]] = []

    class _LegacyHCISock:
        def bind(self, addr: tuple[int, ...]) -> None:
            if len(addr) == 2:
                raise TypeError("AF_BLUETOOTH HCI socket expects 1-tuple on Python <3.14")
            bound_args.append(addr)

    bind_hci_raw_socket(_LegacyHCISock(), dev_id=2, channel=0)
    assert bound_args == [(2,)]

    assert len(build_hci_read_rssi_command(acl_handle=12)) == 6
    assert len(build_hci_read_tx_power_command(acl_handle=12)) == 7
    assert len(build_hci_get_link_quality_command(acl_handle=12)) == 6

    evt_rssi = struct.pack("<BBBBHBHb", HCI_PKT_EVENT, HCI_EVT_CMD_COMPLETE, 7, 1, HCI_OPCODE_READ_RSSI, 0, 12, -59)
    assert parse_hci_read_rssi_complete_event(evt_rssi) == (0, 12, -59)

    evt_txp = struct.pack("<BBBBHBHb", HCI_PKT_EVENT, HCI_EVT_CMD_COMPLETE, 7, 1, HCI_OPCODE_READ_TX_POWER, 0, 12, 4)
    assert parse_hci_read_tx_power_complete_event(evt_txp) == (0, 12, 4)

    evt_lq = struct.pack("<BBBBHBHB", HCI_PKT_EVENT, HCI_EVT_CMD_COMPLETE, 7, 1, HCI_OPCODE_GET_LINK_QUALITY, 0, 12, 240)
    assert parse_hci_get_link_quality_complete_event(evt_lq) == (0, 12, 240)

    req = build_l2cap_echo_request(identifier=7, payload=b"PING")
    assert req[0] == 0x08
    rsp = struct.pack("<BBH", L2CAP_CODE_ECHO_RSP, 7, 4) + b"PING"
    assert parse_l2cap_echo_response(rsp) == (7, b"PING")

    con_txt = "Connections:\n\t> ACL 83:34:03:14:2A:09 handle 42 state 1 lm MASTER\n"
    assert parse_hcitool_con_output(con_txt, DEFAULT_CONTROLLER_MAC) == 42
    assert parse_hcitool_rssi_output("RSSI return value: -61\n") == -61.0


def test_hid_idle_gated_l2cap_keepalive_and_stale_detector() -> None:
    ad = BlueZHCIRSSIAdapter(hid_idle_threshold_ms=45.0, keepalive_hz=15.0)
    t0 = 10_000_000_000
    ad.notify_hid_activity(ts_ns=t0)
    # Within 20 ms of active HID report -> keepalive suppressed
    assert ad.is_hid_idle(now_ns=t0 + 20_000_000) is False
    assert ad.should_send_keepalive(now_ns=t0 + 20_000_000, force=True) is False
    # After 50 ms of HID silence -> keepalive enabled
    assert ad.is_hid_idle(now_ns=t0 + 50_000_000) is True
    assert ad.should_send_keepalive(now_ns=t0 + 50_000_000, force=False) is True

    det = StaleRSSIDetector(stale_run_threshold=4)
    assert det.observe(0.0) is False
    assert det.observe(0.0) is False
    assert det.observe(0.0) is False
    assert det.observe(0.0) is True
    assert det.observe(-56.0) is False


def test_dynamic_absinfo_hid_normalization() -> None:
    assert normalize_abs_axis(127.5, 0, 255, flat=8) == 0.0
    assert normalize_abs_axis(132, 0, 255, flat=8) == 0.0
    assert normalize_abs_axis(255, 0, 255, flat=8) == pytest.approx(1.0)
    assert normalize_abs_axis(0, 0, 255, flat=8) == pytest.approx(-1.0)
    assert normalize_abs_axis(-127, -127, 127, flat=4, invert=True) == pytest.approx(1.0)
    assert normalize_abs_axis(127, -127, 127, flat=4, invert=True) == pytest.approx(-1.0)
    assert normalize_trigger(0, 0, 1023) == pytest.approx(0.0)
    assert normalize_trigger(1023, 0, 1023) == pytest.approx(1.0)


def test_linux_live_adapters_blocked_on_windows() -> None:
    if platform.system() == "Linux":
        pytest.skip("Platform guard check targets non-Linux hosts (Windows).")
    import scripts.live_capture_debian  # noqa: F401
    import src.acquisition  # noqa: F401

    with pytest.raises(PlatformNotSupportedError):
        BlueZHCIRSSIAdapter().open()
    with pytest.raises(PlatformNotSupportedError):
        EvdevGamepadAdapter().open()


def test_hardware_config_defaults_and_evdev_fallbacks() -> None:
    from src.config import load_config

    default_cfg = load_config("config/default.yaml")
    assert default_cfg["training"]["device"] == "cpu"
    assert default_cfg["training"]["smooth_l1_beta"] == pytest.approx(0.05)
    assert default_cfg["model"]["rssi_branch"]["input_features"] == 5

    deb_cfg = load_config("config/debian_capture.yaml")
    assert deb_cfg["hardware"]["host_bt_radio"]["host_bt_mac"] == "74:13:ea:b8:51:d6"
    assert deb_cfg["hardware"]["controller"]["controller_bt_mac"] == "83:34:03:14:2a:09"
    assert deb_cfg["feitcsi"]["enable_ftm"] is False
    assert deb_cfg["feitcsi"]["udp_port"] == 8008
    assert deb_cfg["acquisition"]["linux"]["enable_ftm"] is False

    assert matches_evdev_gamepad(0x045E, 0x02E0, "Generic HID") is True
    assert matches_evdev_gamepad(0x0000, 0x0000, "Xbox Bluetooth Gamepad") is True
    assert matches_evdev_gamepad(0x0000, 0x0000, "Xbox Wireless Controller") is True
    assert matches_evdev_gamepad(0x1234, 0x5678, "AT Translated Set 2 keyboard") is False


def test_debian_preflight_audio_tuning_and_watchdog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    from scripts.live_capture_debian import (
        RotatingChunkedSessionWriter,
        StallWatchdog,
        detect_active_bt_audio_devices,
        inspect_linux_tuning_paths,
    )

    def fake_check_output(cmd, text=True, timeout=2.0):
        del text, timeout
        if cmd[:3] == ["bluetoothctl", "devices", "Connected"]:
            return (
                "Device 83:34:03:14:2A:09 Xbox Wireless Controller\n"
                "Device AA:11:22:33:44:55 Galaxy Buds2 Pro\n"
            )
        if cmd[:2] == ["hcitool", "-i"]:
            return "Connections:\n\t> ACL 83:34:03:14:2A:09 handle 12\n\t> ACL AA:11:22:33:44:55 handle 14\n"
        if cmd[:2] == ["bluetoothctl", "info"] and cmd[2] == "AA:11:22:33:44:55":
            return "Name: Galaxy Buds2 Pro\nUUID: Audio Sink (0000110b-0000-1000-8000-00805f9b34fb)\n"
        return ""

    monkeypatch.setattr(subprocess, "check_output", fake_check_output)
    audio_peers = detect_active_bt_audio_devices(
        controller_mac="83:34:03:14:2a:09", hci_device="hci0"
    )
    assert len(audio_peers) == 1
    assert "AA:11:22:33:44:55" in audio_peers[0]

    # Simulated sysfs/procfs tuning checks
    iwl_dir = tmp_path / "iwlwifi_params"
    iwl_dir.mkdir()
    (iwl_dir / "power_scheme").write_text("2\n", encoding="utf-8")
    usb_dir = tmp_path / "usb" / "1-10"
    (usb_dir / "power").mkdir(parents=True)
    (usb_dir / "idVendor").write_text("8087\n", encoding="utf-8")
    (usb_dir / "idProduct").write_text("0033\n", encoding="utf-8")
    (usb_dir / "power" / "autosuspend").write_text("2\n", encoding="utf-8")
    xpad_dir = tmp_path / "hid_xpadneo"
    xpad_dir.mkdir()
    input_conf = tmp_path / "input.conf"
    input_conf.write_text("[General]\nUserspaceHID=true\n", encoding="utf-8")
    rmem_file = tmp_path / "rmem_max"
    rmem_file.write_text("212992\n", encoding="utf-8")

    tune_warns = inspect_linux_tuning_paths(
        iwlwifi_params_dir=iwl_dir,
        usb_devices_dir=tmp_path / "usb",
        xpadneo_module_dir=xpad_dir,
        bt_input_conf=input_conf,
        rmem_max_path=rmem_file,
    )
    assert len(tune_warns) == 5

    # 3-second stall watchdog + rotating chunk writer
    wd = StallWatchdog(timeout_sec=3.0)
    wd.pet(now_ns=1_000_000_000)
    assert wd.is_stalled(now_ns=3_500_000_000) is False
    assert wd.is_stalled(now_ns=4_100_000_000) is True

    writer = RotatingChunkedSessionWriter(tmp_path / "chunks", chunk_duration_sec=60.0)
    writer.add_rssi(RSSIFrame(ts_ns=1000, device_mac="83:34:03:14:2a:09", rssi_dbm=-58.0))
    chunk0 = writer.flush_chunk(reason="stall_recovery")
    assert chunk0 is not None and (chunk0 / "rssi.parquet").exists()
    assert len(writer.saved_chunks) == 1
