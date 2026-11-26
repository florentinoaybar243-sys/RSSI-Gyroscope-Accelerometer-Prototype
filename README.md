# DualRF-Joystick-Pose

Heterogeneous Dual-Link Multi-Modal RF Sensing fusing device-bound **Bluetooth Classic BR/EDR RSSI** with subcarrier-level **5 GHz Wi-Fi CSI** to infer controller kinematics and drive a virtual HID gamepad.

## Architectural Invariants

1. **Distinct Asynchronous Modalities**: Bluetooth Classic RSSI (`~20 Hz`) and 5 GHz Wi-Fi CSI (`100–500 Hz`) are physically distinct, asynchronous modalities. CSI phase or subcarriers are never derived mathematically from scalar RSSI.
2. **Complementary Modality Roles**:
   - **Stream A (BT Classic RSSI)**: Controller-specific attribution (`83:34:03:14:2A:09`), macro proximity, and an **activity gate** (`activity_gate_prob`).
   - **Stream B (5 GHz Wi-Fi CSI)**: Fine-grained 2x2 MIMO multipath kinematics and trajectory features.
3. **OS-Agnostic Core**: Signal processing (`src/dsp/`), PyTorch fusion (`src/models/`), and virtual gamepad postprocessing (`src/emulation/`) run natively on Windows using synthetic streams for Phase 1. Live RF capture (`BlueZHCIRSSIAdapter`, `FeitCSIBinaryAdapter`, `EvdevGamepadAdapter`) is strictly reserved for Linux (Debian Live USB).

## Hardware & Quirks Profile

- **Controller**: iPega PG-9023 (`R1 + Home` Xbox One S BR/EDR HID emulation, VID `0x045E` / PID `0x02E0`, MAC `83:34:03:14:2A:09`, no internal IMU).
  - Non-IEEE MAC (`0x83` multicast + locally administered bits set) accepted without strict OUI validation.
  - Dynamic `ioctl absinfo` normalization (`min`, `max`, `flat`) in `EvdevGamepadAdapter`.
  - BT Classic Sniff Mode stale-RSSI detection + optional L2CAP echo keep-alive poll (`10–20 Hz`) in `BlueZHCIRSSIAdapter`.
- **Host Wi-Fi / BT**: Intel Wi-Fi 6E AX211 (`8086:51F0`, CNVio2, 2x2 MIMO) + Intel Wireless Bluetooth (`8087:0033`).
  - Wi-Fi CSI locked strictly to **5 GHz (80/160 MHz)**; 2.4 GHz (BT Classic contention) and 6 GHz (AX211 CSI driver failure) are rejected.

## Phase 1 Quickstart (Windows)

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts\run_synthetic_benchmark.py
```

## Phase 2 & 3 (Debian Live USB Capture -> Training -> Real-Time Inference)

Boot Debian Live USB (`kernel < 6.17`, Secure Boot disabled or MOK disabled, kernel parameter `bluetooth.disable_ertm=1`), install `feitcsi-iwlwifi`, `feitcsi`, `bluez`, and run:

```bash
python3 scripts/live_capture_debian.py --session-dir sessions/live_01 --duration-sec 600
python3 scripts/train_offline.py --sessions sessions/live_01 --checkpoint artifacts/dualrf_fused.pt
python3 scripts/run_realtime_inference.py --checkpoint artifacts/dualrf_fused.pt --mode live --backend uinput
```
