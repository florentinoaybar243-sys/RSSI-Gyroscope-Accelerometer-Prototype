#ifndef DUALRF_TELEMETRY_H
#define DUALRF_TELEMETRY_H

#include <stdint.h>

#define DUALRF_TELEMETRY_MAGIC   0x44524632u /* 'DRF2' little-endian */
#define DUALRF_TELEMETRY_VERSION 2u

#define DUALRF_DEVICE_GAMEPAD    0u
#define DUALRF_DEVICE_MOUSE      1u

#define DUALRF_FLAG_GATE_ACTIVE    (1u << 0)
#define DUALRF_FLAG_GRPR_CLAMPED   (1u << 1)
#define DUALRF_FLAG_RAW_WAVES_ONLY (1u << 2)
#define DUALRF_FLAG_BLE_ADV_MODE   (1u << 3)

#pragma pack(push, 1)
typedef struct DualRFTelemetryPacket {
    uint32_t magic;              /* 0..3:   0x44524632 */
    uint16_t version;            /* 4..5:   2 */
    uint16_t device_type;        /* 6..7:   0=gamepad, 1=mouse */
    uint64_t ts_ns;              /* 8..15:  host monotonic timestamp (ns) */
    uint32_t seq;                /* 16..19: packet sequence counter */
    float    rssi_val;           /* 20..23: live RSSI (dBm) */
    float    axes[4];            /* 24..39: inferred [lx, ly, rx, ry] */
    float    gt_axes[4];         /* 40..55: ground-truth [lx, ly, rx, ry] */
    float    virtual_gyro[3];    /* 56..67: [gx, gy, gz] */
    float    virtual_accel[3];   /* 68..79: [ax, ay, az] */
    float    activity_gate_prob; /* 80..83: [0.0, 1.0] */
    int32_t  gesture_id;         /* 84..87: discrete gesture index */
    float    latency_ms;         /* 88..91: pipeline latency (ms) */
    int8_t   tx_power_dbm;       /* 92:     BT TX power (dBm) */
    uint8_t  flags;              /* 93:     status bitmask */
    uint16_t buttons;            /* 94..95: lower 16 bits of HID buttons */
    float    csi_mag[64];        /* 96..351: 64-bin CSI magnitude / delta energy */
    float    csi_phase[64];      /* 352..607: 64-bin CSI phase / normalized RSSI wave */
} DualRFTelemetryPacket;
#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(DualRFTelemetryPacket) == 608, "DualRFTelemetryPacket must be exactly 608 bytes");
#else
_Static_assert(sizeof(DualRFTelemetryPacket) == 608, "DualRFTelemetryPacket must be exactly 608 bytes");
#endif

#endif /* DUALRF_TELEMETRY_H */
