"""Signal processing layer exports."""

from src.dsp.alignment import AlignedDataset, WindowAligner
from src.dsp.csi_sanitization import (
    AntennaRoleSelector,
    CSIRatioProcessor,
    CausalStaticClutterSubtractor,
    StatefulCSIBandpassFilter,
    StatefulHampelFilter,
    SubcarrierCompressor,
    agc_rescale_csi,
    butterworth_bandpass_time,
    compute_regularized_csi_ratio,
    decompose_csi,
    delay_gate_csi_cir,
    hampel_filter_time,
    interpolate_pilot_subcarriers,
    sanitize_csi_phase,
    sanitize_csi_tensor,
)
from src.dsp.kalman import KalmanFilter1D
from src.dsp.rssi_features import (
    RSSICalibrationBaseline,
    StreamingRSSIProcessor,
    calibrate_rssi_baseline,
    extract_rssi_features,
)

__all__ = [
    "AlignedDataset",
    "AntennaRoleSelector",
    "CSIRatioProcessor",
    "CausalStaticClutterSubtractor",
    "KalmanFilter1D",
    "RSSICalibrationBaseline",
    "StatefulCSIBandpassFilter",
    "StatefulHampelFilter",
    "StreamingRSSIProcessor",
    "SubcarrierCompressor",
    "WindowAligner",
    "agc_rescale_csi",
    "butterworth_bandpass_time",
    "calibrate_rssi_baseline",
    "compute_regularized_csi_ratio",
    "decompose_csi",
    "delay_gate_csi_cir",
    "extract_rssi_features",
    "hampel_filter_time",
    "interpolate_pilot_subcarriers",
    "sanitize_csi_phase",
    "sanitize_csi_tensor",
]
