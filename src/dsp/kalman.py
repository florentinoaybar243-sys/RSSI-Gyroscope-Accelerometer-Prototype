"""1D Kalman filter for suppressing indoor multipath spikes in scalar BT Classic RSSI."""

from __future__ import annotations

import numpy as np


class KalmanFilter1D:
    """Scalar random-walk 1D Kalman filter for Bluetooth Classic RSSI smoothing."""

    def __init__(
        self,
        process_variance: float = 0.08,
        measurement_variance: float = 1.2,
        initial_estimate: float | None = None,
        initial_error_covariance: float = 1.0,
    ) -> None:
        if process_variance <= 0 or measurement_variance <= 0:
            raise ValueError("process_variance and measurement_variance must be positive.")
        self.q = float(process_variance)
        self.r = float(measurement_variance)
        self.initial_error_covariance = float(initial_error_covariance)
        self.x: float | None = float(initial_estimate) if initial_estimate is not None else None
        self.p: float = self.initial_error_covariance

    def reset(self, initial_estimate: float | None = None) -> None:
        self.x = float(initial_estimate) if initial_estimate is not None else None
        self.p = self.initial_error_covariance

    def update(self, measurement: float) -> float:
        """Process a single RSSI sample (dBm) and return the filtered estimate."""
        z = float(measurement)
        if self.x is None:
            self.x = z
            self.p = self.initial_error_covariance
            return self.x

        # Time update (predict)
        p_pred = self.p + self.q

        # Measurement update (correct)
        kalman_gain = p_pred / (p_pred + self.r)
        self.x = self.x + kalman_gain * (z - self.x)
        self.p = (1.0 - kalman_gain) * p_pred
        return self.x

    def filter_series(self, measurements: np.ndarray) -> np.ndarray:
        """Filter an entire 1D array of RSSI measurements."""
        arr = np.asarray(measurements, dtype=np.float64).reshape(-1)
        out = np.empty_like(arr, dtype=np.float32)
        self.reset()
        for idx, val in enumerate(arr):
            out[idx] = np.float32(self.update(float(val)))
        return out
