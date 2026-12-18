"""Multimodal calibration and diagnostic-aware fusion modules for EvidenceTrust."""
from evidencetrust.fusion.calibration import (
    PlattScaler,
    TemperatureScaler,
    binary_nll,
    brier_score,
    calibration_metrics,
    expected_calibration_error,
    find_operating_thresholds,
    select_best_calibrator,
    sigmoid,
)

__all__ = [
    "TemperatureScaler",
    "PlattScaler",
    "sigmoid",
    "binary_nll",
    "brier_score",
    "expected_calibration_error",
    "calibration_metrics",
    "find_operating_thresholds",
    "select_best_calibrator",
]
