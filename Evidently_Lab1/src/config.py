from __future__ import annotations

from dataclasses import dataclass

IMAGE_SIDE = 8
FEATURE_COLUMNS = [f"pixel_{row}_{column}" for row in range(IMAGE_SIDE) for column in range(IMAGE_SIDE)]
TARGET_COLUMN = "target"
PREDICTION_COLUMN = "prediction"
CONFIDENCE_COLUMN = "confidence"
RANDOM_STATE = 42
PIXEL_MIN = 0.0
PIXEL_MAX = 16.0


@dataclass(frozen=True)
class GateThresholds:
    """Thresholds used to translate monitoring metrics into operational states."""

    warning_drift_share: float = 0.15
    fail_drift_share: float = 0.50
    warning_accuracy_drop: float = 0.04
    fail_accuracy_drop: float = 0.12
    warning_prediction_js: float = 0.10
    fail_prediction_js: float = 0.25
    warning_quality_rate: float = 0.01
    fail_quality_rate: float = 0.05


THRESHOLDS = GateThresholds()

