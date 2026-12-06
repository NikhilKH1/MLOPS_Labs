from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    CONFIDENCE_COLUMN,
    FEATURE_COLUMNS,
    PIXEL_MAX,
    PIXEL_MIN,
    PREDICTION_COLUMN,
    TARGET_COLUMN,
    THRESHOLDS,
)


def _class_distribution(values: pd.Series) -> np.ndarray:
    counts = values.value_counts(normalize=True)
    return np.array([counts.get(label, 0.0) for label in range(10)], dtype=float)


def feature_drift_table(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for feature in FEATURE_COLUMNS:
        reference_values = reference[feature].dropna().to_numpy()
        current_values = current[feature].dropna().to_numpy()
        if not len(reference_values) or not len(current_values):
            statistic, p_value = 1.0, 0.0
        else:
            result = ks_2samp(reference_values, current_values, method="asymp")
            statistic, p_value = float(result.statistic), float(result.pvalue)
        records.append(
            {
                "feature": feature,
                "ks_statistic": statistic,
                "p_value": p_value,
                "drift_detected": bool(statistic >= 0.12 and p_value < 0.05),
                "reference_mean": float(np.nanmean(reference[feature])),
                "current_mean": float(np.nanmean(current[feature])),
            }
        )
    return pd.DataFrame.from_records(records).sort_values("ks_statistic", ascending=False)


def _gate_status(metrics: dict[str, Any]) -> tuple[str, list[str]]:
    failure_reasons: list[str] = []
    warning_reasons: list[str] = []

    checks = (
        (
            "feature drift share",
            metrics["drifted_feature_share"],
            THRESHOLDS.warning_drift_share,
            THRESHOLDS.fail_drift_share,
        ),
        (
            "accuracy drop",
            metrics["accuracy_drop"],
            THRESHOLDS.warning_accuracy_drop,
            THRESHOLDS.fail_accuracy_drop,
        ),
        (
            "prediction distribution shift",
            metrics["prediction_js_distance"],
            THRESHOLDS.warning_prediction_js,
            THRESHOLDS.fail_prediction_js,
        ),
        (
            "missing-value rate",
            metrics["missing_rate"],
            THRESHOLDS.warning_quality_rate,
            THRESHOLDS.fail_quality_rate,
        ),
        (
            "out-of-range rate",
            metrics["out_of_range_rate"],
            THRESHOLDS.warning_quality_rate,
            THRESHOLDS.fail_quality_rate,
        ),
    )
    for name, value, warning, failure in checks:
        if value >= failure:
            failure_reasons.append(f"{name} {value:.3f} reached fail threshold {failure:.3f}")
        elif value >= warning:
            warning_reasons.append(f"{name} {value:.3f} reached warning threshold {warning:.3f}")

    if failure_reasons:
        return "FAIL", failure_reasons + warning_reasons
    if warning_reasons:
        return "WARNING", warning_reasons
    return "PASS", ["All monitored metrics are within warning thresholds"]


def monitor_batch(
    batch_name: str,
    reference: pd.DataFrame,
    current: pd.DataFrame,
    reference_accuracy: float,
) -> tuple[dict[str, Any], pd.DataFrame]:
    drift = feature_drift_table(reference, current)
    reference_prediction_distribution = _class_distribution(reference[PREDICTION_COLUMN])
    current_prediction_distribution = _class_distribution(current[PREDICTION_COLUMN])
    accuracy = float(accuracy_score(current[TARGET_COLUMN], current[PREDICTION_COLUMN]))
    macro_f1 = float(f1_score(current[TARGET_COLUMN], current[PREDICTION_COLUMN], average="macro"))

    values = current[FEATURE_COLUMNS]
    missing_rate = float(values.isna().to_numpy().mean())
    out_of_range = ((values < PIXEL_MIN) | (values > PIXEL_MAX)).fillna(False)
    out_of_range_rate = float(out_of_range.to_numpy().mean())

    metrics: dict[str, Any] = {
        "batch": batch_name,
        "rows": int(len(current)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "mean_confidence": float(current[CONFIDENCE_COLUMN].mean()),
        "reference_accuracy": float(reference_accuracy),
        "accuracy_drop": max(0.0, float(reference_accuracy - accuracy)),
        "drifted_features": int(drift["drift_detected"].sum()),
        "drifted_feature_share": float(drift["drift_detected"].mean()),
        "prediction_js_distance": float(
            jensenshannon(reference_prediction_distribution, current_prediction_distribution, base=2)
        ),
        "missing_rate": missing_rate,
        "out_of_range_rate": out_of_range_rate,
    }
    status, reasons = _gate_status(metrics)
    metrics["status"] = status
    metrics["reasons"] = reasons
    metrics["thresholds"] = asdict(THRESHOLDS)
    return metrics, drift


def create_evidently_report(reference: pd.DataFrame, current: pd.DataFrame, path: str | Path) -> Path:
    """Create a local, self-contained Evidently drift report without cloud credentials."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset, DataSummaryPreset

    definition = DataDefinition(numerical_columns=FEATURE_COLUMNS)
    reference_dataset = Dataset.from_pandas(reference[FEATURE_COLUMNS], data_definition=definition)
    current_dataset = Dataset.from_pandas(current[FEATURE_COLUMNS], data_definition=definition)
    evaluation = Report([DataSummaryPreset(), DataDriftPreset()]).run(
        current_dataset,
        reference_dataset,
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    evaluation.save_html(str(destination))
    evaluation.save_json(str(destination.with_suffix(".json")))
    return destination

