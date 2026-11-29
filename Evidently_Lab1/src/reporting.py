from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.config import PREDICTION_COLUMN, TARGET_COLUMN

STATUS_COLORS = {"PASS": "#20854E", "WARNING": "#E69F00", "FAIL": "#C73E1D"}


def summary_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    columns = [
        "batch",
        "status",
        "rows",
        "accuracy",
        "macro_f1",
        "accuracy_drop",
        "mean_confidence",
        "drifted_features",
        "drifted_feature_share",
        "prediction_js_distance",
        "missing_rate",
        "out_of_range_rate",
    ]
    return pd.DataFrame(results).loc[:, columns]


def plot_monitoring_overview(summary: pd.DataFrame, path: str | Path) -> Path:
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    names = summary["batch"].str.replace("_", " ")
    colors = [STATUS_COLORS[state] for state in summary["status"]]

    axes[0, 0].bar(names, summary["accuracy"], color=colors)
    axes[0, 0].set_ylim(0, 1.02)
    axes[0, 0].set_title("Accuracy")
    axes[0, 0].tick_params(axis="x", rotation=20)

    axes[0, 1].bar(names, summary["drifted_feature_share"], color=colors)
    axes[0, 1].set_ylim(0, 1.02)
    axes[0, 1].set_title("Drifted feature share")
    axes[0, 1].tick_params(axis="x", rotation=20)

    axes[1, 0].bar(names, summary["prediction_js_distance"], color=colors)
    axes[1, 0].set_ylim(0, max(0.35, float(summary["prediction_js_distance"].max()) * 1.15))
    axes[1, 0].set_title("Prediction distribution shift (JS distance)")
    axes[1, 0].tick_params(axis="x", rotation=20)

    quality = summary["missing_rate"] + summary["out_of_range_rate"]
    axes[1, 1].bar(names, quality, color=colors)
    axes[1, 1].set_title("Data-quality issue rate")
    axes[1, 1].tick_params(axis="x", rotation=20)

    figure.suptitle("Digits production monitoring overview", fontsize=16)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def plot_confusion_matrices(scored_batches: dict[str, pd.DataFrame], path: str | Path) -> Path:
    selected = ["normal", "mild_brightness", "severe_noise", "class_shift"]
    figure, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for name, axis in zip(selected, axes.ravel()):
        frame = scored_batches[name]
        matrix = confusion_matrix(frame[TARGET_COLUMN], frame[PREDICTION_COLUMN], labels=range(10))
        ConfusionMatrixDisplay(matrix, display_labels=range(10)).plot(
            ax=axis,
            colorbar=False,
            cmap="Blues",
            values_format="d",
        )
        axis.set_title(name.replace("_", " ").title())
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination

