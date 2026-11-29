from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from src.config import FEATURE_COLUMNS, PIXEL_MAX, PIXEL_MIN, RANDOM_STATE, TARGET_COLUMN


def load_digit_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the built-in digits data and create stratified train/reference frames."""
    dataset = load_digits()
    frame = pd.DataFrame(dataset.data, columns=FEATURE_COLUMNS)
    frame[TARGET_COLUMN] = dataset.target.astype(int)
    train, reference = train_test_split(
        frame,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=frame[TARGET_COLUMN],
    )
    return train.reset_index(drop=True), reference.reset_index(drop=True)


def _clip_pixels(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output.loc[:, FEATURE_COLUMNS] = output[FEATURE_COLUMNS].clip(PIXEL_MIN, PIXEL_MAX)
    return output


def create_production_batches(reference: pd.DataFrame) -> Mapping[str, pd.DataFrame]:
    """Create deterministic batches representing common production conditions."""
    rng = np.random.default_rng(RANDOM_STATE)
    batches: dict[str, pd.DataFrame] = {}

    normal = reference.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    batches["normal"] = normal

    mild_brightness = reference.copy()
    mild_brightness.loc[:, FEATURE_COLUMNS] = 1.10 * mild_brightness[FEATURE_COLUMNS]
    batches["mild_brightness"] = _clip_pixels(mild_brightness)

    severe_noise = reference.copy()
    severe_noise.loc[:, FEATURE_COLUMNS] = (
        0.55 * severe_noise[FEATURE_COLUMNS].to_numpy()
        + 3.0
        + rng.normal(0.0, 3.25, size=(len(severe_noise), len(FEATURE_COLUMNS)))
    )
    batches["severe_noise"] = _clip_pixels(severe_noise)

    weights = np.where(reference[TARGET_COLUMN].to_numpy() <= 2, 8.0, 1.0)
    sampled = rng.choice(
        reference.index.to_numpy(),
        size=len(reference),
        replace=True,
        p=weights / weights.sum(),
    )
    batches["class_shift"] = reference.loc[sampled].reset_index(drop=True)

    quality_issues = reference.copy()
    feature_values = quality_issues[FEATURE_COLUMNS].to_numpy(copy=True)
    missing_mask = rng.random(feature_values.shape) < 0.035
    invalid_mask = (~missing_mask) & (rng.random(feature_values.shape) < 0.035)
    feature_values[missing_mask] = np.nan
    feature_values[invalid_mask] = PIXEL_MAX + 20.0
    quality_issues.loc[:, FEATURE_COLUMNS] = feature_values
    batches["quality_issues"] = quality_issues

    return batches


def validate_frame(frame: pd.DataFrame) -> None:
    expected = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(expected.difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Monitoring frame must contain at least one row")
    invalid_targets = set(frame[TARGET_COLUMN].dropna().astype(int).unique()).difference(range(10))
    if invalid_targets:
        raise ValueError(f"Targets outside the supported digit classes: {sorted(invalid_targets)}")

