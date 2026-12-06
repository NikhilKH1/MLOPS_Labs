from __future__ import annotations

import numpy as np

from src.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.data import create_production_batches, load_digit_frames, validate_frame


def test_digits_split_is_reproducible_and_stratified() -> None:
    train_a, reference_a = load_digit_frames()
    train_b, reference_b = load_digit_frames()
    assert len(train_a) == 1257
    assert len(reference_a) == 540
    assert train_a.equals(train_b)
    assert reference_a.equals(reference_b)
    assert set(reference_a[TARGET_COLUMN]) == set(range(10))


def test_production_scenarios_are_distinct_and_deterministic() -> None:
    _, reference = load_digit_frames()
    first = create_production_batches(reference)
    second = create_production_batches(reference)
    assert set(first) == {
        "normal",
        "mild_brightness",
        "severe_noise",
        "class_shift",
        "quality_issues",
    }
    assert all(first[name].equals(second[name]) for name in first)
    assert first["quality_issues"][FEATURE_COLUMNS].isna().to_numpy().mean() > 0.02
    assert np.mean(first["class_shift"][TARGET_COLUMN] <= 2) > np.mean(reference[TARGET_COLUMN] <= 2)


def test_validation_rejects_missing_feature() -> None:
    _, reference = load_digit_frames()
    invalid = reference.drop(columns=[FEATURE_COLUMNS[0]])
    try:
        validate_frame(invalid)
    except ValueError as error:
        assert FEATURE_COLUMNS[0] in str(error)
    else:
        raise AssertionError("Expected a missing-column validation error")

