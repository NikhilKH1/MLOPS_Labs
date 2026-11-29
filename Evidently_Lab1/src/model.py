from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import (
    CONFIDENCE_COLUMN,
    FEATURE_COLUMNS,
    PIXEL_MAX,
    PIXEL_MIN,
    PREDICTION_COLUMN,
    RANDOM_STATE,
    TARGET_COLUMN,
)


def build_model() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
            ),
        ]
    )


def train_model(train: pd.DataFrame) -> Pipeline:
    model = build_model()
    model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    return model


def score_batch(model: Pipeline, frame: pd.DataFrame) -> pd.DataFrame:
    """Attach predictions while protecting inference from invalid pixel values."""
    scored = frame.copy()
    inference_features = scored[FEATURE_COLUMNS].clip(PIXEL_MIN, PIXEL_MAX)
    probabilities = model.predict_proba(inference_features)
    scored[PREDICTION_COLUMN] = model.classes_[np.argmax(probabilities, axis=1)].astype(int)
    scored[CONFIDENCE_COLUMN] = np.max(probabilities, axis=1)
    return scored


def save_model(model: Pipeline, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
    return destination

