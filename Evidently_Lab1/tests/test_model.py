from __future__ import annotations

import joblib

from src.data import create_production_batches, load_digit_frames
from src.model import save_model, score_batch, train_model


def test_model_scores_clean_and_invalid_data(tmp_path) -> None:
    train, reference = load_digit_frames()
    model = train_model(train)
    clean = score_batch(model, reference)
    assert (clean["prediction"] == clean["target"]).mean() > 0.94
    assert clean["confidence"].between(0.0, 1.0).all()

    quality = create_production_batches(reference)["quality_issues"]
    scored_quality = score_batch(model, quality)
    assert len(scored_quality) == len(quality)
    assert scored_quality["prediction"].notna().all()

    path = save_model(model, tmp_path / "model.joblib")
    restored = joblib.load(path)
    assert restored.predict(reference.iloc[:5, :-1]).shape == (5,)

