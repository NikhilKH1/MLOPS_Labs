from __future__ import annotations

from sklearn.metrics import accuracy_score

from src.data import create_production_batches, load_digit_frames
from src.model import score_batch, train_model
from src.monitoring import create_evidently_report, monitor_batch


def test_monitoring_detects_healthy_and_unhealthy_batches() -> None:
    train, reference = load_digit_frames()
    model = train_model(train)
    scored_reference = score_batch(model, reference)
    reference_accuracy = accuracy_score(scored_reference["target"], scored_reference["prediction"])
    batches = create_production_batches(reference)

    normal, normal_drift = monitor_batch(
        "normal", scored_reference, score_batch(model, batches["normal"]), reference_accuracy
    )
    severe, severe_drift = monitor_batch(
        "severe_noise",
        scored_reference,
        score_batch(model, batches["severe_noise"]),
        reference_accuracy,
    )
    quality, _ = monitor_batch(
        "quality_issues",
        scored_reference,
        score_batch(model, batches["quality_issues"]),
        reference_accuracy,
    )

    assert normal["status"] == "PASS"
    assert severe["status"] == "FAIL"
    assert quality["status"] == "FAIL"
    assert severe["drifted_feature_share"] > normal["drifted_feature_share"]
    assert len(normal_drift) == len(severe_drift) == 64


def test_evidently_report_is_saved(tmp_path) -> None:
    _, reference = load_digit_frames()
    destination = tmp_path / "drift_report.html"
    create_evidently_report(reference, reference.sample(frac=1.0), destination)
    assert destination.exists()
    assert destination.stat().st_size > 100_000
    assert destination.with_suffix(".json").exists()

