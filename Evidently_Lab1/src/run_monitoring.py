from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import accuracy_score, f1_score

from src.data import create_production_batches, load_digit_frames, validate_frame
from src.io_utils import atomic_csv_dump, atomic_json_dump
from src.model import save_model, score_batch, train_model
from src.monitoring import create_evidently_report, monitor_batch
from src.reporting import plot_confusion_matrices, plot_monitoring_overview, summary_frame


def run(output_dir: str | Path, skip_evidently: bool = False) -> dict[str, object]:
    output = Path(output_dir).expanduser().resolve()
    reports_dir = output / "evidently_reports"
    metrics_dir = output / "metrics"
    drift_dir = output / "drift"
    assets_dir = output / "assets"
    for directory in (reports_dir, metrics_dir, drift_dir, assets_dir):
        directory.mkdir(parents=True, exist_ok=True)

    train, reference = load_digit_frames()
    validate_frame(train)
    validate_frame(reference)
    model = train_model(train)
    save_model(model, output / "model" / "digits_classifier.joblib")

    scored_reference = score_batch(model, reference)
    reference_accuracy = float(
        accuracy_score(scored_reference["target"], scored_reference["prediction"])
    )
    reference_metrics = {
        "rows": int(len(scored_reference)),
        "accuracy": reference_accuracy,
        "macro_f1": float(
            f1_score(scored_reference["target"], scored_reference["prediction"], average="macro")
        ),
        "mean_confidence": float(scored_reference["confidence"].mean()),
    }
    atomic_json_dump(reference_metrics, metrics_dir / "reference_metrics.json")

    scored_batches = {}
    batch_results = []
    for name, batch in create_production_batches(reference).items():
        validate_frame(batch)
        scored = score_batch(model, batch)
        scored_batches[name] = scored
        result, drift = monitor_batch(name, scored_reference, scored, reference_accuracy)
        batch_results.append(result)
        atomic_json_dump(result, metrics_dir / f"{name}.json")
        atomic_csv_dump(drift, drift_dir / f"{name}_feature_drift.csv")
        if not skip_evidently:
            create_evidently_report(
                scored_reference,
                scored,
                reports_dir / f"{name}_drift_report.html",
            )

    summary = summary_frame(batch_results)
    atomic_csv_dump(summary, output / "monitoring_summary.csv")
    plot_monitoring_overview(summary, assets_dir / "monitoring_overview.png")
    plot_confusion_matrices(scored_batches, assets_dir / "confusion_matrices.png")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "scikit-learn handwritten digits",
        "train_rows": int(len(train)),
        "reference_rows": int(len(reference)),
        "reference_metrics": reference_metrics,
        "batch_statuses": {row["batch"]: row["status"] for row in batch_results},
        "evidently_reports_created": not skip_evidently,
    }
    atomic_json_dump(manifest, output / "run_manifest.json")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the digits model-monitoring workflow")
    parser.add_argument("--output-dir", default="artifacts/local_run")
    parser.add_argument(
        "--skip-evidently",
        action="store_true",
        help="Run custom metrics and plots without generating Evidently HTML reports",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    completed = run(arguments.output_dir, skip_evidently=arguments.skip_evidently)
    print(f"Monitoring complete: {completed['batch_statuses']}")

