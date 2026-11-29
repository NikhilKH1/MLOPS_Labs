from __future__ import annotations

from src.run_monitoring import run


def test_end_to_end_without_html_reports(tmp_path) -> None:
    manifest = run(tmp_path / "run", skip_evidently=True)
    assert manifest["batch_statuses"]["normal"] == "PASS"
    assert manifest["batch_statuses"]["severe_noise"] == "FAIL"
    assert (tmp_path / "run" / "monitoring_summary.csv").exists()
    assert (tmp_path / "run" / "assets" / "monitoring_overview.png").exists()
    assert (tmp_path / "run" / "model" / "digits_classifier.joblib").exists()

