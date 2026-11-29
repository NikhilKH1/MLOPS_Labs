# MLOps Labs

My lab submissions for the MLOps course, based on the labs in [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps).

| Lab | Folder | Summary |
|---|---|---|
| Lab Assignment 3: Docker Lab 1 | [`Docker_Lab1/`](Docker_Lab1/) | A breast cancer classifier, trained and served with Docker Compose. Tests run first, then a training container picks the best of four models with cross-validation. A Streamlit dashboard, with a healthcheck, starts only after training succeeds. The trainer and dashboard share the model through a named volume. Run it with `docker compose up --build`. |
| Lab Assignment 4: MLflow Lab 1 | [`MLflow_Lab1/`](MLflow_Lab1/) | Track nine Diabetes regression configurations across three model families, select with training-only cross-validation, compare held-out results, and reload the saved pipeline for inference. Includes an interactive Streamlit dashboard, permutation importance, residual/error plots, tests, measured results, and screenshots. |
| Lab Assignment 5: Airflow Lab 1 | [`Airflow_Lab1/`](Airflow_Lab1/) | Orchestrate a reproducible California Housing regression workflow as a six-task Airflow DAG. Includes data-contract validation, leakage-safe comparison of three models, held-out and geographic-slice evaluation, artifact manifests, a model card, Docker Compose, and 11 automated tests. |
| Lab Assignment 6: Evidently AI Lab 1 | [`Evidently_Lab1/`](Evidently_Lab1/) | Monitor a handwritten-digit classifier across normal traffic, brightness drift, severe corruption, class shift, and data-quality failures. Includes local Evidently reports, feature/prediction/performance/quality metrics, PASS/WARNING/FAIL gates, reproducible evidence, Docker, and seven automated tests. |
