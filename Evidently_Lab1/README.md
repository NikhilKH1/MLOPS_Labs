# Handwritten Digit Model Monitoring with Evidently

This lab trains a handwritten-digit classifier and monitors five deterministic
production batches for feature drift, prediction shift, model-quality decline,
and invalid input data. Evidently generates a self-contained HTML and JSON
report for every batch, while explicit PASS/WARNING/FAIL gates turn monitoring
signals into operational decisions.

## Monitoring workflow

```mermaid
flowchart LR
    load["Load Digits data"] --> split["Stratified train/reference split"]
    split --> train["Train preprocessing + SVC pipeline"]
    train --> simulate["Create five production scenarios"]
    simulate --> score["Score predictions and confidence"]
    score --> monitor["Measure drift, quality, and performance"]
    monitor --> gate{"PASS / WARNING / FAIL"}
    monitor --> evidently["Save local Evidently reports"]
    gate --> evidence["Publish metrics, plots, and monitoring card"]
```

The scikit-learn Digits dataset is bundled with scikit-learn, so the workflow
does not require a network download or an external data credential. It contains
1,797 grayscale 8 x 8 images represented by 64 pixel-intensity features.

## Original lab and enhancements

### Original Evidently lab

The course's
[Evidently AI Lab 1](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/Data_Monitoring/Evidently_AI)
uses the Adult Census dataset from OpenML. It separates reference and production
rows according to education categories, defines numerical and categorical
columns with `DataDefinition`, runs `DataDriftPreset`, displays one report, and
demonstrates an Evidently Cloud workspace connection.

### Enhancements in this implementation

1. **Different dataset and ML task.** The Adult Census example is replaced by
   ten-class handwritten-digit classification using 64 image-pixel features.
2. **A trained model.** A reproducible preprocessing and RBF SVC pipeline is
   fitted, saved, and evaluated instead of monitoring data without a prediction
   model.
3. **Five production conditions.** Normal traffic, mild brightness drift,
   severe image corruption, class-distribution shift, and missing/out-of-range
   values exercise different monitoring failure modes.
4. **Broader monitoring coverage.** The workflow records feature drift,
   prediction Jensen-Shannon distance, accuracy, macro-F1, confidence, missing
   values, and invalid pixel values.
5. **Operational gates.** Version-controlled thresholds assign PASS, WARNING,
   or FAIL and record the exact reasons for each state.
6. **Local and credential-free reports.** Evidently HTML and JSON files are
   written locally; no cloud token or account is required.
7. **Safe inference on bad inputs.** Invalid pixels are measured before the
   inference copy is clipped and imputed, allowing the system to report data
   problems without crashing the batch.
8. **Reproducible evidence.** The run produces batch metrics, per-feature drift
   tables, confusion matrices, a monitoring overview, a saved model, and a run
   manifest.
9. **Automated verification.** Tests cover deterministic data creation, schema
   checks, model persistence, invalid-input inference, monitoring states,
   Evidently report creation, and the complete local pipeline.
10. **Containerized execution.** Pinned dependencies, a Dockerfile, and Docker
    Compose provide the same run and test commands across environments.

### Side-by-side comparison

| Area | Original course lab | Enhanced implementation |
|---|---|---|
| Dataset | Adult Census from OpenML | Built-in scikit-learn Digits |
| Problem | Tabular census drift | Image-feature drift plus classifier monitoring |
| Data split | Education-based reference/production groups | Stratified training/reference split and five controlled production scenarios |
| Model | No trained prediction model | Imputation, scaling, and RBF SVC pipeline |
| Reports | One `DataDriftPreset` evaluation | Five local `DataSummaryPreset` + `DataDriftPreset` HTML/JSON reports |
| Signals | Input feature drift | Feature drift, prediction shift, performance, confidence, and data quality |
| Decision policy | Visual report inspection | Explicit PASS/WARNING/FAIL gates with reasons |
| Outputs | Notebook report object | Saved model, reports, metrics, drift tables, plots, manifest, and monitoring card |
| Credentials | Evidently Cloud workspace example | Fully local; no token or account |
| Tests | No automated test suite | Seven unit/integration tests |

## Production scenarios

| Batch | Change introduced | Expected signal |
|---|---|---|
| `normal` | Reference rows reordered without changing values | Healthy baseline |
| `mild_brightness` | Pixel brightness increased by 10%, clipped to the valid range | Moderate feature drift |
| `severe_noise` | Contrast reduction, brightness shift, and Gaussian corruption | Feature and performance failure |
| `class_shift` | Digits 0, 1, and 2 heavily oversampled | Prediction-distribution shift |
| `quality_issues` | Missing and out-of-range pixel values injected | Data-quality and performance failure |

## Gate policy

The overall batch status is the most severe status from all checks.

| Signal | Warning | Fail |
|---|---:|---:|
| Drifted feature share | 0.15 | 0.50 |
| Accuracy drop | 0.04 | 0.12 |
| Prediction Jensen-Shannon distance | 0.10 | 0.25 |
| Missing-value rate | 0.01 | 0.05 |
| Out-of-range value rate | 0.01 | 0.05 |

## Run the lab

### Local Python environment

```bash
cd Evidently_Lab1
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m src.run_monitoring --output-dir artifacts/local_run
```

Open any file under `artifacts/local_run/evidently_reports/` in a browser to
inspect the interactive Evidently report.

### Docker

```bash
cd Evidently_Lab1
docker compose build
docker compose run --rm tests
docker compose run --rm monitor
```

Generated runtime files are written to `artifacts/local_run/` on the host.

## Measured results

The reference run used a deterministic 70/30 stratified split: 1,257 training
images and 540 reference images. The classifier achieved 0.9815 reference
accuracy and 0.9814 macro-F1.

| Batch | Status | Accuracy | Macro-F1 | Drifted features | Prediction JS | Missing | Out of range |
|---|---|---:|---:|---:|---:|---:|---:|
| Normal | **PASS** | 0.9815 | 0.9814 | 0 / 64 | 0.0000 | 0.0000 | 0.0000 |
| Mild brightness drift | **WARNING** | 0.9778 | 0.9777 | 18 / 64 | 0.0080 | 0.0000 | 0.0000 |
| Severe image corruption | **FAIL** | 0.1000 | 0.0182 | 64 / 64 | 0.8671 | 0.0000 | 0.0000 |
| Class shift | **FAIL** | 0.9870 | 0.9776 | 15 / 64 | 0.3868 | 0.0000 | 0.0000 |
| Data-quality issues | **FAIL** | 0.5648 | 0.6322 | 0 / 64 | 0.3758 | 0.0346 | 0.0344 |

The class-shift batch is particularly useful: accuracy remains high while the
prediction distribution changes enough to fail the gate. This shows why model
performance alone is not sufficient for production monitoring.

![Monitoring overview](assets/monitoring_overview.png)

![Scenario confusion matrices](assets/confusion_matrices.png)

Exact batch metrics, Evidently JSON snapshots, and per-feature drift results are
committed under [`reports/`](reports/). The HTML reports are generated at run
time because each self-contained file includes the visualization bundle and is
approximately 10 MB.

## Project structure

```text
Evidently_Lab1/
|-- src/
|   |-- config.py
|   |-- data.py
|   |-- model.py
|   |-- monitoring.py
|   |-- reporting.py
|   `-- run_monitoring.py
|-- tests/
|-- assets/
|-- reports/
|   |-- evidently/
|   |-- feature_drift/
|   |-- metrics/
|   `-- MONITORING_CARD.md
|-- artifacts/
|-- Dockerfile
|-- docker-compose.yml
|-- requirements.txt
|-- requirements-dev.txt
|-- pytest.ini
`-- README.md
```

## Verification

- Seven automated tests pass in the pinned local environment.
- The end-to-end test trains, saves, scores, monitors, and plots all scenarios.
- A real reference run generated five Evidently HTML reports and five JSON
  snapshots using Evidently 0.7.0.
- All data, batch simulations, model training, and thresholds use fixed seeds or
  version-controlled values.

