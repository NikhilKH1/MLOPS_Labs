# Monitoring Card: Handwritten Digit Classifier

## Monitored system

- **Task:** classify 8 x 8 grayscale images as digits 0 through 9
- **Dataset:** scikit-learn Digits (1,797 labeled images)
- **Model:** median imputation, standard scaling, and an RBF support-vector classifier
- **Training set:** 1,257 stratified rows
- **Reference set:** 540 stratified rows
- **Reference accuracy:** 0.9815
- **Reference macro-F1:** 0.9814

## Signals

Each production batch is checked for feature drift, prediction-distribution
shift, accuracy, macro-F1, model confidence, missing values, and pixel values
outside the valid 0 to 16 range. Feature drift uses a two-sample
Kolmogorov-Smirnov test and requires both a statistic of at least 0.12 and a
p-value below 0.05.

## Gate policy

The overall state is the most severe state produced by any signal.

| Signal | Warning | Fail |
|---|---:|---:|
| Drifted feature share | 0.15 | 0.50 |
| Accuracy drop | 0.04 | 0.12 |
| Prediction Jensen-Shannon distance | 0.10 | 0.25 |
| Missing-value rate | 0.01 | 0.05 |
| Out-of-range value rate | 0.01 | 0.05 |

## Response guidance

- **PASS:** continue serving and retain the batch summary.
- **WARNING:** inspect the Evidently report and compare the batch with recent
  traffic before retraining or changing thresholds.
- **FAIL:** stop automated promotion, investigate the failed signals, validate
  the input pipeline, and retrain only after confirming that the change is
  legitimate.

## Limitations

The scenarios in this lab are controlled simulations rather than live traffic.
Labels are available immediately, while a deployed system may receive labels
later or only for a sample. The thresholds are demonstrations calibrated for
this dataset; production thresholds should be established from historical
traffic, service-level objectives, and the cost of false alarms.

