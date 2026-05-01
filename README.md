# Time Series Anomaly Detection Benchmark

This repository presents an end-to-end benchmark for unsupervised time-series anomaly detection on server and industrial/IoT-style telemetry. The project compares an `LSTM` autoencoder driven by reconstruction error against an `IsolationForest` baseline trained on the same sliding-window representation.

The implementation is built around the Hugging Face dataset [`thuml/Time-Series-Library`](https://hf.co/datasets/thuml/Time-Series-Library) and is designed to support practical experimentation across multiple anomaly benchmarks including `SWaT`, `PSM`, `SMD`, `SMAP`, and `MSL`.

## Objective

The goal of this project is to evaluate how well sequence reconstruction and classical outlier detection perform on labeled anomaly datasets while preserving an unsupervised training setup.

The benchmark:

- trains only on training data
- estimates deployable thresholds from training-score distributions
- evaluates predictions against labeled test anomalies
- reports a diagnostic best-F1 threshold to show attainable headroom

## Methodology

The pipeline follows a consistent evaluation flow:

1. Download raw benchmark files from Hugging Face and cache them locally.
2. Select numeric sensor features and infer or attach labels where available.
3. Standardize features using statistics from the training split only.
4. Convert sequences into sliding windows for model input.
5. Train an `LSTM` autoencoder on training windows and compute reconstruction errors.
6. Train an `IsolationForest` baseline on the same flattened windows.
7. Aggregate window-level anomaly scores back to point-level scores.
8. Apply quantile-based thresholds derived from training behavior.
9. Compare point-level predictions against labeled anomalies using classification and ranking metrics.

## Repository Structure

```text
src/timeseries_ad/
  baselines.py
  cli.py
  datasets.py
  evaluation.py
  models.py
  preprocessing.py
tests/
  test_preprocessing.py
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .[dev]
```

## Run

Example benchmark run:

```bash
tsad-benchmark --dataset PSM --epochs 12 --window-size 64 --stride 8
```

Generated artifacts are written to `artifacts/<dataset>/`:

- `metrics.json`
- `training_curve.png`
- `lstm_scores.png`
- `isolation_forest_scores.png`

## Current Dataset Support

- `SWaT`
- `PSM`
- `SMD`
- `SMAP`
- `MSL`

## Evaluation Notes

- The primary benchmark remains unsupervised because thresholds are learned from training-score quantiles rather than tuned on test labels.
- The `best_f1_diagnostic` result is intentionally reported as an analysis aid, not as the production threshold.
- Point-level scoring is used consistently for both threshold estimation and final evaluation to avoid metric misalignment.

## Key Learnings

This project produced several practical lessons that are broadly useful for anomaly detection work:

- Data access matters as much as model design. Direct raw-file retrieval from Hugging Face proved more reliable and controllable than relying exclusively on the generic dataset builder for larger anomaly benchmarks.
- Evaluation design can easily become inconsistent. A critical improvement was calibrating thresholds on point-level scores when final performance is also measured at the point level.
- Strong anomaly ranking does not automatically translate into strong operational detection. In the smoke benchmark on `PSM`, both methods showed a noticeable gap between ranking metrics and conservative quantile-threshold F1 scores.
- Simpler baselines remain competitive. `IsolationForest` provided a strong diagnostic ceiling in early experiments and remains an important comparator rather than a trivial baseline.
- Sequence models benefit from disciplined preprocessing. Sliding-window design, feature scaling, and score aggregation have a material effect on detector quality and must be treated as first-class parts of the system.
- Benchmarking infrastructure is valuable on its own. Reproducible loaders, artifact generation, and test coverage make it much easier to compare ideas than one-off notebooks or ad hoc scripts.

## Next Steps

- Add multi-run experiment summaries across all supported datasets.
- Introduce event-level anomaly metrics in addition to point-level metrics.
- Add configurable hyperparameter sweeps for window size, threshold quantile, and model capacity.
- Extend reporting with a notebook or dashboard for side-by-side result comparison.
