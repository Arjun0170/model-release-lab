# Model Release Lab

A small, offline model delivery exercise: train a classifier on seeded synthetic tabular data, compare it to a baseline on a held-out split, gate promotion, serve the approved artifact, and inspect a reproducible distribution shift. No cloud account or external dataset is required.

## Quickstart

Python 3.10+ and [uv](https://docs.astral.sh/uv/getting-started/installation/) are required. From the repository root:

```sh
uv sync --locked --extra dev
. .venv/bin/activate
python -m release_lab.train
python -m release_lab.drift --shift 1.5
python -m pytest -q
uvicorn release_lab.api:app --host 127.0.0.1 --port 8000
```

In another terminal:

```sh
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metadata
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"features":[0,0,0,0,0,0,0,0]}'
```

The input contains eight finite numbers in the order `feature_0` through `feature_7`. The API returns a binary prediction and class-1 probability. Invalid input produces 422. `/health` returns 503 when no promoted artifact was loaded; the service loads the artifact at startup, so restart it after promotion. Set `MODEL_PATH` to select a different local artifact. Load only trusted joblib files: deserialization can execute code.

## Release workflow

The fixed seed creates 2,400 observations and a stratified 75/25 training/holdout split. A standard scaler and logistic regression are fitted only on training rows. Evaluation on the holdout reports accuracy and ROC AUC. The gate requires AUC >= 0.80 **and** accuracy at least 0.03 above a most-frequent-class baseline fitted on the training set. The baseline and thresholds make the release decision explicit; they are demonstration criteria, not universal production targets.

`artifacts/evaluation.json` records metrics, split sizes, seed, baseline, thresholds and decision. When the gate passes, the pipeline and its metadata are atomically written to `artifacts/model.joblib`. A failing gate exits 1 and writes the evaluation but leaves any previous promoted model intact. This means the latest evaluation can describe a failed candidate while `/metadata` describes the previously promoted model. To see the rejection deliberately:

```sh
python -m release_lab.train --min-auc 1.1
```

For example, the evaluation contains fields like:

```json
{"baseline": {"strategy": "most_frequent", "accuracy": 0.50}, "gate": {"min_roc_auc": 0.8, "min_accuracy_gain": 0.03, "passed": true}, "metrics": {"accuracy": 0.85, "roc_auc": 0.92}}
```

Values above are illustrative; the full file contains unrounded results. The checked-in `uv.lock` pins dependencies for the quickstart and CI. Fixed seeds make repeated runs reproducible within a consistent dependency environment; numerical results may vary across dependency versions or platforms.

## Monitoring demo

`python -m release_lab.drift --shift 1.5` writes `artifacts/drift.json`. It compares the training feature distributions with separate holdout rows, after shifting `feature_0` by 1.5 reference standard deviations. Each feature reports its means, absolute standardized mean difference and whether it meets the default 0.5 alert threshold. Use `--shift 0` for an unshifted comparison, `--threshold` to adjust sensitivity, and `--output` to choose the report path. For example, a shifted report includes `"feature": "feature_0"` and `"alert": true`. A zero-variance reference yields a null score and alerts only if the current mean differs. This simple mean-shift signal can miss other distribution changes and does not measure model performance; it is a monitoring example, not an automatic retraining decision.

## Container and CI

```sh
docker build -t model-release-lab .
docker run --rm -p 8000:8000 model-release-lab
```

The image trains and gates its own synthetic model at build time. GitHub Actions installs dependencies, runs tests, trains, checks that a deliberately failed gate preserves the promoted artifact, and verifies the shifted drift report.

All data here is generated synthetically. The metrics do not establish suitability for real people, decisions, or production use. Real deployments need representative data, appropriate validation and monitoring, and a governed artifact lifecycle.

MIT licensed; copyright Arjun0170.
