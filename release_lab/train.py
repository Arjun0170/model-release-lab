"""Train, evaluate against a baseline, and promote only on a passing gate."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, SEED, dataset


def train(output: Path, min_auc: float = 0.80, min_accuracy_gain: float = 0.03):
    output.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = dataset()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    model.fit(X_train, y_train)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    accuracy = float(accuracy_score(y_test, model.predict(X_test)))
    auc = float(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
    baseline_accuracy = float(accuracy_score(y_test, baseline.predict(X_test)))
    passed = auc >= min_auc and accuracy >= baseline_accuracy + min_accuracy_gain
    report = {
        "seed": SEED, "train_rows": len(y_train), "holdout_rows": len(y_test),
        "features": FEATURES, "model": "standard_scaler_logistic_regression",
        "metrics": {"accuracy": accuracy, "roc_auc": auc},
        "baseline": {"strategy": "most_frequent", "accuracy": baseline_accuracy},
        "gate": {"min_roc_auc": min_auc, "min_accuracy_gain": min_accuracy_gain,
                 "passed": passed},
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if passed:
        # A failed gate never overwrites the last promoted artifact. Atomic replacement
        # also avoids exposing a partially written model to a running reader.
        fd, tmp = tempfile.mkstemp(dir=output, prefix=".model-", suffix=".joblib")
        os.close(fd)
        try:
            joblib.dump({"model": model, "metadata": report}, tmp)
            os.replace(tmp, output / "model.joblib")
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--min-auc", type=float, default=0.80)
    parser.add_argument("--min-accuracy-gain", type=float, default=0.03)
    args = parser.parse_args()
    report = train(args.output, args.min_auc, args.min_accuracy_gain)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["gate"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
