"""Compare a reference population to current data with standardized mean shifts."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from .data import FEATURES, monitoring_samples


def report(shift: float, threshold: float):
    reference, current = monitoring_samples(shift)
    rows = []
    for i, name in enumerate(FEATURES):
        ref_mean = float(reference[:, i].mean())
        cur_mean = float(current[:, i].mean())
        std = float(reference[:, i].std())
        score = abs(cur_mean - ref_mean) / std if std else None
        alert = score >= threshold if score is not None else cur_mean != ref_mean
        rows.append({"feature": name, "reference_mean": ref_mean, "current_mean": cur_mean,
                     "standardized_mean_shift": score, "alert": alert})
    return {"method": "absolute mean difference / reference standard deviation",
            "reference_rows": len(reference), "current_rows": len(current),
            "synthetic_shift_stddev": shift, "threshold": threshold,
            "alert": any(row["alert"] for row in rows), "features": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shift", type=float, default=1.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=Path("artifacts/drift.json"))
    args = parser.parse_args()
    if not math.isfinite(args.shift):
        parser.error("shift must be finite")
    if not math.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("threshold must be finite and positive")
    result = report(args.shift, args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
