"""Check published evidence integrity and arithmetic without raw data or fitting.

This verifies saved summaries; it does not independently estimate performance
from the original individual sales. See reproduce.py for data-backed execution.
"""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent.parent / "evidence"


def rows(relative):
    with (EVIDENCE / relative).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(actual, expected, tolerance=1e-8):
    if not math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=tolerance):
        raise AssertionError(f"Expected {expected}; found {actual}")


def main():
    manifest = json.loads((EVIDENCE / "manifest.json").read_text())
    root = EVIDENCE.parent
    for item in manifest["entries"]:
        path = root / item["public_path"]
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != item["public_sha256"]:
            raise AssertionError(f"Evidence hash mismatch: {item['public_path']}")

    curve = rows("task_b/model_size_results.csv")
    best = min(curve, key=lambda r: float(r["mean_fold_log_RMSE"]))
    cutoff = float(best["mean_fold_log_RMSE"]) + float(best["standard_error"])
    eligible = [r for r in curve if float(r["mean_fold_log_RMSE"]) <= cutoff]
    selected = min(eligible, key=lambda r: int(r["total_variables"]))
    assert int(best["total_variables"]) == 18
    assert int(selected["total_variables"]) == 8
    assert selected["selected_by_one_se"].lower() == "true"

    folds = rows("task_a/cv_folds.csv")
    counts = Counter(int(r["validation_fold"]) for r in folds)
    assert [counts[k] for k in range(1, 6)] == [234, 234, 234, 233, 233]
    nested = rows("task_b/robustness/nested_selection_folds.csv")
    nested_metric = rows("task_b/robustness/nested_selection_metrics.csv")[0]
    weighted_mse = sum(counts[int(r["fold"])] * float(r["log_RMSE"]) ** 2 for r in nested) / 1168
    weighted_mae = sum(counts[int(r["fold"])] * float(r["MAE_USD"]) for r in nested) / 1168
    close(nested_metric["log_RMSE"], math.sqrt(weighted_mse))
    close(nested_metric["MAE_USD"], weighted_mae)
    frequencies = Counter()
    for row in nested:
        selected_terms = row["selected_variables"].split("|")
        assert len(selected_terms) == int(row["n_predictors"])
        frequencies.update(selected_terms)
    for row in rows("task_b/robustness/selection_frequency.csv"):
        assert int(row["folds_selected"]) == frequencies[row["predictor"]]

    metrics = {r["model"]: r for r in rows("task_d/holdout_metrics.csv")}
    assert len(metrics) == 5 and all(int(r["n_holdout"]) == 292 for r in metrics.values())
    paired = rows("task_d/holdout_pairwise_bootstrap.csv")
    assert len(paired) == 4
    for row in paired:
        value = float(metrics[row["candidate"]][row["metric"]]) - float(metrics[row["reference"]][row["metric"]])
        close(row["difference"], value)
        lower, upper = float(row["ci_low"]), float(row["ci_high"])
        assert lower <= upper
        assert (lower <= 0 <= upper) == (row["interval_contains_zero"].lower() == "true")
        assert int(row["bootstrap_replicates"]) == 5000
    protocol = json.loads((EVIDENCE / "task_d/frozen_protocol.json").read_text())
    fingerprint = hashlib.sha256(json.dumps(protocol["specification"], sort_keys=True).encode()).hexdigest()
    assert fingerprint == protocol["specification_sha256"]
    print(json.dumps({
        "saved_evidence_checks": "PASS",
        "evidence_files_checked": len(manifest["entries"]),
        "one_se_threshold": cutoff,
        "selected_predictor_blocks": int(selected["total_variables"]),
        "nested_selection_log_RMSE": float(nested_metric["log_RMSE"]),
        "holdout_model_count": len(metrics),
        "holdout_rows_per_model": 292,
        "scope": "Integrity and arithmetic checks of saved summaries; no raw data, prediction, fitting, or new performance assessment.",
    }, indent=2))


if __name__ == "__main__":
    main()
