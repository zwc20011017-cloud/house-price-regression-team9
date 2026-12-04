"""Prepare and execute the original analysis in a separate local run folder.

No data are downloaded automatically. Obtain train.csv and data_description.txt
from the Kaggle competition. Full mode enables the original recomputation flags;
cached mode requires the private intermediates produced by a previous full run.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLAGS = [
    "RECOMPUTE_B_SELECTION",
    "RECOMPUTE_B_MODELS",
    "RECOMPUTE_B_COEFFICIENTS",
    "RECOMPUTE_B_ROBUSTNESS",
    "RECOMPUTE_D_MODELS",
]
B_FILES = [
    "Model_Size_Results.csv", "model_comparison.csv", "fold_metrics.csv",
    "oof_predictions.csv", "tuning.csv", "fold_coefficients_ols_ridge.csv",
]
ROBUST_FILES = [
    "bootstrap_expanded_grid.csv", "bootstrap_original_models.csv",
    "categorical_coefficient_variability.csv", "categorical_refit_coefficients.csv",
    "drop_one_ols.csv", "forest_expanded_grid_folds.csv",
    "forest_expanded_grid_oof.csv", "forward_candidates.csv",
    "leave_one_neighborhood_out.csv", "modeling_choices.csv",
    "nested_selection_folds.csv", "nested_selection_metrics.csv",
    "robustness_metrics.csv", "secondary_core_ols.csv", "selection_frequency.csv",
]
D_FILES = [
    "frozen_protocol.json", "final_fit_metadata.json", "final_models.joblib",
    "holdout_predictions_blind.csv",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        help="Folder containing the two original Kaggle files.")
    parser.add_argument("--run-dir", type=Path,
                        default=HERE / "runs" / "Project_Final_1.0",
                        help="Separate local working folder; default is ignored by git.")
    parser.add_argument("--mode", choices=["full", "cached"], default="full")
    parser.add_argument("--check-inputs", action="store_true",
                        help="Validate input hashes and print the plan; do not copy or execute anything.")
    args = parser.parse_args()
    run = args.run_dir.expanduser().resolve()
    data = args.data_dir.expanduser().resolve() if args.data_dir else run / "Project_Data"
    manifest = json.loads((HERE / "project_manifest.json").read_text())

    for name in ["train.csv", "data_description.txt"]:
        source = data / name
        if not source.is_file():
            parser.error(f"Missing {name}. Download the Kaggle competition files and supply --data-dir.")
        expected = manifest["data_files"][f"Project_Data/{name}"]["sha256"]
        if digest(source) != expected:
            parser.error(f"{name} does not match the recorded source hash. Use the original file bytes; do not resave the CSV in a spreadsheet application.")
    protected = [HERE, HERE.parent, HERE / "scripts", HERE.parent / "evidence"]
    if run in protected or any(p in run.parents for p in protected[2:]):
        parser.error("Choose a dedicated run folder, such as analysis/runs/Project_Final_1.0.")
    if args.mode == "cached":
        expected_paths = (
            [run / "Task_B_outputs" / x for x in B_FILES]
            + [run / "Task_B_outputs" / "Robustness" / x for x in ROBUST_FILES]
            + [run / "Task_D_outputs" / x for x in D_FILES]
        )
        missing = [str(p.relative_to(run)) for p in expected_paths if not p.is_file()]
        if missing:
            parser.error("Cached mode needs a completed local full run. Missing: " + ", ".join(missing))
    plan = {
        "mode": args.mode,
        "input_hashes_match": True,
        "development_rows": 1168,
        "reserved_rows": 292,
        "seed": 2026,
        "folds": 5,
        "full_recomputation": args.mode == "full",
        "published_holdout_already_evaluated": True,
    }
    print(json.dumps(plan, indent=2), flush=True)
    if args.check_inputs:
        print("Input-only check completed; no files copied and no models fitted.")
        return 0

    run.mkdir(parents=True, exist_ok=True)
    (run / "Project_Data").mkdir(exist_ok=True)
    (run / "scripts").mkdir(exist_ok=True)
    for name in ["train.csv", "data_description.txt"]:
        target = run / "Project_Data" / name
        if (data / name).resolve() != target.resolve():
            shutil.copyfile(data / name, target)
    for name in ["Robustness_Analysis.py", "execute_notebook.py"]:
        shutil.copyfile(HERE / "scripts" / name, run / "scripts" / name)
    shutil.copyfile(HERE / "requirements.txt", run / "requirements.txt")
    manifest_path = run / "project_manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        existing = json.loads(manifest_path.read_text())
        if existing.get("project_id") != manifest["project_id"]:
            parser.error("The run directory belongs to a different project.")

    notebook = json.loads((HERE / "Project_Final_1.0.ipynb").read_text())
    found = dict.fromkeys(FLAGS, 0)
    value = "True" if args.mode == "full" else "False"
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell.get("source", []))
        for flag in FLAGS:
            source, count = re.subn(
                rf"^{flag}[ \t]*=[ \t]*(?:True|False)[ \t]*$",
                f"{flag} = {value}", source, flags=re.MULTILINE,
            )
            found[flag] += count
        cell["source"] = source.splitlines(keepends=True)
        cell["execution_count"] = None
        cell["outputs"] = []
    if any(count != 1 for count in found.values()):
        raise RuntimeError(f"Unexpected recomputation-flag definitions: {found}")
    input_notebook = run / "Project_Final_1.0.ipynb"
    input_notebook.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n")
    print("Running the original sequential analysis. Full feature selection and robustness work can be expensive.", flush=True)
    return subprocess.call([
        sys.executable, str(run / "scripts" / "execute_notebook.py"),
        str(input_notebook), "--cwd", str(run),
        "--output", str(run / "Project_Final_1.0.executed.ipynb"),
        "--report", str(run / "execution_report.json"),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
