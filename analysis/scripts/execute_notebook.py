"""Run an integrated notebook in a fresh process, retaining rich outputs.

Usage:
    python execute_notebook.py input.ipynb --cwd PROJECT_DIR \
        --output executed.ipynb --report execution_report.json

The notebook is written only after all its code cells succeed. This runner does
not alter notebook source, choose models, or enable optional recomputation flags.
"""

import argparse
import base64
import io
import json
import os
import time
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.figure import Figure
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--cwd", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    notebook_path = args.notebook.resolve()
    output_path = args.output.resolve()
    report_path = args.report.resolve() if args.report else None
    working_directory = args.cwd.resolve()
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    os.chdir(working_directory)
    shell = InteractiveShell.instance()

    def render_figure(figure):
        stream = io.BytesIO()
        figure.savefig(stream, format="png", dpi=110, bbox_inches="tight")
        return stream.getvalue()

    shell.display_formatter.formatters["image/png"].for_type(Figure, render_figure)
    started = time.monotonic()
    details = []
    code_count = 0
    report = {
        "input": str(notebook_path),
        "cwd": str(working_directory),
        "execution_method": "Fresh-process sequential IPython execution",
        "all_code_cells_succeeded": False,
    }
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        code_count += 1
        source = "".join(cell.get("source", []))
        cell_start = time.monotonic()
        with capture_output(stdout=True, stderr=True, display=True) as captured:
            result = shell.run_cell(source, store_history=False)
        cell["execution_count"] = code_count
        cell["outputs"] = []
        if captured.stdout:
            cell["outputs"].append({
                "output_type": "stream", "name": "stdout", "text": captured.stdout
            })
        if captured.stderr:
            cell["outputs"].append({
                "output_type": "stream", "name": "stderr", "text": captured.stderr
            })
        for output in captured.outputs:
            data = {
                mime: base64.b64encode(value).decode("ascii") if isinstance(value, bytes) else value
                for mime, value in output.data.items()
            }
            cell["outputs"].append({
                "output_type": "display_data", "data": data,
                "metadata": output.metadata or {},
            })
        entry = {
            "cell": index, "code_number": code_count,
            "elapsed_seconds": round(time.monotonic() - cell_start, 3),
            "output_count": len(cell["outputs"]), "success": result.success,
        }
        details.append(entry)
        print(json.dumps(entry), flush=True)
        if not result.success:
            error = result.error_in_exec or result.error_before_exec
            report.update({
                "code_cells_executed": code_count, "failed_cell": index,
                "error": repr(error), "cells": details,
            })
            if report_path:
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(captured.stdout)
            print(captured.stderr)
            traceback.print_exception(error)
            return 1

    report.update({
        "all_code_cells_succeeded": True, "code_cells_executed": code_count,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "resolved_project_dir": str(shell.user_ns.get("DIR", "")),
        "cells": details,
    })
    notebook.setdefault("metadata", {}).setdefault("housing_project", {})["execution_validation"] = {
        "all_code_cells_succeeded": True,
        "code_cells_executed": code_count,
        "execution_method": report["execution_method"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved_executed_notebook": str(output_path), "code_cells": code_count}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
