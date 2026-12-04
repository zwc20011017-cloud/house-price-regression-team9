# Reproducing the housing analysis

This directory contains the complete A–D analysis source behind the article, an output-free notebook, the original robustness and notebook-execution helpers, and portable entry points. The published [evidence tables](../evidence/README.md) contain saved aggregate results and the recorded assessment protocol. The original Kaggle observations and fitted model files are not distributed here.

There are two different reproducibility tasks:

| Task | Data needed | What it establishes |
| --- | --- | --- |
| Verify saved tables and recreate selected plots | Public repository only | File integrity, selected arithmetic checks, and visualizations of the recorded results |
| Recompute the analysis and final assessment | Original Kaggle training data and data dictionary, plus the recorded software environment | A fresh execution of the original code on the original sample |

The 292-sale holdout was already evaluated in the completed project. Re-running this code reproduces that assessment; it does not create another independent, untouched test set.

## 1. Check the saved evidence without installing packages

From the repository root, run:

~~~bash
python3 analysis/verify_evidence.py
~~~

This uses only the Python standard library. It checks every file hash in the evidence manifest, the eight-block one-standard-error selection rule, the saved development-fold sizes, nested-selection pooled metrics and selection counts, the final five-model sample sizes, the planned pairwise point differences, and the frozen-specification hash.

These checks are deliberately limited to saved summaries. They do not reconstruct individual predictions or re-estimate the bootstrap intervals.

## 2. Set up Python and plot the saved results

The recorded final assessment used Python 3.12.16. Use Python 3.12 and the package versions in [requirements.txt](requirements.txt). For example, on macOS or Linux, from the repository root:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r analysis/requirements.txt
python analysis/plot_evidence.py
~~~

The plotting script creates five PNG/SVG figure pairs in the ignored local folder **analysis/reproduced_figures/**:

- OLS forward-selection path and the one-standard-error cutoff.
- Development OOF and final holdout performance of the five original models.
- The two planned holdout comparisons and their saved paired bootstrap intervals.
- Development OOF calibration by prediction bin.
- Leave-one-neighborhood-out dollar error.

The figures use the article's saved numerical evidence; their layout need not match the article. No raw observations, downloads, predictions, or fits are required for these plots.

## 3. Obtain the original input files

Download the data from the [Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), using the access and terms presented by Kaggle. Keep these two original files together in a local folder:

- **train.csv** — the 1,460 labeled sales.
- **data_description.txt** — the variable descriptions read by Task A.

The competition test.csv is not used by this analysis. Keep the downloaded bytes unchanged: the preparation script checks the two SHA-256 hashes recorded in [project_manifest.json](project_manifest.json). Re-saving a CSV in a spreadsheet application can change its hash even when it looks similar.

The original inputs are not included in this public repository. The analysis uses Id only to align rows, define splits, and check joins; it is not a predictor.

## 4. Validate the inputs without fitting

From the repository root, with the environment activated:

~~~bash
python analysis/reproduce.py --data-dir "/path/to/kaggle-download" --check-inputs
~~~

Replace the example path with your own download folder. This verifies the input hashes and prints the proposed split, seed, and execution mode. It does not copy files, run the notebook, or fit models.

## 5. Run the complete analysis

~~~bash
python analysis/reproduce.py --data-dir "/path/to/kaggle-download" --mode full
~~~

The wrapper prepares a separate local working directory at **analysis/runs/Project_Final_1.0/**, copies the two inputs and helper scripts into it, and executes the notebook sequentially in a fresh Python process. It creates an executed notebook, an execution report, and Task_A_outputs through Task_D_outputs in that run directory.

The public source notebook retains the original default flags. In the prepared run copy, full mode sets all five recomputation flags to true:

| Flag | Work enabled |
| --- | --- |
| RECOMPUTE_B_SELECTION | OLS forward selection and the one-standard-error choice |
| RECOMPUTE_B_MODELS | The original five-model OOF comparison and its tuning |
| RECOMPUTE_B_COEFFICIENTS | OLS/Ridge coefficient fits for the development folds |
| RECOMPUTE_B_ROBUSTNESS | Nested selection, wider forest grid, bootstrap summaries, sensitivity analyses, and coding/reference checks |
| RECOMPUTE_D_MODELS | Development-only final fitting/tuning and the saved-protocol holdout assessment |

Task A and Task C are also executed. The source keeps the original seed 2026, the 1,168/292 split, the five saved development folds, the original candidate definitions and grids, and the final assessment's planned comparisons. The wider forest and the six-predictor secondary analysis remain development experiments; the final holdout panel contains the five original model specifications.

Full forward selection and repeated nested selection require many fits. Runtime depends on the machine and numerical libraries and can be substantially longer than the original project's cached display workflow. No full clean Task B recomputation was performed while preparing this public package.

To choose a different local working folder, add the argument **--run-dir "/path/to/a/dedicated/run-folder"**. The default run directory is excluded from git. If you choose a different folder, keep its raw observations, predictions, fitted objects, and executed outputs out of the public repository.

## 6. Reuse a successfully completed local run

~~~bash
python analysis/reproduce.py --mode cached
~~~

Cached mode requires the private row-level outputs, model files, and result caches generated by a successful full run in the same run directory. It does not obtain these files from the public aggregate evidence.

In this mode, Task A still executes its data audit and development diagnostics, Task B validates and displays its local caches, Task C regenerates its diagnostic summaries, and Task D validates/reuses its completed local fits and predictions. Cached mode therefore is not a no-computation option. To check only the public results, use verify_evidence.py instead.

If using a custom run directory, supply the same **--run-dir** argument in later runs. The local inputs are then found in that run directory's Project_Data folder.

## Source map

| File | Role |
| --- | --- |
| [Project_Final_1.0.ipynb](Project_Final_1.0.ipynb) | Complete integrated A–D computational source, with outputs and personal kernel metadata removed |
| [scripts/Robustness_Analysis.py](scripts/Robustness_Analysis.py) | Original Task B robustness implementation used by the notebook |
| [scripts/execute_notebook.py](scripts/execute_notebook.py) | Original fresh-process sequential notebook runner |
| [reproduce.py](reproduce.py) | Input checks and preparation of a separate full or cached run |
| [verify_evidence.py](verify_evidence.py) | Public saved-summary integrity and arithmetic checks |
| [plot_evidence.py](plot_evidence.py) | Selected plots from the published aggregate tables |
| [project_manifest.json](project_manifest.json) | Portable project identity, original data hashes, and split specification |
| [requirements.txt](requirements.txt) | Recorded package versions |

The original source computations were preserved. The distribution changes remove notebook outputs, personal environment metadata, and one computer-specific path comment, and add portable run instructions and wrappers. Reproduction can also be inspected interactively by opening the prepared run notebook and selecting the environment created above.

## What has been verified for this public package

The package was checked for Python syntax, preservation of the original notebook's computational code and helper scripts, blank notebook outputs, input-hash agreement, portable paths, evidence-file integrity, and selected metric arithmetic. The evidence plot helper was executed using only aggregate tables. No models were refitted during publication preparation.

The saved final assessment includes an [independent numerical validation record](../evidence/task_d/independent_validation.json) from the completed project. That record checked the scored predictions and paired bootstrap against the original data at the time of assessment. The public verifier is a narrower check and should not be described as a fresh independent replication.

For statistical interpretation—including development selection optimism, the scope of nested selection, and bootstrap limitations—see the [evidence guide](../evidence/README.md) and the main article.
