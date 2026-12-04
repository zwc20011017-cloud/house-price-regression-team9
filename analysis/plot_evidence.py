"""Plot the published aggregate evidence without raw data or model fitting.

The figures use the same saved values as the article, but their layout is
intentionally independent. Generated figures go to a git-ignored local folder.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"
COLORS = ["#405b73", "#197d82", "#cb8b33", "#956a90", "#c45d48"]
MODEL_ORDER = ["Baseline OLS", "Expanded OLS", "Ridge", "Random forest", "GAM"]


def read(relative):
    return pd.read_csv(EVIDENCE / relative)


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "reproduced_figures")
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
    })

    curve = read("task_b/model_size_results.csv")
    best = curve.loc[curve["mean_fold_log_RMSE"].idxmin()]
    threshold = best["mean_fold_log_RMSE"] + best["standard_error"]
    eligible = curve.loc[curve["mean_fold_log_RMSE"].le(threshold)]
    selected = eligible.loc[eligible["total_variables"].idxmin()]
    fig, ax = plt.subplots(figsize=(8.4, 4.5), layout="constrained")
    ax.plot(curve["total_variables"], curve["mean_fold_log_RMSE"], "o-", color=COLORS[0])
    ax.axhline(threshold, color=COLORS[2], ls="--",
               label=f"Minimum mean + one SE = {threshold:.4f}")
    ax.scatter([selected["total_variables"]], [selected["mean_fold_log_RMSE"]],
               s=100, color=COLORS[1], zorder=4, label="Selected: 8 predictor blocks")
    ax.set(xlabel="Number of predictor blocks",
           ylabel="Mean validation-fold log-RMSE",
           title="OLS forward selection: the smallest model within one SE")
    ax.set_xticks(curve["total_variables"])
    ax.legend(frameon=False, loc="upper right")
    save(fig, output, "forward_selection")

    development = read("task_b/model_comparison.csv").set_index("model").loc[MODEL_ORDER]
    holdout = read("task_d/holdout_metrics.csv").set_index("model").loc[MODEL_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
    x = np.arange(len(MODEL_ORDER))
    for ax, metric, label in zip(axes, ["log_RMSE", "MAE_USD"], ["Log-RMSE", "MAE (USD)"]):
        ax.bar(x - 0.2, development[metric], width=0.4, color=COLORS[0], label="Development OOF")
        ax.bar(x + 0.2, holdout[metric], width=0.4, color=COLORS[1], label="292-row holdout")
        ax.set_xticks(x, ["Baseline\nOLS", "Expanded\nOLS", "Ridge", "Random\nforest", "GAM"])
        ax.set(ylabel=label, title=label)
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda value, _: "$" + f"{value:,.0f}"))
    fig.suptitle("Five frozen models: saved development and final assessment results", weight="bold")
    save(fig, output, "development_and_holdout")

    paired = read("task_d/holdout_pairwise_bootstrap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")
    for ax, metric, label in zip(axes, ["log_RMSE", "MAE_USD"], ["Difference in log-RMSE", "Difference in MAE (USD)"]):
        subset = paired.loc[paired["metric"].eq(metric)].set_index("comparison_role").loc[["Primary", "Secondary"]]
        y = np.arange(2)
        ax.errorbar(
            subset["difference"], y,
            xerr=np.vstack([subset["difference"] - subset["ci_low"],
                            subset["ci_high"] - subset["difference"]]),
            fmt="o", capsize=5, color=COLORS[1],
        )
        ax.axvline(0, color="#555555", lw=1, ls="--")
        ax.set_yticks(y, ["Primary:\nExpanded − Baseline", "Secondary:\nGAM − Expanded"])
        ax.set(xlabel=label, ylim=(-0.6, 1.6), title="Candidate minus reference")
        ax.invert_yaxis()
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: "$" + f"{value:,.0f}"))
    fig.suptitle("Paired 95% bootstrap intervals on 292 holdout sales\n5,000 row resamples; fitted predictions held fixed", weight="bold")
    save(fig, output, "holdout_paired_intervals")

    calibration = read("task_c/calibration_bins.csv")
    fig, ax = plt.subplots(figsize=(7, 5.8), layout="constrained")
    largest = max(calibration["mean_predicted"].max(), calibration["mean_actual"].max()) * 1.04
    for name, color in zip(MODEL_ORDER, COLORS):
        subset = calibration.loc[calibration["model"].eq(name)].sort_values("bin")
        ax.plot(subset["mean_predicted"], subset["mean_actual"], "o-", label=name, color=color)
    ax.plot([0, largest], [0, largest], ls="--", lw=1, color="#555555", label="Equal predicted and actual mean")
    ax.set(xlabel="Mean predicted price in prediction bin (USD)",
           ylabel="Mean actual price in prediction bin (USD)",
           title="Development OOF calibration: ten prediction bins",
           xlim=(0, largest), ylim=(0, largest))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "$" + f"{value / 1000:,.0f}k"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "$" + f"{value / 1000:,.0f}k"))
    ax.legend(frameon=False, fontsize=9)
    save(fig, output, "development_calibration")

    lono = read("task_c/lono_pooled.csv")
    fig, ax = plt.subplots(figsize=(8.1, 4.2), layout="constrained")
    ax.barh(
        ["Baseline OLS", "Expanded OLS", "Expanded OLS\nwithout Neighborhood"],
        lono["MAE_USD"], color=[COLORS[0], COLORS[4], COLORS[1]],
    )
    ax.invert_yaxis()
    ax.set(xlabel="Pooled leave-one-neighborhood-out MAE (USD)",
           title="Geographic transfer within the development data")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "$" + f"{value:,.0f}"))
    for position, value in enumerate(lono["MAE_USD"]):
        ax.text(value + 250, position, "$" + f"{value:,.0f}", va="center")
    ax.set_xlim(0, lono["MAE_USD"].max() * 1.20)
    save(fig, output, "leave_one_neighborhood_out")
    print(f"Created five PNG/SVG figure pairs in {output}")
    print("Only published aggregate values were read; no data download or model fitting was performed.")


if __name__ == "__main__":
    main()
