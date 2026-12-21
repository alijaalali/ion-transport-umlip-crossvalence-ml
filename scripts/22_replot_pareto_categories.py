"""
Replots the cost/accuracy (Pareto) frontier with model-family colors and
markers plus a legend, instead of a single plain color with no way to
tell models apart: fifteen models are grouped into five broad families
(linear, kernel/instance-based, tree ensembles, boosting, neural
network). Also draws the achievable accuracy-vs-cost region (the Pareto
frontier itself) as a shaded 2D step region, not just a thin connecting
line. Reads only the existing runtime_complexity_full.csv; no model is
refit.
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from display_names import pretty_protocol

BASE = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE / "models"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)

PROTOCOLS = ["mono_to_multi", "multi_to_mono", "random_split"]

MODEL_CATEGORY = {
    "RandomForest": "Tree/Ensemble", "ExtraTrees": "Tree/Ensemble",
    "GradientBoosting": "Boosting", "XGBoost": "Boosting", "LightGBM": "Boosting",
    "KNN": "Kernel/Instance-based", "KernelRidge_RBF": "Kernel/Instance-based",
    "SVR_RBF": "Kernel/Instance-based", "GaussianProcess": "Kernel/Instance-based",
    "Ridge": "Linear", "Lasso": "Linear", "ElasticNet": "Linear",
    "BayesianRidge": "Linear", "SVR_Linear": "Linear",
    "MLP": "Neural network",
}
CATEGORY_COLORS = {
    "Linear": "#1C84B8",
    "Kernel/Instance-based": "#0D8033",
    "Tree/Ensemble": "#D65F00",
    "Boosting": "#BF2A43",
    "Neural network": "#29158C",
}
CATEGORY_MARKERS = {
    "Linear": "o",
    "Kernel/Instance-based": "D",
    "Tree/Ensemble": "s",
    "Boosting": "^",
    "Neural network": "P",
}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                      "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})


def pareto_mask(times, maes):
    """A point is Pareto-optimal (minimizing MAE at minimum cost) if no
    other point has both lower-or-equal fit time and lower-or-equal MAE,
    with at least one strictly better."""
    n = len(times)
    optimal = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            better_or_equal = maes[j] <= maes[i] and times[j] <= times[i]
            strictly_better = maes[j] < maes[i] or times[j] < times[i]
            if better_or_equal and strictly_better:
                optimal[i] = False
                break
    return optimal


df = pd.read_csv(MODELS_DIR / "runtime_complexity_full.csv")

fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2))
for ax, protocol in zip(axes, PROTOCOLS):
    sub = df[df["protocol"] == protocol].reset_index(drop=True)
    times = sub["fit_time_s"].to_numpy(dtype=float)
    maes = sub["MAE"].to_numpy(dtype=float)

    ymin, ymax = maes.min() - 0.08 * (maes.max() - maes.min()), maes.max() + 0.08 * (maes.max() - maes.min())
    xmin, xmax = times.min() * 0.5, times.max() * 1.8

    opt = pareto_mask(times, maes)
    order = np.argsort(times[opt])
    fx_mid = times[opt][order]
    fy_mid = maes[opt][order]
    fx = np.concatenate([[xmin], fx_mid, [xmax]])
    fy = np.concatenate([[fy_mid[0]], fy_mid, [fy_mid[-1]]])
    ax.fill_between(fx, fy, ymax, step="post", color="#9ecae1", alpha=0.35, zorder=1,
                     label="Achievable region (Pareto frontier)")
    ax.step(fx, fy, where="post", color="#2166ac", lw=1.6, zorder=2)

    for cat in sorted(set(MODEL_CATEGORY.values())):
        rows = sub[sub["model"].map(MODEL_CATEGORY) == cat]
        ax.scatter(rows["fit_time_s"], rows["MAE"], s=55, color=CATEGORY_COLORS[cat],
                   marker=CATEGORY_MARKERS[cat], edgecolors="#1a202c", linewidth=0.5,
                   label=cat, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Fit time (s, log scale)")
    ax.set_title(pretty_protocol(protocol), fontsize=9.5)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
axes[0].set_ylabel("MAE (eV)")

handles, labels = axes[0].get_legend_handles_labels()
fig.suptitle("Accuracy vs. computational-cost trade-off, model families", fontsize=11.5, y=1.03)
fig.subplots_adjust(bottom=0.34, wspace=0.3)
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.3,
           bbox_to_anchor=(0.5, -0.02))
fig.savefig(FIG_DIR / "fig_pareto_frontier_categories.png", dpi=280, bbox_inches="tight")
plt.close(fig)
print("Saved fig_pareto_frontier_categories.png")
