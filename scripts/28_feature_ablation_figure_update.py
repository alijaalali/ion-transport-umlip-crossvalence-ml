from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from display_names import pretty_protocol, pretty_model

BASE = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)

COLOR_MONO = "#4C72B0"
COLOR_MULTI = "#DD8452"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9})


def main():
    df = pd.read_csv(MODELS_DIR / "feature_ablation_results.csv")
    df["CI95"] = df["CI95"].apply(eval)
    naive = pd.read_csv(MODELS_DIR / "naive_baseline_comparison.csv")
    naive_m2m = float(naive.loc[naive["protocol"] == "mono_to_multi", "naive_MAE"].iloc[0])
    naive_x2x = float(naive.loc[naive["protocol"] == "multi_to_mono", "naive_MAE"].iloc[0])

    models = df["model"].unique()
    feat_sets = ["magpie_only", "structural_only", "combined"]
    feat_labels = ["Composition\nonly", "Structural\nonly", "Combined"]

    fig, axes = plt.subplots(1, len(models), figsize=(7.6, 3.2), sharey=True)
    for ax, model in zip(axes, models):
        sub = df[df.model == model]
        mono_mae, mono_err_lo, mono_err_hi = [], [], []
        multi_mae, multi_err_lo, multi_err_hi = [], [], []
        for fs in feat_sets:
            r_mono = sub[(sub.feature_set == fs) & (sub.protocol == "mono_to_multi")].iloc[0]
            r_multi = sub[(sub.feature_set == fs) & (sub.protocol == "multi_to_mono")].iloc[0]
            mono_mae.append(r_mono["MAE"])
            ci = r_mono["CI95"]
            mono_err_lo.append(max(0.0, r_mono["MAE"] - ci[0]) if ci[0] is not None else 0)
            mono_err_hi.append(max(0.0, ci[1] - r_mono["MAE"]) if ci[1] is not None else 0)
            multi_mae.append(r_multi["MAE"])
            ci2 = r_multi["CI95"]
            multi_err_lo.append(max(0.0, r_multi["MAE"] - ci2[0]) if ci2[0] is not None else 0)
            multi_err_hi.append(max(0.0, ci2[1] - r_multi["MAE"]) if ci2[1] is not None else 0)

        x = np.arange(3)
        w = 0.35
        ax.bar(x - w/2, mono_mae, w, yerr=[mono_err_lo, mono_err_hi], capsize=3,
               label=pretty_protocol("mono_to_multi"), color=COLOR_MONO)
        ax.bar(x + w/2, multi_mae, w, yerr=[multi_err_lo, multi_err_hi], capsize=3,
               label=pretty_protocol("multi_to_mono"), color=COLOR_MULTI)
        ax.axhline(naive_m2m, color=COLOR_MONO, ls="--", lw=1.1, alpha=0.8)
        ax.axhline(naive_x2x, color=COLOR_MULTI, ls="--", lw=1.1, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(feat_labels)
        ax.set_title(pretty_model(model))
    axes[0].set_ylabel("MAE (eV), 95% cluster-bootstrap CI")
    axes[0].legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.suptitle("Feature-set ablation: composition- vs. structure-driven asymmetry\n"
                 "(dashed lines: naive training-mean baseline, same color per protocol)",
                 fontsize=8.5)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(FIG_DIR / "fig3_feature_ablation.png", dpi=280, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_feature_ablation.png with CIs and naive-baseline reference lines")
    print(f"naive_m2m={naive_m2m}, naive_x2x={naive_x2x}")


if __name__ == "__main__":
    main()
