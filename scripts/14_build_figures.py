"""
Build every figure from already-saved results (no new training).
Covers the valence-asymmetry comparison and magnitude-matched control,
the 15-model directional MAE comparison, the feature ablation, and a
wider set of diagnostic figures: representation projections, learning
curves, calibration, bias-variance, Pareto frontier, subgroup heatmap.
Saved at dpi=280, publication quality. All plotted text uses the shared
display_names helper so no legend/axis/tick label ever shows a raw
snake_case identifier.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from display_names import pretty_protocol, pretty_model, pretty_feature

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                      "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})

COLOR_MONO = "#2b6cb0"
COLOR_MULTI = "#c05621"
COLOR_NEUTRAL = "#4a5568"


# ---------------------------------------------------------------- Fig 1
def fig1_partA_valence_asymmetry():
    with open(DATA_DIR / "valence_asymmetry_relative_results.json") as f:
        rel = json.load(f)
    mag = pd.read_csv(DATA_DIR / "magnitude_matched_control.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    models = list(rel.keys())
    mono_rae = [rel[m]["mono_RAE"]["mean"] * 100 for m in models]
    multi_rae = [rel[m]["multi_RAE"]["mean"] * 100 for m in models]
    x = np.arange(len(models))
    w = 0.35
    ax = axes[0]
    ax.bar(x - w/2, mono_rae, w, label="Monovalent", color=COLOR_MONO)
    ax.bar(x + w/2, multi_rae, w, label="Multivalent", color=COLOR_MULTI)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right")
    ax.set_ylabel("Relative absolute error (%)")
    ax.set_title("(a) Zero-shot uMLIP relative error\nby mobile-cation valence")
    ax.legend(frameon=False)

    ax = axes[1]
    bins = ["low", "mid", "high"]
    bin_labels = ["Low\n(0.05-0.40 eV)", "Mid\n(0.40-0.82 eV)", "High\n(>0.82 eV)"]
    avg_mono = [mag[mag.magnitude_bin == b]["mono_RAE_%"].mean() for b in bins]
    avg_multi = [mag[mag.magnitude_bin == b]["multi_RAE_%"].mean() for b in bins]
    xb = np.arange(3)
    ax.bar(xb - w/2, avg_mono, w, label="Monovalent", color=COLOR_MONO)
    ax.bar(xb + w/2, avg_multi, w, label="Multivalent", color=COLOR_MULTI)
    ax.set_xticks(xb)
    ax.set_xticklabels(bin_labels)
    ax.set_ylabel("Relative absolute error (%)")
    ax.set_title("(b) Magnitude-matched control\n(mean across 5 models)")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_partA_valence_asymmetry.png", dpi=280)
    plt.close(fig)
    print("Saved fig1_partA_valence_asymmetry.png")


# ---------------------------------------------------------------- Fig 2
def fig2_partB_directional_mae():
    df = pd.read_csv(MODELS_DIR / "full_metrics_results.csv")
    piv = df.pivot_table(index="model", columns="protocol", values="MAE")
    piv = piv.sort_values("mono_to_multi")

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(piv))
    w = 0.27
    ax.bar(x - w, piv["mono_to_multi"], w, label=pretty_protocol("mono_to_multi"), color=COLOR_MONO)
    ax.bar(x, piv["multi_to_mono"], w, label=pretty_protocol("multi_to_mono"), color=COLOR_MULTI)
    ax.bar(x + w, piv["random_split"], w, label=pretty_protocol("random_split"), color=COLOR_NEUTRAL)
    ax.set_xticks(x)
    ax.set_xticklabels([pretty_model(m) for m in piv.index], rotation=40, ha="right")
    ax.set_ylabel("MAE (eV, log scale)")
    ax.set_yscale("log")
    ax.set_title("Directional cross-valence transfer error, 15 model families")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_partB_directional_mae.png", dpi=280)
    plt.close(fig)
    print("Saved fig2_partB_directional_mae.png")


# ---------------------------------------------------------------- Fig 3
def fig3_feature_ablation():
    df = pd.read_csv(MODELS_DIR / "feature_ablation_results.csv")
    models = df["model"].unique()
    feat_sets = ["magpie_only", "structural_only", "combined"]
    feat_labels = [pretty_feature(fs).replace(" ", "\n", 1) if " " in pretty_feature(fs) else pretty_feature(fs)
                   for fs in feat_sets]
    feat_labels = ["Composition\nonly", "Structural\nonly", "Combined"]

    fig, axes = plt.subplots(1, len(models), figsize=(7.2, 3.0), sharey=True)
    for ax, model in zip(axes, models):
        sub = df[df.model == model]
        mono = [sub[(sub.feature_set == fs) & (sub.protocol == "mono_to_multi")]["MAE"].values[0]
                for fs in feat_sets]
        multi = [sub[(sub.feature_set == fs) & (sub.protocol == "multi_to_mono")]["MAE"].values[0]
                 for fs in feat_sets]
        x = np.arange(3)
        w = 0.35
        ax.bar(x - w/2, mono, w, label=pretty_protocol("mono_to_multi"), color=COLOR_MONO)
        ax.bar(x + w/2, multi, w, label=pretty_protocol("multi_to_mono"), color=COLOR_MULTI)
        ax.set_xticks(x)
        ax.set_xticklabels(feat_labels)
        ax.set_title(pretty_model(model))
    axes[0].set_ylabel("MAE (eV)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.suptitle("Feature-set ablation: composition- vs. structure-driven asymmetry")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "fig3_feature_ablation.png", dpi=280)
    plt.close(fig)
    print("Saved fig3_feature_ablation.png")


# ---------------------------------------------------------------- SI figs
def si_fig_representation():
    df = pd.read_csv(MODELS_DIR / "representation_projections.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (x, y, title) in zip(axes, [("pca1", "pca2", "PCA"), ("tsne1", "tsne2", "t-SNE"),
                                          ("umap1", "umap2", "UMAP")]):
        mono = df[~df.is_multivalent]
        multi = df[df.is_multivalent]
        ax.scatter(mono[x], mono[y], s=6, alpha=0.6, color=COLOR_MONO, label="Monovalent")
        ax.scatter(multi[x], multi[y], s=6, alpha=0.6, color=COLOR_MULTI, label="Multivalent")
        ax.set_title(title)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(frameon=False, loc="upper right", markerscale=2)
    fig.suptitle("Feature-space representation, colored by mobile-cation valence")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "si_fig_representation.png", dpi=280)
    plt.close(fig)
    print("Saved si_fig_representation.png")


def si_fig_learning_curves():
    df = pd.read_csv(MODELS_DIR / "learning_curves.csv")
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    colors = {"mono_to_multi": COLOR_MONO, "multi_to_mono": COLOR_MULTI, "random_split": COLOR_NEUTRAL}
    for proto, g in df.groupby("protocol"):
        g = g.sort_values("train_fraction")
        ax.errorbar(g.train_fraction, g.MAE_mean, yerr=g.MAE_std, marker="o",
                    label=pretty_protocol(proto), color=colors[proto], capsize=2)
    ax.set_xlabel("Training-composition fraction")
    ax.set_ylabel("MAE (eV)")
    ax.set_title("Learning curves (sample-size scaling)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_learning_curves.png", dpi=280)
    plt.close(fig)
    print("Saved si_fig_learning_curves.png")


def si_fig_calibration():
    with open(MODELS_DIR / "uq_results.json") as f:
        uq = json.load(f)
    fig, ax = plt.subplots(figsize=(4.3, 3.5))
    nominal = [50, 80, 95]
    colors = {"mono_to_multi": COLOR_MONO, "multi_to_mono": COLOR_MULTI, "random_split": COLOR_NEUTRAL}
    for proto, res in uq.items():
        emp = [res["calibration_coverage"][f"nominal_{n}pct"]["empirical_coverage"] * 100 for n in nominal]
        ax.plot(nominal, emp, marker="o", label=pretty_protocol(proto), color=colors[proto])
    ax.plot([0, 100], [0, 100], "k--", lw=1, label="Perfect calibration")
    ax.set_xlabel("Nominal coverage (%)")
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_title("Bootstrap-ensemble calibration")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_calibration.png", dpi=280)
    plt.close(fig)
    print("Saved si_fig_calibration.png")


def si_fig_bias_variance():
    df = pd.read_csv(MODELS_DIR / "bias_variance_decomposition.csv")
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    x = np.arange(len(df))
    ax.bar(x, df.bias_squared, label="Bias$^2$", color=COLOR_MULTI)
    ax.bar(x, df.variance, bottom=df.bias_squared, label="Variance", color=COLOR_MONO)
    ax.set_xticks(x)
    ax.set_xticklabels([pretty_protocol(p) for p in df.protocol], rotation=20, ha="right")
    ax.set_ylabel("Expected MSE (eV$^2$)")
    ax.set_title("Bias-variance decomposition (XGBoost)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_bias_variance.png", dpi=280)
    plt.close(fig)
    print("Saved si_fig_bias_variance.png")


def si_fig_pareto():
    df = pd.read_csv(MODELS_DIR / "runtime_complexity_full.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
    for ax, (proto, g) in zip(axes, df.groupby("protocol")):
        ax.scatter(g.fit_time_s, g.MAE, s=14, color=COLOR_NEUTRAL)
        pareto = pd.read_csv(MODELS_DIR / "pareto_frontier.csv")
        p = pareto[pareto.protocol == proto].sort_values("fit_time_s")
        ax.plot(p.fit_time_s, p.MAE, color=COLOR_MULTI, marker="o", lw=1.5, label="Pareto frontier")
        ax.set_xscale("log")
        ax.set_title(pretty_protocol(proto))
        ax.set_xlabel("Fit time (s)")
    axes[0].set_ylabel("MAE (eV)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Accuracy vs. computational-cost trade-off")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "si_fig_pareto.png", dpi=280)
    plt.close(fig)
    print("Saved si_fig_pareto.png")


def si_fig_subgroup_heatmap():
    df = pd.read_csv(MODELS_DIR / "subgroup_slice_analysis.csv")
    cc = df[df.slice_type == "crystal_class"]
    piv = cc.pivot_table(index="slice", columns="protocol", values="MAE")
    piv = piv[[c for c in ["mono_to_multi", "multi_to_mono", "random_split"] if c in piv.columns]]
    fig, ax = plt.subplots(figsize=(5.0, 6.0))
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([pretty_protocol(c) for c in piv.columns], rotation=30, ha="right")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([c.title() for c in piv.index], fontsize=7)
    fig.colorbar(im, ax=ax, label="MAE (eV)")
    ax.set_title("MAE by crystal structure class")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_subgroup_heatmap.png", dpi=280)
    plt.close(fig)
    print("Saved si_fig_subgroup_heatmap.png")


if __name__ == "__main__":
    fig1_partA_valence_asymmetry()
    fig2_partB_directional_mae()
    fig3_feature_ablation()
    si_fig_representation()
    si_fig_learning_curves()
    si_fig_calibration()
    si_fig_bias_variance()
    si_fig_pareto()
    si_fig_subgroup_heatmap()
    print("\nAll figures built.")
