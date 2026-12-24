import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 10})


def fig_signed_bias_confound():
    orig = pd.read_csv(DATA_DIR / "valence_asymmetry_summary.csv")
    conf = pd.read_csv(MODELS_DIR / "confound_regression.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))

    ax = axes[0]
    models = orig["model"].tolist()
    diffs = orig["diff_bias (multi-mono)"].to_numpy()
    cis = orig["diff_bias_CI95"].apply(eval).tolist()
    errs_lo = [d - ci[0] for d, ci in zip(diffs, cis)]
    errs_hi = [ci[1] - d for d, ci in zip(diffs, cis)]
    y_pos = np.arange(len(models))
    ax.barh(y_pos, diffs, xerr=[errs_lo, errs_hi], color="#4C72B0", capsize=3, height=0.6)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y_pos); ax.set_yticklabels(models)
    ax.set_xlabel("Signed bias shift, multivalent $-$ monovalent (eV)")
    ax.set_title("(a) Unadjusted bias shift, 95% CI")
    ax.invert_yaxis()

    ax = axes[1]
    models2 = conf["model"].tolist()
    betas = conf["beta_V"].to_numpy()
    lo = conf["beta_V_CI_lo"].to_numpy(); hi = conf["beta_V_CI_hi"].to_numpy()
    errs_lo2 = betas - lo
    errs_hi2 = hi - betas
    y_pos2 = np.arange(len(models2))
    ax.barh(y_pos2, betas, xerr=[errs_lo2, errs_hi2], color="#C44E52", capsize=3, height=0.6)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y_pos2); ax.set_yticklabels(models2)
    ax.set_xlabel(r"Valence coefficient $\beta_V$ (eV), controlling for DFT barrier")
    ax.set_title("(b) Confound-adjusted, $e_i=\\beta_0+\\beta_V V_i+f(E_m^{DFT})+\\varepsilon_i$")
    ax.invert_yaxis()

    for a, lab in zip(axes, ["a", "b"]):
        a.text(-0.02, 1.08, "", transform=a.transAxes)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1c_signed_bias_confound.png", dpi=280, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1c_signed_bias_confound.png")


def fig_sensitivity_bar():
    gen = json.load(open(MODELS_DIR / "generalization_suite_results.json"))
    sobol = gen["sobol_sensitivity"]
    feats = sorted(sobol.keys(), key=lambda f: sobol[f]["S_Ti"])
    s1 = [sobol[f]["S_i"] for f in feats]
    st = [sobol[f]["S_Ti"] for f in feats]

    df = pd.DataFrame({"feature": feats, "S1": s1, "ST": st})

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from display_names import pretty_feature_column

    df["pretty"] = df["feature"].apply(pretty_feature_column)
    struct_set = {"vol_per_atom", "class_OXIDES"}
    colors = ["#C44E52" if f in struct_set else "#4C72B0" for f in df["feature"]]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    y_pos = np.arange(len(df))
    ax.barh(y_pos, df["ST"], color=colors, height=0.6, label="Total-order $S_{T_i}$")
    ax.barh(y_pos, df["S1"], color="black", height=0.25, alpha=0.6, label="First-order $S_i$")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["pretty"])
    ax.set_xlabel("Sobol sensitivity index")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor="#4C72B0", label="Composition (Magpie)"),
                     Patch(facecolor="#C44E52", label="Structural")]
    ax2 = ax.twinx(); ax2.set_yticks([])
    ax.legend(handles=[Patch(facecolor="#4C72B0", label="Composition (Magpie)"),
                        Patch(facecolor="#C44E52", label="Structural"),
                        Patch(facecolor="black", alpha=0.6, label="First-order $S_i$ (overlay)")],
              frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_sensitivity_bar.png", dpi=280, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_sensitivity_bar.png")


if __name__ == "__main__":
    fig_signed_bias_confound()
    try:
        fig_sensitivity_bar()
    except Exception as e:
        print("fig_sensitivity_bar failed, will inspect manually:", e)
