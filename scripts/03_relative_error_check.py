"""
Part A, step 3: relative-error robustness check.

Script 02 found that multivalent DFT barriers are larger on average than
monovalent (0.90 vs 0.59 eV mean), yet absolute MAE is equal-or-lower for
multivalent across all 5 models, while signed bias shifts significantly
toward under-prediction for multivalent in all 5 models. This script
checks whether the error pattern survives in RELATIVE terms (error
normalized by the DFT barrier magnitude), since absolute eV errors are not
directly comparable across two groups with different natural barrier
scales -- the same discipline applied anywhere a normalized cross-group
degradation comparison is needed.

Metric: relative absolute error (RAE) = |pred - DFT| / DFT, and relative
signed bias = (pred - DFT) / DFT, computed per row then cluster-bootstrapped
(composition-level) exactly as in script 02.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core.composition import Composition

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"

MODELS = ["MACE-MP-0", "CHGNet", "M3GNet", "Orb-v3", "SevenNet"]
N_BOOT = 2000
MIN_DFT_BARRIER = 0.05  # eV floor to avoid division blowing up near-zero barriers


def load():
    df = pd.read_parquet(DATA_DIR / "umlip_valence_table.parquet")
    df = df.dropna(subset=["mobile_cation"]).copy()
    df["reduced_formula"] = df["formula"].apply(
        lambda f: Composition(f.replace(" ", "")).reduced_formula
    )
    return df


def cluster_bootstrap_relative(df_sub, model, n_boot=N_BOOT, seed=42):
    col = f"Em_{model}"
    d = df_sub.dropna(subset=[col, "target_Em_DFT"])
    d = d[d["target_Em_DFT"] >= MIN_DFT_BARRIER]
    if len(d) == 0:
        return None
    rae_by_formula = {}
    rbias_by_formula = {}
    for formula, sub in d.groupby("reduced_formula"):
        rel_bias = (sub[col] - sub["target_Em_DFT"]) / sub["target_Em_DFT"]
        rae_by_formula[formula] = np.abs(rel_bias.to_numpy())
        rbias_by_formula[formula] = rel_bias.to_numpy()
    formulas = np.array(list(rae_by_formula.keys()))
    rng = np.random.RandomState(seed)
    raes = np.empty(n_boot)
    rbiases = np.empty(n_boot)
    for i in range(n_boot):
        sampled = rng.choice(formulas, size=len(formulas), replace=True)
        raes[i] = np.concatenate([rae_by_formula[f] for f in sampled]).mean()
        rbiases[i] = np.concatenate([rbias_by_formula[f] for f in sampled]).mean()
    return raes, rbiases


def summarize(arr):
    return {"mean": float(np.mean(arr)),
            "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]}


def main():
    df = load()
    n_dropped = (df["target_Em_DFT"] < MIN_DFT_BARRIER).sum()
    print(f"Dropped {n_dropped} rows with DFT barrier < {MIN_DFT_BARRIER} eV (near-zero-barrier, "
          f"relative error undefined/unstable)")

    rows = []
    results = {}
    for model in MODELS:
        mono = df[~df["is_multivalent"]]
        multi = df[df["is_multivalent"]]
        mono_rae, mono_rbias = cluster_bootstrap_relative(mono, model, seed=1)
        multi_rae, multi_rbias = cluster_bootstrap_relative(multi, model, seed=2)

        diff_rae = multi_rae - mono_rae
        diff_rbias = multi_rbias - mono_rbias

        res = {
            "model": model,
            "mono_RAE": summarize(mono_rae), "multi_RAE": summarize(multi_rae),
            "diff_RAE_multi_minus_mono": summarize(diff_rae),
            "mono_relbias": summarize(mono_rbias), "multi_relbias": summarize(multi_rbias),
            "diff_relbias_multi_minus_mono": summarize(diff_rbias),
        }
        results[model] = res

        sig_rae = (np.percentile(diff_rae, 2.5) > 0) or (np.percentile(diff_rae, 97.5) < 0)
        sig_rbias = (np.percentile(diff_rbias, 2.5) > 0) or (np.percentile(diff_rbias, 97.5) < 0)
        rows.append({
            "model": model,
            "mono_RAE_%": 100 * res["mono_RAE"]["mean"], "multi_RAE_%": 100 * res["multi_RAE"]["mean"],
            "diff_RAE_% (multi-mono)": 100 * res["diff_RAE_multi_minus_mono"]["mean"],
            "RAE_diff_significant": sig_rae,
            "mono_relbias_%": 100 * res["mono_relbias"]["mean"], "multi_relbias_%": 100 * res["multi_relbias"]["mean"],
            "diff_relbias_% (multi-mono)": 100 * res["diff_relbias_multi_minus_mono"]["mean"],
            "relbias_diff_significant": sig_rbias,
        })

    summary_df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n=== Relative-error valence-asymmetry summary (% of DFT barrier; positive = multivalent worse/over) ===")
    print(summary_df.to_string(index=False))

    with open(DATA_DIR / "valence_asymmetry_relative_results.json", "w") as f:
        json.dump(results, f, indent=2)
    summary_df.to_csv(DATA_DIR / "valence_asymmetry_relative_summary.csv", index=False)
    print(f"\nSaved {DATA_DIR / 'valence_asymmetry_relative_results.json'}")


if __name__ == "__main__":
    main()
