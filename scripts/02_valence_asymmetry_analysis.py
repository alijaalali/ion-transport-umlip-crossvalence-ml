"""
Part A, step 2: the actual valence-asymmetry test.

For each of the 5 foundation uMLIPs benchmarked zero-shot by Bheemaguli,
Xiao & Sai Gautam (2026, Digital Discovery), test whether migration-barrier
prediction error (MAE) and signed bias (prediction - DFT, i.e. direction of
over/under-prediction) differ between monovalent (Li, Na, K, Rb) and
multivalent (Mg, Ca, Al, Zn, Sr) mobile cations.

Clustering unit: reduced composition. The dataset has real
non-independence at the composition level, e.g. up to 16 distinct
migration paths reported for the same Li3PO4 polymorph.

Cluster bootstrap: resample distinct compositions WITH replacement
(2000 resamples), recompute each metric on the resampled set each time,
report the 95% percentile CI. This directly follows the cluster-bootstrap
standard practice for clustered resampling with this kind of dataset.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core.composition import Composition

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)

MODELS = ["MACE-MP-0", "CHGNet", "M3GNet", "Orb-v3", "SevenNet"]
N_BOOT = 2000
SEED = 42


def load():
    df = pd.read_parquet(DATA_DIR / "umlip_valence_table.parquet")
    df = df.dropna(subset=["mobile_cation"]).copy()
    df["reduced_formula"] = df["formula"].apply(
        lambda f: Composition(f.replace(" ", "")).reduced_formula
    )
    return df


def cluster_bootstrap_metric(df_sub, model, n_boot=N_BOOT, seed=SEED):
    """Resample distinct compositions (with replacement), recompute MAE and
    mean signed bias on each resample, return arrays of bootstrap values.
    Vectorized: precompute each composition's per-row errors/biases once,
    then for each bootstrap draw just concatenate the precomputed arrays
    for the sampled compositions (fast dict lookup, no repeated filtering)."""
    col = f"Em_{model}"
    d = df_sub.dropna(subset=[col, "target_Em_DFT"])
    if len(d) == 0:
        return None
    err_by_formula = {}
    bias_by_formula = {}
    for formula, sub in d.groupby("reduced_formula"):
        bias = (sub[col] - sub["target_Em_DFT"]).to_numpy()
        err_by_formula[formula] = np.abs(bias)
        bias_by_formula[formula] = bias
    formulas = np.array(list(err_by_formula.keys()))
    rng = np.random.RandomState(seed)
    maes = np.empty(n_boot)
    biases = np.empty(n_boot)
    for i in range(n_boot):
        sampled = rng.choice(formulas, size=len(formulas), replace=True)
        errs = np.concatenate([err_by_formula[f] for f in sampled])
        bss = np.concatenate([bias_by_formula[f] for f in sampled])
        maes[i] = errs.mean()
        biases[i] = bss.mean()
    return maes, biases


def summarize(arr):
    return {
        "mean": float(np.mean(arr)),
        "ci95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
    }


def main():
    df = load()
    print(f"Resolved entries used: {len(df)}")
    print(f"Monovalent: {(~df['is_multivalent']).sum()}, Multivalent: {df['is_multivalent'].sum()}")

    results = {}
    rows_summary = []
    for model in MODELS:
        mono = df[~df["is_multivalent"]]
        multi = df[df["is_multivalent"]]
        n_mono = mono[f"Em_{model}"].notna().sum()
        n_multi = multi[f"Em_{model}"].notna().sum()

        mono_maes, mono_biases = cluster_bootstrap_metric(mono, model, seed=1)
        multi_maes, multi_biases = cluster_bootstrap_metric(multi, model, seed=2)

        # Difference distribution via paired-ish resampling of the two
        # independent bootstrap arrays (same n_boot, elementwise diff is a
        # valid approximation of the difference-of-independent-bootstraps CI).
        diff_mae = multi_maes - mono_maes
        diff_bias = multi_biases - mono_biases

        res = {
            "model": model,
            "n_mono": int(n_mono),
            "n_multi": int(n_multi),
            "mono_MAE": summarize(mono_maes),
            "multi_MAE": summarize(multi_maes),
            "diff_MAE_multi_minus_mono": summarize(diff_mae),
            "mono_bias": summarize(mono_biases),
            "multi_bias": summarize(multi_biases),
            "diff_bias_multi_minus_mono": summarize(diff_bias),
        }
        results[model] = res

        sig_mae = (np.percentile(diff_mae, 2.5) > 0) or (np.percentile(diff_mae, 97.5) < 0)
        sig_bias = (np.percentile(diff_bias, 2.5) > 0) or (np.percentile(diff_bias, 97.5) < 0)
        rows_summary.append({
            "model": model,
            "n_mono": n_mono, "n_multi": n_multi,
            "mono_MAE": res["mono_MAE"]["mean"], "multi_MAE": res["multi_MAE"]["mean"],
            "diff_MAE (multi-mono)": res["diff_MAE_multi_minus_mono"]["mean"],
            "diff_MAE_CI95": res["diff_MAE_multi_minus_mono"]["ci95"],
            "MAE_diff_significant": sig_mae,
            "mono_bias": res["mono_bias"]["mean"], "multi_bias": res["multi_bias"]["mean"],
            "diff_bias (multi-mono)": res["diff_bias_multi_minus_mono"]["mean"],
            "diff_bias_CI95": res["diff_bias_multi_minus_mono"]["ci95"],
            "bias_diff_significant": sig_bias,
        })

    summary_df = pd.DataFrame(rows_summary)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n=== Valence-asymmetry summary (positive diff = multivalent worse/more-overpredicting) ===")
    print(summary_df.to_string(index=False))

    with open(DATA_DIR / "valence_asymmetry_results.json", "w") as f:
        json.dump(results, f, indent=2)
    summary_df.to_csv(DATA_DIR / "valence_asymmetry_summary.csv", index=False)
    print(f"\nSaved {DATA_DIR / 'valence_asymmetry_results.json'} and valence_asymmetry_summary.csv")


if __name__ == "__main__":
    main()
