"""
Part A, step 4: magnitude-matched control for the valence effect found in
scripts 02-03.

Question: does the valence asymmetry (multivalent relative error much
lower than monovalent) survive once monovalent and multivalent paths are
compared within the SAME DFT-barrier-magnitude range, or is it entirely
an artifact of multivalent barriers being larger on average (so a
similar-sized absolute error is a smaller fraction of a bigger number)?

Method: bin all resolved rows into DFT-barrier-magnitude terciles
(computed over the pooled mono+multi distribution, not separately per
group, so the bins are a shared yardstick). Within each magnitude bin,
compare monovalent vs multivalent relative error. If the asymmetry
persists WITHIN bins (not just because multivalent rows cluster in the
large-barrier bin), that is real evidence of a valence effect independent
of barrier size. If it vanishes within bins, the effect in scripts 02-03
is mostly/entirely a barrier-magnitude artifact, not a valence effect,
and must be reported as such -- not forced into the expected story.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core.composition import Composition

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"

MODELS = ["MACE-MP-0", "CHGNet", "M3GNet", "Orb-v3", "SevenNet"]
N_BOOT = 1000
MIN_DFT_BARRIER = 0.05


def load():
    df = pd.read_parquet(DATA_DIR / "umlip_valence_table.parquet")
    df = df.dropna(subset=["mobile_cation"]).copy()
    df["reduced_formula"] = df["formula"].apply(
        lambda f: Composition(f.replace(" ", "")).reduced_formula
    )
    df = df[df["target_Em_DFT"] >= MIN_DFT_BARRIER].copy()
    # Shared terciles over the pooled distribution.
    df["magnitude_bin"] = pd.qcut(df["target_Em_DFT"], q=3, labels=["low", "mid", "high"])
    return df


def cluster_bootstrap_rae(d, col, n_boot=N_BOOT, seed=42):
    d = d.dropna(subset=[col, "target_Em_DFT"])
    if d["reduced_formula"].nunique() < 3:
        return None
    rae_by_formula = {}
    for formula, sub in d.groupby("reduced_formula"):
        rae_by_formula[formula] = np.abs(
            ((sub[col] - sub["target_Em_DFT"]) / sub["target_Em_DFT"]).to_numpy()
        )
    formulas = np.array(list(rae_by_formula.keys()))
    rng = np.random.RandomState(seed)
    raes = np.empty(n_boot)
    for i in range(n_boot):
        sampled = rng.choice(formulas, size=len(formulas), replace=True)
        raes[i] = np.concatenate([rae_by_formula[f] for f in sampled]).mean()
    return raes


def main():
    df = load()
    print("Rows per magnitude bin x valence class:")
    print(df.groupby(["magnitude_bin", "is_multivalent"], observed=True).size().unstack(fill_value=0))
    print("\nBin edges (DFT barrier, eV):")
    for b in ["low", "mid", "high"]:
        sub = df[df["magnitude_bin"] == b]["target_Em_DFT"]
        print(f"  {b}: [{sub.min():.3f}, {sub.max():.3f}] eV")

    rows = []
    for model in MODELS:
        col = f"Em_{model}"
        for mbin in ["low", "mid", "high"]:
            d_bin = df[df["magnitude_bin"] == mbin]
            mono = d_bin[~d_bin["is_multivalent"]]
            multi = d_bin[d_bin["is_multivalent"]]
            mono_rae = cluster_bootstrap_rae(mono, col, seed=1)
            multi_rae = cluster_bootstrap_rae(multi, col, seed=2)
            if mono_rae is None or multi_rae is None:
                continue
            diff = multi_rae - mono_rae
            sig = (np.percentile(diff, 2.5) > 0) or (np.percentile(diff, 97.5) < 0)
            rows.append({
                "model": model, "magnitude_bin": mbin,
                "n_mono": mono[col].notna().sum(), "n_multi": multi[col].notna().sum(),
                "mono_RAE_%": 100 * mono_rae.mean(), "multi_RAE_%": 100 * multi_rae.mean(),
                "diff_RAE_% (multi-mono)": 100 * diff.mean(),
                "diff_CI95_%": [round(100 * np.percentile(diff, 2.5), 1),
                                round(100 * np.percentile(diff, 97.5), 1)],
                "significant": sig,
            })

    out = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print("\n=== Magnitude-matched valence comparison (relative error, % of DFT barrier) ===")
    print(out.to_string(index=False))

    out.to_csv(DATA_DIR / "magnitude_matched_control.csv", index=False)
    print(f"\nSaved {DATA_DIR / 'magnitude_matched_control.csv'}")

    n_sig = out["significant"].sum()
    n_total = len(out)
    print(f"\n{n_sig}/{n_total} (model, magnitude-bin) combinations still show a significant "
          f"valence difference after magnitude-matching.")


if __name__ == "__main__":
    main()
