"""
Feature importance & attribution suite: SHAP (TreeExplainer), permutation importance, and partial-dependence profiles
for the top-performing model (XGBoost, trained on the FULL combined
feature set, random_split protocol -- the in-distribution task, so
attribution reflects genuine learned structure-property relationships
rather than an extrapolation failure mode).

Also repeats SHAP for the mono_to_multi and multi_to_mono directional
protocols specifically, to see whether the FEATURES the model leans on
shift when it is forced to extrapolate across the valence boundary --
directly relevant to explaining the asymmetry found in scripts 06-07.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor
from sklearn.inspection import permutation_importance, partial_dependence

warnings.filterwarnings("ignore")
import sys as _sys
_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common_protocols import protocols


BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)
SEED = 42


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_data():
    df = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
    feature_cols = [c for c in df.columns if c.startswith("magpie_") or c.startswith("class_")
                     or c in ("vol_per_atom", "mobile_coord_mean", "mobile_coord_min",
                               "mobile_coord_max", "mobile_nn_dist_mean", "mobile_nn_dist_min")]
    X = df[feature_cols].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    X = np.where(np.isnan(X), 0.0, X)
    y = df["target_Em"].to_numpy(float)
    return df, X, y, feature_cols


def xgb_default():
    return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                          n_jobs=4, random_state=SEED, verbosity=0)


def main():
    df, X, y, feature_cols = load_data()
    protos = protocols(df)

    results = {}
    for proto_name, (tr, te) in protos.items():
        log(f"=== {proto_name} ===")
        m = xgb_default()
        m.fit(X[tr], y[tr])

        # --- SHAP (TreeExplainer) ---
        explainer = shap.TreeExplainer(m)
        shap_values = explainer.shap_values(X[te])
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        top_idx = np.argsort(mean_abs_shap)[::-1][:20]
        shap_top = [(feature_cols[i], float(mean_abs_shap[i])) for i in top_idx]
        log(f"  Top 5 SHAP features: {shap_top[:5]}")

        # --- Permutation importance (on the held-out/test side) ---
        perm = permutation_importance(m, X[te], y[te], n_repeats=30, random_state=SEED,
                                        scoring="neg_mean_absolute_error", n_jobs=4)
        perm_top_idx = np.argsort(perm.importances_mean)[::-1][:20]
        perm_top = [(feature_cols[i], float(perm.importances_mean[i]), float(perm.importances_std[i]))
                    for i in perm_top_idx]
        log(f"  Top 5 permutation-importance features: {perm_top[:5]}")

        # --- Partial dependence for the single most important feature (by SHAP) ---
        top_feat_idx = int(top_idx[0])
        pdp = partial_dependence(m, X[tr], [top_feat_idx], kind="average", grid_resolution=30)
        pdp_result = {"feature": feature_cols[top_feat_idx],
                      "grid": pdp["grid_values"][0].tolist(),
                      "average": pdp["average"][0].tolist()}

        results[proto_name] = {
            "shap_top20": shap_top,
            "permutation_top20": perm_top,
            "pdp_top_feature": pdp_result,
        }

    with open(MODELS_DIR / "interpretability_results.json", "w") as f:
        json.dump(results, f, indent=2)
    log(f"Saved {MODELS_DIR / 'interpretability_results.json'}")

    print("\n=== Summary: top-3 SHAP features per protocol ===")
    for proto_name, res in results.items():
        print(f"{proto_name}: {[f for f, v in res['shap_top20'][:3]]}")


if __name__ == "__main__":
    main()
