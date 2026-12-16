"""
Uncertainty-quantification suite: ensemble-based epistemic uncertainty
(bootstrap ensemble of XGBoost models, same resampling unit -- reduced
composition -- as every cluster-bootstrap elsewhere in this project),
calibration curves, and coverage at three nominal confidence levels
(50/80/95%), for each of the three directional protocols.

Epistemic uncertainty: std across a 30-member bootstrap ensemble (each
member trained on a composition-level resample of the training set).
Aleatoric uncertainty: not separately modeled here (this dataset has a
single DFT-NEB value per path, no repeated-measurement structure within
a path the way some experimental benchmark datasets have), so only
epistemic uncertainty is reported -- stated as such explicitly, not
silently conflated with a combined/total uncertainty.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from scipy.stats import norm

warnings.filterwarnings("ignore")
import sys as _sys
_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common_protocols import protocols


BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
SEED = 42
N_ENSEMBLE = 30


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


def xgb_member(seed):
    return XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.07,
                          subsample=0.7, colsample_bytree=0.6, reg_lambda=1.0,
                          n_jobs=2, random_state=seed, verbosity=0)


def bootstrap_ensemble_predict(df, X, y, train_mask, test_mask, n_members=N_ENSEMBLE):
    formulas = df.loc[train_mask, "reduced_formula"].unique()
    rng = np.random.RandomState(SEED)
    preds = []
    for i in range(n_members):
        sampled = rng.choice(formulas, size=len(formulas), replace=True)
        sel = df["reduced_formula"].isin(set(sampled)).to_numpy() & train_mask
        m = xgb_member(seed=i)
        m.fit(X[sel], y[sel])
        preds.append(m.predict(X[test_mask]))
    preds = np.array(preds)  # (n_members, n_test)
    return preds.mean(axis=0), preds.std(axis=0), preds


def calibration_coverage(y_true, mu, sigma, levels=(0.5, 0.8, 0.95)):
    out = {}
    for lvl in levels:
        z = norm.ppf(0.5 + lvl / 2)
        lo, hi = mu - z * sigma, mu + z * sigma
        covered = np.mean((y_true >= lo) & (y_true <= hi))
        out[f"nominal_{int(lvl*100)}pct"] = {"empirical_coverage": float(covered)}
    return out


def main():
    df, X, y, feature_cols = load_data()
    protos = protocols(df)
    results = {}
    for proto_name, (tr, te) in protos.items():
        log(f"=== {proto_name}: {N_ENSEMBLE}-member bootstrap ensemble ===")
        mu, sigma, _ = bootstrap_ensemble_predict(df, X, y, tr, te)
        cov = calibration_coverage(y[te], mu, sigma)
        mae = float(np.mean(np.abs(mu - y[te])))
        # Does uncertainty correlate with actual error? Useful-ranking check:
        # uncertainty can still be useful for ranking predictions even when
        # it is not perfectly calibrated.
        abs_err = np.abs(mu - y[te])
        from scipy.stats import spearmanr
        rho, pval = spearmanr(sigma, abs_err)
        results[proto_name] = {
            "ensemble_MAE": mae,
            "mean_epistemic_sigma": float(sigma.mean()),
            "calibration_coverage": cov,
            "uncertainty_error_spearman_rho": float(rho),
            "uncertainty_error_spearman_p": float(pval),
        }
        log(f"  MAE={mae:.3f}, mean sigma={sigma.mean():.3f}, "
            f"coverage@95%={cov['nominal_95pct']['empirical_coverage']:.3f}, "
            f"uncertainty-error rank corr rho={rho:.3f} (p={pval:.3g})")

    with open(MODELS_DIR / "uq_results.json", "w") as f:
        json.dump(results, f, indent=2)
    log(f"Saved {MODELS_DIR / 'uq_results.json'}")

    print("\n=== Calibration summary (nominal vs empirical coverage) ===")
    for proto_name, res in results.items():
        print(proto_name, {k: v["empirical_coverage"] for k, v in res["calibration_coverage"].items()},
              "rho(sigma, |error|)=", round(res["uncertainty_error_spearman_rho"], 3))


if __name__ == "__main__":
    main()
