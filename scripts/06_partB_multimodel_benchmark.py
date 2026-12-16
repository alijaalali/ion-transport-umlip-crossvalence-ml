"""
Part B, step 2: the from-scratch multi-model cross-valence benchmark.

Extends a single-RF/single-GBM cross-valence design (train on monovalent,
test zero-shot on multivalent, and the reverse) to 15 model families, on
the same Devi et al. 2025 migration-barrier dataset (621 entries). Full
feature set: Magpie composition features + crystal-class dummies + the
new structural descriptors from script 05.

Directional protocols, defined in common_protocols.py:
  mono_to_multi : train on all monovalent rows, test zero-shot on all
                  multivalent rows
  multi_to_mono : train on all multivalent rows, test zero-shot on all
                  monovalent rows
  random_split  : an 80/20 random split (pooled, both valence classes),
                  the baseline "no distribution shift" comparison

Uncertainty: source-level cluster bootstrap by reduced_formula (same unit
used in scripts 02-04) -- resample distinct compositions with
replacement, refit, re-evaluate, 200 resamples per protocol per model
(200, not 2000, because this involves refitting a model each time, unlike
scripts 02-04's zero-shot metric resampling).
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
import sys as _sys
_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common_protocols import protocols


BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)

N_BOOT = 200
SEED = 42


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_models():
    """15 model families. Tree/boosting models need no scaling; the rest
    are wrapped with a StandardScaler via the `scale` flag, applied inside
    the fit/predict helper below (not baked into a Pipeline, so the same
    scaler-fit-on-train discipline is explicit and auditable)."""
    return {
        "RandomForest": (lambda: RandomForestRegressor(n_estimators=300, max_depth=None,
                                                          n_jobs=4, random_state=SEED), False),
        "ExtraTrees": (lambda: ExtraTreesRegressor(n_estimators=300, n_jobs=4, random_state=SEED), False),
        "GradientBoosting": (lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                                  learning_rate=0.05, random_state=SEED), False),
        "XGBoost": (lambda: XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                           subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                                           n_jobs=4, random_state=SEED, verbosity=0), False),
        "LightGBM": (lambda: LGBMRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                             subsample=0.8, colsample_bytree=0.7, n_jobs=4,
                                             random_state=SEED, verbosity=-1), False),
        "KNN": (lambda: KNeighborsRegressor(n_neighbors=5), True),
        "KernelRidge_RBF": (lambda: KernelRidge(kernel="rbf", alpha=0.5, gamma=None), True),
        "SVR_RBF": (lambda: SVR(kernel="rbf", C=10.0, epsilon=0.05), True),
        "SVR_Linear": (lambda: SVR(kernel="linear", C=1.0, epsilon=0.05), True),
        "Ridge": (lambda: Ridge(alpha=1.0, random_state=SEED), True),
        "Lasso": (lambda: Lasso(alpha=0.01, random_state=SEED, max_iter=5000), True),
        "ElasticNet": (lambda: ElasticNet(alpha=0.01, l1_ratio=0.5, random_state=SEED, max_iter=5000), True),
        "BayesianRidge": (lambda: BayesianRidge(), True),
        "MLP": (lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000,
                                       random_state=SEED, early_stopping=True), True),
        "GaussianProcess": (lambda: GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
            random_state=SEED, normalize_y=True), True),
    }


def load_data():
    df = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
    feature_cols = [c for c in df.columns if c.startswith("magpie_") or c.startswith("class_")
                     or c in ("vol_per_atom", "mobile_coord_mean", "mobile_coord_min",
                               "mobile_coord_max", "mobile_nn_dist_mean", "mobile_nn_dist_min")]
    X = df[feature_cols].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    # Any all-NaN column (nanmean itself NaN) -> fill with 0.
    X = np.where(np.isnan(X), 0.0, X)
    y = df["target_Em"].to_numpy(float)
    return df, X, y, feature_cols


def fit_predict(model_fn, scale, Xtr, ytr, Xte):
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    else:
        Xtr_s, Xte_s = Xtr, Xte
    m = model_fn()
    m.fit(Xtr_s, ytr)
    return m.predict(Xte_s)


def cluster_bootstrap_refit(df, X, y, model_fn, scale, train_mask, test_mask,
                             n_boot=N_BOOT, seed=SEED):
    """Resample distinct TRAINING-side compositions with replacement, refit,
    evaluate on the (fixed, full) test side each time -- same design as
    a standard composition-grouped resampling routine."""
    train_formulas = df.loc[train_mask, "reduced_formula"].unique()
    rng = np.random.RandomState(seed)
    maes = []
    for i in range(n_boot):
        sampled = rng.choice(train_formulas, size=len(train_formulas), replace=True)
        sel = df["reduced_formula"].isin(set(sampled)).to_numpy() & train_mask
        if sel.sum() < 10:
            continue
        try:
            pred = fit_predict(model_fn, scale, X[sel], y[sel], X[test_mask])
            maes.append(mean_absolute_error(y[test_mask], pred))
        except Exception:
            continue
    return np.array(maes)


def run_one(model_name, model_fn, scale, proto_name, tr, te, df, X, y):
    pred = fit_predict(model_fn, scale, X[tr], y[tr], X[te])
    point_mae = mean_absolute_error(y[te], pred)
    point_r2 = r2_score(y[te], pred)
    boot_maes = cluster_bootstrap_refit(df, X, y, model_fn, scale, tr, te)
    ci = ([float(np.percentile(boot_maes, 2.5)), float(np.percentile(boot_maes, 97.5))]
          if len(boot_maes) > 10 else [None, None])
    res = {"MAE": float(point_mae), "R2": float(point_r2),
           "MAE_boot_mean": float(boot_maes.mean()) if len(boot_maes) else None,
           "MAE_boot_CI95": ci, "n_boot_success": int(len(boot_maes))}
    log(f"  done: {model_name} / {proto_name}: MAE={point_mae:.3f} R2={point_r2:.3f} boot95CI={ci}")
    return model_name, proto_name, res


def main():
    import os
    n_jobs = int(os.environ.get("N_JOBS", "8"))

    df, X, y, feature_cols = load_data()
    log(f"Loaded {len(df)} rows, {len(feature_cols)} features "
        f"({sum(c.startswith('magpie_') for c in feature_cols)} Magpie, "
        f"{sum(c.startswith('class_') for c in feature_cols)} crystal-class, "
        f"{sum(c in ('vol_per_atom','mobile_coord_mean','mobile_coord_min','mobile_coord_max','mobile_nn_dist_mean','mobile_nn_dist_min') for c in feature_cols)} structural)")
    log(f"Monovalent: {(~df['is_multivalent']).sum()}, Multivalent: {df['is_multivalent'].sum()}")
    log(f"Running with n_jobs={n_jobs}")

    protos = protocols(df)
    models = make_models()

    tasks = [
        (model_name, model_fn, scale, proto_name, tr, te)
        for model_name, (model_fn, scale) in models.items()
        for proto_name, (tr, te) in protos.items()
    ]
    log(f"Total (model, protocol) tasks: {len(tasks)}")

    outputs = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(run_one)(model_name, model_fn, scale, proto_name, tr, te, df, X, y)
        for (model_name, model_fn, scale, proto_name, tr, te) in tasks
    )

    results = {}
    for model_name, proto_name, res in outputs:
        results.setdefault(model_name, {})[proto_name] = res

    rows = []
    for model_name, model_res in results.items():
        rows.append({
            "model": model_name,
            "mono_to_multi_MAE": model_res["mono_to_multi"]["MAE"],
            "multi_to_mono_MAE": model_res["multi_to_mono"]["MAE"],
            "random_split_MAE": model_res["random_split"]["MAE"],
            "mono_to_multi_CI95": model_res["mono_to_multi"]["MAE_boot_CI95"],
            "multi_to_mono_CI95": model_res["multi_to_mono"]["MAE_boot_CI95"],
        })

    summary = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    log("\n=== Part B summary: directional cross-valence MAE by model (eV) ===")
    print(summary.to_string(index=False))

    with open(MODELS_DIR / "partB_results.json", "w") as f:
        json.dump(results, f, indent=2)
    summary.to_csv(MODELS_DIR / "partB_summary.csv", index=False)
    log(f"Saved {MODELS_DIR / 'partB_results.json'}")


if __name__ == "__main__":
    main()
