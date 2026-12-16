"""
Part B, step 3: composition-only vs structural-only vs combined feature
ablation. Tests whether adding real 3D-structure-derived information
(the new Voronoi/geometric descriptors from script 05) changes the
cross-valence transfer pattern, or makes extrapolation worse the way
NEB-pathway-derived features have been reported to do elsewhere.

Three feature sets, same 619-row dataset, same 3 directional protocols:
  magpie_only   : the 132 Magpie composition features + class dummies only
  structural_only: the 6 new Voronoi/geometric descriptors only
  combined      : both together (same as script 06's main run)

Models: a representative subset spanning the behaviors seen in script 06
(XGBoost -- best overall; RandomForest -- the paper-12-style baseline;
KernelRidge_RBF -- the one model whose direction FLIPPED in script 06, the
most interesting case to check for feature-set sensitivity).
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"

N_BOOT = 200
SEED = 42

STRUCT_COLS = ["vol_per_atom", "mobile_coord_mean", "mobile_coord_min",
               "mobile_coord_max", "mobile_nn_dist_mean", "mobile_nn_dist_min"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_models():
    return {
        "XGBoost": (lambda: XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                           subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                                           n_jobs=4, random_state=SEED, verbosity=0), False),
        "RandomForest": (lambda: RandomForestRegressor(n_estimators=300, n_jobs=4,
                                                          random_state=SEED), False),
        "KernelRidge_RBF": (lambda: KernelRidge(kernel="rbf", alpha=0.5, gamma=None), True),
    }


def load_data():
    df = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
    magpie_class_cols = [c for c in df.columns if c.startswith("magpie_") or c.startswith("class_")]
    feature_sets = {
        "magpie_only": magpie_class_cols,
        "structural_only": STRUCT_COLS,
        "combined": magpie_class_cols + STRUCT_COLS,
    }
    y = df["target_Em"].to_numpy(float)
    return df, feature_sets, y


def protocols(df):
    mono = (~df["is_multivalent"]).to_numpy()
    multi = df["is_multivalent"].to_numpy()
    return {"mono_to_multi": (mono, multi), "multi_to_mono": (multi, mono)}


def get_X(df, cols):
    X = df[cols].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    X = np.where(np.isnan(X), 0.0, X)
    return X


def fit_predict(model_fn, scale, Xtr, ytr, Xte):
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    m = model_fn()
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def cluster_bootstrap_refit(df, X, y, model_fn, scale, train_mask, test_mask, n_boot=N_BOOT, seed=SEED):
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


def run_one(model_name, model_fn, scale, feat_name, proto_name, X, y, df, tr, te):
    pred = fit_predict(model_fn, scale, X[tr], y[tr], X[te])
    point_mae = mean_absolute_error(y[te], pred)
    boot = cluster_bootstrap_refit(df, X, y, model_fn, scale, tr, te)
    ci = ([float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
          if len(boot) > 10 else [None, None])
    log(f"  done: {model_name} / {feat_name} / {proto_name}: MAE={point_mae:.3f} CI={ci}")
    return model_name, feat_name, proto_name, {"MAE": float(point_mae), "CI95": ci}


def main():
    import os
    n_jobs = int(os.environ.get("N_JOBS", "8"))
    df, feature_sets, y = load_data()
    protos = protocols(df)
    models = make_models()

    tasks = []
    for model_name, (model_fn, scale) in models.items():
        for feat_name, cols in feature_sets.items():
            X = get_X(df, cols)
            for proto_name, (tr, te) in protos.items():
                tasks.append((model_name, model_fn, scale, feat_name, proto_name, X, tr, te))
    log(f"Total tasks: {len(tasks)}")

    outputs = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(run_one)(mn, mf, sc, fn, pn, X, y, df, tr, te)
        for (mn, mf, sc, fn, pn, X, tr, te) in tasks
    )

    rows = []
    for model_name, feat_name, proto_name, res in outputs:
        rows.append({"model": model_name, "feature_set": feat_name, "protocol": proto_name,
                      "MAE": res["MAE"], "CI95": res["CI95"]})
    out = pd.DataFrame(rows)
    pivot = out.pivot_table(index=["model", "feature_set"], columns="protocol", values="MAE")
    pd.set_option("display.width", 200)
    print("\n=== Feature ablation: directional MAE by feature set (eV) ===")
    print(pivot.to_string())

    out.to_csv(MODELS_DIR / "feature_ablation_results.csv", index=False)
    log(f"Saved {MODELS_DIR / 'feature_ablation_results.csv'}")


if __name__ == "__main__":
    main()
