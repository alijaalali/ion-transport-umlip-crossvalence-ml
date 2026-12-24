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
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_protocols import protocols

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)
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
    return df, X, y


SWEEPS = {
    "RandomForest": {
        "param": "n_estimators", "grid": [50, 150, 300, 600],
        "make": lambda v: RandomForestRegressor(n_estimators=v, random_state=SEED), "scale": False,
    },
    "ExtraTrees": {
        "param": "n_estimators", "grid": [50, 150, 300, 600],
        "make": lambda v: ExtraTreesRegressor(n_estimators=v, random_state=SEED), "scale": False,
    },
    "GradientBoosting": {
        "param": "learning_rate", "grid": [0.01, 0.05, 0.1, 0.2],
        "make": lambda v: GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                       learning_rate=v, random_state=SEED), "scale": False,
    },
    "XGBoost": {
        "param": "max_depth", "grid": [2, 3, 4, 6, 8],
        "make": lambda v: XGBRegressor(n_estimators=300, max_depth=v, learning_rate=0.05,
                                         subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                                         random_state=SEED, verbosity=0), "scale": False,
    },
    "LightGBM": {
        "param": "num_leaves", "grid": [7, 15, 31, 63],
        "make": lambda v: LGBMRegressor(n_estimators=300, num_leaves=v, learning_rate=0.05,
                                          subsample=0.8, colsample_bytree=0.7, random_state=SEED,
                                          verbosity=-1), "scale": False,
    },
    "KNN": {
        "param": "n_neighbors", "grid": [3, 5, 10, 20],
        "make": lambda v: KNeighborsRegressor(n_neighbors=v), "scale": True,
    },
    "KernelRidge_RBF": {
        "param": "alpha", "grid": [0.05, 0.5, 2.0, 10.0],
        "make": lambda v: KernelRidge(kernel="rbf", alpha=v, gamma=None), "scale": True,
    },
    "SVR_RBF": {
        "param": "C", "grid": [1.0, 10.0, 50.0, 200.0],
        "make": lambda v: SVR(kernel="rbf", C=v, epsilon=0.05), "scale": True,
    },
    "SVR_Linear": {
        "param": "C", "grid": [0.01, 0.1, 1.0, 10.0],
        "make": lambda v: SVR(kernel="linear", C=v, epsilon=0.05), "scale": True,
    },
    "Ridge": {
        "param": "alpha", "grid": [0.1, 1.0, 10.0, 100.0],
        "make": lambda v: Ridge(alpha=v, random_state=SEED), "scale": True,
    },
    "Lasso": {
        "param": "alpha", "grid": [0.001, 0.01, 0.1, 1.0],
        "make": lambda v: Lasso(alpha=v, random_state=SEED, max_iter=5000), "scale": True,
    },
    "ElasticNet": {
        "param": "alpha", "grid": [0.001, 0.01, 0.1, 1.0],
        "make": lambda v: ElasticNet(alpha=v, l1_ratio=0.5, random_state=SEED, max_iter=5000), "scale": True,
    },
    "BayesianRidge": {
        "param": "alpha_1", "grid": [1e-8, 1e-6, 1e-4, 1e-2],
        "make": lambda v: BayesianRidge(alpha_1=v, lambda_1=v), "scale": True,
    },
    "MLP": {
        "param": "hidden_layer_width", "grid": [16, 32, 64, 128],
        "make": lambda v: MLPRegressor(hidden_layer_sizes=(v, v // 2 if v > 1 else 1),
                                         max_iter=2000, random_state=SEED, early_stopping=True), "scale": True,
    },
    "GaussianProcess": {
        "param": "length_scale", "grid": [0.3, 1.0, 3.0, 10.0],
        "make": lambda v: GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(length_scale=v) + WhiteKernel(noise_level=0.1),
            random_state=SEED, normalize_y=True), "scale": True,
    },
}


def fit_eval(make_fn, scale, Xtr, ytr, Xte, yte):
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    m = make_fn()
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    return mean_absolute_error(yte, pred)


def main():
    df, X, y = load_data()
    protos = protocols(df)
    mono_tr, mono_te = protos["mono_to_multi"]
    multi_tr, multi_te = protos["multi_to_mono"]

    rows = []
    for model_name, spec in SWEEPS.items():
        for val in spec["grid"]:
            make_fn = lambda v=val: spec["make"](v)
            t0 = time.time()
            mae_m2m = fit_eval(make_fn, spec["scale"], X[mono_tr], y[mono_tr], X[mono_te], y[mono_te])
            mae_x2x = fit_eval(make_fn, spec["scale"], X[multi_tr], y[multi_tr], X[multi_te], y[multi_te])
            dt = time.time() - t0
            supports = mae_m2m < mae_x2x
            rows.append({
                "model": model_name, "param": spec["param"], "value": val,
                "mono_to_multi_MAE": mae_m2m, "multi_to_mono_MAE": mae_x2x,
                "supports_claimed_direction": supports, "fit_time_s": dt,
            })
            log(f"{model_name} {spec['param']}={val}: m2m={mae_m2m:.3f} x2x={mae_x2x:.3f} "
                f"supports={supports}")

    out = pd.DataFrame(rows)
    out.to_csv(MODELS_DIR / "full_hyperparameter_sweep_all_models.csv", index=False)

    log("\n=== Direction stability summary ===")
    summary_rows = []
    for model_name, g in out.groupby("model", sort=False):
        n_support = int(g["supports_claimed_direction"].sum())
        n_total = len(g)
        stable = n_support in (0, n_total)
        summary_rows.append({"model": model_name, "n_grid_points": n_total,
                              "n_support_claimed_direction": n_support, "direction_stable": stable})
        print(f"{model_name}: {n_support}/{n_total} grid points support claimed direction "
              f"(stable={stable})")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(MODELS_DIR / "full_hyperparameter_sweep_summary.csv", index=False)
    n_unstable = int((~summary["direction_stable"]).sum())
    log(f"\nModels whose direction flips somewhere in the grid: {n_unstable}/15")


if __name__ == "__main__":
    main()
