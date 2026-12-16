"""
Full-metric-suite benchmark: same 15 model families x 3 directional
protocols as script 06, but reporting the COMPLETE error-metric set
(scripts/metrics_full.py -- every scale-dependent, percentage/relative,
and goodness-of-fit metric, matching papers 26/29's own house convention)
for every (model, protocol) combination, not just MAE/R2.

Also records wall-clock fit time per model (computational-complexity /
runtime-scaling raw data, used later by script 13's Pareto-frontier and
runtime-scaling analysis) and the fitted parameter count where available.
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
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from joblib import Parallel, delayed

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics_full import full_metrics

warnings.filterwarnings("ignore")
import sys as _sys
_sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common_protocols import protocols


BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
SEED = 42


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_models():
    return {
        "RandomForest": (lambda: RandomForestRegressor(n_estimators=300, n_jobs=2, random_state=SEED), False),
        "ExtraTrees": (lambda: ExtraTreesRegressor(n_estimators=300, n_jobs=2, random_state=SEED), False),
        "GradientBoosting": (lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                                  learning_rate=0.05, random_state=SEED), False),
        "XGBoost": (lambda: XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                           subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                                           n_jobs=2, random_state=SEED, verbosity=0), False),
        "LightGBM": (lambda: LGBMRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                             subsample=0.8, colsample_bytree=0.7, n_jobs=2,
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
    X = np.where(np.isnan(X), 0.0, X)
    y = df["target_Em"].to_numpy(float)
    return df, X, y, feature_cols


def run_one(model_name, model_fn, scale, proto_name, tr, te, X, y, n_features):
    if scale:
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    else:
        Xtr, Xte = X[tr], X[te]
    t0 = time.time()
    m = model_fn()
    m.fit(Xtr, y[tr])
    fit_time = time.time() - t0
    t1 = time.time()
    pred = m.predict(Xte)
    predict_time = time.time() - t1
    metrics = full_metrics(y[te], pred, y_train=y[tr], n_features=n_features)
    metrics["fit_time_s"] = fit_time
    metrics["predict_time_s"] = predict_time
    n_params = None
    if hasattr(m, "n_estimators"):
        n_params = int(getattr(m, "n_estimators"))
    elif hasattr(m, "support_"):
        n_params = int(len(m.support_))
    elif hasattr(m, "coefs_"):
        n_params = int(sum(w.size for w in m.coefs_))
    metrics["n_params_proxy"] = n_params
    log(f"  done: {model_name} / {proto_name}: MAE={metrics['MAE']:.3f} R2={metrics['R2']:.3f} "
        f"fit_time={fit_time:.2f}s")
    return model_name, proto_name, metrics


def main():
    import os
    n_jobs = int(os.environ.get("N_JOBS", "8"))
    df, X, y, feature_cols = load_data()
    log(f"Loaded {len(df)} rows, {len(feature_cols)} features")

    protos = protocols(df)
    models = make_models()
    tasks = [(mn, mf, sc, pn, tr, te) for mn, (mf, sc) in models.items()
              for pn, (tr, te) in protos.items()]
    log(f"Total tasks: {len(tasks)}")

    outputs = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(run_one)(mn, mf, sc, pn, tr, te, X, y, len(feature_cols))
        for (mn, mf, sc, pn, tr, te) in tasks
    )

    results = {}
    for model_name, proto_name, metrics in outputs:
        results.setdefault(model_name, {})[proto_name] = metrics

    with open(MODELS_DIR / "full_metrics_results.json", "w") as f:
        json.dump(results, f, indent=2)

    rows = []
    for model_name, proto_dict in results.items():
        for proto_name, m in proto_dict.items():
            row = {"model": model_name, "protocol": proto_name}
            row.update(m)
            rows.append(row)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(MODELS_DIR / "full_metrics_results.csv", index=False)
    log(f"Saved {MODELS_DIR / 'full_metrics_results.json'} and .csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== MAE / RMSE / R2 / MAPE / SMAPE / MASE summary ===")
    print(out_df[["model", "protocol", "MAE", "RMSE", "R2", "MAPE", "SMAPE", "MASE", "fit_time_s"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
