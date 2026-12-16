"""
Diagnostics & trade-offs suite:
  (1) Subgroup / slice analysis: MAE by crystal_class and by DFT-barrier
      magnitude tercile, for each protocol (extends script 04's mono-vs-
      multi-within-bin check, done earlier for the uMLIP reanalysis, to
      Part B's own from-scratch models).
  (2) Error / failure-mode analysis: the worst-10 individual predictions
      per protocol (residual inspection), with their composition, valence,
      and DFT barrier, for a concrete "what actually fails" table.
  (3) Bias-variance decomposition: via repeated composition-grouped
      bootstrap refits (reusing the same resampling unit as everywhere
      else), decomposing mean-squared test error into
      Bias^2 + Variance + (irreducible, not estimated here since there is
      one DFT label per path): E[(y-f^)^2] = Bias[f^]^2 + Var[f^] + sigma^2, averaged over
      independent bootstrap refits.
  (4) Hyperparameter / architecture sensitivity sweep: a small grid over
      XGBoost's max_depth and n_estimators, on the mono_to_multi protocol
      (the hardest/most informative one), to check whether the asymmetry
      finding is an artifact of one specific hyperparameter choice.
  (5) Pareto frontier / accuracy-vs-cost trade-off and (6) computational-
      complexity/runtime scaling: both read directly from script 08's
      already-collected full_metrics_results.json (MAE, fit_time_s,
      n_params_proxy per model) -- no new training needed.
"""
import json
import time
import warnings
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_protocols import protocols
from metrics_full import full_metrics

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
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


def xgb_default(**kw):
    params = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.7, reg_lambda=1.0, n_jobs=2, random_state=SEED, verbosity=0)
    params.update(kw)
    return XGBRegressor(**params)


# ---------------------------------------------------------------- (1)+(2)
def subgroup_and_failure_analysis(df, X, y, protos):
    sub_rows, fail_rows = [], []
    for proto_name, (tr, te) in protos.items():
        m = xgb_default()
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        d = df.loc[te].copy()
        d["pred"] = pred
        d["abs_err"] = np.abs(pred - y[te])
        d["signed_err"] = pred - y[te]

        for cc, g in d.groupby("crystal_class"):
            if len(g) < 3:
                continue
            sub_rows.append({"protocol": proto_name, "slice_type": "crystal_class", "slice": cc,
                             "n": len(g), "MAE": float(g["abs_err"].mean())})
        d["mag_bin"] = pd.qcut(d["target_Em"], q=3, labels=["low", "mid", "high"], duplicates="drop")
        for mb, g in d.groupby("mag_bin", observed=True):
            sub_rows.append({"protocol": proto_name, "slice_type": "DFT_magnitude_tercile", "slice": str(mb),
                             "n": len(g), "MAE": float(g["abs_err"].mean())})

        worst = d.nlargest(10, "abs_err")[["sys_name", "formula", "mobile_cation", "is_multivalent",
                                            "crystal_class", "target_Em", "pred", "abs_err"]]
        worst["protocol"] = proto_name
        fail_rows.append(worst)
        log(f"  subgroup/failure analysis done: {proto_name}")
    return pd.DataFrame(sub_rows), pd.concat(fail_rows, ignore_index=True)


# ---------------------------------------------------------------- (3)
def bias_variance_decomposition(df, X, y, protos, n_boot=100):
    rows = []
    for proto_name, (tr, te) in protos.items():
        train_formulas = df.loc[tr, "reduced_formula"].unique()
        preds = np.zeros((n_boot, te.sum()))
        rng = np.random.RandomState(SEED)
        for b in range(n_boot):
            sampled = rng.choice(train_formulas, size=len(train_formulas), replace=True)
            sel = df["reduced_formula"].isin(set(sampled)).to_numpy() & tr
            m = xgb_default(random_state=b)
            m.fit(X[sel], y[sel])
            preds[b] = m.predict(X[te])
        mean_pred = preds.mean(axis=0)
        y_te = y[te]
        bias_sq = float(np.mean((mean_pred - y_te) ** 2))
        variance = float(np.mean(preds.var(axis=0)))
        expected_mse = float(np.mean((preds - y_te[None, :]) ** 2))
        rows.append({"protocol": proto_name, "expected_MSE": expected_mse,
                     "bias_squared": bias_sq, "variance": variance,
                     "bias_sq_plus_var": bias_sq + variance,
                     "bias_fraction": bias_sq / expected_mse if expected_mse else np.nan,
                     "variance_fraction": variance / expected_mse if expected_mse else np.nan})
        log(f"  bias-variance done: {proto_name}: bias^2={bias_sq:.3f} var={variance:.3f}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (4)
def hyperparameter_sweep(df, X, y, protos, depths=(2, 3, 4, 6, 8), n_estimators_grid=(50, 150, 300, 600)):
    rows = []
    tr, te = protos["mono_to_multi"]
    for depth, n_est in product(depths, n_estimators_grid):
        t0 = time.time()
        m = xgb_default(max_depth=depth, n_estimators=n_est)
        m.fit(X[tr], y[tr])
        fit_time = time.time() - t0
        pred = m.predict(X[te])
        mae = float(np.mean(np.abs(pred - y[te])))
        rows.append({"max_depth": depth, "n_estimators": n_est, "MAE_mono_to_multi": mae,
                     "fit_time_s": fit_time})
    log("  hyperparameter sweep done")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (5)+(6)
def pareto_and_runtime(models_dir):
    with open(models_dir / "full_metrics_results.json") as f:
        full = json.load(f)
    rows = []
    for model_name, protos_dict in full.items():
        for proto_name, m in protos_dict.items():
            rows.append({"model": model_name, "protocol": proto_name,
                         "MAE": m["MAE"], "fit_time_s": m["fit_time_s"],
                         "n_params_proxy": m.get("n_params_proxy")})
    df = pd.DataFrame(rows)
    pareto_rows = []
    for proto_name, g in df.groupby("protocol"):
        g = g.sort_values("fit_time_s")
        best_mae_so_far = np.inf
        for _, row in g.iterrows():
            if row["MAE"] < best_mae_so_far:
                best_mae_so_far = row["MAE"]
                pareto_rows.append({**row.to_dict(), "pareto_optimal": True})
    pareto_df = pd.DataFrame(pareto_rows)
    return df, pareto_df


def main():
    df, X, y, feature_cols = load_data()
    protos = protocols(df)

    log("=== (1)+(2) Subgroup/slice + failure-mode analysis ===")
    sub_df, fail_df = subgroup_and_failure_analysis(df, X, y, protos)
    sub_df.to_csv(MODELS_DIR / "subgroup_slice_analysis.csv", index=False)
    fail_df.to_csv(MODELS_DIR / "worst_predictions.csv", index=False)
    print(sub_df.to_string(index=False))

    log("=== (3) Bias-variance decomposition ===")
    bv_df = bias_variance_decomposition(df, X, y, protos, n_boot=100)
    bv_df.to_csv(MODELS_DIR / "bias_variance_decomposition.csv", index=False)
    print(bv_df.to_string(index=False))

    log("=== (4) Hyperparameter sensitivity sweep (XGBoost, mono_to_multi) ===")
    hp_df = hyperparameter_sweep(df, X, y, protos)
    hp_df.to_csv(MODELS_DIR / "hyperparameter_sweep.csv", index=False)
    print(hp_df.to_string(index=False))

    log("=== (5)+(6) Pareto frontier + computational complexity (from script 08 data) ===")
    full_df, pareto_df = pareto_and_runtime(MODELS_DIR)
    full_df.to_csv(MODELS_DIR / "runtime_complexity_full.csv", index=False)
    pareto_df.to_csv(MODELS_DIR / "pareto_frontier.csv", index=False)
    print(pareto_df.to_string(index=False))

    log("Saved all diagnostics-suite outputs to models/")


if __name__ == "__main__":
    main()
