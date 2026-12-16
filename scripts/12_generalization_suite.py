"""
Data & generalization suite:
  (1) Learning curves / sample-size scaling: MAE vs. training-set fraction,
      for each protocol, composition-grouped subsampling (never split a
      composition's own rows across the curve's "seen" vs "unseen" part).
  (2) Sobol global sensitivity (variance-based, first-order S_i and
      total-order S_Ti) on the top 10 SHAP features from script 09, using
      a cheap Saltelli-style resampling scheme over a fitted XGBoost
      surrogate (S_i = Var[E(Y|X_i)]/Var(Y)).
  (3) Robustness / adversarial stress test: inject increasing levels of
      Gaussian noise into the feature matrix at prediction time (model
      stays fixed, trained on clean data) and track MAE degradation --
      tests whether the directional asymmetry is also a robustness gap,
      not just a point-estimate accuracy gap.
  (4) Data-leakage / confounder check: explicit, mechanical check that no
      reduced-composition group straddles both the train and test side of
      any protocol (the thing composition-grouped splitting is supposed to
      guarantee), plus a duplicate-row check (identical feature vectors
      appearing more than once) that would silently inflate apparent
      accuracy if present.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error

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


def xgb_default(seed=SEED):
    return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                          n_jobs=2, random_state=seed, verbosity=0)


# ---------------------------------------------------------------- (1)
def learning_curves(df, X, y, protos, fractions=(0.1, 0.2, 0.4, 0.6, 0.8, 1.0), n_rep=5):
    rows = []
    for proto_name, (tr, te) in protos.items():
        formulas = df.loc[tr, "reduced_formula"].unique()
        for frac in fractions:
            n_take = max(5, int(round(frac * len(formulas))))
            maes = []
            for rep in range(n_rep):
                rng = np.random.RandomState(1000 * rep + int(frac * 100))
                chosen = rng.choice(formulas, size=n_take, replace=False)
                sel = df["reduced_formula"].isin(set(chosen)).to_numpy() & tr
                if sel.sum() < 10:
                    continue
                m = xgb_default(seed=rep)
                m.fit(X[sel], y[sel])
                pred = m.predict(X[te])
                maes.append(mean_absolute_error(y[te], pred))
            rows.append({"protocol": proto_name, "train_fraction": frac,
                         "n_train_compositions": n_take,
                         "MAE_mean": float(np.mean(maes)), "MAE_std": float(np.std(maes))})
        log(f"  learning curve done: {proto_name}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (2)
def sobol_sensitivity(X, y, feature_cols, top_features, n_samples=512, seed=SEED):
    """Saltelli-style first-order and total-order Sobol indices over a
    fitted XGBoost surrogate, varying only the given top features within
    their observed [min, max] range and holding all others at their
    per-row observed value (a standard surrogate-model Sobol setup when
    the true simulator -- here, DFT-NEB -- is too expensive to re-run)."""
    m = xgb_default()
    m.fit(X, y)
    rng = np.random.RandomState(seed)
    idx_top = [feature_cols.index(f) for f in top_features]
    k = len(idx_top)

    A = X[rng.choice(len(X), n_samples, replace=True)].copy()
    B = X[rng.choice(len(X), n_samples, replace=True)].copy()
    # randomize only the top-feature columns within the pooled empirical range
    for j in idx_top:
        lo, hi = X[:, j].min(), X[:, j].max()
        A[:, j] = rng.uniform(lo, hi, n_samples)
        B[:, j] = rng.uniform(lo, hi, n_samples)

    fA = m.predict(A)
    fB = m.predict(B)
    var_y = np.var(np.concatenate([fA, fB]))

    results = {}
    for pos, j in enumerate(idx_top):
        AB = A.copy()
        AB[:, j] = B[:, j]
        fAB = m.predict(AB)
        Si = np.mean(fB * (fAB - fA)) / var_y if var_y > 0 else np.nan
        STi = 0.5 * np.mean((fA - fAB) ** 2) / var_y if var_y > 0 else np.nan
        results[feature_cols[j]] = {"S_i": float(Si), "S_Ti": float(STi)}
    return results


# ---------------------------------------------------------------- (3)
def noise_robustness(X, y, tr, te, noise_levels=(0.0, 0.05, 0.1, 0.2, 0.5)):
    m = xgb_default()
    m.fit(X[tr], y[tr])
    feat_std = X[tr].std(axis=0)
    rng = np.random.RandomState(SEED)
    rows = []
    for level in noise_levels:
        maes = []
        for rep in range(10):
            noisy = X[te] + rng.normal(0, level, X[te].shape) * feat_std[None, :]
            pred = m.predict(noisy)
            maes.append(mean_absolute_error(y[te], pred))
        rows.append({"noise_level_frac_of_feature_std": level,
                     "MAE_mean": float(np.mean(maes)), "MAE_std": float(np.std(maes))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (4)
def leakage_check(df, protos):
    report = {}
    for proto_name, (tr, te) in protos.items():
        tr_formulas = set(df.loc[tr, "reduced_formula"])
        te_formulas = set(df.loc[te, "reduced_formula"])
        overlap = tr_formulas & te_formulas
        report[proto_name] = {"n_overlapping_compositions": len(overlap),
                              "overlap_examples": list(overlap)[:10]}
    dup_check = df.duplicated(subset=["reduced_formula", "crystal_class", "target_Em"]).sum()
    report["exact_duplicate_rows"] = int(dup_check)
    return report


def main():
    df, X, y, feature_cols = load_data()
    protos = protocols(df)

    log("=== (4) Data leakage / confounder check ===")
    leak = leakage_check(df, protos)
    print(json.dumps(leak, indent=2))

    log("=== (1) Learning curves ===")
    lc = learning_curves(df, X, y, protos)
    lc.to_csv(MODELS_DIR / "learning_curves.csv", index=False)
    print(lc.to_string(index=False))

    log("=== (3) Noise-injection robustness ===")
    robustness = {}
    for proto_name, (tr, te) in protos.items():
        robustness[proto_name] = noise_robustness(X, y, tr, te)
        print(f"\n{proto_name}:")
        print(robustness[proto_name].to_string(index=False))
    with pd.ExcelWriter(MODELS_DIR / "noise_robustness.xlsx") as writer:
        for proto_name, dfr in robustness.items():
            dfr.to_excel(writer, sheet_name=proto_name, index=False)

    log("=== (2) Sobol sensitivity (top 10 SHAP features) ===")
    with open(MODELS_DIR / "interpretability_results.json") as f:
        interp = json.load(f)
    top_feats = [f for f, v in interp["random_split"]["shap_top20"][:10]]
    sobol = sobol_sensitivity(X, y, feature_cols, top_feats)
    print(json.dumps(sobol, indent=2))

    with open(MODELS_DIR / "generalization_suite_results.json", "w") as f:
        json.dump({"leakage_check": leak, "sobol_sensitivity": sobol}, f, indent=2)
    log(f"Saved generalization_suite_results.json, learning_curves.csv, noise_robustness.xlsx")


if __name__ == "__main__":
    main()
