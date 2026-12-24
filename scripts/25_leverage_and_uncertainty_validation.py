import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)
SEED = 42


def log(msg):
    print(f"\n=== {msg} ===", flush=True)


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


def xgb():
    return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbosity=0)


def leverage_cleaning_one_seed(df, X, y, seed, n_pca=20, n_remove=5):
    groups = df["reduced_formula"].to_numpy()
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr, te = next(gss.split(df, groups=groups))

    sc = StandardScaler().fit(X[tr])
    Xtr_s = sc.transform(X[tr])
    pca = PCA(n_components=min(n_pca, X.shape[1]), random_state=SEED).fit(Xtr_s)
    Ztr = pca.transform(Xtr_s)
    H = Ztr @ np.linalg.pinv(Ztr.T @ Ztr) @ Ztr.T
    leverage_tr = np.diag(H)

    baseline = xgb(); baseline.fit(X[tr], y[tr])
    mae_full = mean_absolute_error(y[te], baseline.predict(X[te]))

    order = np.argsort(leverage_tr)[::-1]
    drop_local = order[:n_remove]
    keep_local = np.ones(len(tr), bool); keep_local[drop_local] = False
    tr_clean = tr[keep_local]

    cleaned = xgb(); cleaned.fit(X[tr_clean], y[tr_clean])
    mae_clean = mean_absolute_error(y[te], cleaned.predict(X[te]))

    return {"seed": seed, "n_train": len(tr), "n_test": len(te),
            "MAE_full_train": mae_full, "MAE_leverage_cleaned_train": mae_clean,
            "pct_change": 100 * (mae_full - mae_clean) / mae_full,
            "h_star_3p_over_n": 3 * n_pca / len(tr),
            "max_leverage_in_training": float(leverage_tr.max()),
            "n_training_points_above_h_star": int((leverage_tr > 3 * n_pca / len(tr)).sum())}


def section8():
    log("8. High-leverage-point removal, corrected (train-only PCA, held-out test evaluation)")
    df, X, y = load_data()
    rows = [leverage_cleaning_one_seed(df, X, y, seed) for seed in (42, 7, 123)]
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(MODELS_DIR / "leverage_cleaning_corrected.csv", index=False)

    orig = json.load(open(MODELS_DIR / "influence_cleaning.json"))
    print(f"\nOriginal exercise, correctly reframed as error-concentration "
          f"diagnostic (not a model-improvement claim): of {orig['n_total_test']} "
          f"test points, the 5 with the largest residuals account for "
          f"{100*(orig['MAE_with_influential_points']-orig['MAE_without_influential_points'])/orig['MAE_with_influential_points']:.1f}% "
          f"of the reported test MAE.")
    return out


def section9():
    log("9. GP-native vs. bootstrap-ensemble uncertainty: extra reporting")
    uq = json.load(open(MODELS_DIR / "uq_results.json"))
    gp_cal = json.load(open(MODELS_DIR / "gp_native_calibration.json"))
    print("Keys in uq_results.json:", list(uq.keys()))
    print("Keys in gp_native_calibration.json:", list(gp_cal.keys()))

    rows = []
    for proto in ["mono_to_multi", "multi_to_mono", "random_split"]:
        ens = uq.get(proto, {})
        gp = gp_cal.get(proto, {})
        row = {"protocol": proto}
        if "sigma" in ens or "pred_std" in ens:
            sig = np.array(ens.get("sigma", ens.get("pred_std", [])))
            if sig.size:
                row["ensemble_mean_interval_width_95"] = float(np.mean(1.96 * 2 * sig))
                row["ensemble_median_interval_width_95"] = float(np.median(1.96 * 2 * sig))
        if "sigma" in gp or "pred_std" in gp:
            sig = np.array(gp.get("sigma", gp.get("pred_std", [])))
            if sig.size:
                row["gp_mean_interval_width_95"] = float(np.mean(1.96 * 2 * sig))
                row["gp_median_interval_width_95"] = float(np.median(1.96 * 2 * sig))
        rows.append(row)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(MODELS_DIR / "uncertainty_interval_widths.csv", index=False)


if __name__ == "__main__":
    section8()
    section9()
