import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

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
    return df, X, y, feature_cols


def xgb_default():
    return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbosity=0)


STRUCT_COLS = {"vol_per_atom", "mobile_coord_mean", "mobile_coord_min",
               "mobile_coord_max", "mobile_nn_dist_mean", "mobile_nn_dist_min"}


def grouped_permutation_importance(X, y, feature_cols, tr, te, n_repeats=30, seed=SEED):
    m = xgb_default()
    m.fit(X[tr], y[tr])
    base_mae = mean_absolute_error(y[te], m.predict(X[te]))

    struct_idx = [i for i, c in enumerate(feature_cols) if c in STRUCT_COLS]
    comp_idx = [i for i, c in enumerate(feature_cols)
                if c.startswith("magpie_") or c.startswith("class_")]

    rng = np.random.RandomState(seed)
    results = {}
    for name, idx in [("structural_group", struct_idx), ("composition_group", comp_idx)]:
        deltas = []
        Xte = X[te].copy()
        for _ in range(n_repeats):
            Xp = Xte.copy()
            perm = rng.permutation(len(Xte))
            Xp[:, idx] = Xp[perm][:, idx]
            mae_p = mean_absolute_error(y[te], m.predict(Xp))
            deltas.append(mae_p - base_mae)
        results[name] = {"mean_delta_MAE": float(np.mean(deltas)),
                          "std_delta_MAE": float(np.std(deltas)), "n_features": len(idx)}
    results["base_MAE"] = float(base_mae)
    return results


def section1(df, X, y, feature_cols, protos):
    log("1. Grouped permutation importance (composition group vs. structural group)")
    out = {}
    for proto_name, (tr, te) in protos.items():
        res = grouped_permutation_importance(X, y, feature_cols, tr, te)
        out[proto_name] = res
        print(f"{proto_name}: base MAE={res['base_MAE']:.3f}; "
              f"structural-group shuffle delta={res['structural_group']['mean_delta_MAE']:.3f}"
              f"+-{res['structural_group']['std_delta_MAE']:.3f} "
              f"({res['structural_group']['n_features']} features); "
              f"composition-group shuffle delta={res['composition_group']['mean_delta_MAE']:.3f}"
              f"+-{res['composition_group']['std_delta_MAE']:.3f} "
              f"({res['composition_group']['n_features']} features)")
    json.dump(out, open(MODELS_DIR / "grouped_permutation_importance.json", "w"), indent=2)
    return out


def section2(df, feature_cols):
    log("2. Correlation matrix, top-10 SHAP-ranked features (random_split)")
    interp = json.load(open(MODELS_DIR / "interpretability_results.json"))
    top10 = [f for f, _ in interp["random_split"]["shap_top20"][:10]]
    sub = df[top10].astype(float)
    corr = sub.corr()
    corr.to_csv(MODELS_DIR / "top10_shap_feature_correlation.csv")
    print(corr.round(2).to_string())
    abs_offdiag = corr.to_numpy()[np.triu_indices(10, k=1)]
    print(f"\nMean |correlation| among top-10 features (off-diagonal): "
          f"{np.mean(np.abs(abs_offdiag)):.3f}; max |correlation|: {np.max(np.abs(abs_offdiag)):.3f}")
    return corr


def section3(df, X, y, feature_cols, protos):
    log("3. Ablation: removing vol_per_atom alone (all other features kept)")
    vol_idx = feature_cols.index("vol_per_atom")
    keep = [i for i in range(len(feature_cols)) if i != vol_idx]
    rows = []
    for proto_name, (tr, te) in protos.items():
        m_full = xgb_default(); m_full.fit(X[tr], y[tr])
        mae_full = mean_absolute_error(y[te], m_full.predict(X[te]))
        m_abl = xgb_default(); m_abl.fit(X[tr][:, keep], y[tr])
        mae_abl = mean_absolute_error(y[te], m_abl.predict(X[te][:, keep]))
        rows.append({"protocol": proto_name, "MAE_full": mae_full,
                      "MAE_without_vol_per_atom": mae_abl,
                      "pct_change": 100 * (mae_abl - mae_full) / mae_full})
        print(f"{proto_name}: full={mae_full:.3f}, without vol_per_atom={mae_abl:.3f} "
              f"({100*(mae_abl-mae_full)/mae_full:+.1f}%)")
    out = pd.DataFrame(rows)
    out.to_csv(MODELS_DIR / "vol_per_atom_single_ablation.csv", index=False)
    return out


def section5(df, X, y, feature_cols, protos, n_boot=500, seed=SEED):
    log("5. Resampling-based sensitivity: real joint feature rows, not independent sampling")
    tr, te = protos["random_split"]
    m = xgb_default(); m.fit(X[tr], y[tr])

    interp = json.load(open(MODELS_DIR / "interpretability_results.json"))
    top10 = [f for f, _ in interp["random_split"]["shap_top20"][:10]]
    top10_idx = [feature_cols.index(f) for f in top10]

    rng = np.random.RandomState(seed)
    base_rows = X[tr]
    n = len(base_rows)
    boot_idx = rng.randint(0, n, size=(n_boot, n))
    preds_boot = np.array([m.predict(base_rows[boot_idx[b]]) for b in range(n_boot)])
    total_var = preds_boot.var(axis=0).mean()

    results = {}
    for fname, fi in zip(top10, top10_idx):
        preds_shuffled = []
        for b in range(n_boot):
            rows_b = base_rows[boot_idx[b]].copy()
            perm = rng.permutation(n)
            rows_b[:, fi] = base_rows[boot_idx[b]][:, fi][perm]
            preds_shuffled.append(m.predict(rows_b))
        preds_shuffled = np.array(preds_shuffled)
        var_without = preds_shuffled.var(axis=0).mean()
        first_order_proxy = max(0.0, 1 - var_without / total_var) if total_var > 0 else 0.0
        results[fname] = float(first_order_proxy)
        print(f"{fname}: resampling-based first-order sensitivity proxy = {first_order_proxy:.4f}")

    json.dump(results, open(MODELS_DIR / "resampling_based_sensitivity.json", "w"), indent=2)
    return results


def main():
    df, X, y, feature_cols = load_data()
    protos = protocols(df)
    section1(df, X, y, feature_cols, protos)
    section2(df, feature_cols)
    section3(df, X, y, feature_cols, protos)
    section5(df, X, y, feature_cols, protos)


if __name__ == "__main__":
    main()
