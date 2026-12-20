"""
Cumulative-frequency-of-error plot (empirical CDF of absolute error) for
the directional benchmark, one curve per protocol (mono_to_multi,
multi_to_mono, random_split), XGBoost. Reuses the same lightweight
XGBoost-refit pattern already established in 09_interpretability_suite.py
(a few quick fits on ~600 rows, not heavy compute).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_protocols import protocols
from display_names import pretty_protocol

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
FIG_DIR = BASE / "figures"
TABLES_DIR = BASE / "tables"
FIG_DIR.mkdir(exist_ok=True)
TABLES_DIR.mkdir(exist_ok=True)
SEED = 42

PROTO_COLORS = {"mono_to_multi": "#2b6cb0", "multi_to_mono": "#c05621", "random_split": "#4a5568"}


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


def xgb_default():
    return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                          n_jobs=4, random_state=SEED, verbosity=0)


df, X, y = load_data()
protos = protocols(df)

fig, ax = plt.subplots(figsize=(7.5, 6))
summary_rows = []

for proto_name, (tr, te) in protos.items():
    m = xgb_default()
    m.fit(X[tr], y[tr])
    pred = m.predict(X[te])
    abs_err = np.abs(y[te] - pred)

    x = np.sort(abs_err)
    cy = np.arange(1, len(x) + 1) / len(x) * 100
    ax.plot(x, cy, color=PROTO_COLORS[proto_name], lw=2, label=pretty_protocol(proto_name))

    p70, p90 = np.percentile(abs_err, 70), np.percentile(abs_err, 90)
    summary_rows.append({"protocol": proto_name, "n": int(te.sum()),
                          "p70_abs_err_eV": p70, "p90_abs_err_eV": p90, "max_abs_err_eV": abs_err.max()})
    print(f"{proto_name} (n={int(te.sum())}): 70th pct abs err={p70:.3g} eV, 90th pct abs err={p90:.3g} eV")

ax.set_xlabel("Absolute error threshold (eV)")
ax.set_ylabel("Cumulative percent of test-set predictions below threshold")
ax.set_title("Cumulative error-frequency, XGBoost, all three protocols")
for ref in [70, 90]:
    ax.axhline(ref, color="#474747", lw=0.8, ls=":")
ax.legend(frameon=True, edgecolor="black", fancybox=False, fontsize=9.5, loc="lower right")
fig.tight_layout()
right = ax.get_xlim()[1]
for ref in [70, 90]:
    ax.text(right * 0.995, ref, f"{ref}%", fontsize=8.5, color="#474747", va="bottom", ha="right")
fig.savefig(FIG_DIR / "si_fig_cumulative_error.png", dpi=280, bbox_inches="tight")
print("saved figures/si_fig_cumulative_error.png")

pd.DataFrame(summary_rows).to_csv(TABLES_DIR / "cumulative_error_summary.csv", index=False)
print("saved tables/cumulative_error_summary.csv")
