"""
SHAP pairwise feature-interaction-value heatmap, scoped to the
multi_to_mono protocol -- the one direction that fails to beat the
naive training-mean baseline. Restricted to XGBoost because interaction
values are a TreeExplainer-specific capability.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_protocols import protocols
from display_names import pretty_feature_column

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
    return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
                          n_jobs=4, random_state=SEED, verbosity=0)


df, X, y, feature_cols = load_data()
protos = protocols(df)
tr, te = protos["multi_to_mono"]

model = xgb_default().fit(X[tr], y[tr])

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X[tr])
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top10_idx = np.argsort(mean_abs_shap)[::-1][:10]
top10 = [feature_cols[i] for i in top10_idx]

rng = np.random.default_rng(0)
sample_n = min(250, tr.sum())
sample_idx = rng.choice(np.where(tr)[0], size=sample_n, replace=False)
X_sample = X[sample_idx]

interaction_values = explainer.shap_interaction_values(X_sample)  # (n, p, p)
inter_sub = interaction_values[:, top10_idx, :][:, :, top10_idx]
mean_abs_inter = np.abs(inter_sub).mean(axis=0)

labels = [pretty_feature_column(f) for f in top10]
inter_df = pd.DataFrame(mean_abs_inter, index=labels, columns=labels)
inter_df.to_csv(TABLES_DIR / "shap_interaction_top10_multi_to_mono.csv")
print(inter_df.round(3).to_string())

fig, ax = plt.subplots(figsize=(11.5, 10.0))
im = ax.imshow(mean_abs_inter, cmap="viridis")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=11)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=11)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{mean_abs_inter[i, j]:.3f}", ha="center", va="center", fontsize=10,
                color="white" if mean_abs_inter[i, j] < mean_abs_inter.max() * 0.6 else "black")
cbar = fig.colorbar(im, ax=ax, label="Mean |SHAP interaction value| (eV)", fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=11)
cbar.set_label("Mean |SHAP interaction value| (eV)", fontsize=12)
ax.set_title(f"SHAP pairwise feature-interaction strength, top-10 features\n"
             f"Multi$\\to$mono protocol, XGBoost, training-set sample ($n$={sample_n})", fontsize=13)
fig.tight_layout()
fig.savefig(FIG_DIR / "si_fig_shap_interaction_multi_to_mono.png", dpi=280, bbox_inches="tight")
print("saved figures/si_fig_shap_interaction_multi_to_mono.png")
