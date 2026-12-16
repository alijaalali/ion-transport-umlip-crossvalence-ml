"""
Additional analyses and figures beyond the core benchmark, each showing
genuinely new information rather than a re-plot of an existing figure's
own numbers in a different chart type.

New analyses this script runs (not done by any earlier script here):
  (A) Leave-one-cation-out extrapolation (finer-grained than the binary
      mono/multi split already tested): for each individual mobile
      cation with enough rows, train on every OTHER cation and test
      zero-shot on the held-out one.
  (B) Taylor diagram inputs: refit all 15 models on the random_split
      protocol only (point fit, no bootstrap) and record each model's
      prediction correlation and standard deviation against the true
      values -- not previously saved anywhere (script 08 saved only
      error metrics, not the raw predictions/correlation structure).
  (C) Williams-plot leverage/applicability-domain diagnostic: hat-matrix
      leverage (in a reduced PCA space) vs. standardized residual,
      XGBoost, random_split.

Figures built (all new, none duplicating an existing figure's content):
  1. Per-cation sample counts (full 9-cation breakdown, not just mono/multi)
  2. DFT migration-barrier distribution by valence (histogram)
  3. Leave-one-cation-out MAE bar chart
  4. Predicted-vs-true parity plot, XGBoost, all 3 protocols
  5. Residuals vs. predicted value, XGBoost, all 3 protocols
  6. Sobol sensitivity bar chart (first- vs. total-order)
  7. Partial-dependence curve, top feature, all 3 protocols
  8. Hyperparameter-sweep heatmap (XGBoost, depth x n_estimators)
  9. Noise-injection dose-response curve
  10. PCA explained-variance scree plot
  11. Williams plot (leverage vs. standardized residual)
  12. Taylor diagram, all 15 models, random_split
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_protocols import protocols
from display_names import pretty_protocol, pretty_model, pretty_feature_column

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
FIG_DIR = BASE / "figures"
SEED = 42

COLOR_MONO = "#2b6cb0"
COLOR_MULTI = "#c05621"
COLOR_NEUTRAL = "#4a5568"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                      "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})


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


# ================================================================ (A)
def leave_one_cation_out(df, X, y, min_n=10):
    rows = []
    cation_counts = df["mobile_cation"].value_counts()
    for cation, n in cation_counts.items():
        if n < min_n:
            continue
        te = (df["mobile_cation"] == cation).to_numpy()
        tr = ~te
        m = xgb_default()
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        mae = float(np.mean(np.abs(pred - y[te])))
        rows.append({"cation": cation, "n_test": int(n), "MAE": mae,
                     "valence": int(df.loc[te, "valence"].iloc[0])})
        log(f"  leave-one-cation-out: {cation} (n={n}): MAE={mae:.3f}")
    return pd.DataFrame(rows).sort_values("MAE")


# ================================================================ (B)
def all_models_dict():
    return {
        "RandomForest": (lambda: RandomForestRegressor(n_estimators=300, n_jobs=2, random_state=SEED), False),
        "ExtraTrees": (lambda: ExtraTreesRegressor(n_estimators=300, n_jobs=2, random_state=SEED), False),
        "GradientBoosting": (lambda: GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                                  learning_rate=0.05, random_state=SEED), False),
        "XGBoost": (lambda: xgb_default(), False),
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


def taylor_diagram_data(df, X, y, protos):
    tr, te = protos["random_split"]
    models = all_models_dict()
    rows = []
    for name, (fn, scale) in models.items():
        if scale:
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        else:
            Xtr, Xte = X[tr], X[te]
        m = fn()
        m.fit(Xtr, y[tr])
        pred = m.predict(Xte)
        corr = float(np.corrcoef(pred, y[te])[0, 1])
        rows.append({"model": name, "corr": corr, "std_pred": float(np.std(pred)),
                     "std_true": float(np.std(y[te]))})
        log(f"  Taylor-diagram fit: {name}: corr={corr:.3f}")
    return pd.DataFrame(rows)


def xgb_predictions_all_protocols(df, X, y, protos):
    out = {}
    for proto_name, (tr, te) in protos.items():
        m = xgb_default()
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        out[proto_name] = {"y_true": y[te], "y_pred": pred, "test_idx": te}
    return out


# ================================================================ (C)
def williams_plot_data(X, y, pred_dict, n_pca=20):
    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    pca = PCA(n_components=min(n_pca, X.shape[1]), random_state=SEED)
    Z = pca.fit_transform(Xs)
    H = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
    leverage_all = np.diag(H)

    te = pred_dict["test_idx"]
    y_true = pred_dict["y_true"]
    y_pred = pred_dict["y_pred"]
    resid = y_true - y_pred
    mse = np.mean(resid ** 2)
    lev_te = leverage_all[te]
    std_resid = resid / np.sqrt(mse * np.clip(1 - lev_te, 0.01, None))
    h_star = 3 * n_pca / len(X)
    return lev_te, std_resid, h_star


def main():
    df, X, y, feature_cols = load_data()
    protos = protocols(df)

    # --- (A) Leave-one-cation-out ---
    log("=== (A) Leave-one-cation-out extrapolation ===")
    loco = leave_one_cation_out(df, X, y)
    loco.to_csv(MODELS_DIR / "leave_one_cation_out.csv", index=False)
    print(loco.to_string(index=False))

    # --- raw predictions for parity/residual/Williams plots ---
    log("=== Collecting XGBoost raw predictions, all protocols ===")
    pred_dict = xgb_predictions_all_protocols(df, X, y, protos)

    # --- (B) Taylor diagram data ---
    log("=== (B) Taylor-diagram fits, 15 models, random_split ===")
    taylor_df = taylor_diagram_data(df, X, y, protos)
    taylor_df.to_csv(MODELS_DIR / "taylor_diagram_data.csv", index=False)

    # --- (C) Williams plot ---
    log("=== (C) Williams-plot leverage diagnostic ===")
    lev, std_resid, h_star = williams_plot_data(X, y, pred_dict["random_split"])
    williams_df = pd.DataFrame({"leverage": lev, "std_residual": std_resid})
    williams_df.to_csv(MODELS_DIR / "williams_plot_data.csv", index=False)
    print(f"h* threshold = {h_star:.4f}; points beyond +/-3 std residual: "
          f"{int(np.sum(np.abs(std_resid) > 3))}; points beyond h*: {int(np.sum(lev > h_star))}")

    # ============================================================ FIGURES
    log("=== Building figures ===")

    # 1. Per-cation sample counts
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    counts = df["mobile_cation"].value_counts().sort_values(ascending=False)
    colors = [COLOR_MONO if df[df.mobile_cation == c]["is_multivalent"].iloc[0] == False
              else COLOR_MULTI for c in counts.index]
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_ylabel("Number of rows")
    ax.set_title("Per-cation sample counts")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COLOR_MONO, label="Monovalent"),
                        Patch(color=COLOR_MULTI, label="Multivalent")], frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_percation_counts.png", dpi=280)
    plt.close(fig)

    # 2. DFT barrier distribution by valence
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    mono_y = df.loc[~df.is_multivalent, "target_Em"]
    multi_y = df.loc[df.is_multivalent, "target_Em"]
    bins = np.linspace(0, df["target_Em"].max(), 30)
    ax.hist(mono_y, bins=bins, alpha=0.6, color=COLOR_MONO, label="Monovalent")
    ax.hist(multi_y, bins=bins, alpha=0.6, color=COLOR_MULTI, label="Multivalent")
    ax.set_xlabel("DFT migration barrier (eV)")
    ax.set_ylabel("Count")
    ax.set_title("Target-value distribution by valence")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_target_distribution.png", dpi=280)
    plt.close(fig)

    # 3. Leave-one-cation-out MAE bar
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    colors = [COLOR_MONO if v == 1 else COLOR_MULTI for v in loco["valence"]]
    ax.bar(loco["cation"], loco["MAE"], color=colors)
    ax.set_ylabel("MAE (eV)")
    ax.set_title("Leave-one-cation-out extrapolation (XGBoost)")
    ax.legend(handles=[Patch(color=COLOR_MONO, label="Monovalent"),
                        Patch(color=COLOR_MULTI, label="Multivalent")], frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_leave_one_cation_out.png", dpi=280)
    plt.close(fig)

    # 4. Parity plot, 3 protocols. Each panel gets its OWN axis range, sized
    # to the 99th percentile of that panel's own true+predicted values (not
    # shared across panels, and not stretched out by a single far outlier),
    # so no panel shows mostly-empty space. A handful of genuine outliers
    # beyond the 99th percentile are still plotted, just clipped by the
    # frame -- noted in the caption, not hidden.
    proto_colors = {"mono_to_multi": COLOR_MONO, "multi_to_mono": COLOR_MULTI, "random_split": COLOR_NEUTRAL}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, proto in zip(axes, ["mono_to_multi", "multi_to_mono", "random_split"]):
        d = pred_dict[proto]
        ax.scatter(d["y_true"], d["y_pred"], s=8, alpha=0.5, color=proto_colors[proto])
        upper = float(np.percentile(np.concatenate([d["y_true"], d["y_pred"]]), 99)) * 1.08
        lims = [0, upper]
        ax.plot(lims, lims, "k--", lw=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(pretty_protocol(proto), fontsize=8)
        ax.set_xlabel("DFT $E_m$ (eV)")
    axes[0].set_ylabel("Predicted $E_m$ (eV)")
    fig.suptitle("Predicted vs. true migration barrier (XGBoost)")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "si_fig_parity.png", dpi=280, bbox_inches="tight")
    plt.close(fig)

    # 5. Residuals vs predicted -- same per-panel percentile-based x-range fix.
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, proto in zip(axes, ["mono_to_multi", "multi_to_mono", "random_split"]):
        d = pred_dict[proto]
        resid = d["y_pred"] - d["y_true"]
        ax.scatter(d["y_pred"], resid, s=8, alpha=0.5, color=proto_colors[proto])
        ax.axhline(0, color="k", lw=1, ls="--")
        x_upper = float(np.percentile(d["y_pred"], 99)) * 1.08
        ax.set_xlim(0, x_upper)
        ax.set_title(pretty_protocol(proto), fontsize=8)
        ax.set_xlabel("Predicted $E_m$ (eV)")
    axes[0].set_ylabel("Residual (pred - true, eV)")
    fig.suptitle("Residuals vs. predicted value (XGBoost)")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG_DIR / "si_fig_residuals.png", dpi=280)
    plt.close(fig)

    # 6. Sobol bar chart
    with open(MODELS_DIR / "generalization_suite_results.json") as f:
        gen = json.load(f)
    sobol = gen["sobol_sensitivity"]
    feats = list(sobol.keys())
    si = [sobol[f]["S_i"] for f in feats]
    sti = [sobol[f]["S_Ti"] for f in feats]
    order = np.argsort(sti)[::-1]
    feats = [feats[i] for i in order]
    si = [si[i] for i in order]
    sti = [sti[i] for i in order]
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    x = np.arange(len(feats))
    w = 0.35
    ax.bar(x - w/2, si, w, label="$S_i$ (first-order)", color=COLOR_MONO)
    ax.bar(x + w/2, sti, w, label="$S_{T_i}$ (total-order)", color=COLOR_MULTI)
    ax.set_xticks(x)
    ax.set_xticklabels([pretty_feature_column(f) for f in feats], rotation=45, ha="right", fontsize=6.5)
    ax.set_ylabel("Sobol index")
    ax.set_title("Sobol sensitivity, top-10 SHAP features")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_sobol.png", dpi=280)
    plt.close(fig)

    # 7. Partial dependence
    with open(MODELS_DIR / "interpretability_results.json") as f:
        interp = json.load(f)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for proto, col in proto_colors.items():
        pdp = interp[proto]["pdp_top_feature"]
        ax.plot(pdp["grid"], pdp["average"], color=col,
                label=f"{pretty_protocol(proto)} ({pretty_feature_column(pdp['feature'])})")
    ax.set_xlabel("Feature value (standardized units)")
    ax.set_ylabel("Partial dependence (eV)")
    ax.set_title("Partial dependence, top feature per protocol")
    ax.legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_pdp.png", dpi=280)
    plt.close(fig)

    # 8. Hyperparameter sweep heatmap
    hp = pd.read_csv(MODELS_DIR / "hyperparameter_sweep.csv")
    piv = hp.pivot(index="max_depth", columns="n_estimators", values="MAE_mono_to_multi")
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    im = ax.imshow(piv.to_numpy(), cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    ax.set_xlabel("Number of estimators")
    ax.set_ylabel("Max depth")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.iloc[i,j]:.2f}", ha="center", va="center", fontsize=6.5)
    fig.colorbar(im, ax=ax, label="MAE (eV)")
    ax.set_title("Hyperparameter sweep (XGBoost, mono$\\to$multi)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_hyperparam_heatmap.png", dpi=280)
    plt.close(fig)

    # 9. Noise-injection dose-response
    xls = pd.read_excel(MODELS_DIR / "noise_robustness.xlsx", sheet_name=None)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for proto, dfr in xls.items():
        ax.errorbar(dfr["noise_level_frac_of_feature_std"], dfr["MAE_mean"], yerr=dfr["MAE_std"],
                    marker="o", label=pretty_protocol(proto), color=proto_colors.get(proto, COLOR_NEUTRAL), capsize=2)
    ax.set_xlabel("Injected noise (fraction of feature std.)")
    ax.set_ylabel("MAE (eV)")
    ax.set_title("Robustness to feature noise")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_noise_robustness.png", dpi=280)
    plt.close(fig)

    # 10. PCA scree plot
    with open(MODELS_DIR / "representation_results.json") as f:
        rep = json.load(f)
    ev = rep["explained_variance_ratio_PCA"]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    x = np.arange(1, len(ev) + 1)
    ax.bar(x, [v * 100 for v in ev], color=COLOR_NEUTRAL)
    ax.plot(x, np.cumsum(ev) * 100, color=COLOR_MULTI, marker="o", label="Cumulative")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_title("PCA scree plot")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_pca_scree.png", dpi=280)
    plt.close(fig)

    # 11. Williams plot
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.scatter(lev, std_resid, s=10, alpha=0.6, color=COLOR_NEUTRAL)
    ax.axvline(h_star, color="k", ls="--", lw=1, label=f"$h^*$={h_star:.3f}")
    ax.axhline(3, color="r", ls=":", lw=1)
    ax.axhline(-3, color="r", ls=":", lw=1, label="$\\pm3$ std. residual")
    ax.set_xlabel("Leverage ($h_{ii}$, 20-component PCA space)")
    ax.set_ylabel("Standardized residual")
    ax.set_title("Williams plot (applicability domain), random split")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_williams.png", dpi=280)
    plt.close(fig)

    # 12. Taylor diagram
    fig = plt.figure(figsize=(4.8, 4.8))
    ax = fig.add_subplot(111, polar=True)
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    std_true = taylor_df["std_true"].iloc[0]
    cmap = plt.get_cmap("tab20")
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p", "8", "d", "1"]
    for i, (_, row) in enumerate(taylor_df.iterrows()):
        theta = np.arccos(np.clip(row["corr"], -1, 1))
        ax.plot(theta, row["std_pred"], marker=markers[i % len(markers)],
                color=cmap(i / max(1, len(taylor_df) - 1)), label=pretty_model(row["model"]),
                markersize=7, linestyle="none")
    ax.plot(0, std_true, "k*", markersize=16, label="Reference (true)")
    ax.set_title("Taylor diagram, 15 models, random split", pad=20)
    ax.legend(bbox_to_anchor=(1.3, 1.0), fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_taylor_diagram.png", dpi=280)
    plt.close(fig)

    log("All additional figures saved.")


if __name__ == "__main__":
    main()
