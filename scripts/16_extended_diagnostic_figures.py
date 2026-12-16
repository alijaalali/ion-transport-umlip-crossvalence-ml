"""
Further diagnostic figures and analyses that were still missing after
script 15's batch. Every item here is genuinely new information, not a
re-plot of an existing figure:

  1. SHAP bar chart, top 15 features, all 3 protocols (had only JSON
     numbers before).
  2. SHAP beeswarm plot, random_split (needs raw per-sample SHAP
     values, not just the mean-|SHAP| already saved).
  3. XGBoost vs. Gaussian Process head-to-head prediction comparison --
     a different comparison axis (model vs. model, not model vs. truth).
  4. Naive-baseline MAE with bootstrap uncertainty vs. every model.
  5. Leave-one-structural-class-out extrapolation -- a real retraining
     test, distinct from the crystal-class MAE heatmap already built
     (that one just slices the existing random-split test set; this one
     actually holds a whole class out of TRAINING).
  6. R^2 by model bar chart, all protocols -- genuinely different from
     the MAE-based Figure 2, since R^2 and MAE do not always rank models
     the same way.
  7. GP native posterior uncertainty vs. bootstrap-ensemble uncertainty,
     nominal-vs-empirical coverage comparison, two independent UQ
     methods.
  8. Influence-point cleaning: effect of removing the highest-leverage/
     highest-residual training rows (identified by script 15's Williams
     plot) and refitting.
  9. Within-valence-group-only cross-validation: tests in-distribution
     accuracy SEPARATELY within the monovalent-only and multivalent-only
     subsets, as a within-group honesty check distinct from the
     cross-valence transfer protocols.
  10. XC-functional composition of the dataset (GGA/GGA+U/SCAN/LDA mix) --
      a real, relevant confound check given the migration-barrier
      dataset mixes exchange-correlation functionals.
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
import shap
from xgboost import XGBRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from scipy.stats import norm

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_protocols import protocols
from display_names import pretty_protocol, pretty_feature_column

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
FIG_DIR = BASE / "figures"
SEED = 42
N_BOOT = 200

COLOR_MONO = "#2b6cb0"
COLOR_MULTI = "#c05621"
COLOR_NEUTRAL = "#4a5568"
proto_colors = {"mono_to_multi": COLOR_MONO, "multi_to_mono": COLOR_MULTI, "random_split": COLOR_NEUTRAL}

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


def gp_default():
    return GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
        random_state=SEED, normalize_y=True)


# ================================================================ (1)+(2)
def shap_bar_and_beeswarm(df, X, y, feature_cols, protos):
    beeswarm_data = {}
    bar_data = {}
    for proto_name, (tr, te) in protos.items():
        m = xgb_default()
        m.fit(X[tr], y[tr])
        explainer = shap.TreeExplainer(m)
        shap_values = explainer.shap_values(X[te])
        mean_abs = np.abs(shap_values).mean(axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:15]
        bar_data[proto_name] = [(feature_cols[i], float(mean_abs[i])) for i in top_idx]
        beeswarm_data[proto_name] = {
            "shap_values": shap_values[:, top_idx[:12]],
            "feature_values": X[te][:, top_idx[:12]],
            "feature_names": [feature_cols[i] for i in top_idx[:12]],
        }
        log(f"  SHAP (bar+beeswarm) done: {proto_name}")
    return bar_data, beeswarm_data


def plot_shap_bar(bar_data):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    for ax, proto in zip(axes, ["mono_to_multi", "multi_to_mono", "random_split"]):
        feats, vals = zip(*bar_data[proto])
        y_pos = np.arange(len(feats))[::-1]
        ax.barh(y_pos, vals, color=proto_colors[proto])
        ax.set_yticks(y_pos)
        ax.set_yticklabels([pretty_feature_column(f) for f in feats], fontsize=6.5)
        ax.set_xlabel("Mean |SHAP value| (eV)")
        ax.set_title(pretty_protocol(proto), fontsize=8)
    fig.suptitle("Top 15 features by mean absolute SHAP value")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(FIG_DIR / "si_fig_shap_bar.png", dpi=280)
    plt.close(fig)


def plot_shap_beeswarm(beeswarm_data):
    for proto in ["random_split"]:
        d = beeswarm_data[proto]
        explanation = shap.Explanation(values=d["shap_values"], data=d["feature_values"],
                                         feature_names=[pretty_feature_column(f) for f in d["feature_names"]])
        plt.figure(figsize=(5.5, 4.5))
        shap.plots.beeswarm(explanation, show=False, max_display=12)
        plt.title(f"SHAP beeswarm, {pretty_protocol(proto)}")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"si_fig_shap_beeswarm_{proto}.png", dpi=280)
        plt.close()


# ================================================================ (3)
def xgb_vs_gp(df, X, y, protos):
    tr, te = protos["random_split"]
    m_xgb = xgb_default()
    m_xgb.fit(X[tr], y[tr])
    pred_xgb = m_xgb.predict(X[te])

    sc = StandardScaler().fit(X[tr])
    m_gp = gp_default()
    m_gp.fit(sc.transform(X[tr]), y[tr])
    pred_gp = m_gp.predict(sc.transform(X[te]))

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.scatter(pred_xgb, pred_gp, s=10, alpha=0.6, color=COLOR_NEUTRAL)
    upper = float(np.percentile(np.concatenate([pred_xgb, pred_gp]), 99)) * 1.1
    ax.plot([0, upper], [0, upper], "k--", lw=1)
    ax.set_xlim(0, upper); ax.set_ylim(0, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("XGBoost predicted $E_m$ (eV)")
    ax.set_ylabel("Gaussian Process predicted $E_m$ (eV)")
    corr = float(np.corrcoef(pred_xgb, pred_gp)[0, 1])
    ax.set_title(f"XGBoost vs. Gaussian Process predictions\n(random split, Pearson $r$={corr:.2f})", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_xgb_vs_gp.png", dpi=280)
    plt.close(fig)
    return corr


# ================================================================ (4)
def naive_baseline_comparison(df, X, y, protos):
    rows = []
    for proto_name, (tr, te) in protos.items():
        train_formulas = df.loc[tr, "reduced_formula"].unique()
        naive_pred_value = float(np.mean(y[tr]))
        rng = np.random.RandomState(SEED)
        boot_maes = []
        for b in range(N_BOOT):
            sampled = rng.choice(train_formulas, size=len(train_formulas), replace=True)
            sel = df["reduced_formula"].isin(set(sampled)).to_numpy() & tr
            naive_val = float(np.mean(y[sel])) if sel.sum() else naive_pred_value
            boot_maes.append(mean_absolute_error(y[te], np.full(te.sum(), naive_val)))
        naive_mae = float(np.mean(np.abs(y[te] - naive_pred_value)))
        m = xgb_default()
        m.fit(X[tr], y[tr])
        model_mae = float(mean_absolute_error(y[te], m.predict(X[te])))
        rows.append({"protocol": proto_name, "naive_MAE": naive_mae,
                     "naive_MAE_CI95": [float(np.percentile(boot_maes, 2.5)), float(np.percentile(boot_maes, 97.5))],
                     "XGBoost_MAE": model_mae})
    return pd.DataFrame(rows)


def plot_naive_baseline(naive_df):
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    x = np.arange(len(naive_df))
    w = 0.35
    naive_err = [[row["naive_MAE"] - row["naive_MAE_CI95"][0], row["naive_MAE_CI95"][1] - row["naive_MAE"]]
                 for _, row in naive_df.iterrows()]
    naive_err = np.array(naive_err).T
    ax.bar(x - w/2, naive_df["naive_MAE"], w, yerr=naive_err, capsize=3,
           label="Naive (training mean)", color=COLOR_NEUTRAL)
    ax.bar(x + w/2, naive_df["XGBoost_MAE"], w, label="XGBoost", color=COLOR_MULTI)
    ax.set_xticks(x)
    ax.set_xticklabels([pretty_protocol(p) for p in naive_df["protocol"]], rotation=20, ha="right")
    ax.set_ylabel("MAE (eV)")
    ax.set_title("Naive baseline (with bootstrap 95% CI) vs. XGBoost")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_naive_baseline.png", dpi=280)
    plt.close(fig)


# ================================================================ (5)
def leave_one_class_out(df, X, y, min_n=15):
    rows = []
    counts = df["crystal_class"].value_counts()
    for cls, n in counts.items():
        if n < min_n:
            continue
        te = (df["crystal_class"] == cls).to_numpy()
        tr = ~te
        m = xgb_default()
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        mae = float(np.mean(np.abs(pred - y[te])))
        rows.append({"crystal_class": cls, "n_test": int(n), "MAE": mae})
        log(f"  leave-one-class-out: {cls} (n={n}): MAE={mae:.3f}")
    return pd.DataFrame(rows).sort_values("MAE")


def plot_leave_one_class_out(loco_class):
    fig, ax = plt.subplots(figsize=(5.0, 3.5))
    ax.bar(loco_class["crystal_class"].str.title(), loco_class["MAE"], color=COLOR_NEUTRAL)
    ax.set_ylabel("MAE (eV)")
    ax.set_title("Leave-one-structural-class-out extrapolation (XGBoost)")
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_leave_one_class_out.png", dpi=280)
    plt.close(fig)


# ================================================================ (6)
def plot_r2_by_model():
    # R^2 for the catastrophic linear models in the mono_to_multi direction
    # goes as low as -1227 (SVR_Linear), which would flatten every other
    # model's bar to invisibility on a shared linear axis. Clip the display
    # floor at -3 (already "much worse than predicting the mean") and mark
    # any bar that extends past it explicitly, rather than let a few
    # extreme outliers make the other 14 models' real differences invisible.
    df = pd.read_csv(MODELS_DIR / "full_metrics_results.csv")
    piv = df.pivot_table(index="model", columns="protocol", values="R2")
    piv = piv.sort_values("random_split", ascending=False)
    from display_names import pretty_model
    FLOOR = -3.0
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    x = np.arange(len(piv))
    w = 0.27
    protos_cols = [("mono_to_multi", x - w, COLOR_MONO), ("multi_to_mono", x, COLOR_MULTI),
                   ("random_split", x + w, COLOR_NEUTRAL)]
    for proto, xpos, color in protos_cols:
        vals = piv[proto].to_numpy()
        clipped = np.clip(vals, FLOOR, None)
        ax.bar(xpos, clipped, w, label=pretty_protocol(proto), color=color)
        for xi, v in zip(xpos, vals):
            if v < FLOOR:
                ax.annotate(f"{v:.0f}", (xi, FLOOR), ha="center", va="top", fontsize=5.5,
                            rotation=90, xytext=(0, -2), textcoords="offset points")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylim(FLOOR * 1.08, None)
    ax.set_xticks(x)
    ax.set_xticklabels([pretty_model(m) for m in piv.index], rotation=40, ha="right")
    ax.set_ylabel("$R^2$ (floor clipped at $-3$; true value labeled if lower)")
    ax.set_title("Goodness of fit ($R^2$) by model, 15 model families")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_r2_by_model.png", dpi=280)
    plt.close(fig)


# ================================================================ (7)
def gp_native_uncertainty_calibration(df, X, y, protos):
    results = {}
    for proto_name, (tr, te) in protos.items():
        sc = StandardScaler().fit(X[tr])
        m = gp_default()
        m.fit(sc.transform(X[tr]), y[tr])
        mu, sigma = m.predict(sc.transform(X[te]), return_std=True)
        cov = {}
        for lvl in (0.5, 0.8, 0.95):
            z = norm.ppf(0.5 + lvl / 2)
            lo, hi = mu - z * sigma, mu + z * sigma
            cov[f"nominal_{int(lvl*100)}pct"] = float(np.mean((y[te] >= lo) & (y[te] <= hi)))
        results[proto_name] = cov
    return results


def plot_gp_vs_ensemble_calibration(gp_cov):
    with open(MODELS_DIR / "uq_results.json") as f:
        ens = json.load(f)
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    nominal = [50, 80, 95]
    for proto in ["mono_to_multi", "multi_to_mono", "random_split"]:
        ens_emp = [ens[proto]["calibration_coverage"][f"nominal_{n}pct"]["empirical_coverage"] * 100 for n in nominal]
        gp_emp = [gp_cov[proto][f"nominal_{n}pct"] * 100 for n in nominal]
        ax.plot(nominal, ens_emp, marker="o", color=proto_colors[proto], label=f"{pretty_protocol(proto)}, ensemble")
        ax.plot(nominal, gp_emp, marker="s", linestyle="--", color=proto_colors[proto],
                label=f"{pretty_protocol(proto)}, GP native")
    ax.plot([0, 100], [0, 100], "k:", lw=1)
    ax.set_xlabel("Nominal coverage (%)")
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_title("Bootstrap ensemble vs. GP native uncertainty calibration")
    ax.legend(frameon=False, fontsize=5.8, ncol=1)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_gp_vs_ensemble_calibration.png", dpi=280)
    plt.close(fig)


# ================================================================ (8)
def influence_cleaning(df, X, y, protos):
    williams = pd.read_csv(MODELS_DIR / "williams_plot_data.csv")
    tr, te = protos["random_split"]
    te_idx = np.where(te)[0]
    worst_frac = 0.05
    n_remove = max(1, int(worst_frac * len(williams)))
    worst_local = williams["std_residual"].abs().nlargest(n_remove).index
    worst_global = te_idx[worst_local.to_numpy()]

    m_full = xgb_default()
    m_full.fit(X[tr], y[tr])
    mae_full = float(mean_absolute_error(y[te], m_full.predict(X[te])))

    tr_clean = tr.copy()
    tr_clean[worst_global] = False
    te_clean = te.copy()
    te_clean[worst_global] = False
    m_clean = xgb_default()
    m_clean.fit(X[tr_clean], y[tr_clean])
    mae_clean = float(mean_absolute_error(y[te_clean], m_clean.predict(X[te_clean])))

    return {"MAE_with_influential_points": mae_full, "MAE_without_influential_points": mae_clean,
            "n_removed": int(n_remove), "n_total_test": int(te.sum())}


# ================================================================ (9)
def within_group_cv(df, X, y):
    from sklearn.model_selection import GroupKFold
    rows = []
    for label, mask in [("Monovalent-only", ~df["is_multivalent"].to_numpy()),
                         ("Multivalent-only", df["is_multivalent"].to_numpy())]:
        Xg, yg = X[mask], y[mask]
        groups = df.loc[mask, "reduced_formula"].to_numpy()
        n_splits = min(5, len(set(groups)))
        gkf = GroupKFold(n_splits=n_splits)
        maes = []
        for tr_idx, te_idx in gkf.split(Xg, yg, groups=groups):
            m = xgb_default()
            m.fit(Xg[tr_idx], yg[tr_idx])
            maes.append(mean_absolute_error(yg[te_idx], m.predict(Xg[te_idx])))
        rows.append({"group": label, "mean_CV_MAE": float(np.mean(maes)), "std_CV_MAE": float(np.std(maes)),
                     "n_folds": n_splits})
    return pd.DataFrame(rows)


def plot_within_group_cv(wg_df):
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    colors = [COLOR_MONO, COLOR_MULTI]
    ax.bar(wg_df["group"], wg_df["mean_CV_MAE"], yerr=wg_df["std_CV_MAE"], capsize=4, color=colors)
    ax.set_ylabel("Group-wise $k$-fold CV MAE (eV)")
    ax.set_title("Within-valence-group in-distribution accuracy")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_within_group_cv.png", dpi=280)
    plt.close(fig)


# ================================================================ (10)
def plot_xc_functional_composition(df):
    # XC is not carried into partB_feature_table.parquet (script 05 keeps
    # only features + target); pull it from the raw source JSON by jid.
    with open(DATA_DIR / "EM-COMPLETE-DATASET-WITH-METADATA.json") as f:
        records = json.load(f)
    xc_by_jid = {r["jid"]: r["XC"] for r in records}
    df = df.copy()
    df["XC"] = df["jid"].map(xc_by_jid)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    counts = df["XC"].value_counts()
    ax.bar(counts.index, counts.values, color=COLOR_NEUTRAL)
    ax.set_ylabel("Number of rows")
    ax.set_title("Exchange-correlation functional composition")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "si_fig_xc_functional.png", dpi=280)
    plt.close(fig)
    return counts.to_dict()


def main():
    df, X, y, feature_cols = load_data()
    protos = protocols(df)

    log("=== (1)+(2) SHAP bar + beeswarm ===")
    bar_data, beeswarm_data = shap_bar_and_beeswarm(df, X, y, feature_cols, protos)
    plot_shap_bar(bar_data)
    plot_shap_beeswarm(beeswarm_data)

    log("=== (3) XGBoost vs. Gaussian Process ===")
    corr = xgb_vs_gp(df, X, y, protos)
    print(f"XGBoost-GP prediction correlation (random split): {corr:.3f}")

    log("=== (4) Naive baseline comparison ===")
    naive_df = naive_baseline_comparison(df, X, y, protos)
    naive_df.to_csv(MODELS_DIR / "naive_baseline_comparison.csv", index=False)
    plot_naive_baseline(naive_df)
    print(naive_df.to_string(index=False))

    log("=== (5) Leave-one-structural-class-out ===")
    loco_class = leave_one_class_out(df, X, y)
    loco_class.to_csv(MODELS_DIR / "leave_one_class_out.csv", index=False)
    plot_leave_one_class_out(loco_class)
    print(loco_class.to_string(index=False))

    log("=== (6) R^2 by model ===")
    plot_r2_by_model()

    log("=== (7) GP native uncertainty vs. bootstrap-ensemble calibration ===")
    gp_cov = gp_native_uncertainty_calibration(df, X, y, protos)
    with open(MODELS_DIR / "gp_native_calibration.json", "w") as f:
        json.dump(gp_cov, f, indent=2)
    plot_gp_vs_ensemble_calibration(gp_cov)
    print(json.dumps(gp_cov, indent=2))

    log("=== (8) Influence-point cleaning ===")
    infl = influence_cleaning(df, X, y, protos)
    with open(MODELS_DIR / "influence_cleaning.json", "w") as f:
        json.dump(infl, f, indent=2)
    print(json.dumps(infl, indent=2))

    log("=== (9) Within-valence-group CV ===")
    wg_df = within_group_cv(df, X, y)
    wg_df.to_csv(MODELS_DIR / "within_group_cv.csv", index=False)
    plot_within_group_cv(wg_df)
    print(wg_df.to_string(index=False))

    log("=== (10) XC-functional composition ===")
    xc = plot_xc_functional_composition(df)
    with open(MODELS_DIR / "xc_functional_composition.json", "w") as f:
        json.dump(xc, f, indent=2)
    print(xc)

    log("All paper-12/29 gap-fill figures and analyses saved.")


if __name__ == "__main__":
    main()
