"""
Build every LaTeX table from already-computed results. Pure formatting --
no new modeling. Each table is written as a standalone .tex fragment in
tables/, ready to \input or paste directly. Every table here carries
information no other table or figure in this project already shows.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from display_names import latex_protocol as pretty_protocol, pretty_model, pretty_feature

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
TAB_DIR = BASE / "tables"
TAB_DIR.mkdir(exist_ok=True)

PROTOS = ["mono_to_multi", "multi_to_mono", "random_split"]


def write(name, text):
    (TAB_DIR / name).write_text(text)
    print(f"Wrote tables/{name}")


def esc(s):
    return str(s).replace("_", "\\_").replace("%", "\\%")


# ---------------------------------------------------------------- T1
def t1_hyperparameters():
    rows = [
        ("Random Forest", "n\\_estimators=300, max\\_depth=None, n\\_jobs=2"),
        ("Extra Trees", "n\\_estimators=300, n\\_jobs=2"),
        ("Gradient Boosting", "n\\_estimators=300, max\\_depth=3, learning\\_rate=0.05"),
        ("XGBoost", "n\\_estimators=300, max\\_depth=4, learning\\_rate=0.05, subsample=0.8, colsample\\_bytree=0.7, reg\\_lambda=1.0"),
        ("LightGBM", "same as XGBoost above"),
        ("$k$-Nearest Neighbors", "n\\_neighbors=5, Euclidean distance"),
        ("Kernel Ridge (RBF)", "alpha=0.5, gamma=1/n\\_features (default)"),
        ("SVR (RBF)", "C=10.0, epsilon=0.05"),
        ("SVR (Linear)", "C=1.0, epsilon=0.05"),
        ("Ridge", "alpha=1.0"),
        ("Lasso", "alpha=0.01, max\\_iter=5000"),
        ("Elastic Net", "alpha=0.01, l1\\_ratio=0.5, max\\_iter=5000"),
        ("Bayesian Ridge", "scikit-learn defaults"),
        ("MLP", "hidden\\_layer\\_sizes=(64,32), ReLU, Adam, early\\_stopping=True, max\\_iter=2000"),
        ("Gaussian Process", "kernel=ConstantKernel(1.0)*RBF(1.0)+WhiteKernel(0.1), normalize\\_y=True"),
    ]
    lines = [
        "\\begin{table}[htbp]\\centering\\footnotesize",
        "\\caption{Complete hyperparameters for every one of the 15 model families benchmarked in this work. All random\\_state/seed values fixed to 42.}",
        "\\label{tab:hyperparameters}",
        "\\begin{tabular}{@{}p{3.2cm}p{10.5cm}@{}}",
        "\\toprule",
        "Model & Hyperparameters \\\\",
        "\\midrule",
    ]
    for name, hp in rows:
        lines.append(f"{name} & {hp} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("T1_hyperparameters.tex", "\n".join(lines))


# ---------------------------------------------------------------- T2
def t2_dataset_overview(df):
    with open(MODELS_DIR / "xc_functional_composition.json") as f:
        xc = json.load(f)
    cation_counts = df["mobile_cation"].value_counts()
    lines = [
        "\\begin{table}[htbp]\\centering\\footnotesize",
        "\\caption{Dataset overview: the 619/621-entry Devi et al.\\ (2025) migration-barrier dataset as used in this work (Part B).}",
        "\\label{tab:dataset_overview}",
        "\\begin{tabular}{lll}",
        "\\toprule",
        "Category & Breakdown & Count \\\\",
        "\\midrule",
        f"Total resolved entries & -- & {len(df)} \\\\",
        f"Valence & Monovalent & {(~df['is_multivalent']).sum()} \\\\",
        f"        & Multivalent & {df['is_multivalent'].sum()} \\\\",
    ]
    for cation, n in cation_counts.items():
        lines.append(f"Mobile cation & {cation} & {n} \\\\")
    for func, n in xc.items():
        lines.append(f"XC functional & {func} & {n} \\\\")
    lines.append(f"Crystal structure classes & (distinct count) & {df['crystal_class'].nunique()} \\\\")
    lines.append(f"Distinct reduced compositions & -- & {df['reduced_formula'].nunique()} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("T2_dataset_overview.tex", "\n".join(lines))


# ---------------------------------------------------------------- T3
def t3_extended_metrics_per_protocol():
    df = pd.read_csv(MODELS_DIR / "full_metrics_results.csv")
    key_metrics = ["MAE", "RMSE", "MedAE", "MAPE", "SMAPE", "MASE", "RMSSE", "R2", "AdjR2", "EVS"]
    for proto in PROTOS:
        sub = df[df.protocol == proto].sort_values("MAE")
        lines = [
            "\\begin{table}[htbp]\\centering\\tiny",
            f"\\caption{{Extended error-metric battery, all 15 models, {pretty_protocol(proto)} protocol. "
            "MAPE/SMAPE as percentages; MASE/RMSSE scaled against a training-set-mean naive baseline "
            "(cross-sectional data, no natural lag). Full $\\sim$30-metric set for every protocol is in the public code repository.}",
            f"\\label{{tab:metrics_{proto}}}",
            "\\begin{tabular}{l" + "c" * len(key_metrics) + "}",
            "\\toprule",
            "Model & " + " & ".join(key_metrics) + " \\\\",
            "\\midrule",
        ]
        for _, row in sub.iterrows():
            vals = " & ".join(f"{row[m]:.3f}" if pd.notna(row[m]) else "--" for m in key_metrics)
            lines.append(f"{pretty_model(row['model'])} & {vals} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        write(f"T3_metrics_{proto}.tex", "\n".join(lines))


# ---------------------------------------------------------------- T4
def t4_ambiguous_cations():
    partA = pd.read_parquet(DATA_DIR / "umlip_valence_table.parquet")
    partB = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
    partB_full = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
    # Reload the un-dropped version to find unresolved rows -- rerun resolution quickly is
    # not needed; unresolved rows were excluded before saving, so recover via raw JSON.
    with open(DATA_DIR / "EM-COMPLETE-DATASET-WITH-METADATA.json") as f:
        records = json.load(f)
    from pymatgen.core.composition import Composition
    CANDIDATES = ["Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Zn", "Al"]
    ALKALI = {"Li", "Na", "K", "Rb", "Cs"}
    unresolved = []
    for r in records:
        comp = Composition(r["formula"].replace(" ", ""))
        present = [el.symbol for el in comp.elements if el.symbol in CANDIDATES]
        if len(present) > 1 and len([e for e in present if e in ALKALI]) != 1:
            unresolved.append({"source": "Part B (Devi et al. dataset)", "jid": r["jid"],
                               "formula": r["formula"], "candidates": ",".join(present)})
    lines = [
        "\\begin{table}[htbp]\\centering\\footnotesize",
        "\\caption{Entries where the mobile-cation resolution algorithm (Methods) could not identify a unique candidate -- flagged and excluded from valence-labeled analyses, not guessed.}",
        "\\label{tab:ambiguous_cations}",
        "\\begin{tabular}{llll}",
        "\\toprule",
        "Source & ID & Formula & Candidate cations present \\\\",
        "\\midrule",
    ]
    for u in unresolved:
        lines.append(f"{u['source']} & {u['jid']} & {esc(u['formula'])} & {u['candidates']} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("T4_ambiguous_cations.tex", "\n".join(lines))
    print(f"Found {len(unresolved)} unresolved entries in Part B.")


# ---------------------------------------------------------------- T5
def t5_leave_one_class_out():
    df = pd.read_csv(MODELS_DIR / "leave_one_class_out.csv")
    lines = [
        "\\begin{table}[htbp]\\centering\\footnotesize",
        "\\caption{Leave-one-structural-class-out extrapolation (XGBoost): train on every crystal structure class except one, test zero-shot on the held-out class. Classes with fewer than 15 rows excluded.}",
        "\\label{tab:leave_one_class_out}",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Crystal class & $n$ test rows & MAE (eV) \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(f"{row['crystal_class'].title()} & {int(row['n_test'])} & {row['MAE']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("T5_leave_one_class_out.tex", "\n".join(lines))


# ---------------------------------------------------------------- T6
def t6_influence_cleaning():
    with open(MODELS_DIR / "influence_cleaning.json") as f:
        infl = json.load(f)
    lines = [
        "\\begin{table}[htbp]\\centering\\footnotesize",
        "\\caption{Effect of removing the 5 highest-leverage/highest-residual training-adjacent points (identified by the Williams-plot diagnostic) and refitting, random-split protocol, XGBoost.}",
        "\\label{tab:influence_cleaning}",
        "\\begin{tabular}{lc}",
        "\\toprule",
        "Condition & MAE (eV) \\\\",
        "\\midrule",
        f"With influential points & {infl['MAE_with_influential_points']:.3f} \\\\",
        f"Without influential points ($n$={infl['n_removed']} removed) & {infl['MAE_without_influential_points']:.3f} \\\\",
        f"Test set size & {infl['n_total_test']} \\\\",
        "\\bottomrule", "\\end{tabular}", "\\end{table}",
    ]
    write("T6_influence_cleaning.tex", "\n".join(lines))


# ---------------------------------------------------------------- T7
def t7_within_group_cv():
    df = pd.read_csv(MODELS_DIR / "within_group_cv.csv")
    lines = [
        "\\begin{table}[htbp]\\centering\\footnotesize",
        "\\caption{Within-valence-group $k$-fold cross-validation (XGBoost, composition-grouped folds): in-distribution accuracy computed SEPARATELY within the monovalent-only and multivalent-only subsets, distinct from the cross-valence transfer protocols elsewhere in this paper.}",
        "\\label{tab:within_group_cv}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Group & Mean CV MAE (eV) & Std. across folds & $n$ folds \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(f"{row['group']} & {row['mean_CV_MAE']:.3f} & {row['std_CV_MAE']:.3f} & {int(row['n_folds'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("T7_within_group_cv.tex", "\n".join(lines))


# ---------------------------------------------------------------- T8
def t8_naive_baseline():
    df = pd.read_csv(MODELS_DIR / "naive_baseline_comparison.csv")
    df["naive_MAE_CI95"] = df["naive_MAE_CI95"].apply(eval)
    lines = [
        "\\begin{table}[htbp]\\centering\\footnotesize",
        "\\caption{Naive (training-set-mean) baseline MAE with composition-grouped bootstrap 95\\% CI, vs.\\ XGBoost, every protocol. A model that does not beat this baseline provides no real predictive value over always guessing the training mean.}",
        "\\label{tab:naive_baseline}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Protocol & Naive MAE (eV) & 95\\% CI & XGBoost MAE (eV) \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        ci = row["naive_MAE_CI95"]
        beats = "\\textbf{" + f"{row['XGBoost_MAE']:.3f}" + "}" if row["XGBoost_MAE"] < row["naive_MAE"] else \
            "\\textit{" + f"{row['XGBoost_MAE']:.3f} (worse than naive)" + "}"
        lines.append(f"{pretty_protocol(row['protocol'])} & {row['naive_MAE']:.3f} & "
                     f"[{ci[0]:.3f}, {ci[1]:.3f}] & {beats} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("T8_naive_baseline.tex", "\n".join(lines))


# ---------------------------------------------------------------- T9
def t9_taylor_diagram_data():
    df = pd.read_csv(MODELS_DIR / "taylor_diagram_data.csv").sort_values("corr", ascending=False)
    lines = [
        "\\begin{table}[htbp]\\centering\\footnotesize",
        "\\caption{Underlying correlation and prediction standard deviation for the Taylor diagram (random-split protocol), all 15 models. True-value standard deviation: " +
        f"{df['std_true'].iloc[0]:.3f} eV.}}",
        "\\label{tab:taylor_data}",
        "\\begin{tabular}{lcc}",
        "\\toprule",
        "Model & Pearson $r$ & Std. of predictions (eV) \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(f"{pretty_model(row['model'])} & {row['corr']:.3f} & {row['std_pred']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("T9_taylor_diagram_data.tex", "\n".join(lines))


# ---------------------------------------------------------------- T10
def t10_gp_vs_ensemble_calibration():
    with open(MODELS_DIR / "gp_native_calibration.json") as f:
        gp = json.load(f)
    with open(MODELS_DIR / "uq_results.json") as f:
        ens = json.load(f)
    lines = [
        "\\begin{table}[htbp]\\centering\\footnotesize",
        "\\caption{Nominal vs.\\ empirical coverage, two independent uncertainty-quantification methods: Gaussian Process native posterior variance vs.\\ 30-member composition-grouped bootstrap-ensemble spread.}",
        "\\label{tab:gp_vs_ensemble}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Protocol & Nominal (\\%) & GP native (\\%) & Bootstrap ensemble (\\%) \\\\",
        "\\midrule",
    ]
    for proto in PROTOS:
        for n in (50, 80, 95):
            gp_v = gp[proto][f"nominal_{n}pct"] * 100
            ens_v = ens[proto]["calibration_coverage"][f"nominal_{n}pct"]["empirical_coverage"] * 100
            lines.append(f"{pretty_protocol(proto)} & {n} & {gp_v:.1f} & {ens_v:.1f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("T10_gp_vs_ensemble_calibration.tex", "\n".join(lines))


# ---------------------------------------------------------------- T11
def t11_worst_predictions():
    df = pd.read_csv(MODELS_DIR / "worst_predictions.csv")
    lines = [
        "\\begin{table}[htbp]\\centering\\tiny",
        "\\caption{Ten largest-residual predictions, each directional protocol, XGBoost.}",
        "\\label{tab:worst_predictions}",
        "\\begin{tabular}{llllccc}",
        "\\toprule",
        "Protocol & System & Mobile cation & Crystal class & DFT $E_m$ (eV) & Predicted (eV) & $|$error$|$ (eV) \\\\",
        "\\midrule",
    ]
    for proto in PROTOS:
        sub = df[df.protocol == proto].nlargest(10, "abs_err")
        for _, row in sub.iterrows():
            lines.append(f"{pretty_protocol(proto)} & {esc(row['sys_name'])} & {row['mobile_cation']} & "
                         f"{row['crystal_class'].title()} & {row['target_Em']:.3f} & {row['pred']:.3f} & {row['abs_err']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("T11_worst_predictions.tex", "\n".join(lines))


# ---------------------------------------------------------------- T12
def t12_feature_ablation_full():
    df = pd.read_csv(MODELS_DIR / "feature_ablation_results.csv")
    lines = [
        "\\begin{table}[htbp]\\centering\\footnotesize",
        "\\caption{Full feature-set ablation detail: composition-only vs.\\ structural-only vs.\\ combined features, 3 representative models, both directional protocols, with 95\\% composition-grouped bootstrap CI.}",
        "\\label{tab:feature_ablation_full}",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Model & Feature set & Protocol & MAE (eV) & 95\\% CI \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        ci = eval(row["CI95"]) if isinstance(row["CI95"], str) else row["CI95"]
        ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else "--"
        lines.append(f"{pretty_model(row['model'])} & {pretty_feature(row['feature_set'])} & "
                     f"{pretty_protocol(row['protocol'])} & {row['MAE']:.3f} & {ci_str} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    write("T12_feature_ablation_full.tex", "\n".join(lines))


def main():
    df = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
    t1_hyperparameters()
    t2_dataset_overview(df)
    t3_extended_metrics_per_protocol()
    t4_ambiguous_cations()
    t5_leave_one_class_out()
    t6_influence_cleaning()
    t7_within_group_cv()
    t8_naive_baseline()
    t9_taylor_diagram_data()
    t10_gp_vs_ensemble_calibration()
    t11_worst_predictions()
    t12_feature_ablation_full()
    print("\nAll tables built.")


if __name__ == "__main__":
    main()
