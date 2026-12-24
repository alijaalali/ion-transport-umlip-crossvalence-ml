import ast
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE / "models"
TAB_DIR = BASE / "tables"


def write(name, text):
    (TAB_DIR / name).write_text(text)
    print(f"Wrote tables/{name}")


def t6_corrected():
    df = pd.read_csv(MODELS_DIR / "leverage_cleaning_corrected.csv")
    rows = ""
    for _, r in df.iterrows():
        rows += (f"Seed {int(r['seed'])} & {r['MAE_full_train']:.3f} & "
                  f"{r['MAE_leverage_cleaned_train']:.3f} & {r['pct_change']:+.2f}\\% \\\\\n")
    text = f"""\\begin{{table}}[H]\\centering\\small
\\caption{{High-leverage-point removal, leakage-free design: the 5 highest-leverage points are
identified from a PCA/hat-matrix fit on the training fold only (never using any test-set
information) and dropped before refitting; accuracy is then re-evaluated on the original,
untouched test fold, repeated across three independent random-split seeds.}}
\\label{{tab:leverage_corrected}}
\\begin{{tabular}}{{lccc}}
\\toprule
Seed & MAE, full training set (eV) & MAE, leverage-cleaned training set (eV) & Change \\\\
\\midrule
{rows}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T6_influence_cleaning.tex", text)


def t13_cation_balanced():
    df = pd.read_csv(MODELS_DIR / "cation_balanced_mae.csv")
    rows = ""
    for _, r in df.iterrows():
        proto_label = "Monovalent $\\rightarrow$ Multivalent" if r["protocol"] == "mono_to_multi" \
            else "Multivalent $\\rightarrow$ Monovalent"
        rows += f"{proto_label} & {r['micro_MAE']:.3f} & {r['macro_MAE']:.3f} \\\\\n"
    text = f"""\\begin{{table}}[H]\\centering\\small
\\caption{{Row-weighted (micro-averaged) vs.\\ cation-balanced (macro-averaged over individual
cations) XGBoost MAE, Part~B directional protocols. The cation-balanced figure is lower than the
row-weighted figure in both directions, showing the headline pooled numbers are not inflated by
the dataset's most common elements (Ca/Mg among multivalent rows, Li/Na among monovalent rows).}}
\\label{{tab:cation_balanced}}
\\begin{{tabular}}{{lcc}}
\\toprule
Protocol & Row-weighted MAE (eV) & Cation-balanced MAE (eV) \\\\
\\midrule
{rows}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T13_cation_balanced_mae.tex", text)

    per_cat = pd.read_csv(MODELS_DIR / "per_cation_mae.csv")
    rows2 = ""
    cat_cols = [c for c in per_cat.columns if c != "protocol"]
    header = " & ".join(cat_cols)
    for _, r in per_cat.iterrows():
        proto_label = "Mono $\\rightarrow$ Multi" if r["protocol"] == "mono_to_multi" \
            else "Multi $\\rightarrow$ Mono"
        vals = " & ".join(f"{r[c]:.3f}" if pd.notna(r[c]) else "--" for c in cat_cols)
        rows2 += f"{proto_label} & {vals} \\\\\n"
    text2 = f"""\\begin{{table}}[H]\\centering\\footnotesize
\\caption{{Per-cation XGBoost MAE underlying the cation-balanced average in
\\Tab{{tab:cation_balanced}}, Part~B directional protocols (cations with at least 3 test rows).}}
\\label{{tab:per_cation_mae}}
\\begin{{tabular}}{{l{"c" * len(cat_cols)}}}
\\toprule
Protocol & {header} \\\\
\\midrule
{rows2}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T14_per_cation_mae.tex", text2)


def t15_mobile_cation_validation():
    df = pd.read_csv(MODELS_DIR / "mobile_cation_structural_validation.csv")
    resolved = df.dropna(subset=["assigned_mobile_cation", "element_with_largest_displacement"]).copy()
    mismatches = resolved[resolved["assigned_mobile_cation"] != resolved["element_with_largest_displacement"]]
    rows = ""
    for _, r in mismatches.iterrows():
        rows += (f"{int(r['jid'])} & {r['formula']} & {r['assigned_mobile_cation']} & "
                  f"{r['element_with_largest_displacement']} \\\\\n")
    n_total = len(df)
    n_multi_cand = int((df["n_candidates"] > 1).sum())
    n_checkable = len(resolved)
    n_match = int((resolved["assigned_mobile_cation"] == resolved["element_with_largest_displacement"]).sum())
    text = f"""\\begin{{table}}[H]\\centering\\small
\\caption{{Independent, structure-based validation of the formula-based mobile-cation assignment,
Part~B dataset ({n_total} entries, {n_multi_cand} with more than one candidate mobile-cation
element present in the formula). For each entry, the assigned mobile cation is checked against
the element with the single largest atomic displacement between the initial and final NEB-endpoint
structures. Agreement: {n_match}/{n_checkable} ({100*n_match/n_checkable:.1f}\\%). The
{len(mismatches)} disagreements below are excluded in the robustness check reported in the main
text.}}
\\label{{tab:mobile_cation_validation}}
\\begin{{tabular}}{{l>{{\\centering\\arraybackslash}}p{{4.0cm}}>{{\\centering\\arraybackslash}}p{{2.2cm}}>{{\\centering\\arraybackslash}}p{{2.4cm}}}}
\\toprule
jid & Formula & Assigned cation & Largest-displ.\\ element \\\\
\\midrule
{rows}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T15_mobile_cation_validation.tex", text)


def t16_gp_uncertainty_detail():
    df = pd.read_csv(MODELS_DIR / "gp_vs_ensemble_full_uncertainty.csv")
    rows = ""
    proto_names = {"mono_to_multi": "Mono $\\rightarrow$ Multi",
                   "multi_to_mono": "Multi $\\rightarrow$ Mono",
                   "random_split": "Random split"}
    for _, r in df.iterrows():
        rho_gp = "undefined" if pd.isna(r["gp_error_uncertainty_spearman_rho"]) else f"{r['gp_error_uncertainty_spearman_rho']:.3f}"
        rows += (f"{proto_names[r['protocol']]} & {r['gp_mean_interval_width_95']:.2f} & "
                  f"{r['ensemble_mean_interval_width_95']:.2f} & {rho_gp} & "
                  f"{r['ensemble_error_uncertainty_spearman_rho']:.3f} \\\\\n")
    text = f"""\\begin{{table}}[H]\\centering\\small
\\caption{{Full uncertainty comparison: mean 95\\% predictive-interval width and the Spearman
correlation between predicted uncertainty and absolute error, Gaussian process regression
(native posterior, including its WhiteKernel observation-noise term, i.e.\\ total predictive
standard deviation rather than latent-function uncertainty alone) vs.\\ the 30-member bootstrap
ensemble. The Gaussian process's much wider intervals explain its higher empirical coverage
reported in main text Figure~7; its near-constant predictive variance leaves its
error--uncertainty correlation undefined (zero variance) in two of three protocols.}}
\\label{{tab:gp_uncertainty_detail}}
\\begin{{tabular}}{{l>{{\\centering\\arraybackslash}}p{{2.6cm}}>{{\\centering\\arraybackslash}}p{{2.6cm}}>{{\\centering\\arraybackslash}}p{{2.0cm}}>{{\\centering\\arraybackslash}}p{{2.0cm}}}}
\\toprule
Protocol & GP mean 95\\% width (eV) & Ensemble mean 95\\% width (eV) & GP $\\rho$(error,$\\sigma$) & Ensemble $\\rho$(error,$\\sigma$) \\\\
\\midrule
{rows}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T16_gp_uncertainty_detail.tex", text)


def t17_confound_and_subset():
    conf = pd.read_csv(MODELS_DIR / "confound_regression.csv")
    rows = ""
    for _, r in conf.iterrows():
        rows += f"{r['model']} & {r['n']} & {r['beta_V']:.3f} & [{r['beta_V_CI_lo']:.3f}, {r['beta_V_CI_hi']:.3f}] \\\\\n"
    text = f"""\\begin{{table}}[H]\\centering\\small
\\caption{{Confound-control regression for Part~A, $e_i=\\beta_0+\\beta_V V_i+f(E_{{m,i}}^{{DFT}})+\\varepsilon_i$
(signed bias on mobile-cation valence and a quadratic function of the DFT barrier), per foundation
potential. The valence coefficient $\\beta_V$ remains significantly negative for every model after
this control.}}
\\label{{tab:confound_regression}}
\\begin{{tabular}}{{lccc}}
\\toprule
Model & $n$ & $\\beta_V$ (eV) & 95\\% cluster-bootstrap CI \\\\
\\midrule
{rows}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T17_confound_regression.tex", text)

    sub = pd.read_csv(MODELS_DIR / "common_subset_check.csv")
    rows2 = ""
    for _, r in sub.iterrows():
        rows2 += (f"{r['model']} & {int(r['n_mono'])} & {int(r['n_multi'])} & "
                   f"{r['mono_to_multi_MAE_commonsubset']:.3f} & {r['multi_to_mono_MAE_commonsubset']:.3f} \\\\\n")
    text2 = f"""\\begin{{table}}[H]\\centering\\small
\\caption{{Part~B directional benchmark, restricted to the 548 Part~B entries also present in
Part~A's 574-path foundation-potential benchmark, confirming the directional pattern is not an
artifact of the two parts using different, differently-selected subsets of the underlying
literature-compiled structures.}}
\\label{{tab:common_subset}}
\\begin{{tabular}}{{lccccc}}
\\toprule
Model & $n$ mono & $n$ multi & Mono$\\to$Multi MAE (eV) & Multi$\\to$Mono MAE (eV) \\\\
\\midrule
{rows2}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T18_common_subset_check.tex", text2)


if __name__ == "__main__":
    t6_corrected()
    t13_cation_balanced()
    t15_mobile_cation_validation()
    t16_gp_uncertainty_detail()
    t17_confound_and_subset()
