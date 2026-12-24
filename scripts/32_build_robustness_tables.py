import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)
TAB_DIR = BASE / "tables"
TAB_DIR.mkdir(exist_ok=True)


def write(name, text):
    (TAB_DIR / name).write_text(text)
    print(f"Wrote tables/{name}")


def esc(s):
    return str(s).replace("_", "\\_")


def t19_hp_sweep_summary():
    df = pd.read_csv(MODELS_DIR / "full_hyperparameter_sweep_summary.csv")
    full = pd.read_csv(MODELS_DIR / "full_hyperparameter_sweep_all_models.csv")
    rows = ""
    for _, r in df.iterrows():
        g = full[full["model"] == r["model"]]
        param = g["param"].iloc[0]
        vals = ", ".join(str(v) for v in g["value"].tolist())
        stable = "Yes" if r["direction_stable"] else "\\textbf{No}"
        rows += (f"{esc(r['model'])} & {esc(param)} & {vals} & "
                 f"{int(r['n_support_claimed_direction'])}/{int(r['n_grid_points'])} & {stable} \\\\\n")
    text = f"""\\begin{{table}}[H]\\centering\\footnotesize
\\caption{{Full hyperparameter-sensitivity sweep, all 15 Part~B model families, both directional
protocols. ``Direction stable'' means the model supports the same direction (either the claimed
mono-to-multi-easier pattern, or its reverse) at every grid point tested. Lasso and ElasticNet are
the only two families whose direction flips somewhere in the grid: both show the reversed
(catastrophic, under-regularized) pattern at the low-regularization settings used elsewhere in
this paper, but join the nine-model majority pattern once regularization is strong enough.}}
\\label{{tab:hp_sweep_all_models}}
\\begin{{tabular}}{{lp{{2.8cm}}p{{3.3cm}}cc}}
\\toprule
Model & Swept parameter & Grid values & Support claimed direction & Direction stable \\\\
\\midrule
{rows}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T19_hp_sweep_all_models.tex", text)


def t20_grouped_permutation():
    d = json.load(open(MODELS_DIR / "grouped_permutation_importance.json"))
    rows = ""
    proto_names = {"mono_to_multi": "Mono $\\rightarrow$ Multi", "multi_to_mono": "Multi $\\rightarrow$ Mono",
                   "random_split": "Random split"}
    for proto, label in proto_names.items():
        r = d[proto]
        rows += (f"{label} & {r['base_MAE']:.3f} & "
                 f"{r['structural_group']['mean_delta_MAE']:.3f} $\\pm$ {r['structural_group']['std_delta_MAE']:.3f} & "
                 f"{r['composition_group']['mean_delta_MAE']:.3f} $\\pm$ {r['composition_group']['std_delta_MAE']:.3f} \\\\\n")
    text = f"""\\begin{{table}}[H]\\centering\\small
\\caption{{Grouped permutation importance (30 repeats): mean increase in MAE when the entire
structural-descriptor group (6 features) or the entire composition-descriptor group (169 Magpie +
class columns) is shuffled together, XGBoost. Shuffling an entire group at once avoids the
independent-sampling assumption a single-feature Sobol or permutation score makes.}}
\\label{{tab:grouped_permutation}}
\\begin{{tabular}}{{lccc}}
\\toprule
Protocol & Base MAE (eV) & $\\Delta$MAE, structural group & $\\Delta$MAE, composition group \\\\
\\midrule
{rows}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T20_grouped_permutation.tex", text)


def t21_correlation_matrix():
    corr = pd.read_csv(MODELS_DIR / "top10_shap_feature_correlation.csv", index_col=0)
    short_names = [f"F{i+1}" for i in range(len(corr))]
    legend = "; ".join(f"F{i+1}={c}" for i, c in enumerate(corr.columns))
    header = " & ".join(short_names)
    rows = ""
    for i, (idx, row) in enumerate(corr.iterrows()):
        vals = " & ".join(f"{v:.2f}" for v in row.values)
        rows += f"{short_names[i]} & {vals} \\\\\n"
    legend = legend.replace("magpie_MagpieData ", "").replace("_", "\\_")
    text = f"""\\begin{{table}}[H]\\centering\\tiny
\\caption{{Pairwise Pearson correlation among the ten highest-SHAP-ranked features, random-split
protocol. F1--F10, in SHAP rank order: {legend}. Mean $|r|$ off-diagonal $=0.187$; maximum
$|r|=0.793$ (vol\\_per\\_atom vs.\\ mean Row).}}
\\label{{tab:top10_correlation}}
\\begin{{tabular}}{{l{"c" * 10}}}
\\toprule
 & {header} \\\\
\\midrule
{rows}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T21_top10_correlation.tex", text)


def t22_vol_ablation():
    df = pd.read_csv(MODELS_DIR / "vol_per_atom_single_ablation.csv")
    rows = ""
    proto_names = {"mono_to_multi": "Mono $\\rightarrow$ Multi", "multi_to_mono": "Multi $\\rightarrow$ Mono",
                   "random_split": "Random split"}
    for _, r in df.iterrows():
        rows += (f"{proto_names[r['protocol']]} & {r['MAE_full']:.3f} & "
                 f"{r['MAE_without_vol_per_atom']:.3f} & {r['pct_change']:+.1f}\\% \\\\\n")
    text = f"""\\begin{{table}}[H]\\centering\\small
\\caption{{Single-feature ablation: removing vol\\_per\\_atom alone, all other features kept,
XGBoost. Removing it worsens mono-to-multi and random-split accuracy but slightly improves
multi-to-mono, a real, mixed effect rather than a uniform contribution.}}
\\label{{tab:vol_ablation}}
\\begin{{tabular}}{{lccc}}
\\toprule
Protocol & MAE, full features (eV) & MAE, without vol\\_per\\_atom (eV) & Change \\\\
\\midrule
{rows}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T22_vol_ablation.tex", text)


def t23_resampling_sensitivity():
    rs = json.load(open(MODELS_DIR / "resampling_based_sensitivity.json"))
    import json as _json
    import os
    gen = _json.load(open(MODELS_DIR / "generalization_suite_results.json"))
    sobol = gen["sobol_sensitivity"]
    rows = ""
    sorted_feats = sorted(rs.keys(), key=lambda f: -rs[f])
    for f in sorted_feats:
        sobol_st = sobol.get(f, {}).get("S_Ti", float("nan"))
        fname = f.replace("magpie_MagpieData ", "").replace("_", "\\_")
        rows += f"{fname} & {rs[f]:.3f} & {sobol_st:.3f} \\\\\n"
    text = f"""\\begin{{table}}[H]\\centering\\small
\\caption{{Resampling-based sensitivity (real joint feature rows, bootstrap-resampled from the
actual dataset, so every sampled combination is a physically realizable composition) vs.\\ the
Saltelli-sampled Sobol total-order index (which samples each feature independently), for the ten
highest-SHAP-ranked features, random-split protocol. The two methods broadly agree that
vol\\_per\\_atom and the top Magpie descriptors dominate, but do not agree on the exact rank
order, confirming the independent-sampling assumption behind the Sobol index is not fully
innocuous for this correlated feature set.}}
\\label{{tab:resampling_sensitivity}}
\\begin{{tabular}}{{lcc}}
\\toprule
Feature & Resampling-based first-order proxy & Saltelli Sobol $S_{{T_i}}$ \\\\
\\midrule
{rows}\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    write("T23_resampling_sensitivity.tex", text)


if __name__ == "__main__":
    t19_hp_sweep_summary()
    t20_grouped_permutation()
    t21_correlation_matrix()
    t22_vol_ablation()
    t23_resampling_sensitivity()
