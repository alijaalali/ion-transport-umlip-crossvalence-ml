import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Structure, Lattice
from pymatgen.core.composition import Composition
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)
OUT_DIR = BASE / "models"
SEED = 42

CANDIDATES = ["Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Zn", "Al"]
VALENCE = {"Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
           "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Al": 3}


def log(msg):
    print(f"\n=== {msg} ===", flush=True)


def section1():
    log("1. Directional-pattern recount (Part B, 15 models)")
    summ = pd.read_csv(MODELS_DIR / "partB_summary.csv")
    summ["supports_claimed_direction"] = summ["mono_to_multi_MAE"] < summ["multi_to_mono_MAE"]
    n_support = int(summ["supports_claimed_direction"].sum())
    n_reverse = int((~summ["supports_claimed_direction"]).sum())
    print(summ[["model", "mono_to_multi_MAE", "multi_to_mono_MAE", "supports_claimed_direction"]]
          .to_string(index=False))
    print(f"\nSupport claimed direction (mono->multi easier): {n_support}/15")
    print(f"Reverse direction (multi->mono easier):           {n_reverse}/15")
    tree_boosting = {"RandomForest", "ExtraTrees", "GradientBoosting", "XGBoost", "LightGBM"}
    all_tree_support = summ[summ["model"].isin(tree_boosting)]["supports_claimed_direction"].all()
    print(f"All 5 tree/boosting models support claimed direction: {all_tree_support}")
    summ.to_csv(OUT_DIR / "directional_pattern_recount.csv", index=False)
    return summ


def _fit_ols_betaV(sub):
    X = np.column_stack([np.ones(len(sub)), sub["V"], sub["E_dft"], sub["E_dft2"]])
    y = sub["signed_bias"].to_numpy(float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef[1]  # index of V


def section2():
    log("2. Confound-control regression: signed bias ~ valence + f(DFT barrier)")
    df = pd.read_parquet(DATA_DIR / "umlip_valence_table.parquet")
    df = df.dropna(subset=["mobile_cation"]).copy()
    models = ["MACE-MP-0", "CHGNet", "M3GNet", "Orb-v3", "SevenNet"]
    results = []
    rng = np.random.RandomState(SEED)
    for m in models:
        sub = df.dropna(subset=[f"Em_{m}"]).copy()
        sub["signed_bias"] = sub[f"Em_{m}"] - sub["target_Em_DFT"]
        sub["V"] = sub["is_multivalent"].astype(int)
        sub["E_dft"] = sub["target_Em_DFT"]
        sub["E_dft2"] = sub["E_dft"] ** 2
        beta_V = _fit_ols_betaV(sub)

        formulas = sub["formula"].to_numpy()
        uniq = np.unique(formulas)
        boots = []
        for _ in range(2000):
            samp = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([np.where(formulas == s)[0] for s in samp])
            boots.append(_fit_ols_betaV(sub.iloc[idx]))
        boots = np.array(boots)
        ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])

        results.append({
            "model": m, "n": len(sub), "beta_V": beta_V,
            "beta_V_CI_lo": ci_lo, "beta_V_CI_hi": ci_hi,
        })
        print(f"{m}: beta_V={beta_V:.4f} eV (95% cluster-bootstrap CI "
              f"[{ci_lo:.4f}, {ci_hi:.4f}]), n={len(sub)}")
    out = pd.DataFrame(results)
    out.to_csv(OUT_DIR / "confound_regression.csv", index=False)
    all_negative_excl_zero = bool((out["beta_V_CI_hi"] < 0).all())
    print(f"\nAll 5 models: beta_V (valence coefficient) CI entirely below zero after "
          f"controlling for DFT barrier magnitude (quadratic): {all_negative_excl_zero}")
    return out


def section3():
    log("3. Common-subset check (Part A paths also present in Part B dataset)")
    partA = pd.read_parquet(DATA_DIR / "umlip_valence_table.parquet")
    with open(DATA_DIR / "EM-COMPLETE-DATASET-WITH-METADATA.json") as f:
        partB_raw = json.load(f)
    partB_jids = {r["jid"] for r in partB_raw}
    partA_jids = set(partA["jid"].dropna())
    common = partA_jids & partB_jids
    print(f"Part A jids: {len(partA_jids)}, Part B jids: {len(partB_jids)}, "
          f"common (by jid): {len(common)}")

    if len(common) < 50:
        partB_df = pd.DataFrame(partB_raw)[["jid", "formula", "target"]]
        partA_m = partA[["jid", "formula", "target_Em_DFT"]].rename(
            columns={"target_Em_DFT": "target"})
        merged = partA_m.merge(partB_df, on=["formula"], suffixes=("_A", "_B"))
        merged = merged[np.isclose(merged["target_A"], merged["target_B"], atol=1e-3)]
        common_formulas = set(merged["formula"])
        print(f"Fallback formula+target match: {len(merged)} rows / "
              f"{len(common_formulas)} distinct formulas")
        partB_feat = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
        mask = partB_feat["formula"].isin(common_formulas)
    else:
        partB_feat = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
        mask = partB_feat["jid"].isin(common)

    n_match = int(mask.sum())
    print(f"Part B feature-table rows matched to Part A's path set: {n_match}")
    if n_match < 30:
        print("Too few matched rows for a meaningful restricted refit; reporting count only.")
        return {"n_matched": n_match}

    sub = partB_feat[mask].reset_index(drop=True)
    feature_cols = [c for c in sub.columns if c.startswith("magpie_") or c.startswith("class_")
                     or c in ("vol_per_atom", "mobile_coord_mean", "mobile_coord_min",
                               "mobile_coord_max", "mobile_nn_dist_mean", "mobile_nn_dist_min")]
    X = sub[feature_cols].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    X = np.where(np.isnan(X), 0.0, X)
    y = sub["target_Em"].to_numpy(float)
    mono = (~sub["is_multivalent"]).to_numpy()
    multi = sub["is_multivalent"].to_numpy()
    out_rows = []
    for name, Model in [("XGBoost", lambda: XGBRegressor(n_estimators=300, max_depth=4,
                                                            learning_rate=0.05, subsample=0.8,
                                                            colsample_bytree=0.7, reg_lambda=1.0,
                                                            random_state=SEED, verbosity=0)),
                         ("RandomForest", lambda: RandomForestRegressor(n_estimators=300,
                                                                          random_state=SEED))]:
        if mono.sum() < 5 or multi.sum() < 5:
            continue
        m1 = Model(); m1.fit(X[mono], y[mono])
        mae_m2m = mean_absolute_error(y[multi], m1.predict(X[multi]))
        m2 = Model(); m2.fit(X[multi], y[multi])
        mae_x2x = mean_absolute_error(y[mono], m2.predict(X[mono]))
        out_rows.append({"model": name, "n_mono": int(mono.sum()), "n_multi": int(multi.sum()),
                          "mono_to_multi_MAE_commonsubset": mae_m2m,
                          "multi_to_mono_MAE_commonsubset": mae_x2x})
        print(f"{name} on common subset (n_mono={mono.sum()}, n_multi={multi.sum()}): "
              f"mono->multi={mae_m2m:.3f} eV, multi->mono={mae_x2x:.3f} eV")
    out = pd.DataFrame(out_rows)
    out.to_csv(OUT_DIR / "common_subset_check.csv", index=False)
    return out


def jarvis_to_structure(d):
    lattice = Lattice(d["lattice_mat"])
    return Structure(lattice, d["elements"], d["coords"], coords_are_cartesian=False)


def max_displacement_by_element(struct_ini, struct_fin):
    if len(struct_ini) != len(struct_fin):
        return {}
    disp_by_el = {}
    lattice = struct_ini.lattice
    for i in range(len(struct_ini)):
        el = struct_ini[i].specie.symbol
        f1 = struct_ini[i].frac_coords
        f2 = struct_fin[i].frac_coords
        df_ = f1 - f2
        df_ -= np.round(df_)
        d_cart = lattice.get_cartesian_coords(df_)
        dist = float(np.linalg.norm(d_cart))
        disp_by_el[el] = max(disp_by_el.get(el, 0.0), dist)
    return disp_by_el


def section4():
    log("4. Mobile-cation assignment validation (independent structural check)")
    with open(DATA_DIR / "EM-COMPLETE-DATASET-WITH-METADATA.json") as f:
        records = json.load(f)

    rows = []
    for r in records:
        comp = Composition(r["formula"].replace(" ", ""))
        present = [el.symbol for el in comp.elements if el.symbol in CANDIDATES]
        try:
            si = jarvis_to_structure(r["structure_ini"])
            sf = jarvis_to_structure(r["structure_fin"])
            disp = max_displacement_by_element(si, sf)
        except Exception:
            disp = {}
        moved_most = max(disp, key=disp.get) if disp else None
        rows.append({
            "jid": r["jid"], "formula": r["formula"],
            "n_candidates": len(present), "candidates": ",".join(present),
            "element_with_largest_displacement": moved_most,
            "largest_displacement_A": disp.get(moved_most) if moved_most else None,
        })
    val = pd.DataFrame(rows)

    def assign(formula):
        comp = Composition(formula.replace(" ", ""))
        present = [el.symbol for el in comp.elements if el.symbol in CANDIDATES]
        if len(present) == 1:
            return present[0]
        alkalis = [e for e in present if e in {"Li", "Na", "K", "Rb", "Cs"}]
        if len(alkalis) == 1:
            return alkalis[0]
        return None

    val["assigned_mobile_cation"] = val["formula"].apply(assign)
    resolved = val.dropna(subset=["assigned_mobile_cation", "element_with_largest_displacement"]).copy()
    resolved["match"] = (resolved["assigned_mobile_cation"]
                          == resolved["element_with_largest_displacement"])
    n_multi_candidate = int((val["n_candidates"] > 1).sum())
    n_resolved = len(resolved)
    n_match = int(resolved["match"].sum())
    print(f"Total entries: {len(val)}")
    print(f"Entries with >1 candidate mobile-cation element present in formula: {n_multi_candidate}")
    print(f"Entries where assignment could be checked against structural displacement: {n_resolved}")
    print(f"Agreement (assigned cation = element with largest ini->fin displacement): "
          f"{n_match}/{n_resolved} ({100*n_match/n_resolved:.1f}%)")
    mismatches = resolved[~resolved["match"]]
    print(f"Mismatches ({len(mismatches)}):")
    if len(mismatches):
        print(mismatches[["jid", "formula", "assigned_mobile_cation",
                           "element_with_largest_displacement"]].to_string(index=False))
    val.to_csv(OUT_DIR / "mobile_cation_structural_validation.csv", index=False)
    return val, mismatches


def voronoi_coord(struct, idx):
    from pymatgen.analysis.local_env import VoronoiNN
    try:
        vnn = VoronoiNN(tol=0.05)
        return len(vnn.get_nn_info(struct, idx))
    except Exception:
        return np.nan


def section5():
    log("5. Path-specific descriptors (migration distance, coordination change, local distortion)")
    with open(DATA_DIR / "EM-COMPLETE-DATASET-WITH-METADATA.json") as f:
        records = json.load(f)

    def assign(formula):
        comp = Composition(formula.replace(" ", ""))
        present = [el.symbol for el in comp.elements if el.symbol in CANDIDATES]
        if len(present) == 1:
            return present[0]
        alkalis = [e for e in present if e in {"Li", "Na", "K", "Rb", "Cs"}]
        if len(alkalis) == 1:
            return alkalis[0]
        return None

    rows = []
    for r in records:
        mobile = assign(r["formula"])
        row = {"jid": r["jid"], "formula": r["formula"], "mobile_cation": mobile,
               "target_Em": r["target"]}
        if mobile is None:
            rows.append(row)
            continue
        try:
            si = jarvis_to_structure(r["structure_ini"])
            sf = jarvis_to_structure(r["structure_fin"])
        except Exception:
            rows.append(row)
            continue
        if len(si) != len(sf):
            rows.append(row)
            continue
        mobile_idx = [i for i in range(len(si)) if si[i].specie.symbol == mobile]
        if not mobile_idx:
            rows.append(row)
            continue
        lattice = si.lattice
        disps = []
        for i in mobile_idx:
            df_ = si[i].frac_coords - sf[i].frac_coords
            df_ -= np.round(df_)
            disps.append(float(np.linalg.norm(lattice.get_cartesian_coords(df_))))
        i_move = mobile_idx[int(np.argmax(disps))]
        row["migration_distance"] = float(np.max(disps))

        coord_ini = voronoi_coord(si, i_move)
        coord_fin = voronoi_coord(sf, i_move)
        row["coord_ini"] = coord_ini
        row["coord_fin"] = coord_fin
        row["coord_change"] = (coord_fin - coord_ini) if np.isfinite(coord_ini) and np.isfinite(coord_fin) else np.nan

        f_mid = 0.5 * (si[i_move].frac_coords + sf[i_move].frac_coords)
        cart_mid = lattice.get_cartesian_coords(f_mid)
        min_d = np.inf
        for j in range(len(si)):
            if j == i_move:
                continue
            fj = si[j].frac_coords
            d_f = fj - f_mid
            d_f -= np.round(d_f)
            d_cart = np.linalg.norm(lattice.get_cartesian_coords(d_f))
            min_d = min(min_d, d_cart)
        row["bottleneck_radius_proxy"] = float(min_d) if np.isfinite(min_d) else np.nan

        fw_disps = []
        for j in range(len(si)):
            if si[j].specie.symbol == mobile:
                continue
            dfj = si[j].frac_coords - sf[j].frac_coords
            dfj -= np.round(dfj)
            fw_disps.append(np.linalg.norm(lattice.get_cartesian_coords(dfj)))
        row["framework_rms_distortion"] = float(np.sqrt(np.mean(np.square(fw_disps)))) if fw_disps else np.nan

        rows.append(row)

    path_df = pd.DataFrame(rows)
    path_df.to_csv(OUT_DIR / "path_specific_descriptors.csv", index=False)
    cov = path_df[["migration_distance", "coord_change", "bottleneck_radius_proxy",
                    "framework_rms_distortion"]].notna().sum()
    print(f"Coverage out of {len(path_df)} entries:\n{cov}")

    dup = path_df[path_df["formula"].str.replace(" ", "") == "MgCoSiO4"]
    if len(dup):
        print("\nMgCoSiO4 entries (duplicate-prediction case the reviewer flagged):")
        print(dup[["jid", "target_Em", "migration_distance", "coord_change",
                    "bottleneck_radius_proxy", "framework_rms_distortion"]].to_string(index=False))

    feat_df = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
    merged = feat_df.merge(
        path_df[["jid", "migration_distance", "coord_change",
                 "bottleneck_radius_proxy", "framework_rms_distortion"]],
        on="jid", how="left")
    base_cols = [c for c in merged.columns if c.startswith("magpie_") or c.startswith("class_")
                 or c in ("vol_per_atom", "mobile_coord_mean", "mobile_coord_min",
                           "mobile_coord_max", "mobile_nn_dist_mean", "mobile_nn_dist_min")]
    path_cols = ["migration_distance", "coord_change", "bottleneck_radius_proxy",
                 "framework_rms_distortion"]
    y = merged["target_Em"].to_numpy(float)
    mono = (~merged["is_multivalent"]).to_numpy()
    multi = merged["is_multivalent"].to_numpy()

    def run(cols):
        X = merged[cols].to_numpy(float)
        X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
        X = np.where(np.isnan(X), 0.0, X)
        m1 = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbosity=0)
        m1.fit(X[mono], y[mono])
        mae_m2m = mean_absolute_error(y[multi], m1.predict(X[multi]))
        m2 = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbosity=0)
        m2.fit(X[multi], y[multi])
        mae_x2x = mean_absolute_error(y[mono], m2.predict(X[mono]))
        return mae_m2m, mae_x2x

    mae_base_m2m, mae_base_x2x = run(base_cols)
    mae_path_m2m, mae_path_x2x = run(base_cols + path_cols)
    print(f"\nXGBoost without path descriptors: mono->multi={mae_base_m2m:.3f}, "
          f"multi->mono={mae_base_x2x:.3f}")
    print(f"XGBoost WITH path descriptors:     mono->multi={mae_path_m2m:.3f}, "
          f"multi->mono={mae_path_x2x:.3f}")

    pd.DataFrame([{"features": "without_path", "mono_to_multi_MAE": mae_base_m2m,
                    "multi_to_mono_MAE": mae_base_x2x},
                  {"features": "with_path", "mono_to_multi_MAE": mae_path_m2m,
                   "multi_to_mono_MAE": mae_path_x2x}]).to_csv(
        OUT_DIR / "path_descriptor_effect.csv", index=False)
    return path_df


def section6():
    log("6. Cation-balanced (macro) vs row-weighted (micro) MAE, Part B")
    feat_df = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
    feature_cols = [c for c in feat_df.columns if c.startswith("magpie_") or c.startswith("class_")
                     or c in ("vol_per_atom", "mobile_coord_mean", "mobile_coord_min",
                               "mobile_coord_max", "mobile_nn_dist_mean", "mobile_nn_dist_min")]
    X = feat_df[feature_cols].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    X = np.where(np.isnan(X), 0.0, X)
    y = feat_df["target_Em"].to_numpy(float)
    mono = (~feat_df["is_multivalent"]).to_numpy()
    multi = feat_df["is_multivalent"].to_numpy()
    cations = feat_df["mobile_cation"].to_numpy()

    print("Multivalent-row composition:", feat_df.loc[multi, "mobile_cation"].value_counts(normalize=True).round(3).to_dict())
    print("Monovalent-row composition:", feat_df.loc[mono, "mobile_cation"].value_counts(normalize=True).round(3).to_dict())

    def macro_micro_mae(y_true, y_pred, cats):
        micro = mean_absolute_error(y_true, y_pred)
        per_cat = {}
        for c in np.unique(cats):
            m = cats == c
            if m.sum() >= 3:
                per_cat[c] = mean_absolute_error(y_true[m], y_pred[m])
        macro = float(np.mean(list(per_cat.values()))) if per_cat else np.nan
        return micro, macro, per_cat

    m1 = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbosity=0)
    m1.fit(X[mono], y[mono])
    pred_m2m = m1.predict(X[multi])
    micro_m2m, macro_m2m, per_cat_m2m = macro_micro_mae(y[multi], pred_m2m, cations[multi])
    print(f"\nmono->multi: row-weighted (micro) MAE={micro_m2m:.3f}, "
          f"cation-balanced (macro) MAE={macro_m2m:.3f}")
    print(f"  per-cation: {per_cat_m2m}")

    m2 = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbosity=0)
    m2.fit(X[multi], y[multi])
    pred_x2x = m2.predict(X[mono])
    micro_x2x, macro_x2x, per_cat_x2x = macro_micro_mae(y[mono], pred_x2x, cations[mono])
    print(f"multi->mono: row-weighted (micro) MAE={micro_x2x:.3f}, "
          f"cation-balanced (macro) MAE={macro_x2x:.3f}")
    print(f"  per-cation: {per_cat_x2x}")

    pd.DataFrame([
        {"protocol": "mono_to_multi", "micro_MAE": micro_m2m, "macro_MAE": macro_m2m},
        {"protocol": "multi_to_mono", "micro_MAE": micro_x2x, "macro_MAE": macro_x2x},
    ]).to_csv(OUT_DIR / "cation_balanced_mae.csv", index=False)
    pd.DataFrame([{"protocol": "mono_to_multi", **per_cat_m2m},
                  {"protocol": "multi_to_mono", **per_cat_x2x}]).to_csv(
        OUT_DIR / "per_cation_mae.csv", index=False)


def section7():
    log("7. Bootstrap-CI audit (point estimate vs reported 95% CI)")
    summ = pd.read_csv(MODELS_DIR / "partB_summary.csv")
    n_outside = 0
    rows = []
    for _, r in summ.iterrows():
        for proto, mae_col, ci_col in [("mono_to_multi", "mono_to_multi_MAE", "mono_to_multi_CI95"),
                                         ("multi_to_mono", "multi_to_mono_MAE", "multi_to_mono_CI95")]:
            ci = eval(r[ci_col])
            point = r[mae_col]
            outside = not (ci[0] <= point <= ci[1])
            if outside:
                n_outside += 1
            rows.append({"model": r["model"], "protocol": proto, "point_MAE": point,
                          "CI_lo": ci[0], "CI_hi": ci[1], "point_outside_CI": outside})
    audit = pd.DataFrame(rows)
    print(audit[audit["point_outside_CI"]].to_string(index=False))
    print(f"\nTotal (model, protocol) pairs: {len(audit)}; point estimate outside its "
          f"own reported 95% CI: {n_outside}")
    audit.to_csv(OUT_DIR / "bootstrap_ci_audit.csv", index=False)
    return audit


def main():
    section1()
    section2()
    section3()
    section4()
    section5()
    section6()
    section7()


if __name__ == "__main__":
    main()
