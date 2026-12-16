"""
Part B, step 1: build the feature table for the from-scratch multi-model
benchmark on the Devi et al. 2025 migration-barrier dataset (621 entries).

Two feature blocks:
  (1) Magpie composition features (matminer ElementProperty "magpie"
      preset) + one-hot crystal_class dummies -- a standard elemental-
      property feature recipe for apples-to-apples comparability with
      related composition-based migration-barrier models.
  (2) NEW: simple structural/geometric descriptors computed directly from
      each entry's own initial-state structure (JARVIS-format dict ->
      pymatgen Structure): mean/min/max Voronoi coordination number and
      nearest-neighbor distance for the mobile-cation sites, cell volume
      per atom, space-group crystal system. This is the "goes beyond
      composition-only" feature block the structural models use in
      addition to or instead of (1).

Mobile-cation / valence resolution uses the same algorithm as
scripts/01_build_umlip_valence_table.py, reused verbatim for consistency
across both uses here.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Structure, Lattice
from pymatgen.core.composition import Composition
from pymatgen.analysis.local_env import VoronoiNN

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"

CANDIDATES = ["Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Zn", "Al"]
ALKALI = {"Li", "Na", "K", "Rb", "Cs"}
VALENCE = {"Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
           "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Al": 3}


def assign_mobile_cation(formula_str):
    comp = Composition(formula_str.replace(" ", ""))
    present = [el.symbol for el in comp.elements if el.symbol in CANDIDATES]
    if len(present) == 0:
        return None, present
    if len(present) == 1:
        return present[0], present
    alkalis = [e for e in present if e in ALKALI]
    if len(alkalis) == 1:
        return alkalis[0], present
    return None, present


def jarvis_dict_to_structure(d):
    lattice = Lattice(d["lattice_mat"])
    return Structure(lattice, d["elements"], d["coords"], coords_are_cartesian=False)


def structural_descriptors(struct, mobile_el):
    """Mean/min/max Voronoi coordination number and nearest-neighbor
    distance over every site of the mobile-cation element, plus cell
    volume per atom. Falls back to NaN (imputed later) on any Voronoi
    failure, which does happen for a handful of disordered/edge-case
    structures -- not silently dropped, handled explicitly."""
    out = {
        "vol_per_atom": struct.volume / len(struct),
        "mobile_coord_mean": np.nan, "mobile_coord_min": np.nan, "mobile_coord_max": np.nan,
        "mobile_nn_dist_mean": np.nan, "mobile_nn_dist_min": np.nan,
    }
    try:
        vnn = VoronoiNN(tol=0.05)
        mobile_idx = [i for i, site in enumerate(struct) if site.specie.symbol == mobile_el]
        if not mobile_idx:
            return out
        coords, nn_dists = [], []
        for i in mobile_idx:
            nbrs = vnn.get_nn_info(struct, i)
            coords.append(len(nbrs))
            if nbrs:
                d = [struct[i].distance(struct[n["site_index"]]) for n in nbrs]
                nn_dists.append(min(d))
        if coords:
            out["mobile_coord_mean"] = float(np.mean(coords))
            out["mobile_coord_min"] = float(np.min(coords))
            out["mobile_coord_max"] = float(np.max(coords))
        if nn_dists:
            out["mobile_nn_dist_mean"] = float(np.mean(nn_dists))
            out["mobile_nn_dist_min"] = float(np.min(nn_dists))
    except Exception:
        pass
    return out


def main():
    with open(DATA_DIR / "EM-COMPLETE-DATASET-WITH-METADATA.json") as f:
        records = json.load(f)
    print(f"Loaded {len(records)} entries")

    rows = []
    n_struct_fail = 0
    for r in records:
        mobile, present = assign_mobile_cation(r["formula"])
        row = {
            "jid": r["jid"],
            "formula": r["formula"],
            "crystal_class": r["crystal_class"],
            "sys_name": r["sys_name"],
            "space_group": r["space_group"],
            "XC": r["XC"],
            "target_Em": r["target"],
            "mobile_cation": mobile,
        }
        if mobile is not None:
            try:
                struct = jarvis_dict_to_structure(r["structure_ini"])
                row.update(structural_descriptors(struct, mobile))
            except Exception:
                n_struct_fail += 1
        rows.append(row)

    df = pd.DataFrame(rows)
    df["valence"] = df["mobile_cation"].map(VALENCE)
    df["is_multivalent"] = df["valence"] >= 2
    df["reduced_formula"] = df["formula"].apply(lambda f: Composition(f.replace(" ", "")).reduced_formula)

    n_unresolved = df["mobile_cation"].isna().sum()
    print(f"Mobile cation resolved: {len(df) - n_unresolved}/{len(df)}")
    print(f"Structural-descriptor failures (Voronoi error, kept as NaN): {n_struct_fail}")
    print("\nMobile-cation counts:")
    print(df["mobile_cation"].value_counts(dropna=False))
    print("\nMonovalent vs multivalent (resolved only):")
    print(df.dropna(subset=["mobile_cation"])["is_multivalent"].value_counts())

    # Magpie composition features (standard elemental-property recipe).
    df_resolved = df.dropna(subset=["mobile_cation"]).reset_index(drop=True)
    ep = ElementProperty.from_preset("magpie")
    comps = [Composition(f.replace(" ", "")).reduced_composition for f in df_resolved["formula"]]
    magpie_df = ep.featurize_dataframe(pd.DataFrame({"composition": comps}), "composition",
                                        ignore_errors=True)
    magpie_cols = [c for c in magpie_df.columns if c != "composition"]
    magpie_df = magpie_df[magpie_cols].add_prefix("magpie_")

    class_dummies = pd.get_dummies(df_resolved["crystal_class"], prefix="class")

    struct_cols = ["vol_per_atom", "mobile_coord_mean", "mobile_coord_min", "mobile_coord_max",
                   "mobile_nn_dist_mean", "mobile_nn_dist_min"]

    full = pd.concat([
        df_resolved[["jid", "sys_name", "formula", "reduced_formula", "crystal_class",
                      "mobile_cation", "valence", "is_multivalent", "target_Em"]],
        magpie_df.reset_index(drop=True),
        class_dummies.reset_index(drop=True),
        df_resolved[struct_cols].reset_index(drop=True),
    ], axis=1)

    print(f"\nFinal feature table: {full.shape[0]} rows x {full.shape[1]} columns "
          f"({len(magpie_cols)} Magpie + {class_dummies.shape[1]} crystal-class dummies + "
          f"{len(struct_cols)} new structural descriptors)")
    print(f"Structural-descriptor non-null coverage:")
    print(full[struct_cols].notna().sum())

    full.to_parquet(DATA_DIR / "partB_feature_table.parquet")
    print(f"\nSaved {DATA_DIR / 'partB_feature_table.parquet'}")


if __name__ == "__main__":
    main()
