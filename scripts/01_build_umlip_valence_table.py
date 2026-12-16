"""
Part A, step 1: build a per-path, per-model table joining the Bheemaguli,
Xiao & Sai Gautam (2026, Digital Discovery) foundation-uMLIP zero-shot
migration-barrier predictions against their own DFT-NEB reference values,
with mobile-cation valence resolved directly from each path's full
simulation-cell chemical formula.

Inputs:
  data/Dataset-2_uMLIP-NEB-results.json   -- DFT reference set (574 paths)
  data/mlips-migration-barriers-repo/Dataset-2/<sys_name>/<MODEL>/{energies.csv,neb_results.csv}
      -- per-model predicted migration barrier for each path

Output:
  data/umlip_valence_table.parquet / .csv
"""
import json
import re
from pathlib import Path

import pandas as pd
from pymatgen.core.composition import Composition

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
REPO_DIR = DATA_DIR / "mlips-migration-barriers-repo" / "Dataset-2"
REF_JSON = DATA_DIR / "Dataset-2_uMLIP-NEB-results.json"

# Candidate mobile-cation list, alkali-vs-alkaline-earth/post-transition-metal
# valence map, and an alkali-preference resolution heuristic for compositions
# where more than one candidate cation is present.
CANDIDATES = ["Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Zn", "Al"]
ALKALI = {"Li", "Na", "K", "Rb", "Cs"}
VALENCE = {"Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1,
           "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Al": 3}

# Model folder name -> canonical model name, as actually spelled in the
# source repo (confirmed by direct inspection 2026-12-16, not assumed).
MODEL_DIRS = {
    "MACE": "MACE-MP-0",
    "CHGNET": "CHGNet",
    "M3GNET": "M3GNet",
    "Orb-v3": "Orb-v3",
    "SevenNet_run_ACTUAL": "SevenNet",
}
# Per-model result-file name, confirmed by direct inspection: MACE alone
# uses "neb_results.csv"; every other model uses "energies.csv".
RESULT_FILENAME = {
    "MACE": "neb_results.csv",
    "CHGNET": "energies.csv",
    "M3GNET": "energies.csv",
    "Orb-v3": "energies.csv",
    "SevenNet_run_ACTUAL": "energies.csv",
}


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
    return None, present  # genuinely ambiguous, flagged not guessed


def parse_migration_barrier(csv_path):
    """The per-model result file ends with a line 'Migration Barrier,<value>'
    after the per-image energy rows. Parse it directly rather than
    recomputing max-min, since the source repo's own value is authoritative
    and some files may include images beyond the simple two-endpoint case."""
    if not csv_path.exists():
        return None
    text = csv_path.read_text()
    m = re.search(r"Migration Barrier,\s*([-\d.eE]+)", text)
    if m is None:
        return None
    return float(m.group(1))


def main():
    with open(REF_JSON) as f:
        records = json.load(f)
    print(f"Loaded {len(records)} DFT reference entries")

    rows = []
    n_missing_dir = 0
    for r in records:
        mobile, present = assign_mobile_cation(r["formula"])
        row = {
            "jid": r["jid"],
            "sys_name": r["sys_name"],
            "formula": r["formula"],
            "crystal_class": r["crystal_class"],
            "space_group": r["space_group"],
            "XC": r["XC"],
            "target_Em_DFT": r["target"],
            "mobile_cation": mobile,
            "candidate_cations_present": ",".join(present),
            "n_candidates": len(present),
        }
        comp_dir = REPO_DIR / r["sys_name"]
        if not comp_dir.is_dir():
            n_missing_dir += 1
        for folder, canon_name in MODEL_DIRS.items():
            fname = RESULT_FILENAME[folder]
            csv_path = comp_dir / folder / fname
            row[f"Em_{canon_name}"] = parse_migration_barrier(csv_path)
        rows.append(row)

    df = pd.DataFrame(rows)
    df["valence"] = df["mobile_cation"].map(VALENCE)
    df["is_multivalent"] = df["valence"] >= 2

    n_unresolved = df["mobile_cation"].isna().sum()
    print(f"\nComposition directories not found in repo: {n_missing_dir}/{len(df)}")
    print(f"Mobile cation resolved for {len(df) - n_unresolved}/{len(df)} entries")
    print("Unresolved (ambiguous, 2+ non-alkali candidates or none):")
    print(df[df["mobile_cation"].isna()][["formula", "candidate_cations_present"]].to_string())

    print("\nMobile-cation counts (all 574 entries):")
    print(df["mobile_cation"].value_counts(dropna=False))

    print("\nMonovalent vs multivalent counts (resolved only):")
    print(df.dropna(subset=["mobile_cation"])["is_multivalent"].value_counts())

    print("\nPer-model prediction coverage (non-null Em):")
    for canon_name in MODEL_DIRS.values():
        col = f"Em_{canon_name}"
        print(f"  {canon_name}: {df[col].notna().sum()}/{len(df)}")

    df.to_parquet(DATA_DIR / "umlip_valence_table.parquet")
    df.to_csv(DATA_DIR / "umlip_valence_table.csv", index=False)
    print(f"\nSaved {DATA_DIR / 'umlip_valence_table.parquet'}")


if __name__ == "__main__":
    main()
