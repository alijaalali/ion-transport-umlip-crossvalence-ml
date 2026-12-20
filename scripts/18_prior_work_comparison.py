"""
Prior-work comparison: re-aggregates the public uMLIP-NEB benchmark data
(data/umlip_valence_table.csv) without the valence stratification the
main analysis applies, to show what a reader would see from the
pooled results alone, for direct comparison against the valence-
stratified finding reported elsewhere in this pipeline.
"""
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"

df = pd.read_csv(DATA_DIR / "umlip_valence_table.csv")

MODELS = ["MACE-MP-0", "CHGNet", "M3GNet", "Orb-v3", "SevenNet"]
pooled_mae = {m: (df[f"Em_{m}"] - df["target_Em_DFT"]).abs().mean() for m in MODELS}
best_model = min(pooled_mae, key=pooled_mae.get)

print(f"Pooled (no valence stratification), n={len(df)}:")
for m, mae in pooled_mae.items():
    print(f"  {m}: MAE = {mae:.3f} eV")
print(f"  best pooled model: {best_model} (MAE = {pooled_mae[best_model]:.3f} eV)")
