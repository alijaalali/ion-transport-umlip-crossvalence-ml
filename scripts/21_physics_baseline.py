"""
Physics/empirical-heuristic baseline: a literature-fixed, size-mismatch
migration-barrier model, evaluated zero-shot, with only its amplitude
and offset calibrated by ordinary least squares. The functional form is
fixed from the standard elastic-strain picture of ion migration in
solid-state ionics (migration barrier scales with the square of the
mismatch between the mobile ion's own size and the geometric "doorway"
it must pass through, e.g. Anderson & Stuart, J. Am. Ceram. Soc. 1954,
37, 573), not fit to this dataset. Ionic radii are the standard CN=6
Shannon effective ionic radii (Shannon, Acta Crystallogr. A 1976, 32,
751-767), a literature table. The "doorway" size uses the mobile
cation's own mean nearest-neighbor distance already computed in this
pipeline's own descriptor set.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_protocols import protocols
from display_names import pretty_protocol
from metrics_full import full_metrics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
FIG_DIR = BASE / "figures"
TABLES_DIR = BASE / "tables"
FIG_DIR.mkdir(exist_ok=True)
TABLES_DIR.mkdir(exist_ok=True)

# Shannon (1976) effective ionic radii, CN = 6, angstrom.
SHANNON_RADII_CN6 = {
    "Li": 0.76, "Na": 1.02, "K": 1.38, "Rb": 1.52, "Cs": 1.67,
    "Mg": 0.72, "Ca": 1.00, "Sr": 1.18, "Ba": 1.35, "Zn": 0.74, "Al": 0.535,
}

df = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
y = df["target_Em"].to_numpy(float)

missing_cations = set(df["mobile_cation"].unique()) - set(SHANNON_RADII_CN6)
if missing_cations:
    raise RuntimeError(f"No tabulated Shannon radius for: {missing_cations}")

r_ion = df["mobile_cation"].map(SHANNON_RADII_CN6).to_numpy(float)
doorway = df["mobile_nn_dist_mean"].to_numpy(float)
X_phys = ((r_ion / doorway) ** 2).reshape(-1, 1)

protos = protocols(df)
rows = []
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))

for ax, (proto_name, (tr, te)) in zip(axes, protos.items()):
    reg = LinearRegression().fit(X_phys[tr], y[tr])
    pred = reg.predict(X_phys[te])
    m = full_metrics(y[te], pred)
    rows.append({"protocol": proto_name, "model": "Physics baseline (size-mismatch)",
                 "MAE": m["MAE"], "RMSE": m["RMSE"], "R2": m["R2"], "n": int(te.sum()),
                 "slope": float(reg.coef_[0]), "intercept": float(reg.intercept_)})
    print(f"{proto_name}: physics-baseline MAE={m['MAE']:.3f} eV, R2={m['R2']:.3f}")

    ax.scatter(y[te], pred, s=10, alpha=0.5, color="#718096")
    lims = [0, max(y[te].max(), pred.max()) * 1.05]
    ax.plot(lims, lims, "k--", lw=1)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_title(pretty_protocol(proto_name), fontsize=10)
    ax.set_xlabel("DFT $E_m$ (eV)", fontsize=9)
    if ax is axes[0]:
        ax.set_ylabel("Physics-baseline predicted $E_m$ (eV)", fontsize=9)

fig.suptitle("Zero-shot size-mismatch physics baseline (amplitude/offset calibrated only)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(FIG_DIR / "si_fig_physics_baseline.png", dpi=280, bbox_inches="tight")
print("saved figures/si_fig_physics_baseline.png")

phys_df = pd.DataFrame(rows)
phys_df.to_csv(TABLES_DIR / "physics_baseline_results.csv", index=False)
print("saved tables/physics_baseline_results.csv")
