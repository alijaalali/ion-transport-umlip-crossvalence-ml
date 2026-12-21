"""
A global-sensitivity-analysis figure: a 3D cone ("corn"-spike) rendering
of the ten SHAP-ranked features' Saltelli-sampled Sobol total-order
sensitivity indices (S_Ti), one cone per feature. Cones are colored by
feature type (composition/Magpie vs. structural) since that distinction
is this paper's own central feature-ablation finding. Reads only the
existing generalization_suite_results.json (already computed by
12_generalization_suite.py); no model is refit.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.text as mtext
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).resolve().parent))
from display_names import pretty_feature_column

BASE = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE / "models"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(exist_ok=True)

STRUCTURAL_FEATURES = {"vol_per_atom", "class_OXIDES"}
COLOR_STRUCTURAL = "#D65F00"
COLOR_COMPOSITION = "#1C84B8"

with open(MODELS_DIR / "generalization_suite_results.json") as f:
    gen = json.load(f)
sobol = gen["sobol_sensitivity"]

feats = sorted(sobol.keys(), key=lambda f: -sobol[f]["S_Ti"])
sti = [sobol[f]["S_Ti"] for f in feats]
n = len(feats)


def _cone(ax, x0, y0, z0, height, radius=0.34, n_theta=48, color="#4393c3", alpha=0.92, zorder=5):
    """One 3D cone: circular base at z0, apex at z0+height."""
    theta = np.linspace(0, 2 * np.pi, n_theta)
    xs = x0 + radius * np.cos(theta)
    ys = y0 + radius * np.sin(theta)
    apex = (x0, y0, z0 + height)
    side_faces = [[(xs[i], ys[i], z0), (xs[i + 1], ys[i + 1], z0), apex]
                  for i in range(n_theta - 1)]
    base_face = [(xs[i], ys[i], z0) for i in range(n_theta)]
    poly = Poly3DCollection(side_faces + [base_face], facecolor=color,
                             edgecolor="#333333", linewidths=0.2, alpha=alpha, zorder=zorder)
    ax.add_collection3d(poly)


fig = plt.figure(figsize=(11.0, 6.0))
ax = fig.add_subplot(111, projection="3d")
ax.computed_zorder = False

xx, yy = np.meshgrid([-0.7, n - 0.3], [-0.6, 0.6])
ax.plot_surface(xx, yy, np.zeros_like(xx), color="#dddddd", alpha=0.3, zorder=0)

for xi, feat in enumerate(feats):
    val = float(sobol[feat]["S_Ti"])
    color = COLOR_STRUCTURAL if feat in STRUCTURAL_FEATURES else COLOR_COMPOSITION
    _cone(ax, xi, 0.0, 0.0, max(val, 0.0005), color=color)

ax.set_xlim(-0.7, n - 0.3)
ax.set_ylim(-0.8, 0.8)
ax.set_zlim(0.0, max(sti) * 1.45)
ax.set_xticks(range(n))
ax.set_xticklabels([pretty_feature_column(f) for f in feats], fontsize=7.0, rotation=-55, ha="left")
ax.tick_params(axis="x", pad=0)
ax.set_yticks([])
ax.grid(False)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.fill = False
    axis.pane.set_edgecolor("none")
ax.set_zlabel("Sobol total-order index ($S_{T_i}$)", labelpad=8, fontsize=9.5)
ax.tick_params(axis="z", labelsize=8)
ax.set_title("Global sensitivity analysis: top-10 SHAP-ranked features\n"
             "(Sobol total-order index, 3D cone height = $S_{T_i}$)", fontsize=12, pad=0)
ax.view_init(elev=14, azim=-82)

handles = [mpatches.Patch(color=COLOR_COMPOSITION, label="Composition (Magpie)"),
           mpatches.Patch(color=COLOR_STRUCTURAL, label="Structural")]
ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.92), fontsize=9.5, frameon=False)
fig.tight_layout()

# 3D text (ax.text(x, y, z, ...)) ignores a plain `rotation` kwarg, and
# its on-screen angle is otherwise derived automatically from the
# viewing projection, which does not reliably reproduce the fixed -55
# degree angle used for the x-tick labels above. Instead, each value
# label is placed as a genuine 2D Text artist at the already-projected
# screen position of its data point (same projection Text3D itself uses
# internally), so its `rotation` is honored exactly -- giving it the
# same angle and reading direction as the feature-name labels below,
# instead of a different, projection-dependent orientation.
fig.canvas.draw()  # populates ax.M, needed before projecting any point
zspan = max(sti)
for xi, feat in enumerate(feats):
    val = float(sobol[feat]["S_Ti"])
    # A -55-degree label runs diagonally across more than one cone's own
    # width, so immediate neighbors collide unless alternating ones sit
    # noticeably higher above their own cone.
    stagger = 0.06 * zspan if xi % 2 == 1 else 0.0
    tx, ty, _ = proj3d._scale_proj_transform(
        np.array([float(xi)]), np.array([0.0]), np.array([val + 0.02 * zspan + stagger]), ax)
    label = mtext.Text(tx[0], ty[0], f"{val:.3f}", rotation=-55, ha="center", va="bottom",
                        fontsize=8.0, fontweight="bold", transform=ax.transData, zorder=10)
    ax.add_artist(label)
fig.savefig(FIG_DIR / "fig_sensitivity_sobol_cone.png", dpi=280, bbox_inches="tight")
plt.close(fig)
print("Saved fig_sensitivity_sobol_cone.png")
