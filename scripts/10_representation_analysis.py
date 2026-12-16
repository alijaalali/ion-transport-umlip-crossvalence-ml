"""
Representation / latent-space analysis: PCA, t-SNE, and UMAP projections
of the feature space, colored by mobile-cation valence. Directly
visualizes whether monovalent and multivalent rows occupy separable
regions of feature space -- the geometric picture behind the directional
transfer-failure finding in scripts 06-08: if the two valence classes
are well-separated in this projection, that is direct visual evidence of
a real distribution shift, not a modeling artifact.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import umap

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
SEED = 42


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
    return df, X, feature_cols


def main():
    df, X, feature_cols = load_data()
    Xs = StandardScaler().fit_transform(X)

    log("Running PCA...")
    pca = PCA(n_components=10, random_state=SEED)
    X_pca = pca.fit_transform(Xs)
    explained_var = pca.explained_variance_ratio_.tolist()

    log("Running t-SNE (perplexity=30)...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, init="pca")
    X_tsne = tsne.fit_transform(Xs)

    log("Running UMAP...")
    reducer = umap.UMAP(n_components=2, random_state=SEED)
    X_umap = reducer.fit_transform(Xs)

    out = pd.DataFrame({
        "jid": df["jid"].to_numpy(),
        "mobile_cation": df["mobile_cation"].to_numpy(),
        "is_multivalent": df["is_multivalent"].to_numpy(),
        "crystal_class": df["crystal_class"].to_numpy(),
        "target_Em": df["target_Em"].to_numpy(),
        "pca1": X_pca[:, 0], "pca2": X_pca[:, 1], "pca3": X_pca[:, 2],
        "tsne1": X_tsne[:, 0], "tsne2": X_tsne[:, 1],
        "umap1": X_umap[:, 0], "umap2": X_umap[:, 1],
    })
    out.to_csv(MODELS_DIR / "representation_projections.csv", index=False)

    # Quantify separability: for each 2D projection, compare between-class
    # (mono vs multi) centroid distance to within-class scatter -- a simple,
    # honest separability index (not a formal statistical test, reported as
    # a descriptive diagnostic alongside the visual projections).
    def separability(coords, labels):
        g0 = coords[~labels]
        g1 = coords[labels]
        c0, c1 = g0.mean(axis=0), g1.mean(axis=0)
        between = float(np.linalg.norm(c0 - c1))
        within = float(np.mean([np.std(g0, axis=0).mean(), np.std(g1, axis=0).mean()]))
        return {"between_centroid_dist": between, "mean_within_class_std": within,
                "separability_ratio": between / within if within > 0 else None}

    is_multi = df["is_multivalent"].to_numpy()
    sep = {
        "PCA(1,2)": separability(X_pca[:, :2], is_multi),
        "t-SNE": separability(X_tsne, is_multi),
        "UMAP": separability(X_umap, is_multi),
    }
    with open(MODELS_DIR / "representation_results.json", "w") as f:
        json.dump({"explained_variance_ratio_PCA": explained_var, "separability_by_valence": sep}, f, indent=2)

    print("\n=== Valence separability (between-centroid dist / within-class scatter) ===")
    for k, v in sep.items():
        print(k, v)
    print("\nPCA explained variance (first 10 components):", [round(x, 4) for x in explained_var])
    log(f"Saved {MODELS_DIR / 'representation_projections.csv'} and representation_results.json")


if __name__ == "__main__":
    main()
