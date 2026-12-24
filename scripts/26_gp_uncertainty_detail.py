import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA_DIR = BASE / "data"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)
SEED = 42

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_protocols import protocols


def gp_default():
    return GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
        random_state=SEED, normalize_y=True)


def load_data():
    df = pd.read_parquet(DATA_DIR / "partB_feature_table.parquet")
    feature_cols = [c for c in df.columns if c.startswith("magpie_") or c.startswith("class_")
                     or c in ("vol_per_atom", "mobile_coord_mean", "mobile_coord_min",
                               "mobile_coord_max", "mobile_nn_dist_mean", "mobile_nn_dist_min")]
    X = df[feature_cols].to_numpy(float)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    X = np.where(np.isnan(X), 0.0, X)
    y = df["target_Em"].to_numpy(float)
    return df, X, y


def interval_score(y_true, lo, hi, alpha):
    width = hi - lo
    below = (y_true < lo) * (2 / alpha) * (lo - y_true)
    above = (y_true > hi) * (2 / alpha) * (y_true - hi)
    return float(np.mean(width + below + above))


def main():
    df, X, y = load_data()
    protos = protocols(df)
    uq_ens = json.load(open(MODELS_DIR / "uq_results.json"))

    rows = []
    for proto_name, (tr, te) in protos.items():
        sc = StandardScaler().fit(X[tr])
        m = gp_default()
        m.fit(sc.transform(X[tr]), y[tr])
        mu, sigma = m.predict(sc.transform(X[te]), return_std=True)
        resid = np.abs(y[te] - mu)
        rho, p = spearmanr(sigma, resid)

        z95 = norm.ppf(0.975)
        width95 = 2 * z95 * sigma
        lo95, hi95 = mu - z95 * sigma, mu + z95 * sigma
        iscore95 = interval_score(y[te], lo95, hi95, 0.05)

        ens = uq_ens[proto_name]
        ens_sigma_mean = ens["mean_epistemic_sigma"]
        ens_width95_mean = 2 * norm.ppf(0.975) * ens_sigma_mean

        rows.append({
            "protocol": proto_name,
            "gp_mean_sigma": float(sigma.mean()), "gp_median_sigma": float(np.median(sigma)),
            "gp_mean_interval_width_95": float(width95.mean()),
            "gp_median_interval_width_95": float(np.median(width95)),
            "gp_interval_score_95": iscore95,
            "gp_error_uncertainty_spearman_rho": float(rho), "gp_error_uncertainty_spearman_p": float(p),
            "ensemble_mean_sigma": ens_sigma_mean,
            "ensemble_mean_interval_width_95": ens_width95_mean,
            "ensemble_error_uncertainty_spearman_rho": ens["uncertainty_error_spearman_rho"],
            "ensemble_error_uncertainty_spearman_p": ens["uncertainty_error_spearman_p"],
        })
        print(f"{proto_name}: GP mean sigma={sigma.mean():.4f} eV (95% width={width95.mean():.3f} eV), "
              f"rho={rho:.3f} (p={p:.2e}) | Ensemble mean sigma={ens_sigma_mean:.4f} eV "
              f"(95% width={ens_width95_mean:.3f} eV), rho={ens['uncertainty_error_spearman_rho']:.3f}")

    out = pd.DataFrame(rows)
    out.to_csv(MODELS_DIR / "gp_vs_ensemble_full_uncertainty.csv", index=False)
    print(f"\nNote on uncertainty type: this GP's kernel includes a WhiteKernel noise "
          f"term, so predict(..., return_std=True) returns TOTAL predictive standard "
          f"deviation (latent-function uncertainty plus the learned observation-noise "
          f"term), not latent-function uncertainty alone.")


if __name__ == "__main__":
    main()
