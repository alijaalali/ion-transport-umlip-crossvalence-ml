"""
Comprehensive regression error-metric suite, shared by every analysis
script here. Implements the full scale-dependent, percentage/relative,
and goodness-of-fit metric families, so one function call gives a
complete, reusable metric set for any (y_true, y_pred, y_train) triple.

MASE / RMSSE convention (cross-sectional, not time-series, data -- there
is no natural "previous observation" to scale against the way MASE was
originally defined for forecasting): the naive baseline is the
TRAINING-SET mean ("MASE = MAE / (1/m * sum_j |y_j^tr - ybar^tr|)").
RMSSE follows the same convention with squared terms.
"""
import numpy as np


def _safe_div(a, b, default=np.nan):
    return a / b if b != 0 else default


def huber_loss(y, yhat, delta=1.0):
    r = y - yhat
    abs_r = np.abs(r)
    quad = np.minimum(abs_r, delta)
    lin = abs_r - quad
    return np.mean(0.5 * quad**2 + delta * lin)


def log_cosh_loss(y, yhat):
    r = yhat - y
    return np.mean(np.log(np.cosh(r)))


def quantile_loss(y, yhat, q):
    r = y - yhat
    return np.mean(np.maximum(q * r, (q - 1) * r))


def full_metrics(y_true, y_pred, y_train=None, n_features=None, eps=1e-8):
    """Returns a dict with every requested metric. y_train (the TRAINING
    set's own target values) is required for MASE/RMSSE; n_features is
    required for Adjusted R^2 (set to None to skip it)."""
    y = np.asarray(y_true, float)
    yhat = np.asarray(y_pred, float)
    n = len(y)
    resid = y - yhat
    abs_resid = np.abs(resid)
    ybar = np.mean(y)

    out = {}

    # --- Scale-dependent errors ---
    out["MAE"] = float(np.mean(abs_resid))
    out["MSE"] = float(np.mean(resid**2))
    out["RMSE"] = float(np.sqrt(out["MSE"]))
    out["MedAE"] = float(np.median(abs_resid))
    out["MaxError"] = float(np.max(abs_resid))
    out["MBE"] = float(np.mean(yhat - y))  # signed mean bias (prediction - truth)
    out["SSE"] = float(np.sum(resid**2))  # = RSS
    out["SAE"] = float(np.sum(abs_resid))
    # RMSLE/MSLE require non-negative values; migration barriers are >=0 by construction.
    y_pos = np.clip(y, 0, None)
    yhat_pos = np.clip(yhat, 0, None)
    log_resid = np.log1p(yhat_pos) - np.log1p(y_pos)
    out["MSLE"] = float(np.mean(log_resid**2))
    out["RMSLE"] = float(np.sqrt(out["MSLE"]))
    out["HuberLoss"] = float(huber_loss(y, yhat, delta=1.0))
    out["LogCoshLoss"] = float(log_cosh_loss(y, yhat))
    out["QuantileLoss_q50"] = float(quantile_loss(y, yhat, 0.5))
    out["QuantileLoss_q10"] = float(quantile_loss(y, yhat, 0.1))
    out["QuantileLoss_q90"] = float(quantile_loss(y, yhat, 0.9))

    # --- Percentage / relative errors ---
    nonzero = np.abs(y) > eps
    if nonzero.sum() > 0:
        out["MAPE"] = float(np.mean(abs_resid[nonzero] / np.abs(y[nonzero])) * 100)
        out["MPE"] = float(np.mean((y[nonzero] - yhat[nonzero]) / y[nonzero]) * 100)
    else:
        out["MAPE"] = np.nan
        out["MPE"] = np.nan
    denom_smape = (np.abs(y) + np.abs(yhat))
    smape_mask = denom_smape > eps
    out["SMAPE"] = float(np.mean(abs_resid[smape_mask] / denom_smape[smape_mask]) * 100) if smape_mask.sum() else np.nan
    out["WMAPE"] = float(_safe_div(np.sum(abs_resid), np.sum(np.abs(y))) * 100)
    out["MAAPE"] = float(np.mean(np.arctan(np.divide(abs_resid, np.abs(y) + eps))))

    sst = float(np.sum((y - ybar) ** 2))
    out["RSE"] = float(_safe_div(out["SSE"], sst))
    out["RRSE"] = float(np.sqrt(out["RSE"])) if not np.isnan(out["RSE"]) else np.nan
    sum_abs_dev = float(np.sum(np.abs(y - ybar)))
    out["RAE"] = float(_safe_div(out["SAE"], sum_abs_dev))

    y_range = float(np.max(y) - np.min(y))
    out["NRMSE_range"] = float(_safe_div(out["RMSE"], y_range))
    out["NMAE_range"] = float(_safe_div(out["MAE"], y_range))
    out["NRMSE_mean"] = float(_safe_div(out["RMSE"], ybar))
    out["NMAE_mean"] = float(_safe_div(out["MAE"], ybar))
    out["CV_RMSE"] = float(_safe_div(out["RMSE"], ybar) * 100)

    if y_train is not None and len(y_train) > 0:
        ytr = np.asarray(y_train, float)
        ytr_bar = np.mean(ytr)
        naive_mae = float(np.mean(np.abs(ytr - ytr_bar)))
        naive_mse = float(np.mean((ytr - ytr_bar) ** 2))
        out["MASE"] = float(_safe_div(out["MAE"], naive_mae))
        out["RMSSE"] = float(np.sqrt(_safe_div(out["MSE"], naive_mse))) if naive_mse else np.nan
    else:
        out["MASE"] = np.nan
        out["RMSSE"] = np.nan

    # --- Goodness-of-fit / variance metrics ---
    out["TSS"] = sst
    out["ESS"] = float(sst - out["SSE"])  # SSR, explained sum of squares
    out["R2"] = float(1 - _safe_div(out["SSE"], sst))
    if n_features is not None and (n - n_features - 1) > 0:
        out["AdjR2"] = float(1 - (1 - out["R2"]) * (n - 1) / (n - n_features - 1))
    else:
        out["AdjR2"] = np.nan
    var_y = float(np.var(y))
    var_resid = float(np.var(y - yhat))
    out["EVS"] = float(1 - _safe_div(var_resid, var_y))

    out["n"] = int(n)
    return out


METRIC_GROUPS = {
    "scale_dependent": ["MAE", "MSE", "RMSE", "MedAE", "MaxError", "MBE", "SSE", "SAE",
                         "MSLE", "RMSLE", "HuberLoss", "LogCoshLoss",
                         "QuantileLoss_q10", "QuantileLoss_q50", "QuantileLoss_q90"],
    "percentage_relative": ["MAPE", "SMAPE", "WMAPE", "MPE", "MASE", "RMSSE", "MAAPE",
                             "RSE", "RRSE", "RAE", "NRMSE_range", "NMAE_range",
                             "NRMSE_mean", "NMAE_mean", "CV_RMSE"],
    "goodness_of_fit": ["R2", "AdjR2", "EVS", "TSS", "ESS"],
}
