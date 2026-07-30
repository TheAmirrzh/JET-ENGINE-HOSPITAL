"""
cmapss_lib.metrics
-------------------
Copied verbatim from the Stage-1 notebook: cell 56 (phm_score + sign-convention
worked example), cell 57 (compute_metrics), cell 59 (engine_bootstrap_ci + _mae),
cell 61 (life_region), cell 119 (ece). Only modification for module format:
`compute_metrics`'s `clip_at` parameter defaulted to the notebook global
`RUL_CAP` (a value tuned per-subset at runtime in cell 54) — since a module
cannot capture that runtime global, `clip_at` is now a required argument here;
every call site in the notebooks passes the subset's tuned RUL_CAP explicitly.
`engine_bootstrap_ci`'s `seed` default now reads `cmapss_lib.config.SEED`
directly (the same value CFG.seed carries), instead of a notebook-global `CFG`.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import SEED


# ---  asymmetric PHM score ---
def phm_score(y_true, y_pred):
    d = np.asarray(y_pred) - np.asarray(y_true)   # d = predicted - true, per the sign convention above
    s = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(s.sum()), float(s.mean())


def verify_phm_sign_convention():
    """Cell 56's worked-example verification, wrapped for reuse in any notebook."""
    d_late_true, d_late_pred = 50.0, 60.0    # d = +10: predicted 10 cycles too much life
    d_early_true, d_early_pred = 50.0, 40.0  # d = -10: predicted 10 cycles too little life

    _, late_score = phm_score(np.array([d_late_true]), np.array([d_late_pred]))
    _, early_score = phm_score(np.array([d_early_true]), np.array([d_early_pred]))

    print(f"Late overestimate  (d=+10): score = {late_score:.4f}")
    print(f"Early underestimate(d=-10): score = {early_score:.4f}")
    assert late_score > early_score, (
        "SIGN CONVENTION VIOLATION: a late RUL overestimate must be penalized more than an early "
        "underestimate of equal magnitude -- check the sign of d and which branch uses which constant."
    )
    print("Verified: late overestimation is penalized more heavily than early underestimation, as required.")


# --- standard + asymmetric metrics helper ---
def compute_metrics(y_true, y_pred, clip_at):
    y_pred_clipped = np.clip(y_pred, 0, None)  # RUL cannot be physically negative
    mae = mean_absolute_error(y_true, y_pred_clipped)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred_clipped))
    r2 = r2_score(y_true, y_pred_clipped)
    phm_total, phm_mean = phm_score(y_true, y_pred_clipped)
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "PHM_mean": phm_mean, "PHM_total": phm_total}


# --- engine-level bootstrap CI ---
def engine_bootstrap_ci(df, group_col, y_true_col, y_pred_col, metric_fn,
                         n_boot=1000, seed=SEED, ci=95):
    rng = np.random.default_rng(seed)
    engines = df[group_col].unique()
    idx_by_engine = {e: df.index[df[group_col] == e].to_numpy() for e in engines}
    n = len(engines)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        sampled = rng.choice(engines, size=n, replace=True)
        idx = np.concatenate([idx_by_engine[e] for e in sampled])
        stats[b] = metric_fn(df.loc[idx, y_true_col].to_numpy(), df.loc[idx, y_pred_col].to_numpy())
    lo = float(np.percentile(stats, (100 - ci) / 2))
    hi = float(np.percentile(stats, 100 - (100 - ci) / 2))
    return float(stats.mean()), lo, hi


def _mae(y_true, y_pred):
    return mean_absolute_error(y_true, np.clip(y_pred, 0, None))


# --- life-region binning ---
def life_region(rul):
    return pd.cut(rul, bins=[-np.inf, 30, 100, np.inf],
                   labels=["near_failure (<=30)", "mid_life (30-100)", "early_life (>100)"])


# --- expected calibration error ---
def ece(y_true, proba, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(proba, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        e += (m.sum() / len(proba)) * abs(y_true[m].mean() - proba[m].mean())
    return float(e)
