"""
cmapss_lib.conformal
---------------------
Extracted from the Stage-1 notebook cell 117 ("RUL intervals: split conformal,
cal/eval engine split within VAL, stratified by life_region"). The quantile-
fitting core of that cell is wrapped into `fit_conformal_quantiles` /
`apply_conformal_intervals` so Stage 2 and the bonus FD004 notebook call the
identical calibration logic instead of re-deriving it. The engine-level
cal/eval split and the coverage-table reporting stay inline in each notebook
(they are one-off diagnostics over that run's val_xy, not reusable library
logic), exactly as in the original cell.
"""
import numpy as np
import pandas as pd


def fit_conformal_quantiles(cal_df: pd.DataFrame, resid_col: str, life_region_col: str, alpha: float) -> dict:
    """Cell 117's per-life-region quantile search, wrapped. `cal_df` must already
    be restricted to the calibration-engine subset and contain `resid_col`
    (|y_true - y_pred|) and `life_region_col`."""
    quantiles = {}
    for region, g in cal_df.groupby(life_region_col, observed=True):
        n = len(g)
        q_level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        quantiles[region] = float(np.quantile(g[resid_col], q_level))
    return quantiles


def apply_conformal_intervals(df: pd.DataFrame, pred_col: str, life_region_col: str, quantiles: dict) -> pd.DataFrame:
    """Cell 117's interval construction, wrapped: adds conformal_halfwidth, rul_lo, rul_hi."""
    df = df.copy()
    df["conformal_halfwidth"] = df[life_region_col].map(quantiles).astype(float)
    df["rul_lo"] = np.clip(df[pred_col] - df["conformal_halfwidth"], 0, None)
    df["rul_hi"] = df[pred_col] + df["conformal_halfwidth"]
    return df


class ConformalCalibrator:
    """fit()/apply() wrapper around fit_conformal_quantiles / apply_conformal_intervals --
    the same two-step shape as FeaturePipeline.fit()/.transform(), so Task 7.1's calibration
    step can be carried around as one object (e.g. inside PrognosticsSystem) instead of a bare
    quantiles dict. No numeric logic is new: fit() calls fit_conformal_quantiles verbatim and
    stores its return value; apply() calls apply_conformal_intervals verbatim with that stored
    dict."""

    def __init__(self, alpha: float, life_region_col: str = "life_region",
                 resid_col: str = "conformal_resid"):
        self.alpha = alpha
        self.life_region_col = life_region_col
        self.resid_col = resid_col
        self.quantiles_ = None   # set by fit(); identical dict fit_conformal_quantiles returns

    def fit(self, cal_df: pd.DataFrame) -> "ConformalCalibrator":
        self.quantiles_ = fit_conformal_quantiles(
            cal_df, resid_col=self.resid_col, life_region_col=self.life_region_col, alpha=self.alpha)
        return self

    def apply(self, df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
        assert self.quantiles_ is not None, "Call fit() on the calibration engines before apply()."
        return apply_conformal_intervals(
            df, pred_col=pred_col, life_region_col=self.life_region_col, quantiles=self.quantiles_)
