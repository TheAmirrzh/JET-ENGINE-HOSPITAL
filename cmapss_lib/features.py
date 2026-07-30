"""
cmapss_lib.features
--------------------
Copied verbatim from the Stage-1 notebook: cell 37 (feature-family
hyperparameters), cell 38 (rolling_slope), cell 39 (FeaturePipeline — already
built with the condition_aware / n_regimes switch this project uses for
FD002/FD004 in Stage 2 and the bonus notebook), cell 47 (causality_test), and
cell 49 (physically motivated cross-sensor ratio features). No logic changed;
only relocated out of notebook globals into an importable module.
"""
import numpy as np
import pandas as pd

# --- feature-family hyperparameters ---
WINDOW_SIZES = (5, 10, 20)     # trailing cycles; must be << shortest FIT engine length
EWM_SPANS = (10, 20)           # exponential decay spans, same time-scale as the rolling windows
BASELINE_CYCLES = 5            # cycles used to define each engine's own "healthy" reference level


def assert_windows_safe(df_fit: pd.DataFrame, window_sizes=WINDOW_SIZES):
    """Cell 37's safety assertion, wrapped: windows must be << shortest FIT engine run."""
    shortest_fit_engine = df_fit.groupby("engine_id")["cycle"].max().min()
    assert max(window_sizes) < shortest_fit_engine, (
        "A window is longer than the shortest FIT engine run -- shrink WINDOW_SIZES or this engine "
        "will contribute degenerate (constant-length) rolling statistics for its entire history."
    )
    print(f"Shortest FIT engine run: {shortest_fit_engine} cycles -- windows {window_sizes} are all safe.")
    return shortest_fit_engine


# --- causal rolling-slope helper ---
def rolling_slope(s: pd.Series, window: int) -> pd.Series:
    # Trailing-window OLS slope of `s` against a local cycle index (0..n-1 within the window).
    # Causal by construction: window(t) uses only observations with index <= t.
    def _slope(y):
        n = len(y)
        if n < 2 or np.allclose(y, y[0]):
            return 0.0
        x = np.arange(n, dtype=float)
        xm, ym = x.mean(), y.mean()
        cov = np.sum((x - xm) * (y - ym))
        var = np.sum((x - xm) ** 2)
        return cov / var if var > 0 else 0.0
    return s.rolling(window, min_periods=2).apply(_slope, raw=True).fillna(0.0)


# --- FeaturePipeline (matches the brief's minimal-interfaces sketch) ---
# optional condition-aware (regime) normalization.
#   condition_aware=False (default): single global regime -> _resid_fitpop is identical
#       to the original plain population normalization (FD001 / FD003, single condition).
#   condition_aware=True : KMeans on the 3 op_settings (fit on FIT engines only) recovers the
#       operating regimes; each reading is normalized by ITS OWN regime's healthy mean/std,
#       separating operating-context variation from degradation (FD002 / FD004, 6 conditions).
#
# Causality is preserved: regime assignment at row t uses ONLY that row's own op_setting
# values plus the fixed centers learned in fit() -- no future cycle and no other engine's
# data. The Task-2 CAUSALITY TEST therefore still passes (and the residual at cycle=cutoff
# is invariant to deleting rows after cutoff, exactly as before).
class FeaturePipeline:
    def __init__(self, base_cols, op_setting_cols, window_sizes=WINDOW_SIZES,
                 ewm_spans=EWM_SPANS, baseline_cycles=BASELINE_CYCLES,
                 condition_aware=False, n_regimes=6, random_state=42):
        self.base_cols = list(base_cols)
        self.op_setting_cols = list(op_setting_cols)      # the 3 raw operating settings
        self.window_sizes = window_sizes
        self.ewm_spans = ewm_spans
        self.baseline_cycles = baseline_cycles
        self.condition_aware = condition_aware
        self.n_regimes = n_regimes
        self.random_state = random_state
        self.fit_mean_ = None            # global (kept for backward-compat / fallback)
        self.fit_std_ = None
        self.regime_model_ = None        # KMeans centers, fit on FIT engines only
        self.regime_mean_ = None          # dict: regime_id -> Series over base_cols
        self.regime_std_ = None           # dict: regime_id -> Series over base_cols
        self.is_fitted = False

    def _assign_regimes(self, df):
        # Point-in-time, causal: nearest-regime assignment using each row's OWN op_settings.
        if not self.condition_aware or self.regime_model_ is None:
            return np.zeros(len(df), dtype=int)          # single global regime (id 0)
        X = df[self.op_setting_cols].to_numpy(dtype=float)
        return self.regime_model_.predict(X)

    def fit(self, train_df: pd.DataFrame):
        # --- operating regimes: learned on FIT engines only ---
        if self.condition_aware and self.n_regimes > 1 and len(self.op_setting_cols) > 0:
            from sklearn.cluster import KMeans
            X = train_df[self.op_setting_cols].to_numpy(dtype=float)
            k = min(self.n_regimes, len(np.unique(X, axis=0)))   # never exceed distinct points
            self.regime_model_ = KMeans(n_clusters=k, n_init=10,
                                        random_state=self.random_state)
            regimes = self.regime_model_.fit_predict(X)
        else:
            self.regime_model_ = None
            regimes = np.zeros(len(train_df), dtype=int)

        # --- per-regime mean/std on base_cols, FIT engines only ---
        # (degenerate to the single global regime when condition_aware=False)
        self.regime_mean_, self.regime_std_ = {}, {}
        for r in np.unique(regimes):
            mask = (regimes == r)
            m = train_df.loc[train_df.index[mask], self.base_cols].mean()
            s = train_df.loc[train_df.index[mask], self.base_cols].std().replace(0, 1.0)
            self.regime_mean_[int(r)] = m
            self.regime_std_[int(r)] = s
        # global stats kept for backward compatibility / fallback
        self.fit_mean_ = train_df[self.base_cols].mean()
        self.fit_std_ = train_df[self.base_cols].std().replace(0, 1.0)
        self.is_fitted = True
        return self

    def transform_engine(self, engine_history: pd.DataFrame, at_cycle=None) -> pd.DataFrame:
        h = engine_history
        if at_cycle is not None:
            h = h[h["cycle"] <= at_cycle]
        return self.transform(h)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.is_fitted, "Call fit() on FIT engines before transform()."
        d = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True).copy()
        g = d.groupby("engine_id", sort=False)
        out = {"engine_id": d["engine_id"], "cycle": d["cycle"]}

        # per-row regime assignment (causal: uses only the row's own op_settings + fit-learned centers)
        regimes = self._assign_regimes(d)

        # expose the regime id as a context feature for tree models (only when condition-aware,
        # so FD001/FD003 output stays identical to the original 370-column schema)
        if self.condition_aware:
            out["op_regime"] = regimes

        for col in self.base_cols:
            # (a) current-cycle baseline: the raw reading itself, no history used
            out[f"{col}_cur"] = d[col]

            # (b) rolling level/dispersion/rate statistics over trailing windows
            for w in self.window_sizes:
                roll = g[col].rolling(w, min_periods=1)
                out[f"{col}_rmean_{w}"] = roll.mean().reset_index(level=0, drop=True)
                out[f"{col}_rstd_{w}"] = roll.std().reset_index(level=0, drop=True).fillna(0.0)
                out[f"{col}_rmin_{w}"] = roll.min().reset_index(level=0, drop=True)
                out[f"{col}_rmax_{w}"] = roll.max().reset_index(level=0, drop=True)
                out[f"{col}_rslope_{w}"] = g[col].transform(lambda s, w=w: rolling_slope(s, w))

            # (c) exponentially weighted statistics -- causal, no window edge to tune
            for span in self.ewm_spans:
                out[f"{col}_ewm_{span}"] = g[col].transform(
                    lambda s, sp=span: s.ewm(span=sp, adjust=False).mean())
                out[f"{col}_ewstd_{span}"] = g[col].transform(
                    lambda s, sp=span: s.ewm(span=sp, adjust=False).std().fillna(0.0))

            # (d) first difference -- instantaneous rate of change; first cycle has no history -> 0
            out[f"{col}_diff1"] = g[col].diff().fillna(0.0)

            # (e) ratio to this engine's own early-life baseline (causal: baseline uses only
            #     that engine's first `baseline_cycles` rows, all of which are <= any t we query)
            baseline = g[col].transform(lambda s: s.iloc[: self.baseline_cycles].mean())
            baseline = baseline.replace(0, np.nan)
            out[f"{col}_ratio_baseline"] = (d[col] / baseline).fillna(1.0)

            # (f) condition-aware residual: normalize by THIS ROW'S regime mean/std (FIT-learned).
            #     Single regime (FD001/FD003) -> numerically identical to the old global _resid_fitpop.
            col_vals = d[col].to_numpy(dtype=float)
            resid = np.zeros(len(d), dtype=float)
            for r in np.unique(regimes):
                mask = (regimes == r)
                m, s = self.regime_mean_[int(r)], self.regime_std_[int(r)]
                resid[mask] = (col_vals[mask] - m[col]) / s[col]
            out[f"{col}_resid_fitpop"] = resid

        return pd.DataFrame(out)


# --- causality test implementation ---
def causality_test(pipeline: FeaturePipeline, raw_df: pd.DataFrame, engine_ids,
                    cutoff_fractions=(0.3, 0.6, 0.9), atol=1e-8) -> pd.DataFrame:
    results = []
    for eng in engine_ids:
        eng_df = raw_df[raw_df["engine_id"] == eng].sort_values("cycle").reset_index(drop=True)
        max_cycle = int(eng_df["cycle"].max())
        full_feat = pipeline.transform_engine(eng_df).set_index("cycle")

        for frac in cutoff_fractions:
            cutoff = max(int(round(max_cycle * frac)), pipeline.baseline_cycles + 1)
            cutoff = min(cutoff, max_cycle)
            trunc_feat = pipeline.transform_engine(eng_df, at_cycle=cutoff).set_index("cycle")

            if cutoff not in full_feat.index or cutoff not in trunc_feat.index:
                continue

            row_full = full_feat.loc[cutoff].drop(labels=["engine_id"], errors="ignore").astype(float)
            row_trunc = trunc_feat.loc[cutoff].drop(labels=["engine_id"], errors="ignore").astype(float)
            diffs = (row_full - row_trunc).abs()
            max_diff = float(diffs.max())
            results.append({
                "engine_id": eng,
                "cutoff_cycle": cutoff,
                "max_abs_diff": max_diff,
                "worst_feature": diffs.idxmax(),
                "passed": bool(max_diff <= atol),
            })
    return pd.DataFrame(results)


def assert_causality_passed(causality_report: pd.DataFrame):
    """Cell 48's pass/fail assertion, wrapped for reuse."""
    n_checks = len(causality_report)
    n_failed = int((~causality_report["passed"]).sum())
    print(f"\n{n_checks} (engine, cutoff) checks run, {n_failed} violations.")
    assert n_failed == 0, (
        f"CAUSALITY TEST FAILED: {n_failed} of {n_checks} checks show a feature value that changed "
        "when future rows were removed. Inspect the 'worst_feature' column above -- it names the "
        "leaking feature family (e.g. a *_rmean_* computed with a centered window, or a *_resid_fitpop* "
        "accidentally re-fit on the truncated slice) before proceeding to Task 3."
    )
    print("CAUSALITY TEST PASSED: every checked feature at cycle=cutoff is invariant to rows after cutoff.")


# --- physically motivated cross-sensor ratio features ---
# Pairs reflect known C-MAPSS sensor semantics (Saxena & Goebel documentation):
#   sensor_3/sensor_2 : T30/T24  -- HPC vs LPC outlet temperature (compressor temperature rise)
#   sensor_4/sensor_3 : T50/T30  -- LPT vs HPC outlet temperature (turbine temperature drop)
#   sensor_9/sensor_8 : Nc/Nf    -- core speed vs fan speed (spool speed ratio)
#   sensor_11/sensor_7: Ps30/P30 -- static vs total HPC-outlet pressure ratio
RATIO_PAIRS = [
    ("sensor_3", "sensor_2"),
    ("sensor_4", "sensor_3"),
    ("sensor_9", "sensor_8"),
    ("sensor_11", "sensor_7"),
]


def add_ratio_features(feat_df: pd.DataFrame, pairs, eps=1e-6) -> pd.DataFrame:
    # Built from already-causal `_cur` columns, so a ratio at cycle t is itself causal:
    # a function of two current-cycle readings at the same t, nothing from t' > t.
    out = feat_df.copy()
    for num, den in pairs:
        num_col, den_col = f"{num}_cur", f"{den}_cur"
        if num_col not in out.columns or den_col not in out.columns:
            continue  # sensor was dropped as near-constant in Task 2.1 -- skip, don't error
        out[f"{num}_over_{den}_ratio"] = out[num_col] / out[den_col].replace(0, eps)
    return out
