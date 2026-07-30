"""
cmapss_lib.evaluation
----------------------
Section-10 "Minimal Interfaces" EvaluationSuite, matching the brief's sketch:

    class EvaluationSuite:
        def engine_bootstrap(self, predictions, n_boot=1000): ...
        def warning_lead_time(self, timeline, persistence_rule): ...
        def asymmetric_cost(self, warnings, cost_policy): ...

This is a thin OOP wrapper only. Every method below calls the exact function the
Stage-1/Stage-2 notebook cells already called inline:
  - engine_bootstrap    -> cmapss_lib.metrics.engine_bootstrap_ci   (cells 61, 70, 87, 102, ...)
  - warning_lead_time   -> cmapss_lib.decision.first_persistent_cycle (cell 108, Task 6.1)
  - asymmetric_cost     -> cmapss_lib.decision.per_engine_cost        (cell 110, Task 6.3)
No numeric logic is new or changed here: replacing the inline calls with
EvaluationSuite method calls does not alter a single computed value, only where
the code that computes it lives.
"""
import numpy as np
import pandas as pd

from .metrics import engine_bootstrap_ci
from .decision import first_persistent_cycle, per_engine_cost, PERSIST_M, PERSIST_N


class EvaluationSuite:
    def __init__(self, seed=None):
        # seed=None -> engine_bootstrap_ci falls back to its own default (cmapss_lib.config.SEED),
        # exactly as every notebook call site already relied on.
        self.seed = seed

    # --- Task 3.5 / 4.4 / 5.5 engine-level bootstrap CI ---
    def engine_bootstrap(self, predictions: pd.DataFrame, n_boot=1000, group_col="engine_id",
                          y_true_col=None, y_pred_col=None, metric_fn=None, ci=95):
        """Wraps cmapss_lib.metrics.engine_bootstrap_ci unchanged.
        `predictions` is the same per-row DataFrame (val_xy, or a row-per-engine
        slice such as `tmp` in cell 5.5) already passed to engine_bootstrap_ci at
        every notebook call site. Returns (mean, ci_lo, ci_hi), identical to before."""
        kwargs = {} if self.seed is None else {"seed": self.seed}
        return engine_bootstrap_ci(predictions, group_col, y_true_col, y_pred_col,
                                    metric_fn, n_boot=n_boot, ci=ci, **kwargs)

    # --- Task 6.1 per-engine lead time ---
    def warning_lead_time(self, timeline: pd.DataFrame, persistence_rule=(PERSIST_M, PERSIST_N),
                           score_col=None, cycle_col="cycle", threshold=None):
        """Wraps cell 108's per-engine lead-time computation.
        `timeline` is one engine's cycle-ordered slice of val_xy (e.g. the notebook's
        `g = val_xy[val_xy["engine_id"] == eng]`). Returns the same
        {T, tau, miss, lead_time} the cell's loop body already computed, via the
        unchanged cmapss_lib.decision.first_persistent_cycle."""
        m, n = persistence_rule
        scores = timeline[score_col].to_numpy()
        cycles = timeline[cycle_col].to_numpy()
        T_i = float(cycles.max())
        tau = first_persistent_cycle(scores, cycles, threshold, m=m, n=n)
        miss = (tau is None) or (tau >= T_i)
        lead_time = np.nan if miss else (T_i - tau)
        return {"T": T_i, "tau": tau, "miss": bool(miss), "lead_time": lead_time}

    # --- Task 6.3 asymmetric cost decomposition ---
    def asymmetric_cost(self, warnings: pd.DataFrame, cost_policy: dict) -> pd.DataFrame:
        """Wraps cell 110's per-engine cost decomposition (cmapss_lib.decision.per_engine_cost).
        `warnings` is a DataFrame with 'lead_time' and 'miss' columns (e.g. lead_time_df
        filtered to one detector). Returns miss_cost/late_cost/early_cost per row,
        unchanged from the notebook's math -- callers still do `.sum(axis=1)` and
        `.mean()` exactly as before."""
        comps = warnings.apply(
            lambda r: per_engine_cost(r["lead_time"], r["miss"], cost=cost_policy),
            axis=1, result_type="expand")
        comps.columns = ["miss_cost", "late_cost", "early_cost"]
        return comps
