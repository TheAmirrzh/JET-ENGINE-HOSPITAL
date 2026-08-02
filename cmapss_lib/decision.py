"""
cmapss_lib.decision
--------------------
Copied verbatim from the Stage-1 notebook: cell 103 (cal_percentile), cell 109
(persistent_alert_series, first_persistent_cycle), cell 111 (per_engine_cost),
cell 113 (true_urgency), cell 123 (uncertainty_aware_action). Only
modification for module format: functions that defaulted to notebook globals
(PERSIST_M, PERSIST_N, COST, H_STOP_RUL, H_INSPECT_RUL,
CLASSIFICATION_THRESHOLDS) now take them as explicit arguments/module-level
constants defined in this file, since a library module has no access to a
notebook's live global namespace. Default values match the notebook's chosen
policy (m=2,n=3; c_miss=1000,c_late=10,c_early=1; H_STOP=10,H_INSPECT=30)
exactly, so calling with no overrides reproduces cell 109-123 behavior.
"""
import numpy as np
import pandas as pd

# --- persistence-rule and cost-policy defaults (identical values chosen in the notebook) ---
PERSIST_M, PERSIST_N = 2, 3          # m alerts within the last n cycles (incl. current)
ACTION_H = 30                        # desired action window = longest classification horizon
COST = {"c_miss": 1000.0, "c_late": 10.0, "c_early": 1.0, "h": ACTION_H}  # c_miss > c_late > c_early
H_STOP_RUL, H_INSPECT_RUL = 10, 30


def cal_percentile(scores, cal_sorted):
    return np.searchsorted(cal_sorted, scores, side="right") / len(cal_sorted)


def persistent_alert_series(scores, cycles, threshold, m=PERSIST_M, n=PERSIST_N):
    """Causal persistent-alert flag per row (>=m alerts in the last n cycles, incl. current).
    Returns a boolean array aligned to the INPUT row order."""
    scores = np.asarray(scores, dtype=float); cycles = np.asarray(cycles)
    order = np.argsort(cycles)
    alert = pd.Series((scores[order] >= threshold).astype(int))
    roll = alert.rolling(window=n, min_periods=1).sum()
    pers = (roll >= m).to_numpy()
    out = np.empty(len(scores), dtype=bool); out[order] = pers
    return out


def first_persistent_cycle(scores, cycles, threshold, m=PERSIST_M, n=PERSIST_N):
    """Cycle value of the first persistent alert, or None if it never fires."""
    pers = persistent_alert_series(scores, cycles, threshold, m, n)
    if not pers.any():
        return None
    return float(np.asarray(cycles)[pers].min())


def per_engine_cost(L, miss, cost=COST):
    """Return (miss_cost, late_cost, early_cost). Misses -> late/early=0 (no double-count)."""
    if miss:
        return cost["c_miss"], 0.0, 0.0
    late = max(0.0, cost["h"] - L); early = max(0.0, L - cost["h"])
    return 0.0, cost["c_late"] * late, cost["c_early"] * early


def true_urgency(rul, h_stop=H_STOP_RUL, h_inspect=H_INSPECT_RUL):
    if rul <= h_stop:      return "STOP"
    if rul <= h_inspect:   return "INSPECT"
    return "CONTINUE"


def uncertainty_aware_action(p10, p30, rul_hat, rul_lo, rul_hi, persistent,
                              classification_thresholds, h_stop=H_STOP_RUL, h_inspect=H_INSPECT_RUL):
    """classification_thresholds: dict {10: thr10, 20: thr20, 30: thr30}, i.e. the notebook's
    CLASSIFICATION_THRESHOLDS from Task 4.7, passed explicitly instead of read as a global."""
    reasons = []
    interval_confirms_stop = rul_hi <= h_stop     # even the pessimistic-for-safety upper bound says STOP
    point_says_stop = rul_hat <= h_stop
    class_stop = p10 >= classification_thresholds[10]
    class_inspect = p30 >= classification_thresholds[30]
    point_inspect = rul_hat <= h_inspect
    corroborated = persistent or (p10 >= classification_thresholds[10])

    if class_stop: reasons.append("p10_calibrated>=thr")
    if point_says_stop: reasons.append("RUL_point<=10")
    if interval_confirms_stop: reasons.append("RUL_interval_upper<=10")
    if persistent: reasons.append("persistent_anomaly")
    if class_inspect: reasons.append("p30_calibrated>=thr")
    if point_inspect: reasons.append("RUL_point<=30")

    # if point_says_stop and not interval_confirms_stop and not corroborated:
    #     return "INSPECT", "model_uncertainty:" + ",".join(reasons)
    if interval_confirms_stop or (point_says_stop and corroborated):
        return "STOP", ",".join(reasons) or "corroborated"
    if reasons:
        return "INSPECT", ",".join(reasons)
    return "CONTINUE", "none"


class DecisionPolicy:
    """Bundles the cost policy, tuned classification thresholds, and STOP/INSPECT cutoffs that
    cell 112 (Task 6.5, naive fused rule) and cell 121 (Task 7.4, uncertainty-aware rule) were
    each passed as separate loose arguments/globals (CLASSIFICATION_THRESHOLDS, H_STOP_RUL,
    H_INSPECT_RUL, COST). No numeric logic is new:
      - fused_action()  reproduces cell 112's 3-line vectorized action-array construction exactly
      - recommend()     delegates to uncertainty_aware_action() unchanged
      - cost_of()       delegates to per_engine_cost() unchanged
    """

    def __init__(self, classification_thresholds, h_stop=H_STOP_RUL, h_inspect=H_INSPECT_RUL,
                 persistence_rule=(PERSIST_M, PERSIST_N), cost=COST):
        self.classification_thresholds = classification_thresholds
        self.h_stop = h_stop
        self.h_inspect = h_inspect
        self.persistence_rule = persistence_rule
        self.cost = cost

    def fused_action(self, p10, p30, rul_hat, persistent):
        """Cell 112's naive per-cycle fused rule, vectorized over an engine's rows.
        Precedence (unchanged): INSPECT flags first, then STOP overrides."""
        p10 = np.asarray(p10); p30 = np.asarray(p30)
        rul_hat = np.asarray(rul_hat); persistent = np.asarray(persistent)
        action = np.array(["CONTINUE"] * len(rul_hat), dtype=object)
        action[persistent | (p30 >= self.classification_thresholds[30]) | (rul_hat <= self.h_inspect)] = "INSPECT"
        action[(p10 >= self.classification_thresholds[10]) | (rul_hat <= self.h_stop)] = "STOP"   # precedence
        return action

    def recommend(self, outputs: dict):
        """Row-level uncertainty-aware rule (Task 7.4). `outputs` = the same
        {'p10','p30','rul_hat','rul_lo','rul_hi','persistent'} dict PrognosticsSystem.recommend
        expects."""
        return uncertainty_aware_action(
            outputs["p10"], outputs["p30"], outputs["rul_hat"],
            outputs["rul_lo"], outputs["rul_hi"], outputs["persistent"],
            classification_thresholds=self.classification_thresholds,
            h_stop=self.h_stop, h_inspect=self.h_inspect)

    def cost_of(self, lead_time, miss):
        return per_engine_cost(lead_time, miss, cost=self.cost)
