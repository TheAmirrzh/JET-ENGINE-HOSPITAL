"""
cmapss_lib
==========
Shared, leakage-safe pipeline code for the NASA C-MAPSS early-warning system
(Jet Engine Hospital), extracted from the Stage-1 (FD001) notebook so Stage 2
(FD002/FD003), the bonus FD004 notebook, and the future Task 8 dashboard app
all call the exact same functions/classes rather than re-implementing them.

Every function/class body in this package was copied verbatim from the
notebook cell that originally defined it (see each module's docstring for the
exact cell reference). The only changes made were mechanical ones needed to
turn notebook-global-dependent code into an importable module: wrapping
inline script bodies in functions that take `cfg` explicitly, and replacing a
few notebook-global default arguments (CFG.seed, RUL_CAP, PERSIST_M/N,
CLASSIFICATION_THRESHOLDS) with either explicit parameters or module-level
constants carrying the same values the notebook chose.
"""
from .config import Config, make_config, print_config, SEED, BASE_COLS, OP_SETTING_COLS, SENSOR_COLS
from .data import (
    load_cmapss_run, load_rul_file, file_hash, load_subset, assert_test_rul_alignment,
    engine_level_split, add_rul, add_horizon_labels,
)
from .features import (
    WINDOW_SIZES, EWM_SPANS, BASELINE_CYCLES, RATIO_PAIRS,
    assert_windows_safe, rolling_slope, FeaturePipeline, causality_test,
    assert_causality_passed, add_ratio_features,
)
from .metrics import phm_score, verify_phm_sign_convention, compute_metrics, engine_bootstrap_ci, _mae, life_region, ece
from .decision import (
    PERSIST_M, PERSIST_N, ACTION_H, COST, H_STOP_RUL, H_INSPECT_RUL,
    cal_percentile, persistent_alert_series, first_persistent_cycle, per_engine_cost,
    true_urgency, uncertainty_aware_action,
)
from .conformal import fit_conformal_quantiles, apply_conformal_intervals
from .artifacts import model_size_kb, latency_ms_per_row, save_artifact, load_artifact
from .artifacts import model_size_kb, latency_ms_per_row, save_artifact, load_artifact, ArtifactStore
from .conformal import fit_conformal_quantiles, apply_conformal_intervals, ConformalCalibrator
from .decision import (
    PERSIST_M, PERSIST_N, ACTION_H, COST, H_STOP_RUL, H_INSPECT_RUL,
    cal_percentile, persistent_alert_series, first_persistent_cycle, per_engine_cost,
    true_urgency, uncertainty_aware_action, DecisionPolicy
)
from .evaluation import EvaluationSuite
from .prognostics import PrognosticsSystem

__all__ = [
    "Config", "make_config", "print_config", "SEED", "BASE_COLS", "OP_SETTING_COLS", "SENSOR_COLS",
    "load_cmapss_run", "load_rul_file", "file_hash", "load_subset", "assert_test_rul_alignment",
    "engine_level_split", "add_rul", "add_horizon_labels",
    "WINDOW_SIZES", "EWM_SPANS", "BASELINE_CYCLES", "RATIO_PAIRS",
    "assert_windows_safe", "rolling_slope", "FeaturePipeline", "causality_test",
    "assert_causality_passed", "add_ratio_features",
    "phm_score", "verify_phm_sign_convention", "compute_metrics", "engine_bootstrap_ci", "_mae", "life_region", "ece",
    "PERSIST_M", "PERSIST_N", "ACTION_H", "COST", "H_STOP_RUL", "H_INSPECT_RUL",
    "cal_percentile", "persistent_alert_series", "first_persistent_cycle", "per_engine_cost",
    "true_urgency", "uncertainty_aware_action",
    "fit_conformal_quantiles", "apply_conformal_intervals",
    "model_size_kb", "latency_ms_per_row", "save_artifact", "load_artifact",
    "model_size_kb", "latency_ms_per_row", "save_artifact", "load_artifact", "ArtifactStore",
    "fit_conformal_quantiles", "apply_conformal_intervals", "ConformalCalibrator",
    "DecisionPolicy", "EvaluationSuite", "PrognosticsSystem"
]
