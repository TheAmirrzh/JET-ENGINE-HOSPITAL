"""
cmapss_lib.prognostics
-----------------------
Section-10 "Minimal Interfaces" PrognosticsSystem, matching the brief's sketch:

    class PrognosticsSystem:
        def predict_rul(self, features, interval=True): ...
        def failure_risk(self, features, horizons=(10, 20, 30)): ...
        def anomaly_score(self, features): ...
        def recommend(self, outputs, policy): ...

This is the single, row-level inference contract behind Task 8's "App parity"
requirement (Task 0) and Task 7's uncertainty-aware evidence chain. It bundles
the already-fitted champion objects Tasks 3-7 select -- nothing is refit here.
Every method delegates to the exact function the notebook already calls at bulk
scale, so a row scored through PrognosticsSystem returns the same numbers the
bulk notebook cells already print for that row:
  - predict_rul    -> the champion RUL model + cmapss_lib.conformal.apply_conformal_intervals
  - failure_risk   -> the champion calibrated classifier per horizon (Task 4.6)
  - anomaly_score  -> the champion detector + cmapss_lib.decision.cal_percentile (Task 5.5)
  - recommend      -> cmapss_lib.decision.uncertainty_aware_action, unchanged (Task 7.4)
"""
import numpy as np
import pandas as pd

from .conformal import apply_conformal_intervals
from .decision import cal_percentile, uncertainty_aware_action, H_STOP_RUL, H_INSPECT_RUL


class PrognosticsSystem:
    def __init__(self, rul_model, rul_pred_col, conformal_quantiles, life_region_fn,
                 classifiers, classification_thresholds,
                 anomaly_model, anomaly_scaler, anomaly_feature_cols,
                 anomaly_cal_scores_sorted, anomaly_threshold,
                 decision_policy=None):
        """
        rul_model                 : the Task 3 champion's fitted estimator (`rul_champion_obj`)
        rul_pred_col               : e.g. `best_pred_col`, kept for column-naming consistency
        conformal_quantiles        : Task 7.1's `CONFORMAL_QUANTILES` dict (life_region -> halfwidth)
        life_region_fn             : cmapss_lib.metrics.life_region (bins a RUL array into regions)
        classifiers                : {horizon: fitted CalibratedClassifierCV}, Task 4.6 champions
        classification_thresholds : Task 4.7's `CLASSIFICATION_THRESHOLDS` dict
        anomaly_model              : Task 5's champion detector object (or the PCA object)
        anomaly_scaler             : Task 5's `anom_scaler` (StandardScaler, fit on det-fit healthy rows)
        anomaly_feature_cols       : Task 5's `ANOMALY_FEATURE_COLS`
        anomaly_cal_scores_sorted  : Task 5's healthy-calibration score array for the champion detector
        anomaly_threshold          : Task 5's p95 healthy-cal threshold for the champion detector
        decision_policy            : {"h_stop": H_STOP_RUL, "h_inspect": H_INSPECT_RUL} (Task 6/7 defaults)
        """
        self.rul_model = rul_model
        self.rul_pred_col = rul_pred_col
        self.conformal_quantiles = conformal_quantiles
        self.life_region_fn = life_region_fn
        self.classifiers = classifiers
        self.classification_thresholds = classification_thresholds
        self.anomaly_model = anomaly_model
        self.anomaly_scaler = anomaly_scaler
        self.anomaly_feature_cols = list(anomaly_feature_cols)
        self.anomaly_cal_scores_sorted = np.sort(np.asarray(anomaly_cal_scores_sorted, dtype=float))
        self.anomaly_threshold = anomaly_threshold
        self.decision_policy = decision_policy or {}

    # --- Task 3 (point RUL) + Task 7.1 (life-region-stratified split conformal) ---
    def predict_rul(self, features: pd.DataFrame, interval: bool = True) -> pd.DataFrame:
        """`features` must carry the exact columns the champion model was fit on
        (e.g. `X_val_all`/`X_val_cur`/... depending on which model won Task 3.13)."""
        point = np.clip(self.rul_model.predict(features), 0, None)
        out = pd.DataFrame({self.rul_pred_col: point}, index=features.index)
        if not interval:
            return out
        out["life_region"] = self.life_region_fn(pd.Series(point, index=features.index))
        out = apply_conformal_intervals(out, pred_col=self.rul_pred_col,
                                         life_region_col="life_region",
                                         quantiles=self.conformal_quantiles)
        return out

    # --- Task 4 (calibrated per-horizon failure probability) ---
    def failure_risk(self, features: pd.DataFrame, horizons=(10, 20, 30)) -> pd.DataFrame:
        out = pd.DataFrame(index=features.index)
        for h in horizons:
            clf = self.classifiers[h]
            proba = clf.predict_proba(features)[:, 1]
            out[f"proba_h{h}_calibrated"] = proba
            out[f"alert_h{h}"] = (proba >= self.classification_thresholds[h]).astype(int)
        return out

    # --- Task 5 (normalized, healthy-cal-percentile anomaly score) ---
    def anomaly_score(self, features: pd.DataFrame) -> pd.DataFrame:
        """Never returns a raw score alone (brief: 'do not label an arbitrary raw
        score as probability') -- always paired with its healthy-cal percentile,
        via the same cal_percentile used at Task 5.5."""
        X = self.anomaly_scaler.transform(features[self.anomaly_feature_cols])
        if hasattr(self.anomaly_model, "score_samples"):
            raw = -self.anomaly_model.score_samples(X)          # IF / LOF / OCSVM convention
        elif hasattr(self.anomaly_model, "inverse_transform"):   # PCA reconstruction error
            recon = self.anomaly_model.inverse_transform(self.anomaly_model.transform(X))
            raw = np.mean((X - recon) ** 2, axis=1)
        else:
            raw = self.anomaly_model(X)                          # bare callable, e.g. a score fn
        pct = cal_percentile(raw, self.anomaly_cal_scores_sorted)
        return pd.DataFrame({"anomaly_raw": raw, "anomaly_pct": pct,
                              "anomaly_alert": (raw >= self.anomaly_threshold).astype(int)},
                             index=features.index)

    # --- Task 6/7 fused, uncertainty-aware decision ---
    def recommend(self, outputs: dict, policy: dict = None):
        """`outputs` = {'p10', 'p30', 'rul_hat', 'rul_lo', 'rul_hi', 'persistent'} for one
        row, as already assembled from predict_rul/failure_risk/anomaly_score (or, as in
        the notebook's Task 7.4 loop, read directly off val_xy for that row). Delegates
        to cmapss_lib.decision.uncertainty_aware_action unchanged."""
        policy = policy or self.decision_policy
        return uncertainty_aware_action(
            outputs["p10"], outputs["p30"], outputs["rul_hat"],
            outputs["rul_lo"], outputs["rul_hi"], outputs["persistent"],
            classification_thresholds=self.classification_thresholds,
            h_stop=policy.get("h_stop", H_STOP_RUL),
            h_inspect=policy.get("h_inspect", H_INSPECT_RUL))
