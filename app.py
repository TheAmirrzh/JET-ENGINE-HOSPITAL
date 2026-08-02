"""
Jet Engine Hospital — Task 8 Dashboard (Gradio Space, server-side)
====================================================================
Loads frozen, validation-calibrated artifacts and serves RUL, calibrated
failure-risk, anomaly, and maintenxance-action outputs through the actual
cmapss_lib.PrognosticsSystem.
"""

import functools
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import spaces

import cmapss_lib as lib
from cmapss_lib.features import FeaturePipeline
from cmapss_lib.decision import persistent_alert_series, PERSIST_M, PERSIST_N

ARTIFACT_DIR = Path("artifacts")
DATASETS = ["FD001", "FD002", "FD004"]
DET_KEY_MAP = {"IF": "iforest", "LOF": "lof", "OCSVM": "ocsvm", "PCA": "pca"}


# ---------------------------------------------------------------------------
# Bundle: one per dataset, built once and cached (mirrors what st.cache_resource
# / demo.load() did in the earlier drafts, but as a plain server-side cache —
# no browser round-trip involved here).
# ---------------------------------------------------------------------------

class Bundle:
    def __init__(self, dataset: str):
        self.dataset = dataset
        self._load()

    def _path(self, name: str) -> Path:
        return ARTIFACT_DIR / f"{name}_{self.dataset}.joblib"

    def _load(self):
        ds = self.dataset

        # ---- FeaturePipeline: reconstruct from saved state -------------------
        # feature_pipeline_{ds}.joblib only stored the extracted state, not the
        # FeaturePipeline instance itself (confirmed via inspect_artifacts.py).
        pdict = joblib.load(self._path("feature_pipeline"))
        pipeline = FeaturePipeline(
            base_cols=pdict["base_cols"],
            op_setting_cols=lib.OP_SETTING_COLS,
            window_sizes=tuple(pdict["window_sizes"]),
            ewm_spans=tuple(pdict["ewm_spans"]),
            baseline_cycles=pdict["baseline_cycles"],
            condition_aware=pdict["regime_model"] is not None,
            n_regimes=len(pdict["regime_mean"]),
        )
        pipeline.fit_mean_ = pd.Series(pdict["fit_mean"])
        pipeline.fit_std_ = pd.Series(pdict["fit_std"])
        pipeline.regime_model_ = pdict["regime_model"]
        pipeline.regime_mean_ = {int(k): pd.Series(v) for k, v in pdict["regime_mean"].items()}
        pipeline.regime_std_ = {int(k): pd.Series(v) for k, v in pdict["regime_std"].items()}
        pipeline.is_fitted = True
        self.pipeline = pipeline

        # ---- RUL model + classifiers (require the task8_* save cells) --------
        rul_path = self._path("task8_rul_model")
        clf_path = self._path("task8_classifiers")
        if not rul_path.exists() or not clf_path.exists():
            raise FileNotFoundError(
                f"Missing {rul_path.name} or {clf_path.name}. Add "
                'store.save("task8_rul_model", rul_champion_obj) and '
                'store.save("task8_classifiers", CLF_CALIBRATED) to the '
                f"{ds} stage notebook and re-run those cells."
            )
        rul_model = joblib.load(rul_path)
        classifiers = joblib.load(clf_path)  # {10: model, 20: model, 30: model}

        champion_meta = joblib.load(self._path("task3_champion_meta"))
        clf_meta = joblib.load(self._path("task4_classification_meta"))
        classification_thresholds = {int(k): float(v) for k, v in clf_meta["thresholds_by_horizon"].items()}
        self.rul_feature_columns = champion_meta["feature_columns"]
        self.clf_feature_columns = clf_meta["feature_columns"]

        # ---- Anomaly champion detector -----------------------------------------
        anomaly = joblib.load(self._path("task5_anomaly"))
        early = joblib.load(self._path("task6_early_warning"))
        champion_det = early["artifact"]["best_policy_detector_VAL"]
        anomaly_model = anomaly[DET_KEY_MAP[champion_det]]
        anomaly_scaler = anomaly["scaler"]
        anomaly_feature_cols = anomaly["artifact"]["anomaly_feature_cols"]
        anomaly_threshold = float(anomaly["artifact"]["detectors"][champion_det]["threshold"])
        score_col = anomaly["artifact"]["score_columns"][champion_det]

        # Healthy calibration scores for cal_percentile() -- reconstructed from
        # the results CSV since the joblib bundle stores only the threshold.
        results = pd.read_csv(ARTIFACT_DIR / f"task5_anomaly_cal_scores_{ds}.csv")
        cal_engines = anomaly["artifact"]["cal_engines"]
        healthy_thr = anomaly["artifact"]["healthy_rul_threshold"]
        cal_mask = results["engine_id"].isin(cal_engines) & (results["RUL"] > healthy_thr)
        anomaly_cal_scores_sorted = np.sort(results.loc[cal_mask, score_col].to_numpy())

        # ---- Conformal quantiles + decision cutoffs (Task 7) --------------------
        uncertainty = joblib.load(self._path("task7_uncertainty"))
        conformal_quantiles = uncertainty["artifact"]["conformal"]["quantiles_by_life_region"]
        policy = uncertainty["artifact"]["uncertainty_aware_policy"]
        decision_policy = {"h_stop": int(policy["H_STOP_RUL"]), "h_inspect": int(policy["H_INSPECT_RUL"])}

        # ---- Assemble the REAL PrognosticsSystem ---------------------------------
        self.prog_sys = lib.PrognosticsSystem(
            rul_model=rul_model,
            rul_pred_col="RUL_pred",
            conformal_quantiles=conformal_quantiles,
            life_region_fn=lib.life_region,
            classifiers=classifiers,
            classification_thresholds=classification_thresholds,
            anomaly_model=anomaly_model,
            anomaly_scaler=anomaly_scaler,
            anomaly_feature_cols=anomaly_feature_cols,
            anomaly_cal_scores_sorted=anomaly_cal_scores_sorted,
            anomaly_threshold=anomaly_threshold,
            decision_policy=decision_policy,
        )
        self.classification_thresholds = classification_thresholds
        self.anomaly_threshold = anomaly_threshold

        # ---- Metadata + engine cache ------------------------------------------
        cache_path = ARTIFACT_DIR / f"engine_cache_{ds}.csv"
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing {cache_path.name}. Run prepare_engine_cache.py once first."
            )
        raw = pd.read_csv(cache_path)
        self.engine_cache = {int(eid): g.reset_index(drop=True) for eid, g in raw.groupby("engine_id")}
        self.sensor_cols = [c for c in pdict["base_cols"] if c.startswith("sensor")][:6]
        self.metadata_md = (
            f"**Dataset:** {ds}  \n"
            f"**RUL champion:** {champion_meta['model_name']}  \n"
            f"**Anomaly champion:** {champion_det}  \n"
            f"**Feature window:** {max(pdict['window_sizes'])} cycles"
        )

    def build_features(self, history: pd.DataFrame, at_cycle: int) -> pd.DataFrame:
        feat = self.pipeline.transform_engine(history, at_cycle=at_cycle)
        feat = lib.add_ratio_features(feat, lib.RATIO_PAIRS)
        return feat

    def score_row(self, history: pd.DataFrame, at_cycle: int) -> dict:
        at_cycle = int(min(at_cycle, history["cycle"].max()))
        feat = self.build_features(history, at_cycle)
        row = feat[feat["cycle"] == at_cycle]
        rul_out = self.prog_sys.predict_rul(row[self.rul_feature_columns], interval=True)
        risk_out = self.prog_sys.failure_risk(row[self.clf_feature_columns], horizons=(10, 20, 30))

        anom_all = self.prog_sys.anomaly_score(feat)
        pers_series = persistent_alert_series(
            anom_all["anomaly_raw"].to_numpy(), feat["cycle"].to_numpy(),
            self.anomaly_threshold, m=PERSIST_M, n=PERSIST_N,
        )
        cycle_mask = feat["cycle"].to_numpy() == at_cycle
        anom_row = anom_all[cycle_mask].iloc[0]
        persistent_now = bool(pers_series[cycle_mask][0])

        outputs = {
            "p10": float(risk_out["proba_h10_calibrated"].iloc[0]),
            "p30": float(risk_out["proba_h30_calibrated"].iloc[0]),
            "rul_hat": float(rul_out["RUL_pred"].iloc[0]),
            "rul_lo": float(rul_out["rul_lo"].iloc[0]),
            "rul_hi": float(rul_out["rul_hi"].iloc[0]),
            "persistent": persistent_now,
        }
        action, reason = self.prog_sys.recommend(outputs)

        return {
            "rul": outputs["rul_hat"], "rul_lo": outputs["rul_lo"], "rul_hi": outputs["rul_hi"],
            "p10": outputs["p10"], "p20": float(risk_out["proba_h20_calibrated"].iloc[0]), "p30": outputs["p30"],
            "thr10": self.classification_thresholds[10],
            "thr20": self.classification_thresholds[20],
            "thr30": self.classification_thresholds[30],
            "anomaly_raw": float(anom_row["anomaly_raw"]),
            "anomaly_pct": float(anom_row["anomaly_pct"]),
            "anomaly_alert": bool(anom_row["anomaly_alert"]),
            "persistent": persistent_now,
            "action": action,
            "reason": reason,
        }


@functools.lru_cache(maxsize=len(DATASETS))
def get_bundle(dataset: str) -> Bundle:
    return Bundle(dataset)


# ---------------------------------------------------------------------------
# UI callbacks
# ---------------------------------------------------------------------------

def on_dataset_change(dataset: str):
    bundle = get_bundle(dataset)
    engine_ids = sorted(bundle.engine_cache.keys())
    max_cycle = max(2, int(bundle.engine_cache[engine_ids[0]]["cycle"].max()))
    return (
        gr.update(choices=engine_ids, value=engine_ids[0]),
        gr.update(minimum=1, maximum=max_cycle, value=max_cycle),
        gr.update(choices=bundle.sensor_cols, value=bundle.sensor_cols[0]),
        bundle.metadata_md,
    )


@spaces.GPU
def run_inference(dataset, engine_id, cycle, sensor):
    if engine_id is None or cycle is None:
        return None, "", "", "", ""

    bundle = get_bundle(dataset)
    history = bundle.engine_cache[int(engine_id)]
    cycle = int(cycle)
    result = bundle.score_row(history, at_cycle=cycle)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["cycle"], y=history[sensor], mode="lines", name=sensor))
    fig.add_vline(x=cycle, line_dash="dash", line_color="red")
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))

    rul_md = (
        f"### RUL\n**{result['rul']:.0f} cycles**\n\n"
        f"Conformal interval: [{result['rul_lo']:.0f}, {result['rul_hi']:.0f}] cycles"
    )
    risk_md = "### Failure risk (calibrated)\n" + "\n".join(
        f"{'⚠️' if result[f'p{h}'] >= result[f'thr{h}'] else '✅'} "
        f"h={h}: **{result[f'p{h}']:.2f}** (threshold {result[f'thr{h}']:.2f})"
        for h in (10, 20, 30)
    )
    anomaly_md = (
        f"### Anomaly\nRaw score: **{result['anomaly_raw']:.3f}**\n\n"
        f"Healthy-cal percentile: {result['anomaly_pct']*100:.0f}th\n\n"
        f"Persistent alert now: {'Yes' if result['persistent'] else 'No'} "
        f"(rule: {PERSIST_M} of last {PERSIST_N} cycles)"
    )
    color = {"CONTINUE": "🟢", "INSPECT": "🟠", "STOP": "🔴"}[result["action"]]
    action_md = f"## {color} {result['action']}\n**Trigger:** {result['reason']}"
    if result["anomaly_alert"] and not (result["p10"] >= result["thr10"] or result["p30"] >= result["thr30"]):
        action_md += (
            "\n\n⚠️ *Signal disagreement: anomaly detector flags this row but the "
            "supervised classifier does not corroborate it at either horizon.*"
        )

    return fig, rul_md, risk_md, anomaly_md, action_md


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
def on_engine_change(dataset, engine_id):
    bundle = get_bundle(dataset)
    max_cycle = max(2, int(bundle.engine_cache[int(engine_id)]["cycle"].max()))
    # keep the slider at the same relative cycle if still valid, else snap to the new max
    return gr.update(minimum=1, maximum=max_cycle, value=max_cycle)

with gr.Blocks(title="Jet Engine Hospital") as demo:
    gr.Markdown("# 🛠️ Jet Engine Hospital — Early-Warning Dashboard")

    with gr.Row():
        with gr.Column(scale=1):
            dataset_dd = gr.Dropdown(label="Dataset", choices=DATASETS, value=DATASETS[0])
            engine_dd = gr.Dropdown(label="Engine ID", choices=[])
            cycle_slider = gr.Slider(label="Cycle", minimum=1, maximum=2, step=1)
            sensor_dd = gr.Dropdown(label="Signal to display", choices=[])
            gr.Markdown("---")
            meta_md = gr.Markdown()
        with gr.Column(scale=3):
            timeline_plot = gr.Plot(label="Engine timeline")
            with gr.Row():
                rul_out = gr.Markdown()
                risk_out = gr.Markdown()
                anomaly_out = gr.Markdown()
            action_out = gr.Markdown()

    demo.load(fn=on_dataset_change, inputs=[dataset_dd],
              outputs=[engine_dd, cycle_slider, sensor_dd, meta_md])
    dataset_dd.change(fn=on_dataset_change, inputs=[dataset_dd],
                       outputs=[engine_dd, cycle_slider, sensor_dd, meta_md])
    engine_dd.change(fn=on_engine_change, inputs=[dataset_dd, engine_dd],
                  outputs=[cycle_slider])   # cycle_slider.change below re-triggers inference
    cycle_slider.change(fn=run_inference, inputs=[dataset_dd, engine_dd, cycle_slider, sensor_dd],
                        outputs=[timeline_plot, rul_out, risk_out, anomaly_out, action_out])
    sensor_dd.change(fn=run_inference, inputs=[dataset_dd, engine_dd, cycle_slider, sensor_dd],
                    outputs=[timeline_plot, rul_out, risk_out, anomaly_out, action_out])
    for trigger in (engine_dd, cycle_slider, sensor_dd):
        trigger.change(fn=run_inference, inputs=[dataset_dd, engine_dd, cycle_slider, sensor_dd],
                        outputs=[timeline_plot, rul_out, risk_out, anomaly_out, action_out])

if __name__ == "__main__":
    demo.launch()