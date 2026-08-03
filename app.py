"""
Jet Engine Hospital — Task 8 Dashboard (Gradio Space, server-side)
====================================================================
Loads frozen, validation-calibrated artifacts and serves RUL, calibrated
failure-risk, anomaly, and maintenance-action outputs through the actual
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

ACTION_EMOJI = {"CONTINUE": "🟢", "INSPECT": "🟠", "STOP": "🔴"}
ACTION_COLOR = {"CONTINUE": "#22c55e", "INSPECT": "#f97316", "STOP": "#ef4444"}


class Bundle:
    def __init__(self, dataset: str):
        self.dataset = dataset
        self._load()

    def _path(self, name: str) -> Path:
        return ARTIFACT_DIR / f"{name}_{self.dataset}.joblib"

    def _load(self):
        ds = self.dataset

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
        classifiers = joblib.load(clf_path)

        champion_meta = joblib.load(self._path("task3_champion_meta"))
        clf_meta = joblib.load(self._path("task4_classification_meta"))
        classification_thresholds = {int(k): float(v) for k, v in clf_meta["thresholds_by_horizon"].items()}
        self.rul_feature_columns = champion_meta["feature_columns"]
        self.clf_feature_columns = clf_meta["feature_columns"]

        anomaly = joblib.load(self._path("task5_anomaly"))
        early = joblib.load(self._path("task6_early_warning"))
        champion_det = early["artifact"]["best_policy_detector_VAL"]
        anomaly_model = anomaly[DET_KEY_MAP[champion_det]]
        anomaly_scaler = anomaly["scaler"]
        anomaly_feature_cols = anomaly["artifact"]["anomaly_feature_cols"]
        anomaly_threshold = float(anomaly["artifact"]["detectors"][champion_det]["threshold"])
        score_col = anomaly["artifact"]["score_columns"][champion_det]

        results = pd.read_csv(ARTIFACT_DIR / f"task5_anomaly_cal_scores_{ds}.csv")
        cal_engines = anomaly["artifact"]["cal_engines"]
        healthy_thr = anomaly["artifact"]["healthy_rul_threshold"]
        cal_mask = results["engine_id"].isin(cal_engines) & (results["RUL"] > healthy_thr)
        anomaly_cal_scores_sorted = np.sort(results.loc[cal_mask, score_col].to_numpy())

        uncertainty = joblib.load(self._path("task7_uncertainty"))
        conformal_quantiles = uncertainty["artifact"]["conformal"]["quantiles_by_life_region"]
        policy = uncertainty["artifact"]["uncertainty_aware_policy"]
        decision_policy = {"h_stop": int(policy["H_STOP_RUL"]), "h_inspect": int(policy["H_INSPECT_RUL"])}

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

    def score_engine(self, history: pd.DataFrame, at_cycle: int) -> dict:
        """
        Scores the ENTIRE observed trajectory in one pass (causal features mean this is
        numerically identical to scoring incrementally up to each cycle), returning both:
          - the "as of the selected cycle" values the info cards show, and
          - a per-cycle action timeline covering the whole engine history, for the plot.
        """
        full_max = int(history["cycle"].max())
        at_cycle = int(min(at_cycle, full_max))
        feat = self.build_features(history, full_max)   # every observed cycle, 1..full_max

        # --- RUL across the whole trajectory, monotonicity-guarded via running cummin ---
        rul_full = self.prog_sys.predict_rul(feat[self.rul_feature_columns], interval=True)
        rul_full["RUL_pred_guarded"] = rul_full["RUL_pred"].cummin()
        rul_full["rul_hi_guarded"] = rul_full["rul_hi"].cummin()
        rul_full["rul_lo_guarded"] = np.minimum(rul_full["rul_lo"], rul_full["RUL_pred_guarded"])

        risk_full = self.prog_sys.failure_risk(feat[self.clf_feature_columns], horizons=(10, 20, 30))

        anom_full = self.prog_sys.anomaly_score(feat)
        pers_full = persistent_alert_series(
            anom_full["anomaly_raw"].to_numpy(), feat["cycle"].to_numpy(),
            self.anomaly_threshold, m=PERSIST_M, n=PERSIST_N,
        )

        # --- action at every cycle, for the timeline coloring ---
        cycles = feat["cycle"].to_numpy()
        actions = []
        for i in range(len(feat)):
            act, _ = self.prog_sys.recommend({
                "p10": float(risk_full["proba_h10_calibrated"].iat[i]),
                "p30": float(risk_full["proba_h30_calibrated"].iat[i]),
                "rul_hat": float(rul_full["RUL_pred_guarded"].iat[i]),
                "rul_lo": float(rul_full["rul_lo_guarded"].iat[i]),
                "rul_hi": float(rul_full["rul_hi_guarded"].iat[i]),
                "persistent": bool(pers_full[i]),
            })
            actions.append(act)
        timeline = pd.DataFrame({"cycle": cycles, "action": actions})

        # --- "as of at_cycle" values for the info cards (identical numbers to before) ---
        idx = int(np.searchsorted(cycles, at_cycle))
        rul_raw_here = float(rul_full["RUL_pred"].iat[idx])
        row_action = actions[idx]
        _, reason = self.prog_sys.recommend({
            "p10": float(risk_full["proba_h10_calibrated"].iat[idx]),
            "p30": float(risk_full["proba_h30_calibrated"].iat[idx]),
            "rul_hat": float(rul_full["RUL_pred_guarded"].iat[idx]),
            "rul_lo": float(rul_full["rul_lo_guarded"].iat[idx]),
            "rul_hi": float(rul_full["rul_hi_guarded"].iat[idx]),
            "persistent": bool(pers_full[idx]),
        })

        return {
            "rul": float(rul_full["RUL_pred_guarded"].iat[idx]),
            "rul_lo": float(rul_full["rul_lo_guarded"].iat[idx]),
            "rul_hi": float(rul_full["rul_hi_guarded"].iat[idx]),
            "rul_raw": rul_raw_here,
            "p10": float(risk_full["proba_h10_calibrated"].iat[idx]),
            "p20": float(risk_full["proba_h20_calibrated"].iat[idx]),
            "p30": float(risk_full["proba_h30_calibrated"].iat[idx]),
            "thr10": self.classification_thresholds[10],
            "thr20": self.classification_thresholds[20],
            "thr30": self.classification_thresholds[30],
            "anomaly_raw": float(anom_full["anomaly_raw"].iat[idx]),
            "anomaly_pct": float(anom_full["anomaly_pct"].iat[idx]),
            "anomaly_alert": bool(anom_full["anomaly_alert"].iat[idx]),
            "persistent": bool(pers_full[idx]),
            "action": row_action,
            "reason": reason,
            "timeline": timeline,   # cycle -> action, for the whole engine
        }


@functools.lru_cache(maxsize=len(DATASETS))
def get_bundle(dataset: str) -> Bundle:
    return Bundle(dataset)


def build_timeline_figure(history, sensor, timeline, cycle, action_color):
    """One Scatter trace per contiguous same-action run, so the line itself changes color
    as the engine crosses health zones -- consecutive runs share their boundary point so
    segments connect visually with no gaps."""
    merged = history[["cycle", sensor]].merge(timeline, on="cycle", how="left")
    merged["action"] = merged["action"].ffill().bfill()

    fig = go.Figure()
    run_start = 0
    for i in range(1, len(merged) + 1):
        if i == len(merged) or merged["action"].iat[i] != merged["action"].iat[run_start]:
            seg = merged.iloc[run_start:i]
            act = merged["action"].iat[run_start]
            fig.add_trace(go.Scatter(
                x=seg["cycle"], y=seg[sensor], mode="lines",
                line=dict(color=ACTION_COLOR[act], width=2),
                showlegend=False, hoverinfo="skip",
            ))
            if i < len(merged):
                run_start = i - 0  # start next run one point earlier isn't needed; reset below
                run_start = i
    # connect segment boundaries (avoid visible gaps at color transitions)
    for i in range(1, len(merged)):
        if merged["action"].iat[i] != merged["action"].iat[i - 1]:
            fig.add_trace(go.Scatter(
                x=[merged["cycle"].iat[i - 1], merged["cycle"].iat[i]],
                y=[merged[sensor].iat[i - 1], merged[sensor].iat[i]],
                mode="lines", line=dict(color=ACTION_COLOR[merged["action"].iat[i]], width=2),
                showlegend=False, hoverinfo="skip",
            ))

    fig.add_vline(x=cycle, line_dash="dash", line_color="white", line_width=1.5, opacity=0.7)
    cur_val = merged.loc[merged["cycle"] == cycle, sensor]
    if not cur_val.empty:
        fig.add_trace(go.Scatter(
            x=[cycle], y=[cur_val.iloc[0]], mode="markers", showlegend=False,
            marker=dict(size=12, color=action_color, line=dict(width=2, color="white")),
        ))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    return fig


@spaces.GPU
def run_inference(dataset, engine_id, cycle, sensor):
    if engine_id is None or cycle is None:
        return None, "", "", "", ""

    bundle = get_bundle(dataset)
    history = bundle.engine_cache[int(engine_id)]
    cycle = int(cycle)
    result = bundle.score_engine(history, at_cycle=cycle)
    action_color = ACTION_COLOR[result["action"]]

    fig = build_timeline_figure(history, sensor, result["timeline"], cycle, action_color)

    rul_md = (
        f"### RUL\n**{result['rul']:.0f} cycles**\n\n"
        f"Conformal interval: [{result['rul_lo']:.0f}, {result['rul_hi']:.0f}] cycles"
    )
    if result["rul_raw"] > result["rul"] + 1:
        rul_md += (
            f"\n\n*Monotonicity guard applied: raw model output was {result['rul_raw']:.0f} "
            f"cycles; displayed value clamped to the lowest RUL predicted so far, since true "
            f"RUL cannot increase.*"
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
    action_md = f"## {ACTION_EMOJI[result['action']]} {result['action']}\n**Trigger:** {result['reason']}"
    if result["anomaly_alert"] and not (result["p10"] >= result["thr10"] or result["p30"] >= result["thr30"]):
        action_md += (
            "\n\n⚠️ *Signal disagreement: anomaly detector flags this row but the "
            "supervised classifier does not corroborate it at either horizon.*"
        )

    return fig, rul_md, risk_md, anomaly_md, action_md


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


def on_engine_change(dataset, engine_id):
    bundle = get_bundle(dataset)
    max_cycle = max(2, int(bundle.engine_cache[int(engine_id)]["cycle"].max()))
    return gr.update(minimum=1, maximum=max_cycle, value=max_cycle)


with gr.Blocks(title="Jet Engine Hospital") as demo:
    gr.Markdown("# 🛠️ Jet Engine Hospital — Early-Warning Dashboard")
    gr.Markdown(
        "🟢 CONTINUE&nbsp;&nbsp;&nbsp;🟠 INSPECT&nbsp;&nbsp;&nbsp;🔴 STOP "
        "— the timeline line itself is colored by the recommended action at each cycle."
    )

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
                      outputs=[cycle_slider])
    cycle_slider.change(fn=run_inference, inputs=[dataset_dd, engine_dd, cycle_slider, sensor_dd],
                         outputs=[timeline_plot, rul_out, risk_out, anomaly_out, action_out])
    sensor_dd.change(fn=run_inference, inputs=[dataset_dd, engine_dd, cycle_slider, sensor_dd],
                      outputs=[timeline_plot, rul_out, risk_out, anomaly_out, action_out])

if __name__ == "__main__":
    demo.launch()