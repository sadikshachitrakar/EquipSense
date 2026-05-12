"""Pump Predictive Maintenance — Streamlit web app.

Run with:  streamlit run app/app.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

# Make `app` importable both as `streamlit run app/app.py` and `python -m app.app`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app import config
from app import dataset as ds
from app import inference
from app import recommendation as rec
from app import retrieval
from app.visualization import waveform_and_spectrogram


# ---------- cached resource loaders ---------------------------------------

@st.cache_resource(show_spinner="Loading supervised model...")
def _supervised():
    return inference.load_supervised()


@st.cache_resource(show_spinner="Loading anomaly model...")
def _anomaly():
    return inference.load_anomaly()


@st.cache_resource(show_spinner="Indexing maintenance reports...")
def _reports():
    return retrieval.load_reports(config.REPORTS_CSV)


@st.cache_data(show_spinner="Scanning dataset folder...")
def _dataset_index():
    return ds.discover_clips(config.DATASET_DIR)


# ---------- helpers --------------------------------------------------------

def _save_temp(file_bytes: bytes, suffix: str = ".wav") -> Path:
    with tempfile.NamedTemporaryFile(
        dir=config.UPLOAD_DIR, delete=False, suffix=suffix
    ) as tmp:
        tmp.write(file_bytes)
        return Path(tmp.name)


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except Exception:
        pass


def _risk_color(risk: str) -> str:
    return {"Normal": "#16a34a", "Warning": "#f59e0b", "Critical": "#dc2626"}.get(
        risk, "#6b7280"
    )


def _render_metrics(result: Dict[str, Any]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Prediction", result["prediction"])
    c2.markdown(
        f"<div style='font-size:0.85rem;color:#6b7280;'>Risk</div>"
        f"<div style='font-size:1.6rem;font-weight:600;color:{_risk_color(result['risk'])};'>"
        f"{result['risk']}</div>",
        unsafe_allow_html=True,
    )
    if result.get("confidence") is not None:
        c3.metric("Confidence", f"{result['confidence']:.3f}")
    else:
        c3.metric("Anomaly score", f"{result['score']:.4f}")
    c4.metric("Mode", result["mode"].title())


def _push_history(result: Dict[str, Any], pump: str, machine_id: str, source: str) -> None:
    if "history" not in st.session_state:
        st.session_state["history"] = []
    st.session_state["history"].append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "pump": pump,
        "machine_id": machine_id,
        "mode": result["mode"],
        "prediction": result["prediction"],
        "risk": result["risk"],
        "score": result["score"],
        "confidence": result.get("confidence"),
    })


def _analyse_clip(
    file_path: Path,
    *,
    mode: str,
    pump: str,
    machine_id: str,
    threshold: float,
    use_llm: bool,
    api_key: str,
    top_k: int,
) -> Dict[str, Any]:
    """Run prediction + retrieval + recommendation for one clip."""
    if mode == "Supervised":
        model, scaler = _supervised()
        result = inference.predict_supervised(file_path, model, scaler, threshold)
    else:
        model, scaler, thresholds = _anomaly()
        result = inference.predict_anomaly(file_path, model, scaler, thresholds)

    df, vec, mat = _reports()
    query = (
        f"Pump {pump} machine {machine_id} prediction {result['prediction']} "
        f"risk {result['risk']} score {result['score']}"
    )
    retrieved = retrieval.retrieve(df, vec, mat, query, pump, machine_id, top_k)
    history = rec.format_history(retrieved)

    if result["prediction"] == "Normal":
        recommendation = rec.fallback(retrieved, result["risk"], result["prediction"])
        recommendation_source = "rule"
    elif use_llm and api_key:
        try:
            recommendation = rec.call_gemini(
                rec.build_prompt(result, history, pump, machine_id), api_key
            )
            recommendation_source = "gemini"
        except Exception as e:
            recommendation = rec.fallback(retrieved, result["risk"], result["prediction"])
            recommendation_source = f"fallback (LLM failed: {e})"
    else:
        recommendation = rec.fallback(retrieved, result["risk"], result["prediction"])
        recommendation_source = "rule"

    return {
        "result": result,
        "retrieved": retrieved,
        "recommendation": recommendation,
        "recommendation_source": recommendation_source,
    }


def _render_analysis(file_path: Path, analysis: Dict[str, Any]) -> None:
    result = analysis["result"]
    left, right = st.columns([1.1, 0.9], gap="large")

    with left:
        st.subheader("Result")
        _render_metrics(result)

        with st.expander("Model details", expanded=False):
            st.json({k: v for k, v in result.items()
                     if k not in ("prediction", "risk")})

        st.subheader(f"Recommendation  ·  *{analysis['recommendation_source']}*")
        st.code(analysis["recommendation"], language="markdown")

        st.subheader("Similar past reports")
        retrieved = analysis["retrieved"]
        if retrieved.empty:
            st.info("No matching maintenance history found.")
        else:
            cols = [c for c in [
                "report_id", "date", "pump", "machine_id",
                "issue_type", "severity", "repair_action", "similarity"
            ] if c in retrieved.columns]
            st.dataframe(retrieved[cols], use_container_width=True, hide_index=True)

    with right:
        st.subheader("Audio")
        try:
            fig = waveform_and_spectrogram(str(file_path))
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        except Exception as e:
            st.warning(f"Could not render spectrogram: {e}")


# ---------- page setup -----------------------------------------------------

st.set_page_config(
    page_title="Equipments Predictive Maintenance",
    page_icon="🛠️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main .block-container { padding-top: 2rem; max-width: 1300px; }
    [data-testid='stMetricValue'] { font-size: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛠️ EquipSense: Intelligent Predictive Maintenance Assistant for Industrial Equipment")
st.caption(
    "Acoustic monitoring for industrial equipments — upload, record live, or batch-analyse "
    "audio clips and receive technician-ready maintenance guidance."
)

# ---------- sidebar --------------------------------------------------------

with st.sidebar:
    st.header("Configuration")
    mode = st.radio("Inference mode", ["Supervised", "Anomaly"], index=0,
                    help="Supervised = trained Normal/Abnormal classifier. "
                         "Anomaly = unsupervised IsolationForest score.")

    threshold = st.slider(
        "Supervised decision threshold (P[abnormal] ≥ θ)",
        min_value=0.05, max_value=0.95,
        value=config.DEFAULT_SUPERVISED_THRESHOLD, step=0.01,
        disabled=(mode != "Supervised"),
    )

    df_reports, _, _ = _reports()
    pump_opts = sorted(df_reports["pump"].astype(str).unique()) if not df_reports.empty else ["pump1"]
    pump = st.selectbox("Pump group", pump_opts, index=0)

    machine_opts: List[str]
    if not df_reports.empty:
        machine_opts = sorted(
            df_reports.loc[df_reports["pump"].astype(str) == pump, "machine_id"]
            .astype(str).unique()
        ) or ["id_00"]
    else:
        machine_opts = ["id_00"]
    machine_id = st.selectbox("Machine ID", machine_opts, index=0)

    top_k = st.slider("Reports to retrieve", 1, 10, 5)

    st.divider()
    use_llm = st.toggle("Use Gemini for recommendation", value=False)
    api_key = st.text_input("Gemini API key", type="password",
                            value=os.environ.get("GOOGLE_API_KEY", "")) if use_llm else ""

    st.divider()
    st.caption("Models loaded from `/models`. Reports loaded from `/reports`.")

# ---------- tabs -----------------------------------------------------------

tab_upload, tab_dataset, tab_live, tab_batch, tab_history, tab_about = st.tabs(
    ["📁 Upload", "📂 Dataset", "🎙️ Live record", "📦 Batch", "📊 Session history", "ℹ️ About"]
)

common_kwargs = dict(
    mode=mode, pump=pump, machine_id=machine_id,
    threshold=threshold, use_llm=use_llm, api_key=api_key, top_k=top_k,
)


# --- Upload tab ------------------------------------------------------------
with tab_upload:
    uploaded = st.file_uploader("Upload a WAV file", type=["wav"], key="single_upload")
    if uploaded is None:
        st.info("Upload a `.wav` clip (≤ 5 s used for analysis).")
    else:
        st.audio(uploaded, format="audio/wav")
        path = _save_temp(uploaded.getvalue(), Path(uploaded.name).suffix or ".wav")
        try:
            with st.spinner("Analysing..."):
                analysis = _analyse_clip(path, **common_kwargs)
            _push_history(analysis["result"], pump, machine_id, source=uploaded.name)
            _render_analysis(path, analysis)
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.code(traceback.format_exc())
        finally:
            _safe_unlink(path)


# --- Dataset tab (ground-truth labelled clips) -----------------------------
def _gt_color(label: str) -> str:
    return "#16a34a" if label.lower() == "normal" else "#dc2626"


def _match_badge(gt: str, pred: str) -> str:
    ok = gt.lower() == pred.lower()
    color = "#16a34a" if ok else "#dc2626"
    icon = "✓ correct" if ok else "✗ wrong"
    return (f"<span style='background:{color};color:white;padding:2px 8px;"
            f"border-radius:4px;font-size:0.85rem;'>{icon}</span>")


with tab_dataset:
    idx = _dataset_index()
    if idx.empty:
        st.info(
            f"No labelled clips found under `{config.DATASET_DIR}`. "
            "Expected layout:\n"
            "```\n"
            "dataset/<machine_id>/<normal|abnormal>/*.wav\n"
            "  or\n"
            "dataset/<pump>/<machine_id>/<normal|abnormal>/*.wav\n"
            "```"
        )
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Clips found", len(idx))
        c2.metric("Normal", int((idx["label"] == "normal").sum()))
        c3.metric("Abnormal", int((idx["label"] == "abnormal").sum()))

        st.divider()

        # ---- filters
        f1, f2 = st.columns(2)
        machine_choices = ["(all)"] + sorted(idx["machine_id"].unique().tolist())
        sel_machine = f1.selectbox("Filter by machine", machine_choices, index=0,
                                   key="ds_machine_filter")
        sel_label = f2.selectbox("Filter by ground truth",
                                 ["(all)", "normal", "abnormal"], index=0,
                                 key="ds_label_filter")

        view = idx.copy()
        if sel_machine != "(all)":
            view = view[view["machine_id"] == sel_machine]
        if sel_label != "(all)":
            view = view[view["label"] == sel_label]

        st.write(f"Showing **{len(view)}** of {len(idx)} clips.")

        # ---- single-clip inference
        st.subheader("Single clip — inference vs ground truth")
        if view.empty:
            st.info("No clips match the current filter.")
        else:
            options = view.apply(
                lambda r: f"{r['machine_id']}/{r['label']}/{r['file']}", axis=1
            ).tolist()
            chosen = st.selectbox("Pick a clip", options, key="ds_pick")
            row = view.iloc[options.index(chosen)]
            file_path = Path(row["path"])
            gt = row["label"]

            st.markdown(
                f"**Ground truth:** "
                f"<span style='color:{_gt_color(gt)};font-weight:600;'>{gt.upper()}</span>",
                unsafe_allow_html=True,
            )
            st.audio(str(file_path), format="audio/wav")

            if st.button("Run inference on this clip", type="primary", key="ds_run_one"):
                try:
                    with st.spinner("Analysing..."):
                        analysis = _analyse_clip(file_path, **common_kwargs)
                    pred = analysis["result"]["prediction"]
                    st.markdown(
                        f"**Prediction:** {pred} &nbsp; {_match_badge(gt, pred)}",
                        unsafe_allow_html=True,
                    )
                    _push_history(analysis["result"], pump,
                                  row["machine_id"], source=f"dataset/{row['file']}")
                    _render_analysis(file_path, analysis)
                except Exception as e:
                    st.error(f"Analysis failed: {e}")

        st.divider()

        # ---- batch evaluation
        st.subheader("Batch evaluation on filtered clips")
        max_n = len(view)
        if max_n == 0:
            st.caption("Adjust filters to enable batch evaluation.")
        else:
            n_eval = st.slider(
                "How many clips to evaluate?",
                min_value=1, max_value=max_n,
                value=min(50, max_n),
                key="ds_n_eval",
            )
            if st.button(f"Evaluate {n_eval} clip(s)", key="ds_run_batch"):
                rows: List[Dict[str, Any]] = []
                progress = st.progress(0.0)
                status = st.empty()
                subset = view.head(n_eval).reset_index(drop=True)
                for i, r in subset.iterrows():
                    status.text(f"[{i+1}/{n_eval}] {r['file']}")
                    try:
                        if mode == "Supervised":
                            m, sc = _supervised()
                            res = inference.predict_supervised(r["path"], m, sc, threshold)
                        else:
                            m, sc, th = _anomaly()
                            res = inference.predict_anomaly(r["path"], m, sc, th)
                        rows.append({
                            "machine_id": r["machine_id"],
                            "file": r["file"],
                            "ground_truth": r["label"],
                            "prediction": res["prediction"].lower(),
                            "risk": res["risk"],
                            "score": res["score"],
                            "confidence": res.get("confidence"),
                        })
                    except Exception as e:
                        rows.append({
                            "machine_id": r["machine_id"], "file": r["file"],
                            "ground_truth": r["label"], "prediction": "error",
                            "risk": "-", "score": None, "confidence": str(e),
                        })
                    progress.progress((i + 1) / n_eval)
                progress.empty()
                status.empty()

                df_eval = pd.DataFrame(rows)
                df_eval["correct"] = (df_eval["ground_truth"] == df_eval["prediction"])

                ok_rows = df_eval[df_eval["prediction"].isin(["normal", "abnormal"])]
                counts = ds.confusion_counts(
                    ok_rows["ground_truth"].tolist(),
                    ok_rows["prediction"].tolist(),
                )
                m = ds.metrics_from_counts(counts)

                st.subheader("Metrics")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Accuracy", f"{m['accuracy']:.1%}")
                k2.metric("Precision (abnormal)", f"{m['precision_abnormal']:.1%}")
                k3.metric("Recall (abnormal)", f"{m['recall_abnormal']:.1%}")
                k4.metric("F1 (abnormal)", f"{m['f1_abnormal']:.1%}")

                st.subheader("Confusion matrix")
                cm = pd.DataFrame(
                    [[counts["TN"], counts["FP"]],
                     [counts["FN"], counts["TP"]]],
                    index=["GT: normal", "GT: abnormal"],
                    columns=["Pred: normal", "Pred: abnormal"],
                )
                st.dataframe(cm, use_container_width=True)

                st.subheader("Per-clip results")
                st.dataframe(df_eval, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download results CSV",
                    df_eval.to_csv(index=False).encode(),
                    file_name="dataset_eval.csv",
                    mime="text/csv",
                )


# --- Live recording tab ----------------------------------------------------
with tab_live:
    st.write(
        "Press the microphone button below to capture a short clip from your "
        "device's microphone, then run the analysis."
    )
    if not hasattr(st, "audio_input"):
        st.warning(
            "Live recording requires Streamlit ≥ 1.31. "
            "Upgrade with `pip install -U streamlit`."
        )
    else:
        recorded = st.audio_input("Record pump sound (≈ 5 seconds)")
        if recorded is None:
            st.info("Record a clip to analyse.")
        else:
            st.audio(recorded, format="audio/wav")
            if st.button("Analyse recording", type="primary"):
                path = _save_temp(recorded.getvalue(), ".wav")
                try:
                    with st.spinner("Analysing..."):
                        analysis = _analyse_clip(path, **common_kwargs)
                    _push_history(analysis["result"], pump, machine_id, source="live-mic")
                    _render_analysis(path, analysis)
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.code(traceback.format_exc())
                finally:
                    _safe_unlink(path)


# --- Batch tab -------------------------------------------------------------
with tab_batch:
    files = st.file_uploader(
        "Upload multiple WAV files",
        type=["wav"], accept_multiple_files=True, key="batch_upload",
    )
    if not files:
        st.info("Upload one or more `.wav` clips for batch scoring.")
    else:
        if st.button(f"Analyse {len(files)} clip(s)", type="primary"):
            rows: List[Dict[str, Any]] = []
            progress = st.progress(0.0)
            for i, f in enumerate(files, start=1):
                path = _save_temp(f.getvalue(), Path(f.name).suffix or ".wav")
                try:
                    a = _analyse_clip(path, **common_kwargs)
                    r = a["result"]
                    rows.append({
                        "file": f.name,
                        "prediction": r["prediction"],
                        "risk": r["risk"],
                        "score": r["score"],
                        "confidence": r.get("confidence"),
                        "top_issue": (a["retrieved"]["issue_type"].iloc[0]
                                      if not a["retrieved"].empty else ""),
                    })
                    _push_history(r, pump, machine_id, source=f.name)
                except Exception as e:
                    rows.append({"file": f.name, "prediction": "ERROR",
                                 "risk": "-", "score": None,
                                 "confidence": None, "top_issue": str(e)})
                finally:
                    _safe_unlink(path)
                progress.progress(i / len(files))
            progress.empty()
            df = pd.DataFrame(rows)
            st.subheader("Results")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download CSV", df.to_csv(index=False).encode(),
                file_name="batch_predictions.csv", mime="text/csv",
            )


# --- History tab -----------------------------------------------------------
with tab_history:
    hist = st.session_state.get("history", [])
    if not hist:
        st.info("No analyses yet this session.")
    else:
        df_h = pd.DataFrame(hist)
        st.dataframe(df_h, use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        c1.download_button(
            "Download history CSV",
            df_h.to_csv(index=False).encode(),
            file_name="session_history.csv",
            mime="text/csv",
        )
        if c2.button("Clear history"):
            st.session_state["history"] = []
            st.rerun()


# --- About tab -------------------------------------------------------------
with tab_about:
    st.markdown(
        """
        ### What this app does
        - Extracts a 74-dimensional feature vector (MFCC, chroma, spectral, ZCR, RMS)
          from each pump audio clip.
        - Runs either a supervised Random Forest classifier or an unsupervised
          IsolationForest anomaly detector trained on the MIMII pump dataset.
        - Retrieves the most similar past maintenance reports via TF-IDF cosine
          similarity and turns them into a recommendation (rule-based fallback or
          Gemini LLM if you supply an API key).

        ### Three ways to feed audio
        - **Upload** a single WAV clip.
        - **Record live** from the browser microphone (Streamlit ≥ 1.31).
        - **Batch** score many WAV files at once and download a CSV.

        ### Files on disk
        - `models/` — saved scikit-learn model + scaler + thresholds.
        - `reports/synthetic_maintenance_reports.csv` — historical reports indexed at startup.
        - `outputs/` — evaluation metrics and plots from training.

        ### Tips
        - If supervised PR-AUC is low for your data, raise the decision threshold
          to favour precision (fewer false alarms) or lower it for higher recall.
        - The anomaly model is unsupervised — it doesn't need labels and is the
          better choice when you only have *normal* audio from a new machine.
        """
    )
