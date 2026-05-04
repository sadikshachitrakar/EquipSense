# Future Work

Ranked roughly by effort‑to‑impact.

## 1. Real reports, not synthetic

Replace `reports/synthetic_maintenance_reports.csv` with a real CMMS export. Schema is already deployment‑shaped; only `app/retrieval.py` would need any changes if column names differ. Expect the LLM recommendations to immediately become more useful because the retrieval evidence becomes specific instead of templated.

## 2. Time‑aware features

The current 74‑dim summary collapses every feature to mean+std over a 5‑second window. Bearing wear and cavitation produce *non‑stationary* sounds — knocks, intermittent rattles, slow modulation — which mean+std throws away. Two minimal upgrades:

- Add **delta‑MFCC** and **delta‑delta‑MFCC** (each is another 20 dims of mean+std → +80 features). Very cheap; usually +5–10 PR‑AUC points on this kind of dataset.
- Replace the summary altogether with a small CNN over the log‑Mel spectrogram. ~500 k parameters fits in any browser; PyTorch + ONNX export keeps deployment simple.

## 3. Per‑machine fine‑tune

`pump3_id_04`'s ROC‑AUC sits at 0.55 — barely above chance. A 5‑minute calibration run on a healthy/abnormal sample from that specific machine would train a thin head on top of the shared 74‑dim features and make the model genuinely usable there.

## 4. Streaming inference

Today the app analyses fixed 5‑second clips. A factory deployment would prefer continuous monitoring. Use a sliding‑window feature extractor (e.g. 2‑second windows, 1‑second stride) and a small EMA smoother on the anomaly score. Live‑record tab is already wired for this — just swap the one‑shot `audio_input` for `webrtc_streamer` from `streamlit-webrtc`.

## 5. Multi‑machine fleet view

Right now the app is single‑machine‑at‑a‑time. A fleet operator would want a dashboard:

- One row per `(pump, machine_id)`.
- Latest prediction, current risk band, time since last Critical alarm, last maintenance action.
- Sparkline of anomaly scores over the last 24 h.

This is mostly a UI change — the inference and retrieval pieces are already pluggable.

## 6. Better LLM grounding

The Gemini prompt currently passes retrieved reports as flat text. Two improvements:

- **Cite explicit report IDs** in the prompt and require the model to quote them in its evidence line. Makes hallucinations easy to spot.
- **Tool‑call** the retrieval system: let the model issue follow‑up queries for "show me reports involving cavitation on this pump". Increases latency but produces much sharper recommendations.

## 7. Equipment beyond pumps

The whole pipeline — features, scaler, classifier, anomaly model, retrieval, recommendation — is class‑agnostic. To extend to fans, valves, motors, conveyor bearings, or compressors:

1. Re‑train on the new equipment's labelled (or normal‑only) audio.
2. Drop the new artefacts into `models/` under new filenames.
3. Add an "equipment type" sidebar selector in the app that picks which model artefacts to load.

The training notebook is already written generically enough to support this.

## 8. Calibration UI

A "calibrate this machine" button in the app that:

1. Records 30 seconds of healthy audio in chunks.
2. Re‑calibrates the IsolationForest's percentile thresholds against that machine specifically.
3. Saves the new thresholds without touching the model itself.

This is the single most useful operator‑facing feature you could add — it turns the system from a benchmark demo into something a non‑ML engineer can deploy on a new pump.

## 9. CI for the artefacts

Add a GitHub Actions workflow that:

- Loads each `models/*` file with the pinned dependency set.
- Runs the existing smoke‑test on a sample WAV.
- Fails fast if a future PR breaks model loading.

Cheap insurance for a project that mixes serialised ML artefacts with a Python codebase.
