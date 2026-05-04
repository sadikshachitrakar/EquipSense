# Web App

The Streamlit app at `app/app.py` is the deployment layer. It reuses every saved model artifact verbatim and adds inputs (file, microphone, dataset, batch), retrieval, recommendation, and visualization.

## Sidebar configuration

| Control | Effect |
|---|---|
| **Inference mode** | Switches between Supervised and Anomaly. |
| **Supervised decision threshold** | Slider, 0.05 – 0.95. Only active in Supervised mode. |
| **Pump group** | Populated from `reports/synthetic_maintenance_reports.csv`. Used for retrieval filtering. |
| **Machine ID** | Cascaded from Pump group selection. |
| **Reports to retrieve** | Top‑k for the TF‑IDF retrieval. |
| **Use Gemini for recommendation** | Toggle. |
| **Gemini API key** | Read from `GOOGLE_API_KEY` env var by default; can be overridden in the textbox. |

## Tabs

### 📁 Upload
Drag a single `.wav` file. Plays the audio inline, runs the analysis, and renders prediction, recommendation, retrieved reports, and waveform + log‑Mel spectrogram.

### 📂 Dataset
Auto‑scans `dataset/` for labelled clips and supports two layouts:

```
dataset/<machine_id>/<normal|abnormal>/*.wav
dataset/<pump>/<machine_id>/<normal|abnormal>/*.wav
```

Provides:
- KPI strip (clip count, normal count, abnormal count).
- Filters by machine and ground‑truth label.
- **Single‑clip view** — shows the GT label, lets you run inference, and renders a coloured ✓/✗ correctness badge.
- **Batch evaluation** — runs N filtered clips, shows accuracy / precision / recall / F1, a confusion matrix (treating *abnormal* as positive), per‑clip results, and a CSV download.

This tab is the most useful one for a capstone demo because it lets you defend the model with real numbers on a held‑out, labelled set.

### 🎙️ Live record
Uses Streamlit's built‑in `st.audio_input` (≥ 1.31) to capture from the browser microphone. No extra dependency, no signed certificate required for `localhost`. Tap the mic, record ~5 seconds, click *Analyse*.

### 📦 Batch
Multi‑file upload. Runs every clip through the active mode and produces a downloadable CSV (file, prediction, risk, score, confidence, top retrieved issue).

### 📊 Session history
Every analysis writes a row to `st.session_state["history"]` with timestamp, source, pump, machine, mode, prediction, risk, score, and confidence. The tab renders the table, exports it as CSV, and offers a *Clear history* button.

### ℹ️ About
Static markdown summary used as a quick refresher during demos.

## Single‑result rendering

Whichever input tab is used, results converge on the same layout produced by `_render_analysis()`:

- Four metric cards: Prediction, Risk (coloured), Confidence or Anomaly score, Mode.
- Collapsible **Model details** with raw scores, thresholds, and calibration metadata.
- **Recommendation** code block (rule‑based or Gemini, indicated in the section title).
- **Similar past reports** dataframe (with cosine similarity).
- Right column: waveform + log‑Mel spectrogram.

## Code map (where to look for what)

| Behaviour | Function |
|---|---|
| Load supervised assets | `inference.load_supervised()` |
| Load anomaly assets | `inference.load_anomaly()` |
| Build TF‑IDF index | `retrieval.load_reports()` |
| Discover labelled clips | `dataset.discover_clips()` |
| Run a clip through the full pipeline | `app._analyse_clip()` |
| Push a row to session history | `app._push_history()` |
| Render the right‑column visualisation | `visualization.waveform_and_spectrogram()` |
| Format the recommendation prompt | `recommendation.build_prompt()` |
| Rule‑based fallback recommendation | `recommendation.fallback()` |

## Performance notes

- Models load **once** per process (`st.cache_resource`); subsequent analyses are pure CPU work.
- A typical clip takes 200–500 ms end‑to‑end (feature extraction is the dominant cost; librosa STFT is the bottleneck).
- The Batch and Dataset evaluation tabs run sequentially with a progress bar; they're CPU‑bound but not multi‑process — switching to a `concurrent.futures.ThreadPoolExecutor` would reclaim ~3× on a typical laptop if a future bottleneck appears.
