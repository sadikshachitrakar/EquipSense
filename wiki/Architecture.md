# Architecture

## High‑level data flow

```
                              ┌────────────────────────┐
  WAV  ─►  Feature extractor ─►  Scaler (StandardScaler) ─►  Model
  16k          (74 dims)        └────────────────────────┘    │
   ▲                                                          ▼
   │                                            Supervised: P(abnormal)
   │                                            Anomaly:    score
   │                                                          │
   │                                                          ▼
   │                                                   Risk band
   │                                              (Normal/Warning/Critical)
   │                                                          │
   └────────── Pump + machine_id ──┐                          ▼
                                   │            ┌─────────────────────┐
                          Reports CSV ─► TF‑IDF │  Top‑k similar past │
                                                │  maintenance reports│
                                                └─────────────────────┘
                                                          │
                                                          ▼
                                                ┌────────────────────┐
                                                │ Recommendation     │
                                                │  Gemini (optional) │
                                                │  Rule fallback     │
                                                └────────────────────┘
```

Every entry tab in the UI (Upload, Dataset, Live Record, Batch) flows through the same `_analyse_clip()` helper in `app/app.py`, which is the single point that touches all four boxes above.

## Module layout

```
app/
├── app.py             # Streamlit UI + tab routing + session state
├── config.py          # paths and constants (sample rate, n_features, file names)
├── features.py        # extract_features() – 74-dim audio vector
├── inference.py       # load_supervised(), load_anomaly(), predict_*()
├── retrieval.py       # TF-IDF index + cosine retrieval over reports
├── recommendation.py  # Gemini call + deterministic fallback
├── visualization.py   # waveform + log-Mel spectrogram
└── dataset.py         # discover labelled clips for ground-truth eval
```

| Concern | File | Why it lives here |
|---|---|---|
| Where files are on disk | `config.py` | Single source of truth so paths only change in one place. |
| Audio → vector | `features.py` | Must mirror the notebook *exactly*; isolating it prevents drift. |
| Vector → prediction | `inference.py` | Caches loaded models behind `st.cache_resource`. |
| Reports → top‑k | `retrieval.py` | TF‑IDF is rebuilt at startup from the CSV so matrix and dataframe rows can never diverge. |
| Prediction + history → text | `recommendation.py` | LLM call is fully replaceable by the rule‑based fallback. |
| WAV → plots | `visualization.py` | Shared by every tab that displays a clip. |
| Folder of labelled clips | `dataset.py` | Discovery + confusion‑matrix metrics for the Dataset tab. |

## Tabs and shared state

```
┌──────── sidebar ─────────┐    ┌────────── tabs ──────────┐
│ Mode (Supervised/Anom.)  │    │ 📁 Upload                │
│ Threshold slider         │    │ 📂 Dataset               │
│ Pump / Machine selectors │ ─► │ 🎙️ Live record          │
│ Top‑k slider             │    │ 📦 Batch                 │
│ Gemini toggle / API key  │    │ 📊 Session history       │
└──────────────────────────┘    │ ℹ️  About                │
                                └───────────────────────────┘
                                       │
                                       ▼
                          common_kwargs flow through
                          _analyse_clip(file_path, **kwargs)
                                       │
                                       ▼
                          _push_history()  ──►  st.session_state["history"]
```

Every analysis writes a row to `st.session_state["history"]`, which the **Session history** tab renders and lets you export.

## Caching strategy

- `st.cache_resource` for the **models** and **TF‑IDF index** — they're large, unhashable, and we want one shared in‑memory copy.
- `st.cache_data` for the **dataset folder scan** — a pure function of the directory.

A future change to a cached function clears its cache automatically, so re‑running the app always serves the right artifacts.

## Threading and concurrency

The Streamlit script is single‑threaded per session. Models are loaded once and reused across reruns; predictions are CPU‑bound but fast (a few hundred milliseconds per clip), so no batching infrastructure is required.
