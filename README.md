# Pump Predictive Maintenance — Web App

A capstone project that turns a sound recording of an industrial pump into an
actionable maintenance recommendation. The training pipeline lives in
`pump_predictive_maintenance.ipynb`; this repo is the deployment layer around
the trained models.

## What it does

1. Captures pump audio (file upload, browser-mic live recording, or batch).
2. Extracts a 74-dim feature vector (MFCC, chroma, spectral, ZCR, RMS — mean+std).
3. Runs **either**:
   - a supervised Random Forest classifier (Normal vs Abnormal with tunable threshold), **or**
   - an unsupervised IsolationForest anomaly detector with percentile-calibrated thresholds.
4. Retrieves the most similar past maintenance reports via TF-IDF cosine similarity.
5. Generates a technician-ready recommendation — rule-based by default, or via
   Google Gemini if you supply an API key.

## Folder structure

```
pump_maintenance_web_app/
├── app/
│   ├── app.py                # Streamlit UI (Upload / Live / Batch / History / About)
│   ├── config.py             # paths + constants
│   ├── features.py           # 74-dim audio feature extractor
│   ├── inference.py          # supervised + anomaly prediction
│   ├── retrieval.py          # TF-IDF retrieval over reports
│   ├── recommendation.py     # Gemini call + deterministic fallback
│   └── visualization.py      # waveform + log-Mel spectrogram
├── scripts/
│   └── generate_reports.py   # regenerates synthetic_maintenance_reports.csv
├── models/                   # trained artifacts produced by the notebook
│   ├── pump_audio_classifier_groupaware.pkl
│   ├── pump_audio_scaler_groupaware.pkl
│   ├── pump_audio_anomaly_model.joblib
│   ├── audio_scaler_anomaly.joblib
│   ├── pump_thresholds_anomaly.joblib
│   └── anomaly_thresholds.json
├── reports/
│   └── synthetic_maintenance_reports.csv
├── outputs/                  # metrics + plots from training
├── pump_predictive_maintenance.ipynb
├── requirements.txt
└── README.md
```

## Quickstart

```bash
# 1. (optional but recommended) create a virtualenv
python -m venv .venv && source .venv/bin/activate

# 2. install pinned deps
pip install -r requirements.txt

# 3. (optional) regenerate the maintenance reports DB
python scripts/generate_reports.py

# 4. launch the app
streamlit run app/app.py
```

The app expects the trained model files in `models/` (the names listed above).
They are produced by running `pump_predictive_maintenance.ipynb`.

### Live microphone recording

Live recording uses Streamlit's built-in `st.audio_input` (no extra deps). It
requires Streamlit ≥ 1.31 and a browser that allows microphone access.

### Using Gemini

Toggle **Use Gemini for recommendation** in the sidebar and paste an API key,
or set the `GOOGLE_API_KEY` environment variable before launching the app. If
the call fails for any reason the app falls back to the rule-based recommender
based on the most-similar retrieved report.

## Inference modes — when to use which

| | Supervised | Anomaly |
|---|---|---|
| Training data needed | Labelled normal + abnormal | Normal-only |
| Output | P(abnormal) ∈ [0, 1] | Anomaly score (higher = more anomalous) |
| Threshold | Tunable in sidebar (default 0.50) | Percentile-calibrated (warn=p90, crit=p97.5) |
| Best when | You have labels for the specific machine | New machine with only healthy recordings |

## Notes for graders / reviewers

- Feature extraction in `app/features.py` is the *single source of truth* and
  exactly mirrors the notebook layout (74 dims). Changing it requires
  retraining; the loader will refuse vectors of the wrong length.
- The TF-IDF index is rebuilt at app startup from `reports/*.csv` so the matrix
  and dataframe row counts always agree (avoids a class of subtle bugs where
  the precomputed vectors and shipped CSV drifted apart).
- Pinned `numpy<2.0` and `scikit-learn<1.6` so existing `joblib` artefacts load
  cleanly; loosen these only if you retrain.
