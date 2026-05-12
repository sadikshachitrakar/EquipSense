# EquipSense: Intelligent Predictive Maintenance Assistant for Industrial Equipment

EquipSense is an audio-based predictive maintenance system that analyzes pump sound recordings to detect abnormal machine behavior and provide actionable maintenance recommendations. The project combines machine learning, maintenance-history retrieval, and a Streamlit web application to support practical predictive maintenance workflows. The training pipeline lives in `pump_predictive_maintenance.ipynb`; this repository serves as the deployment layer around the trained models.

## What it does

1. Captures pump audio through file upload, browser-microphone live recording, or batch upload.
2. Extracts a 74-dimensional feature vector using MFCC, chroma, spectral features, zero-crossing rate, and RMS energy with mean and standard deviation statistics.
3. Runs either:
   - a supervised Random Forest classifier for Normal vs Abnormal prediction with a tunable threshold, or
   - an unsupervised IsolationForest anomaly detector with percentile-calibrated thresholds.
4. Retrieves the most similar past maintenance reports using TF-IDF cosine similarity.
5. Generates a technician-ready recommendation using rule-based logic by default, or Google Gemini if an API key is provided.

## Features

- Audio-based pump condition detection
- Supervised classification with Random Forest
- Anomaly detection with IsolationForest
- Maintenance report retrieval using TF-IDF and cosine similarity
- Recommendation generation with Gemini or rule-based fallback
- Interactive Streamlit web application

## Tech Stack

- Python
- Streamlit
- Librosa
- Scikit-learn
- Pandas
- NumPy
- Matplotlib

## Folder Structure

```text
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

## Setup Guide ⚙️

### Requirements

- Python 3.10 to 3.13
- Streamlit
- Librosa
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Modern web browser

### Clone the Repository

```bash
git clone https://github.com/UNH-TCOE-ECECS/SafeSight.git
cd SafeSight
```

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Virtual Environment

#### macOS / Linux

```bash
source .venv/bin/activate
```

#### Windows

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configure Gemini (Optional)

#### macOS / Linux

```bash
export GOOGLE_API_KEY="your-api-key"
```

#### Windows PowerShell

```powershell
$env:GOOGLE_API_KEY="your-api-key"
```

If Gemini is not configured, the app will still work using the rule-based fallback.

### Run the Application

```bash
streamlit run app/app.py
```

Open the app at:

```text
http://localhost:8501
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

The app expects the trained model files in `models/` with the names listed below. They are produced by running `pump_predictive_maintenance.ipynb`.

## Required Model Files

The `models/` folder should contain:

```text
pump_audio_classifier_groupaware.pkl
pump_audio_scaler_groupaware.pkl
pump_audio_anomaly_model.joblib
audio_scaler_anomaly.joblib
pump_thresholds_anomaly.joblib
anomaly_thresholds.json
```

## Required Reports File

The reports file should be located at:

```text
reports/synthetic_maintenance_reports.csv
```

## Live Microphone Recording

Live recording uses Streamlit’s built-in `st.audio_input` and does not require extra dependencies. It requires Streamlit version 1.31 or higher and a browser that allows microphone access.

## Using Gemini

Toggle **Use Gemini for recommendation** in the sidebar and paste an API key, or set the `GOOGLE_API_KEY` environment variable before launching the app. If the Gemini call fails for any reason, the app falls back to the rule-based recommender based on the most similar retrieved report.

## Inference Modes — When to Use Which

| | Supervised | Anomaly |
|---|---|---|
| Training data needed | Labelled normal + abnormal | Normal-only |
| Output | P(abnormal) ∈ [0, 1] | Anomaly score (higher = more anomalous) |
| Threshold | Tunable in sidebar (default 0.50) | Percentile-calibrated (warn = p90, crit = p97.5) |
| Best when | You have labels for the specific machine | New machine with only healthy recordings |

## Team

- Sadiksha Chitrakar
- Nischal Subedi
- Kalam Uddin