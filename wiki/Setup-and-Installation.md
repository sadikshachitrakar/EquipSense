# Setup and Installation

## Requirements

- Python 3.10 – 3.13
- macOS, Linux, or WSL (Windows native works but the live‑mic browser permissions can be flakier).
- A modern browser (Chrome, Edge, Firefox, Safari) for live microphone capture.

## 1. Clone

```bash
git clone https://github.com/UNH-TCOE-ECECS/SafeSight.git
cd SafeSight
```

## 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

The pinned versions are deliberately conservative — `numpy<2.0` and `scikit-learn<1.6` are required so the existing `joblib` artefacts in `models/` deserialise cleanly. If you retrain from the notebook, you can loosen them.

## 4. (Optional) Regenerate the maintenance reports

```bash
python scripts/generate_reports.py
```

This rewrites `reports/synthetic_maintenance_reports.csv` with 30 reports (10 per machine). You can override:

```bash
python scripts/generate_reports.py --reports-per-machine 12 --seed 7
```

## 5. (Optional) Configure Gemini

To use the LLM recommendation:

```bash
export GOOGLE_API_KEY="your-api-key"
```

Or paste the key into the sidebar at runtime. Without it, the rule‑based fallback handles everything.

## 6. Launch

```bash
streamlit run app/app.py
```

Open `http://localhost:8501`. The app will:

- Load both the supervised classifier and the IsolationForest at startup.
- Build the TF‑IDF index from the reports CSV.
- Scan `dataset/` if present for labelled clips.

## Verifying the install

A quick smoke test that doesn't need the UI:

```bash
python - <<'PY'
import sys; sys.path.insert(0, '.')
from app import inference, retrieval, config
print("Supervised:", type(inference.load_supervised()[0]).__name__)
print("Anomaly:", type(inference.load_anomaly()[0]).__name__)
df, vec, mat = retrieval.load_reports(config.REPORTS_CSV)
print(f"Reports: {len(df)} rows, TF-IDF matrix: {mat.shape}")
PY
```

Expected output:

```
Supervised: RandomForestClassifier
Anomaly: IsolationForest
Reports: 30 rows, TF-IDF matrix: (30, 191)
```

## File checklist

The app expects these files in `models/`:

```
pump_audio_classifier_groupaware.pkl
pump_audio_scaler_groupaware.pkl
pump_audio_anomaly_model.joblib
audio_scaler_anomaly.joblib
pump_thresholds_anomaly.joblib
anomaly_thresholds.json   (twin of the above; either is enough)
```

If any of the supervised artefacts are missing, the Supervised tab errors but the Anomaly tab still works (and vice versa).

## Common gotchas

- **`numpy.dtype size mismatch` on model load** — you have NumPy 2.x. Reinstall: `pip install "numpy<2.0"`.
- **Browser blocks microphone** — live recording needs an explicit permission grant on first use; for non‑`localhost` deployments you also need HTTPS.
- **Empty Dataset tab** — the folder layout must be `dataset/<machine_id>/<normal|abnormal>/*.wav` or `dataset/<pump>/<machine_id>/<normal|abnormal>/*.wav`.
