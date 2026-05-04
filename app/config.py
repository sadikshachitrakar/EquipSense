"""Centralised paths and constants for the pump maintenance web app."""
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
OUTPUTS_DIR = ROOT_DIR / "outputs"
UPLOAD_DIR = ROOT_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

SUPERVISED_MODEL = MODELS_DIR / "pump_audio_classifier_groupaware.pkl"
SUPERVISED_SCALER = MODELS_DIR / "pump_audio_scaler_groupaware.pkl"

ANOMALY_MODEL = MODELS_DIR / "pump_audio_anomaly_model.joblib"
ANOMALY_SCALER = MODELS_DIR / "audio_scaler_anomaly.joblib"
ANOMALY_THRESHOLDS = MODELS_DIR / "pump_thresholds_anomaly.joblib"
ANOMALY_THRESHOLDS_JSON = MODELS_DIR / "anomaly_thresholds.json"

REPORTS_CSV = REPORTS_DIR / "synthetic_maintenance_reports.csv"

DATASET_DIR = ROOT_DIR / "dataset"

SAMPLE_RATE = 16000
CLIP_DURATION_SEC = 5
N_MFCC = 20
N_FEATURES = 74

DEFAULT_SUPERVISED_THRESHOLD = 0.50

RISK_BANDS_SUPERVISED = [(0.30, "Normal"), (0.60, "Warning"), (1.01, "Critical")]
