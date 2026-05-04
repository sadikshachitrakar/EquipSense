"""Model loading and prediction (supervised + anomaly)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np

from . import config
from .features import extract_features


def _load_thresholds() -> Dict[str, float]:
    if config.ANOMALY_THRESHOLDS.exists():
        return joblib.load(config.ANOMALY_THRESHOLDS)
    if config.ANOMALY_THRESHOLDS_JSON.exists():
        with open(config.ANOMALY_THRESHOLDS_JSON) as f:
            return json.load(f)
    raise FileNotFoundError("No anomaly thresholds found in /models.")


def load_supervised() -> Tuple[Any, Any]:
    if not config.SUPERVISED_MODEL.exists() or not config.SUPERVISED_SCALER.exists():
        raise FileNotFoundError(
            "Supervised model or scaler missing. Expected:\n"
            f"  {config.SUPERVISED_MODEL}\n  {config.SUPERVISED_SCALER}"
        )
    return joblib.load(config.SUPERVISED_MODEL), joblib.load(config.SUPERVISED_SCALER)


def load_anomaly() -> Tuple[Any, Any, Dict[str, float]]:
    if not config.ANOMALY_MODEL.exists() or not config.ANOMALY_SCALER.exists():
        raise FileNotFoundError(
            "Anomaly model or scaler missing. Expected:\n"
            f"  {config.ANOMALY_MODEL}\n  {config.ANOMALY_SCALER}"
        )
    model = joblib.load(config.ANOMALY_MODEL)
    scaler = joblib.load(config.ANOMALY_SCALER)
    thresholds = _load_thresholds()
    return model, scaler, thresholds


def _supervised_risk(prob_abnormal: float) -> str:
    for upper, label in config.RISK_BANDS_SUPERVISED:
        if prob_abnormal < upper:
            return label
    return "Critical"


def predict_supervised(
    file_path: str | Path, model, scaler, threshold: float
) -> Dict[str, Any]:
    feats = extract_features(str(file_path)).reshape(1, -1)
    feats_scaled = scaler.transform(feats)
    prob_abnormal = float(model.predict_proba(feats_scaled)[0, 1])
    prediction = "Abnormal" if prob_abnormal >= threshold else "Normal"
    confidence = prob_abnormal if prediction == "Abnormal" else 1.0 - prob_abnormal
    return {
        "mode": "supervised",
        "prediction": prediction,
        "confidence": round(confidence, 3),
        "score": round(prob_abnormal, 4),
        "risk": _supervised_risk(prob_abnormal),
        "threshold": threshold,
    }


def _anomaly_score(model, x: np.ndarray) -> float:
    if hasattr(model, "decision_function"):
        return float(model.decision_function(x)[0])
    if hasattr(model, "score_samples"):
        return float(model.score_samples(x)[0])
    raise ValueError("Anomaly model exposes neither decision_function nor score_samples.")


def predict_anomaly(
    file_path: str | Path, model, scaler, thresholds: Dict[str, float]
) -> Dict[str, Any]:
    """For IsolationForest: more negative decision_function => more anomalous.

    Notebook calibrated thresholds at the 90th and 97.5th percentile of the
    *anomaly score* (which is `-decision_function`). Higher score => more
    anomalous, so we compare `score = -decision_function` against the
    persisted percentile thresholds.
    """
    feats = extract_features(str(file_path)).reshape(1, -1)
    feats_scaled = scaler.transform(feats)
    raw = _anomaly_score(model, feats_scaled)
    score = -raw  # convert so "higher = more anomalous"

    warn = float(thresholds["threshold_warning"])
    crit = float(thresholds["threshold_critical"])

    if score < warn:
        risk, prediction = "Normal", "Normal"
    elif score < crit:
        risk, prediction = "Warning", "Abnormal"
    else:
        risk, prediction = "Critical", "Abnormal"

    return {
        "mode": "anomaly",
        "prediction": prediction,
        "confidence": None,
        "score": round(score, 4),
        "raw_decision": round(raw, 4),
        "risk": risk,
        "threshold_warning": warn,
        "threshold_critical": crit,
    }
