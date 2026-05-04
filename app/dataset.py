"""Discovery of labeled audio clips for ground-truth evaluation.

Supported folder layouts (auto-detected):
    dataset/<machine_id>/<label>/*.wav                 # e.g. dataset/id_00/normal/x.wav
    dataset/<pump>/<machine_id>/<label>/*.wav          # e.g. dataset/pump1/id_00/normal/x.wav
where <label> is "normal" or "abnormal".
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

VALID_LABELS = {"normal", "abnormal"}


def discover_clips(root: Path) -> pd.DataFrame:
    """Return a dataframe of all labeled WAVs under `root`.

    Columns: pump, machine_id, label, file, path, size_bytes
    """
    if not root.exists():
        return pd.DataFrame(columns=["pump", "machine_id", "label", "file", "path", "size_bytes"])

    rows: List[dict] = []
    for wav in sorted(root.rglob("*.wav")):
        rel = wav.relative_to(root).parts
        # Layout A: <machine_id>/<label>/file.wav
        # Layout B: <pump>/<machine_id>/<label>/file.wav
        if len(rel) == 3 and rel[1].lower() in VALID_LABELS:
            machine_id, label, fname = rel
            pump = ""
        elif len(rel) == 4 and rel[2].lower() in VALID_LABELS:
            pump, machine_id, label, fname = rel
        else:
            continue
        rows.append({
            "pump": pump,
            "machine_id": machine_id,
            "label": label.lower(),
            "file": fname,
            "path": str(wav),
            "size_bytes": wav.stat().st_size,
        })
    return pd.DataFrame(rows)


def confusion_counts(y_true: List[str], y_pred: List[str]) -> dict:
    """Return TP/FP/TN/FN treating 'abnormal' as the positive class."""
    tp = fp = tn = fn = 0
    for t, p in zip(y_true, y_pred):
        t_pos = t.lower() == "abnormal"
        p_pos = p.lower() == "abnormal"
        if t_pos and p_pos:
            tp += 1
        elif t_pos and not p_pos:
            fn += 1
        elif (not t_pos) and p_pos:
            fp += 1
        else:
            tn += 1
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def metrics_from_counts(c: dict) -> dict:
    tp, fp, tn, fn = c["TP"], c["FP"], c["TN"], c["FN"]
    n = tp + fp + tn + fn
    acc = (tp + tn) / n if n else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "n": n,
        "accuracy": acc,
        "precision_abnormal": precision,
        "recall_abnormal": recall,
        "f1_abnormal": f1,
        "specificity_normal": specificity,
    }
