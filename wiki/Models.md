# Models

The project ships **two** trained models that target complementary deployment scenarios. Both are loaded by `app/inference.py` and exposed via the **Inference mode** sidebar radio.

## 1. Supervised classifier — Random Forest

**File**: `models/pump_audio_classifier_groupaware.pkl`
**Scaler**: `models/pump_audio_scaler_groupaware.pkl`

- Algorithm: `sklearn.ensemble.RandomForestClassifier`
- Input: 74‑dim feature vector (see [Data Pipeline](./Data-Pipeline.md))
- Output: `predict_proba` → probability the clip is **abnormal**.

### Decision rule

```python
prob_abnormal = model.predict_proba(features_scaled)[0, 1]
prediction    = "Abnormal" if prob_abnormal >= threshold else "Normal"
```

The threshold is **tunable in the sidebar** (default 0.50). Lowering it favours recall (catching more failures); raising it favours precision (fewer false alarms).

### Risk band (purely UI, derived from `prob_abnormal`)

| `prob_abnormal` | Risk |
|---|---|
| < 0.30 | Normal |
| 0.30 – 0.59 | Warning |
| ≥ 0.60 | Critical |

### Held‑out metrics (`outputs/metrics/supervised_baseline_metrics.json`)

| Metric | Value |
|---|---|
| Accuracy at θ=0.50 | **0.895** |
| ROC‑AUC | **0.821** |
| PR‑AUC | **0.616** |

PR‑AUC is the more honest number on this task because the dataset is imbalanced (~88% normal). Treat the supervised model as a strong baseline that benefits from threshold tuning per machine.

## 2. Unsupervised anomaly detector — IsolationForest

**File**: `models/pump_audio_anomaly_model.joblib`
**Scaler**: `models/audio_scaler_anomaly.joblib`
**Thresholds**: `models/pump_thresholds_anomaly.joblib` (and a JSON twin in `anomaly_thresholds.json`)

- Algorithm: `sklearn.ensemble.IsolationForest`
- Trained on **normal clips only** — useful when no labelled abnormal data is available for a new machine.

### Decision rule

IsolationForest's `decision_function` returns higher values for "more normal" points. The notebook calibrated thresholds at the **90th** and **97.5th** percentile of the *anomaly score* (`= -decision_function`, so higher = more anomalous).

```python
raw   = model.decision_function(features_scaled)[0]
score = -raw                       # higher  ⇒ more anomalous
if   score < threshold_warning:  Normal,   Normal
elif score < threshold_critical: Warning,  Abnormal
else:                            Critical, Abnormal
```

Getting the sign right is what stops the system from inverting Normal and Critical. The sign flip and the threshold comparison live in `inference.predict_anomaly`.

### Calibrated thresholds shipped with the repo

| Threshold | Percentile | Value |
|---|---|---|
| Warning  | 90.0  | −0.0209 |
| Critical | 97.5  | +0.0067 |

Calibration method: `percentile`.

### Held‑out metrics (`outputs/metrics/anomaly_metrics.json`)

| Metric | Value |
|---|---|
| Test samples | 3,067 |
| Normal / Abnormal in GT | 2,713 / 354 |
| ROC‑AUC | **0.638** |
| PR‑AUC | **0.176** |
| Risk band counts | Normal 2,655 · Warning 309 · Critical 103 |

The anomaly model alone is weaker than the supervised one (its ROC‑AUC barely exceeds 0.5 on `pump3`), but it is the **only** option for a freshly commissioned machine where you have only healthy recordings.

## Per‑pump performance (`outputs/metrics/per_pump_metrics.csv`)

| Pump | n samples | ROC‑AUC | PR‑AUC |
|---|---|---|---|
| `pump1` | 1,149 | 0.729 | 0.250 |
| `pump3` | 1,918 | 0.576 | 0.146 |

The model generalises better to `pump1` than to `pump3` — common with MIMII because the two pump groups have very different background SNR.

## Choosing a mode at runtime

| Use the **Supervised** classifier when… | Use the **Anomaly** detector when… |
|---|---|
| You have labelled abnormal data for the target machine | You only have healthy recordings |
| You want to tune the operating point against a precision/recall trade‑off | You want a calibrated risk band out of the box |
| You're operating in steady state | You're commissioning a new machine or new operating regime |

The retrieval and recommendation stages downstream are identical regardless of mode.
