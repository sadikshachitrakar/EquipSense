# Data Pipeline

## Source dataset

[MIMII](https://zenodo.org/records/3384388) — Malfunctioning Industrial Machine Investigation and Inspection — provides 10‑second clips of pumps recorded with a circular array of microphones, with `normal` and `abnormal` subfolders per machine ID.

For this project we use three machine groups:

| Pump group | Machine ID | Train+test clips |
|---|---|---|
| `pump1` | `id_00` | 1,149 |
| `pump3` | `id_02` | 1,116 |
| `pump3` | `id_04` | 802 |

A subset is shipped in this repo under `dataset/id_00/{normal,abnormal}/*.wav` for the in‑app evaluation tab.

## Audio loading

```python
audio, sr = librosa.load(path, sr=16000, duration=5)   # 5 s × 16 kHz = 80 000 samples
```

Anything shorter than 5 s is loaded at its native length (librosa does not pad). Anything longer is truncated. The same parameters are used by both the training notebook and the web app — the constants live in `app/config.py`.

## Feature extraction

`app/features.py::extract_features()` produces a fixed 74‑dim vector. Layout (must mirror the notebook exactly):

| Block | Dims (rows in librosa) | Summarised as | Output dims |
|---|---|---|---|
| MFCC | 20 | mean, std | 40 |
| Chroma (STFT) | 12 | mean, std | 24 |
| Spectral centroid | 1 | mean, std | 2 |
| Spectral bandwidth | 1 | mean, std | 2 |
| Spectral rolloff | 1 | mean, std | 2 |
| Zero‑crossing rate | 1 | mean, std | 2 |
| RMS energy | 1 | mean, std | 2 |
| **Total** | | | **74** |

`extract_features` raises if the resulting vector is the wrong length — the loader will refuse to feed an out‑of‑shape array into the scaler, which is what stops a quiet feature‑drift bug from corrupting predictions.

## Why these features

- **MFCC (20)** captures the overall timbre of the pump — bearing wear and cavitation shift energy across the mel‑frequency bands in characteristic ways.
- **Chroma (12)** is included because some failure modes (cavitation, impeller imbalance) produce tonal periodic components.
- **Spectral centroid / bandwidth / rolloff** describe where the energy sits in the spectrum and how spread out it is.
- **ZCR** correlates with high‑frequency noise — useful for grinding/scraping bearing sounds.
- **RMS** is overall loudness; useful as a normalisation signal and as a coarse anomaly cue on its own.

Using `mean` and `std` collapses the time axis, which keeps the model very small (74 features) at the cost of throwing away temporal structure. This is a deliberate trade for an interpretable, fast capstone baseline.

## Scaling

`StandardScaler` is fit on the training split and saved alongside the model:

- `models/pump_audio_scaler_groupaware.pkl` — used by the supervised classifier.
- `models/audio_scaler_anomaly.joblib` — used by the IsolationForest.

Both expect 74 features. The web app verifies this on load.

## Train / test split

The notebook uses a **group‑aware** split: clips from the same `(pump, machine_id)` are not allowed to leak across train and test. This is critical because clips from the same machine are highly correlated; without it, accuracy numbers look much better than they really are.

## Synthetic maintenance reports

`scripts/generate_reports.py` reproduces the notebook's Step 11 logic:

- Six issue templates (Bearing wear, Cavitation, Impeller damage, Misalignment, Loose mounting, Seal leakage).
- For each `(pump, machine_id)` we sample 10 reports with random dates, downtime hours, and severities.
- The seed is configurable so the dataset is reproducible.

The CSV columns are: `report_id, pump, machine_id, date, issue_type, technician_notes, repair_action, downtime_hours, severity`.

The web app builds the TF‑IDF index from this CSV at startup, so the index always matches the rows the user sees.
