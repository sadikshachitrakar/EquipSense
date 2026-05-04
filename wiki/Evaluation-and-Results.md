# Evaluation and Results

All numbers below come from the held‑out test split produced by the training notebook. Raw artefacts live in `outputs/metrics/` and `outputs/plots/`.

## Test split summary (anomaly evaluation)

| Quantity | Value |
|---|---|
| Total samples | 3,067 |
| Normal (ground truth) | 2,713 (88.5%) |
| Abnormal (ground truth) | 354 (11.5%) |

Class imbalance is intentional — it mirrors real industrial settings, where most clips of a running pump are healthy. It is also why **PR‑AUC** is the more honest metric than ROC‑AUC.

## Supervised classifier (Random Forest)

`outputs/metrics/supervised_baseline_metrics.json`:

| Metric | Value |
|---|---|
| Accuracy at θ=0.50 | **0.895** |
| ROC‑AUC | **0.821** |
| PR‑AUC | **0.616** |

Reading these:

- 89.5% accuracy looks impressive but is partly a function of the 88% prior — a "predict Normal" baseline already scores ~88%.
- ROC‑AUC at 0.82 is comfortably above the 0.5 chance line and shows the model has genuine signal.
- PR‑AUC at 0.62 is the meaningful one: the model is much better than the 0.115 prior‑equal baseline at ranking the abnormal class above the normal class.

## Anomaly detector (IsolationForest)

`outputs/metrics/anomaly_metrics.json`:

| Metric | Value |
|---|---|
| ROC‑AUC | **0.638** |
| PR‑AUC | **0.176** |
| Risk band counts | Normal **2,655** · Warning **309** · Critical **103** |

The anomaly detector is intentionally weaker than the supervised model — it never sees abnormal data during training. The **risk band distribution** is a more useful artefact than the AUCs because it shows how many clips end up in each operator action queue.

### Calibrated thresholds

The thresholds are **percentiles of the anomaly score** (`= -decision_function`):

| Threshold | Percentile | Value |
|---|---|---|
| Warning  | 90.0  | −0.0209 |
| Critical | 97.5  | +0.0067 |

This calibration is *unsupervised* — it uses only the score distribution on training‑normal data, so it generalises to new machines without abnormal labels.

## Per‑pump performance

`outputs/metrics/per_pump_metrics.csv`:

| Pump | n samples | ROC‑AUC | PR‑AUC | Normal | Abnormal |
|---|---|---|---|---|---|
| `pump1` | 1,149 | 0.729 | 0.250 | 1,006 | 143 |
| `pump3` | 1,918 | 0.576 | 0.146 | 1,707 | 211 |

`pump3` is harder than `pump1`. This usually traces to:

- Higher background SNR variance across `id_02` and `id_04`.
- Subtler abnormal modes that move energy in narrower frequency bands than the 74‑dim summary captures.

## Per‑machine performance

`outputs/metrics/per_machine_metrics.csv`:

| Machine | n samples | ROC‑AUC | PR‑AUC |
|---|---|---|---|
| `pump1_id_00` | 1,149 | 0.729 | 0.250 |
| `pump3_id_02` | 1,116 | 0.601 | 0.133 |
| `pump3_id_04` |   802 | 0.545 | 0.165 |

If you can only afford to retrain on one machine first, retrain `pump3_id_04` — its near‑chance ROC‑AUC suggests current features are not capturing whatever distinguishes its abnormal mode.

## Plots

`outputs/plots/` contains:

- `roc_curve.png` — ROC for the anomaly detector.
- `pr_curve.png` — Precision/Recall (the more honest curve under imbalance).
- `score_distribution.png` — anomaly score histograms for normal vs abnormal, with the Warning/Critical thresholds overlaid.

Read the score distribution plot first when the AUC numbers feel ambiguous — it shows how separable the classes actually are and where the thresholds fall.

## Reproducing on the labelled dataset folder

The **Dataset** tab inside the web app gives you accuracy / precision / recall / F1 / a confusion matrix on whatever clips live under `dataset/`. That's the most defensible number to quote at a capstone presentation, because the artefacts shipped in the repo can be re‑evaluated end‑to‑end without re‑running the notebook.

## Honest limitations

- The supervised model's accuracy is partly inflated by class prior; always cite PR‑AUC alongside.
- Both models only see a 5‑second window summarised by mean+std — they cannot model time‑evolving patterns (slow degradation, intermittent knocking).
- The dataset is a public benchmark; transfer to a specific deployed pump will require re‑calibration of thresholds and probably a small per‑machine fine‑tune.
