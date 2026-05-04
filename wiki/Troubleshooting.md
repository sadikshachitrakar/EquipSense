# Troubleshooting

Concrete fixes for the failure modes we have actually seen.

## Install / dependency errors

### `ValueError: numpy.dtype size changed` when loading a model
You have NumPy 2.x; the saved artefacts were written under NumPy 1.x.
```bash
pip install "numpy<2.0"
```

### `ImportError: cannot import name 'X' from 'sklearn.Y'`
You have scikit‑learn 1.6+. Pin to the supported range:
```bash
pip install "scikit-learn>=1.3,<1.6"
```

### `FileNotFoundError: ... pump_audio_classifier_groupaware.pkl`
The model artefacts didn't ship with the clone. Re‑run the training notebook (`pump_predictive_maintenance.ipynb`) and copy its `models/` outputs into this repo's `models/` folder. The exact filenames the app expects are listed in [Setup and Installation](./Setup-and-Installation.md#file-checklist).

## App startup

### `Empty pump dropdown` / `No machines listed`
`reports/synthetic_maintenance_reports.csv` is missing or empty. Regenerate it:
```bash
python scripts/generate_reports.py
```

### `Live record` tab shows a "Streamlit ≥ 1.31 required" warning
Upgrade Streamlit:
```bash
pip install -U "streamlit>=1.31"
```

## Inference errors

### `Feature length mismatch: got N, expected 74`
The audio file is too short to compute one of the feature blocks. Use clips of at least ~1 second; the extractor expects librosa to return non‑empty matrices for MFCC, chroma, and spectral features.

### `ValueError: X has N features, but StandardScaler is expecting 74 features`
You changed `app/features.py` without retraining the scaler. Either revert the change or retrain by re‑running the notebook so a new scaler with the new feature count is saved.

### Anomaly mode marks every clip as Critical (or every clip as Normal)
Check the sign of the anomaly comparison in `app/inference.py::predict_anomaly`. The thresholds were calibrated on `score = -decision_function`, so if you swap the sign you invert all bands. The shipped code is correct — only relevant if you have edited it.

## Live microphone

### Browser doesn't show the mic button
- You're on a Streamlit < 1.31 — upgrade.
- Browser blocked mic access. Click the lock icon in the address bar → Site settings → allow Microphone.
- For non‑`localhost` deployments, browsers require **HTTPS** to expose `getUserMedia`.

### Recordings sound silent / clipped
- macOS sometimes routes the wrong input device. Open *System Settings → Sound → Input* and pick the correct mic before reloading the page.
- The clip is automatically truncated to 5 seconds. Anything beyond that is ignored by the feature extractor.

## Dataset tab

### "No labelled clips found"
The folder layout is wrong. The supported layouts are:
```
dataset/<machine_id>/<normal|abnormal>/*.wav
dataset/<pump>/<machine_id>/<normal|abnormal>/*.wav
```
Subfolder names must be lowercase `normal` or `abnormal`.

### Batch evaluation hangs on a clip
Look at the per‑clip status text just under the progress bar — it shows the file name. If a single clip is bad (corrupt header, 0‑byte WAV), open it with `soundfile.read()` from a Python REPL to confirm; the eval loop catches the exception and moves on, but the file shows up with `prediction == "error"` in the results table.

## Recommendation

### `LLM call failed: ... PERMISSION_DENIED`
The Gemini API key is invalid, missing, or doesn't have access to `gemini-2.5-flash`. Either fix the key, switch the model in `recommendation.call_gemini`, or untoggle Gemini and use the rule‑based fallback.

### Recommendation seems to ignore the retrieved history
The most common cause is that retrieval returned no rows for the selected `(pump, machine_id)`. Check the **Similar past reports** table — if it's empty, your `reports/synthetic_maintenance_reports.csv` doesn't contain that machine. Either select a different machine or extend the CSV.

## Git / GitHub

### "I lost my files after `git reset --hard`"
Almost always recoverable for ~90 days. From the affected repo:
```bash
git reflog                     # find the SHA of the lost commit
git fsck --lost-found          # find dangling commits
git branch backup-now HEAD     # safety branch first
git reset --hard <good-sha>    # restore
```
Then `git push --force-with-lease origin <branch>` to update the remote (only if you're certain). See the in‑repo session notes in this wiki's history for an example walk‑through.

### `Updates were rejected because the tip of your current branch is behind`
You diverged from the remote. If your local copy is the canonical one (e.g. you recovered it from a reflog):
```bash
git push --force-with-lease origin main
```
Use `--force-with-lease` over `--force` so the push is rejected if anyone else pushed in the meantime.
