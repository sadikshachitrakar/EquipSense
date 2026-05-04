# Usage Guide

A short tour of each tab, in roughly the order you'd use them at a demo.

## Sidebar setup (do this once per session)

1. Pick **Inference mode**: *Supervised* if you have labelled abnormal clips for the machine; *Anomaly* otherwise.
2. (Supervised only) Set the **decision threshold** — start at 0.50, raise to reduce false alarms, lower to catch more failures.
3. Pick the **Pump group** and **Machine ID**. These drive the retrieval filter.
4. Set **Reports to retrieve** (top‑k) — 5 is a good default.
5. Toggle **Use Gemini for recommendation** if you have an API key.

## 📁 Upload — try a single clip

1. Drag a `.wav` file into the uploader.
2. Listen to it inline (the player appears automatically).
3. Watch the analysis run — it usually finishes in under a second.
4. Read the four metric cards: Prediction, Risk (coloured), Confidence/Score, Mode.
5. Skim **Similar past reports** for the top‑k retrieved rows.
6. Read the **Recommendation** block.
7. Inspect the waveform and log‑Mel spectrogram on the right — useful when the model is uncertain.

## 📂 Dataset — defend the model with ground truth

This is the tab to use when grading or demoing performance.

1. Confirm the KPI strip shows the expected counts (clips, normal, abnormal).
2. Filter by **machine** and / or **ground truth** label.
3. **Single‑clip view**: pick a clip, hit *Run inference*, and you'll see a big green ✓ *correct* or red ✗ *wrong* badge next to the prediction.
4. **Batch evaluation**: choose how many filtered clips to score (default 50) and click *Evaluate*. The output is:
   - Accuracy, Precision (abnormal), Recall (abnormal), F1.
   - A 2×2 confusion matrix with abnormal as the positive class.
   - The full per‑clip table.
   - A **Download results CSV** button.

This is the path that turns "the demo plays a sound and a number comes out" into "here's a confusion matrix on 200 held‑out clips, with the false positives and false negatives listed."

## 🎙️ Live record — capture from the browser microphone

1. Click the microphone icon. Allow microphone access if asked.
2. Record ~5 seconds of pump audio (closer is better; reduce HVAC and chatter).
3. Click *Stop*, then *Analyse recording*.
4. Result layout is identical to the Upload tab.

This tab requires Streamlit ≥ 1.31 and a browser that supports `MediaRecorder` (every modern browser does).

## 📦 Batch — score a folder of clips

1. Drag any number of `.wav` files (or use the file picker).
2. Click *Analyse N clip(s)*.
3. A progress bar shows file‑by‑file progress.
4. Final view is a table with file, prediction, risk, score, confidence, and the top retrieved issue per clip — exportable as CSV.

Use this when the user has unlabelled audio (e.g. monitoring a deployed pump for a week) and just wants risk triage.

## 📊 Session history — review what you ran

Every analysis (Upload / Dataset / Live / Batch) is appended here with a timestamp and the source label. Useful for:

- Re‑running through different thresholds and comparing.
- Exporting a session log to attach to a report.

## ℹ️ About — quick refresher

A static page that summarises the workflow. Handy for handing the laptop to someone who hasn't seen the project before.

## Tips that make demos go well

- Open the app, then open the Dataset tab first — counts visible in the KPI strip prove the system is wired to real data, not a placeholder.
- Run the **batch evaluation** on, say, 100 abnormal clips before live demoing the upload tab. It establishes credibility before any single‑clip outcome.
- For live mic, hold the laptop steady ~30 cm from the pump intake; mounting noise on the chassis hurts SNR more than distance does.
- If a single clip surprises you, hit the spectrogram — the human eye picks up bearing harmonics and cavitation crackle very fast.
