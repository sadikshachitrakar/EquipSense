# SafeSight — Pump Predictive Maintenance

Welcome to the project wiki. SafeSight is a capstone project that turns a sound recording of an industrial pump into an actionable maintenance recommendation. It combines an audio classifier, an unsupervised anomaly detector, a TF‑IDF retrieval index over historical maintenance reports, and a Streamlit web app that ties everything together.

## Quick links

| Topic | Page |
|---|---|
| Why this project exists and what it does | [Project Overview](./Project-Overview.md) |
| End‑to‑end system diagram and module layout | [Architecture](./Architecture.md) |
| Audio dataset, features, and preprocessing | [Data Pipeline](./Data-Pipeline.md) |
| Supervised + anomaly model details and metrics | [Models](./Models.md) |
| The Streamlit app and its five tabs | [Web App](./Web-App.md) |
| Synthetic reports + TF‑IDF retrieval | [Maintenance Reports and Retrieval](./Maintenance-Reports-and-Retrieval.md) |
| Gemini LLM + rule‑based fallback | [Recommendation System](./Recommendation-System.md) |
| Install and run | [Setup and Installation](./Setup-and-Installation.md) |
| Step‑by‑step usage of each tab | [Usage Guide](./Usage-Guide.md) |
| Evaluation results and reading the metrics | [Evaluation and Results](./Evaluation-and-Results.md) |
| Common errors and fixes | [Troubleshooting](./Troubleshooting.md) |
| What we would build next | [Future Work](./Future-Work.md) |

## At a glance

- **Inputs**: a 5‑second `.wav` clip of a running pump (uploaded, recorded live in‑browser, batch, or pulled from the labelled `dataset/` folder).
- **Models**:
  - A supervised Random Forest classifier (Normal vs Abnormal) trained group‑aware on the MIMII pump dataset.
  - An unsupervised IsolationForest anomaly detector with percentile‑calibrated Warning/Critical thresholds.
- **Retrieval**: TF‑IDF cosine similarity over a synthetic maintenance‑report database, filtered by pump and machine.
- **Recommendation**: Google Gemini call with a deterministic rule‑based fallback that uses the most‑similar past report.
- **Interface**: Streamlit app with Upload / Dataset / Live Record / Batch / Session History / About tabs.

## Repository

`https://github.com/UNH-TCOE-ECECS/SafeSight`
