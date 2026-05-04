"""TF-IDF retrieval over historical maintenance reports."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


REPORT_TEXT_TEMPLATE = (
    "Issue type: {issue_type}. "
    "Technician notes: {technician_notes}. "
    "Repair action: {repair_action}. "
    "Severity: {severity}."
)


def _ensure_report_text(df: pd.DataFrame) -> pd.DataFrame:
    if "report_text" in df.columns and df["report_text"].notna().all():
        return df
    df = df.copy()
    df["report_text"] = df.apply(
        lambda r: REPORT_TEXT_TEMPLATE.format(
            issue_type=r.get("issue_type", ""),
            technician_notes=r.get("technician_notes", ""),
            repair_action=r.get("repair_action", ""),
            severity=r.get("severity", ""),
        ),
        axis=1,
    )
    return df


def load_reports(path: Path) -> Tuple[pd.DataFrame, Optional[TfidfVectorizer], object]:
    if not path.exists():
        return pd.DataFrame(), None, None
    df = pd.read_csv(path)
    if df.empty:
        return df, None, None
    df = _ensure_report_text(df)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(df["report_text"])
    return df, vectorizer, matrix


def retrieve(
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    matrix,
    query: str,
    pump: Optional[str] = None,
    machine_id: Optional[str] = None,
    top_k: int = 5,
) -> pd.DataFrame:
    if df.empty or vectorizer is None:
        return pd.DataFrame()

    candidate_idx = df.index.tolist()
    if pump and "pump" in df.columns:
        narrowed = df.index[df["pump"].astype(str) == str(pump)].tolist()
        if narrowed:
            candidate_idx = narrowed
    if machine_id and "machine_id" in df.columns:
        narrowed = [i for i in candidate_idx
                    if str(df.at[i, "machine_id"]) == str(machine_id)]
        if narrowed:
            candidate_idx = narrowed

    qv = vectorizer.transform([query])
    sims = cosine_similarity(qv, matrix[candidate_idx]).flatten()
    out = df.loc[candidate_idx].copy()
    out["similarity"] = sims
    return out.sort_values("similarity", ascending=False).head(top_k)
