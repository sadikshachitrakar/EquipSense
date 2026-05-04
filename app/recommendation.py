"""Maintenance recommendation: LLM (Gemini) with deterministic fallback."""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd

try:
    import google.generativeai as genai
except Exception:
    genai = None


def format_history(df: pd.DataFrame) -> str:
    if df.empty:
        return "No maintenance history available for this machine."
    chunks = []
    for _, r in df.iterrows():
        chunks.append(
            f"- Report {r.get('report_id', 'N/A')} ({r.get('date', 'N/A')}): "
            f"{r.get('issue_type', 'N/A')} | severity={r.get('severity', 'N/A')} | "
            f"notes: {r.get('technician_notes', 'N/A')} | "
            f"action: {r.get('repair_action', 'N/A')}"
        )
    return "\n".join(chunks)


def build_prompt(result: Dict[str, Any], history: str, pump: str, machine_id: str) -> str:
    return f"""You are an industrial predictive-maintenance assistant for pump equipment.

A pump has just been analysed acoustically.

Machine
  Pump group: {pump}
  Machine ID: {machine_id}

Model output
  Mode: {result['mode']}
  Prediction: {result['prediction']}
  Risk band: {result['risk']}
  Score: {result['score']}
  Confidence: {result.get('confidence')}

Recent maintenance history
{history}

Respond in this exact format:

1. Most likely issue:
2. Evidence from history:
3. Recommended fix:
4. First inspection step:
5. Urgency (Low / Medium / High):

Keep it concise and actionable for a field technician."""


def call_gemini(prompt: str, api_key: str, model_name: str = "gemini-2.5-flash") -> str:
    if genai is None:
        raise RuntimeError("google-generativeai is not installed.")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)
    return model.generate_content(prompt).text


def fallback(retrieved: pd.DataFrame, risk: str, prediction: str) -> str:
    if prediction == "Normal":
        return (
            "1. Most likely issue: None detected\n"
            "2. Evidence from history: Acoustic profile matches normal operation.\n"
            "3. Recommended fix: No corrective action required.\n"
            "4. First inspection step: Continue routine preventive checks.\n"
            "5. Urgency: Low"
        )
    if retrieved.empty:
        return (
            "1. Most likely issue: Unknown — no similar history\n"
            "2. Evidence from history: None\n"
            "3. Recommended fix: General inspection of bearings, impeller, "
            "mounting, seals, and inlet line.\n"
            "4. First inspection step: Listen for grinding/knocking and check "
            "for visible damage or leaks.\n"
            f"5. Urgency: {'High' if risk == 'Critical' else 'Medium'}"
        )
    top = retrieved.iloc[0]
    return (
        f"1. Most likely issue: {top.get('issue_type', 'Unknown')}\n"
        f"2. Evidence from history: Similar past report ({top.get('report_id','N/A')}) — "
        f"{top.get('technician_notes', 'N/A')}\n"
        f"3. Recommended fix: {top.get('repair_action', 'Inspect affected components.')}\n"
        f"4. First inspection step: Check the component named in the issue type above.\n"
        f"5. Urgency: {top.get('severity', 'Medium')}"
    )
