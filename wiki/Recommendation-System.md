# Recommendation System

The recommendation step turns *(prediction, risk, retrieved history)* into a short, structured suggestion a technician can act on. It has two interchangeable backends — Google Gemini for natural‑language depth and a deterministic rule‑based path for offline / no‑LLM operation.

The whole module is `app/recommendation.py`.

## Output contract

Both backends produce text in the same five‑line shape so the UI is identical:

```
1. Most likely issue: ...
2. Evidence from history: ...
3. Recommended fix: ...
4. First inspection step: ...
5. Urgency: Low | Medium | High
```

A consistent shape matters: the screen always shows the same labels, and downstream tooling (e.g. exporting to a work order) can parse it.

## LLM backend — Google Gemini

```python
genai.configure(api_key=...)
model = genai.GenerativeModel("gemini-2.5-flash")
text  = model.generate_content(prompt).text
```

**Prompt** (`recommendation.build_prompt`) gives the model:

- Role framing ("industrial predictive‑maintenance assistant").
- Machine identity (pump group, machine ID).
- Model output (mode, prediction, risk band, score, confidence).
- The retrieved history block (top‑k reports formatted by `format_history`).
- The exact five‑line response template.

Why those slots, in that order:

| Slot | Why it's there |
|---|---|
| Role + machine | Forces task framing instead of a generic answer. |
| Model output | The LLM doesn't re‑derive Normal/Abnormal — it explains *why* and what to do. |
| History block | Grounds the recommendation in real prior incidents on the same machine. |
| Five‑line template | Makes the output parseable and predictable. |

Gemini is enabled per‑session via the sidebar toggle and an API key (or `GOOGLE_API_KEY` env var). The call is wrapped in `try/except` — any failure (rate limit, network, invalid key) silently falls back to the rule path and surfaces the cause to the user as a warning.

## Rule‑based fallback

`recommendation.fallback(retrieved, risk, prediction)` returns deterministic text.

| Branch | Behaviour |
|---|---|
| `prediction == "Normal"` | Static "no action required, continue routine PM" message at Low urgency. |
| Abnormal **and** `retrieved` is empty | Generic checklist (bearings, impeller, mounting, seals, inlet) at Medium / High urgency depending on risk band. |
| Abnormal **and** `retrieved` non‑empty | Pull `issue_type`, `technician_notes`, `repair_action`, and `severity` from the **top‑1** retrieved row. |

The fallback is good enough that a deployer who can't or won't enable an LLM still gets a sensible recommendation, with the same response shape.

## Why have a fallback at all?

- **Air‑gapped sites** — many industrial floors do not allow outbound API calls.
- **Cost discipline** — recommendations on every clip would otherwise be a per‑inference LLM bill.
- **Reliability** — LLMs fail in non‑deterministic ways (rate limits, content filtering, transient errors); the system stays usable when they do.

## Switching backends or models

The Gemini model name is configurable via the `model_name` argument of `recommendation.call_gemini`. Swapping for OpenAI / Anthropic only requires:

1. Replace the `genai` block with the new SDK call.
2. Keep the prompt template — it's deliberately model‑agnostic.

The rest of the app is untouched.
