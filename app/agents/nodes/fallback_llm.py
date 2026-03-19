"""
fallback_llm.py — LangGraph fallback LLM node.

Runs when retrieval_evaluator_node signals that RAG context is weak or absent
(retrieval_failed=True).  The student gets an answer from the model's
parametric knowledge, but the system prompt instructs the model to be explicit
about any uncertainty so the student is not misled.

Differences from llm_node:
  1. System prompt addendum — appends a caveat that the model must flag
     uncertainty clearly rather than inventing confident-sounding answers.
  2. No context injection — there is nothing trustworthy to inject; the
     user_prompt is the raw question (same as llm_node's no-context branch).

Everything else is identical to llm_node:
  - Same _call_with_fallback model-priority strategy from llm.py
  - Same JSON response parsing and normalisation
  - Same output state shape (answer, confidence, keywords, model_used, tokens,
    latency_seconds) so chat.py requires zero changes.
"""

import re
import json
import time
import logging
from pydantic import BaseModel, ValidationError

from app.agents.state import AgentState
from app.config.settings import MODELS, LLM_TIMEOUT
from app.llm_adaptor import build_system_prompt
from app.agents.nodes.llm import _call_with_fallback   # reuse — avoids duplication

logger = logging.getLogger(__name__)

# Appended to the standard system prompt when retrieval has failed.
# Instructs the model to be transparent about uncertainty rather than
# generating plausible-sounding but ungrounded answers.
_UNCERTAINTY_ADDENDUM = (
    "\n\nIMPORTANT: You do not have access to verified source material for this "
    "question. Answer from your general knowledge, but if you are not fully "
    "certain about any part of your answer, say so clearly. "
    "Do not fabricate facts or present uncertain information as definitive."
)


class _StructuredResponse(BaseModel):
    answer: str
    confidence: str = "low"    # default low — we have no RAG grounding
    keywords: list = []


def fallback_llm_node(state: AgentState) -> dict:
    question      = state["question"]
    history       = state.get("history", [])
    student_class = state.get("student_class", "general")
    subject       = state.get("subject")
    start_time    = state.get("start_time", time.time())

    # ── System prompt: standard base + uncertainty caveat ─────────────────
    system_prompt = build_system_prompt(student_class) + _UNCERTAINTY_ADDENDUM
    if subject:
        system_prompt += (
            f"\n\nThe student is currently studying: **{subject}**. "
            "Focus your answer on this subject where relevant."
        )

    # ── User prompt: no context available ─────────────────────────────────
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": question})

    # ── Call Groq with model-priority fallback (same as llm_node) ─────────
    response, model_used = _call_with_fallback(messages)
    latency = round(time.time() - start_time, 3)
    raw_output = response.choices[0].message.content.strip()

    # ── Parse and normalise (mirrors llm_node exactly) ────────────────────
    try:
        parsed = json.loads(raw_output)

        if isinstance(parsed.get("answer"), dict):
            parsed["answer"] = " ".join(parsed["answer"].values())
        elif isinstance(parsed.get("answer"), list):
            parsed["answer"] = " ".join(str(x) for x in parsed["answer"])

        if isinstance(parsed.get("answer"), str):
            parsed["answer"] = re.sub(r'(?m)^\* ', '- ', parsed["answer"])

        raw_kw = parsed.get("keywords", [])
        parsed["keywords"] = (
            [str(k) for k in raw_kw if k] if isinstance(raw_kw, list) else []
        )

        # Force confidence to "low" when retrieval failed — the answer is
        # ungrounded regardless of what the model self-reports.
        parsed["confidence"] = "low"

        validated = _StructuredResponse(**parsed)

        logger.info(
            "Fallback LLM response OK: model=%s latency=%.2fs tokens=%d",
            model_used, latency, response.usage.total_tokens,
        )

        return {
            "answer":            validated.answer,
            "confidence":        validated.confidence,
            "keywords":          validated.keywords,
            "model_used":        model_used,
            "prompt_tokens":     response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens":      response.usage.total_tokens,
            "latency_seconds":   latency,
        }

    except (json.JSONDecodeError, ValidationError) as e:
        logger.error(
            "Fallback LLM parse error: model=%s error=%s raw=%r",
            model_used, e, raw_output[:200],
        )
        return {
            "answer":            raw_output,
            "confidence":        "low",
            "keywords":          [],
            "model_used":        model_used,
            "prompt_tokens":     getattr(response.usage, "prompt_tokens", 0),
            "completion_tokens": getattr(response.usage, "completion_tokens", 0),
            "total_tokens":      getattr(response.usage, "total_tokens", 0),
            "latency_seconds":   latency,
        }
