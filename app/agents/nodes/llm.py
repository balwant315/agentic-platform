"""
llm.py — LangGraph LLM node.

Responsibilities:
  1. Build the full prompt (system prompt + conversation history + context + question).
  2. Call Groq with model-priority fallback and per-attempt timeout protection.
  3. Parse and validate the structured JSON response.
  4. Return a partial state update containing the answer, metadata, and token counts.

Model fallback strategy (mirrors the original llm_adaptor.py behaviour):
  Each model in settings.MODELS is tried in order.  On timeout, rate-limit,
  or API error, the next model is attempted.  If all models are exhausted
  the last exception is re-raised so the API layer can return a 50x.

Response normalisation:
  The LLM is instructed to return JSON, but occasionally the structure is
  malformed (answer as dict/list, bullets using * instead of -, etc.).
  All known malformation patterns are corrected before Pydantic validation.
  On an unrecoverable parse error the raw text is surfaced with confidence=low.
"""

import re
import json
import time
import logging
from openai import RateLimitError, APIStatusError, APITimeoutError
from pydantic import BaseModel, ValidationError

from app.agents.state import AgentState
from app.config.settings import groq_client, MODELS, LLM_TIMEOUT
from app.llm_adaptor import build_system_prompt   # reuse the existing prompt builder

logger = logging.getLogger(__name__)


# ── Response schema ────────────────────────────────────────────────────────────

class StructuredResponse(BaseModel):
    answer: str
    confidence: str = "medium"
    keywords: list = []


# ── Model fallback helper ──────────────────────────────────────────────────────

def _call_with_fallback(messages: list) -> tuple:
    """
    Try each model in settings.MODELS with timeout protection.
    Returns (response_object, model_name).
    Raises the last exception if all models fail.
    """
    last_error = None
    for model in MODELS:
        try:
            logger.info("LLM attempt: model=%s", model)
            response = groq_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.3,
                response_format={"type": "json_object"},
                timeout=LLM_TIMEOUT,
            )
            logger.info("LLM success: model=%s", model)
            return response, model

        except APITimeoutError as e:
            last_error = e
            logger.warning("LLM timeout: model=%s timeout=%ss — trying next", model, LLM_TIMEOUT)
        except RateLimitError as e:
            last_error = e
            logger.warning("LLM rate limit: model=%s — trying next", model)
        except APIStatusError as e:
            last_error = e
            logger.warning("LLM API error: model=%s status=%s — trying next", model, e.status_code)
        except Exception as e:
            last_error = e
            logger.warning("LLM unknown error: model=%s error=%s — trying next", model, e)

    logger.error("LLM all models exhausted: models=%s", MODELS)
    raise last_error


# ── LLM node ──────────────────────────────────────────────────────────────────

def llm_node(state: AgentState) -> dict:
    question = state["question"]
    context = state.get("context", "")
    history = state.get("history", [])
    student_class = state.get("student_class", "general")
    subject = state.get("subject")
    start_time = state.get("start_time", time.time())

    # ── Build system prompt ────────────────────────────────────────────────
    system_prompt = build_system_prompt(student_class)
    if subject:
        system_prompt += (
            f"\n\nThe student is currently studying: **{subject}**. "
            "Focus your answer on this subject where relevant."
        )

    # ── Build user prompt (inject RAG context if available) ───────────────
    if context:
        user_prompt = (
            "Use the following context if it is relevant to the question. "
            "If not, ignore it.\n\n"
            f"Context:\n{context}\n\nQuestion:\n{question}"
        )
    else:
        user_prompt = question

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})

    # ── Call Groq with model fallback ──────────────────────────────────────
    response, model_used = _call_with_fallback(messages)
    latency = round(time.time() - start_time, 3)
    raw_output = response.choices[0].message.content.strip()

    # ── Parse and normalise structured response ────────────────────────────
    try:
        parsed = json.loads(raw_output)

        # Normalise malformed answer types returned by some models
        if isinstance(parsed.get("answer"), dict):
            parsed["answer"] = " ".join(parsed["answer"].values())
        elif isinstance(parsed.get("answer"), list):
            parsed["answer"] = " ".join(str(x) for x in parsed["answer"])

        # Normalise bullet markers: "* item" → "- item" (avoids markdown conflicts)
        if isinstance(parsed.get("answer"), str):
            parsed["answer"] = re.sub(r'(?m)^\* ', '- ', parsed["answer"])

        # Ensure keywords is a flat list of non-empty strings
        raw_kw = parsed.get("keywords", [])
        parsed["keywords"] = (
            [str(k) for k in raw_kw if k] if isinstance(raw_kw, list) else []
        )

        validated = StructuredResponse(**parsed)

        logger.info(
            "LLM response OK: model=%s latency=%.2fs tokens=%d",
            model_used, latency, response.usage.total_tokens,
        )

        return {
            "answer": validated.answer,
            "confidence": validated.confidence,
            "keywords": validated.keywords,
            "model_used": model_used,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
            "latency_seconds": latency,
        }

    except (json.JSONDecodeError, ValidationError) as e:
        logger.error(
            "LLM response parse error: model=%s error=%s raw=%r",
            model_used, e, raw_output[:200],
        )
        # Degrade gracefully — surface raw text so the student gets some answer
        return {
            "answer": raw_output,
            "confidence": "low",
            "keywords": [],
            "model_used": model_used,
            "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
            "completion_tokens": getattr(response.usage, "completion_tokens", 0),
            "total_tokens": getattr(response.usage, "total_tokens", 0),
            "latency_seconds": latency,
        }
