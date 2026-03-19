"""
guardrail.py — LangGraph guardrail node.

Runs a two-stage safety pipeline against the resolved question.

  Stage 1 (keyword):  instant regex blocklist — zero API calls, sub-millisecond.
  Stage 2 (LLM):      stateless classifier — evaluates the resolved question,
                      no conversation history is passed.

Guardrail level (from state["config"]["guardrails"]["level"]):
  "low"    — Stage 1 only (keyword blocklist).  LLM classifier is skipped
             entirely.  Use for trusted internal tenants or debug environments.
  "medium" — Both stages (default).  Current standard behaviour.
  "high"   — Both stages, plus a stricter addendum injected into the LLM
             classifier prompt instructing it to err on the side of caution.

  Falls back to "medium" when config is absent, preserving full backward
  compatibility for tests and direct graph invocations.

Input question source:
  The guardrail operates on state["rewritten_question"] produced by the
  context_resolver_node that runs before it.  This ensures that follow-up
  questions with pronouns ("what is its colour?") are evaluated as fully
  self-contained queries ("what is the colour of water?"), eliminating false
  positives caused by ambiguous fragments.  When no rewrite was needed, the
  resolver sets rewritten_question equal to the original question, so
  behaviour is identical for first-turn questions.

Why history is still excluded from the guardrail:
  Passing prior turns to the LLM classifier causes false positives — a previous
  educational answer about a sensitive topic poisons the classifier context.
  The resolver already extracted the relevant subject; the guardrail only needs
  the resolved, self-contained question to make its safety decision.

If either stage blocks the question, the node sets state["blocked"] = True.
The graph's conditional router will then skip retrieval and the main LLM,
routing directly to END and letting the API layer return the refusal message.

On success (both stages pass), the node sets blocked=False and the graph
continues to the decision node.
"""

import logging
from app.agents.state import AgentState
from app.config.settings import groq_client, GUARDRAIL_MODEL
from app.guardrails import is_obviously_blocked, is_query_allowed, GUARDRAIL_PROMPT

logger = logging.getLogger(__name__)

# Appended to the base GUARDRAIL_PROMPT when level="high".
_HIGH_LEVEL_ADDENDUM = (
    "\n\nIMPORTANT: This tenant has strict content requirements. "
    "When in doubt, classify as BLOCKED. Prioritise safety over permissiveness."
)


def guardrail_node(state: AgentState) -> dict:
    # Use the self-contained rewrite from context_resolver_node.
    # Falls back to raw question when no resolver ran (e.g. tests, direct invocation).
    question = state.get("rewritten_question") or state["question"]

    # ── Tenant guardrail level (safe default: "medium") ────────────────────
    guardrail_cfg = (state.get("config") or {}).get("guardrails", {})
    level         = guardrail_cfg.get("level", "medium")

    logger.debug("Guardrail: level=%r query=%r", level, question[:80])

    # ── Stage 1: Keyword blocklist (always runs, regardless of level) ──────
    is_blocked, matched_kw = is_obviously_blocked(question)
    if is_blocked:
        logger.info(
            "Guardrail [keyword] blocked: query=%r matched=%r",
            question[:80], matched_kw,
        )
        return {
            "blocked": True,
            "blocked_by": "keyword",
            "block_reason": f"Matched blocked keyword: '{matched_kw}'",
        }

    # ── Stage 2: LLM classifier ────────────────────────────────────────────
    # Skipped entirely for level="low" (keyword check above is sufficient).
    if level == "low":
        logger.debug("Guardrail: level=low — skipping LLM classifier stage")
        return {
            "blocked": False,
            "blocked_by": "",
            "block_reason": "",
        }

    # For level="high", append a strictness addendum to the system prompt.
    # is_query_allowed uses GUARDRAIL_PROMPT internally; we pass an override
    # via a lightweight wrapper that temporarily replaces the prompt string.
    if level == "high":
        strict_prompt = GUARDRAIL_PROMPT + _HIGH_LEVEL_ADDENDUM
        allowed, reason = _query_allowed_with_prompt(question, strict_prompt)
    else:
        # level="medium" (default) — standard behaviour, no modifications.
        allowed, reason = is_query_allowed(
            client=groq_client,
            guardrail_model=GUARDRAIL_MODEL,
            query=question,
        )

    if not allowed:
        logger.info(
            "Guardrail [llm/%s] blocked: query=%r reason=%s",
            level, question[:80], reason,
        )
        return {
            "blocked": True,
            "blocked_by": "guardrail",
            "block_reason": reason,
        }

    logger.debug("Guardrail passed: level=%r query=%r", level, question[:80])
    return {
        "blocked": False,
        "blocked_by": "",
        "block_reason": "",
    }


def _query_allowed_with_prompt(query: str, system_prompt: str) -> tuple:
    """
    Thin wrapper that calls the Groq guardrail model with a custom system
    prompt.  Used only for level="high" to inject the strictness addendum
    without modifying the shared is_query_allowed() function in guardrails.py.
    """
    import json
    from openai import RateLimitError

    try:
        response = groq_client.chat.completions.create(
            model=GUARDRAIL_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": f"New question: {query}"},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
            max_tokens=100,
            timeout=10.0,
        )
        raw     = response.choices[0].message.content.strip()
        parsed  = json.loads(raw)
        verdict = parsed.get("verdict", "blocked").lower()
        reason  = parsed.get("reason", "")
        return verdict == "allowed", reason

    except RateLimitError:
        raise
    except Exception as exc:
        logger.error("Guardrail [high] LLM check failed: %s", exc)
        return False, f"Guardrail check failed: {exc}"
