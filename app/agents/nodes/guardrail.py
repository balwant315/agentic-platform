"""
guardrail.py — LangGraph guardrail node.

Runs a two-stage safety pipeline against the incoming question:

  Stage 1 (keyword):  instant regex blocklist — zero API calls, sub-millisecond.
  Stage 2 (LLM):      context-aware classifier using a small, fast guardrail model.

If either stage blocks the question, the node sets state["blocked"] = True.
The graph's conditional router will then skip retrieval and the main LLM,
routing directly to END and letting the API layer return the refusal message.

On success (both stages pass), the node sets blocked=False and the graph
continues to the retriever node.
"""

import logging
from app.agents.state import AgentState
from app.config.settings import groq_client, GUARDRAIL_MODEL
from app.guardrails import is_obviously_blocked, is_query_allowed

logger = logging.getLogger(__name__)


def guardrail_node(state: AgentState) -> dict:
    question = state["question"]
    history = state.get("history", [])

    # ── Stage 1: Keyword blocklist (no network call) ───────────────────────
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

    # ── Stage 2: LLM classifier (context-aware, fast model) ───────────────
    allowed, reason = is_query_allowed(
        client=groq_client,
        guardrail_model=GUARDRAIL_MODEL,
        query=question,
        history=history,
    )
    if not allowed:
        logger.info(
            "Guardrail [llm] blocked: query=%r reason=%s",
            question[:80], reason,
        )
        return {
            "blocked": True,
            "blocked_by": "guardrail",
            "block_reason": reason,
        }

    logger.debug("Guardrail passed: query=%r", question[:80])
    return {
        "blocked": False,
        "blocked_by": "",
        "block_reason": "",
    }
