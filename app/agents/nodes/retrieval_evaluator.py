"""
retrieval_evaluator.py — LangGraph retrieval evaluator node.

Sits between retriever_node and the LLM choice nodes.  Its single job is to
decide whether the retrieved context is good enough to trust, and to signal
this decision via state["retrieval_failed"] so the graph router can choose
the right LLM node.

What "weak retrieval" means here:
  used_retrieval=False already encodes the key signal: the retriever_node sets
  it to False whenever no chunks were returned OR the best chunk's cosine
  distance exceeded RETRIEVAL_DISTANCE_THRESHOLD.  An empty context string
  is a redundant but defensive second check.

Fallback gate:
  retrieval_failed is only set to True when the tenant's config explicitly
  enables fallback (config["retrieval"]["fallback"] == True).  If fallback
  is disabled, this node always sets retrieval_failed=False and the standard
  llm_node runs regardless of retrieval quality — this is the correct
  behaviour for tenants that require strict source-grounded answers.

Graph routing downstream:
  retrieval_failed=True  → fallback_llm_node (uncertainty-aware prompt)
  retrieval_failed=False → llm_node           (standard prompt with context)
"""

import logging
from app.agents.state import AgentState

logger = logging.getLogger(__name__)


def retrieval_evaluator_node(state: AgentState) -> dict:
    used_retrieval = state.get("used_retrieval", False)
    context        = state.get("context", "")

    # ── Read fallback gate from tenant config ──────────────────────────────
    retrieval_cfg    = (state.get("config") or {}).get("retrieval", {})
    fallback_enabled = retrieval_cfg.get("fallback", True)   # safe default: True

    # ── Evaluate retrieval quality ─────────────────────────────────────────
    # used_retrieval=False means either:
    #   a) no chunks were returned from pgvector, or
    #   b) the nearest chunk's cosine distance exceeded the threshold.
    # Both cases indicate we have no trustworthy grounding for the answer.
    retrieval_weak = (not used_retrieval) or (not context)

    if retrieval_weak and fallback_enabled:
        logger.info(
            "Retrieval evaluator: weak retrieval detected "
            "(used_retrieval=%s context_len=%d fallback_enabled=%s) → fallback_llm",
            used_retrieval, len(context), fallback_enabled,
        )
        return {"retrieval_failed": True}

    if retrieval_weak and not fallback_enabled:
        logger.info(
            "Retrieval evaluator: weak retrieval but fallback disabled by config "
            "(used_retrieval=%s) → standard llm",
            used_retrieval,
        )
    else:
        logger.debug(
            "Retrieval evaluator: retrieval OK (used_retrieval=%s context_len=%d)",
            used_retrieval, len(context),
        )

    return {"retrieval_failed": False}
