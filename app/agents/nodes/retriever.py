"""
retriever.py — LangGraph retriever node.

Embeds the student's question (enriched with recent conversation context)
and queries pgvector for the most semantically similar document chunks.

Context injection policy:
  - If the nearest chunk is within RETRIEVAL_DISTANCE_THRESHOLD, the top-k
    chunks are joined and placed into state["context"] for the LLM node.
  - If all chunks exceed the threshold:
      fallback=True  (default) — context is set to "" and used_retrieval=False;
                                  the LLM node answers from parametric knowledge.
      fallback=False           — context is set to "" and used_retrieval=False;
                                  the LLM node receives no context but still runs.
    Both paths produce the same state shape; fallback=False is reserved for
    tenants that require strict source-grounded answers (future enforcement in
    the LLM node prompt).

Config keys read from state["config"]["retrieval"]:
  top_k    — number of chunks to request from pgvector (default: RETRIEVAL_TOP_K)
  fallback — whether to continue without context when RAG finds nothing useful
             (default: True)

Falls back to module-level constants from settings.py when config is absent,
preserving full backward compatibility for tests and direct graph invocations.
"""

import logging
from app.agents.state import AgentState
from app.services.rag_service import embed_query, retrieve_chunks
from app.config.settings import RETRIEVAL_DISTANCE_THRESHOLD, RETRIEVAL_TOP_K

logger = logging.getLogger(__name__)


def retriever_node(state: AgentState) -> dict:
    question = state["question"]
    history  = state.get("history", [])

    # ── Tenant config (with safe defaults) ────────────────────────────────
    tenant_id     = state.get("tenant_id") or "default"
    retrieval_cfg = (state.get("config") or {}).get("retrieval", {})
    top_k         = retrieval_cfg.get("top_k",    RETRIEVAL_TOP_K)
    fallback      = retrieval_cfg.get("fallback", True)

    logger.debug(
        "Retriever: tenant_id=%r top_k=%d fallback=%s", tenant_id, top_k, fallback
    )

    # Enrich the query with the last two user turns so the embedding
    # captures conversational context (e.g. follow-up questions).
    if history:
        recent_user_msgs = [m["content"] for m in history[-6:] if m["role"] == "user"]
        enriched_query = " ".join(recent_user_msgs[-2:] + [question])
    else:
        enriched_query = question

    logger.debug("Retriever: enriched_query=%r", enriched_query[:120])

    query_embedding = embed_query(enriched_query)
    chunks = retrieve_chunks(query_embedding, top_k=top_k, tenant_id=tenant_id)

    use_retrieval = (
        bool(chunks)
        and chunks[0]["distance"] < RETRIEVAL_DISTANCE_THRESHOLD
    )

    if chunks:
        logger.info(
            "Retriever: best_distance=%.3f used=%s chunks=%d top_k=%d fallback=%s",
            chunks[0]["distance"], use_retrieval, len(chunks), top_k, fallback,
        )
    else:
        logger.info(
            "Retriever: no chunks returned from pgvector (top_k=%d fallback=%s)",
            top_k, fallback,
        )

    # When fallback=False and no useful context was found, the LLM node will
    # receive an empty context string.  Enforcement of "no answer without
    # sources" is a prompt-level concern in the LLM node, not here.
    context = "\n\n".join(c["content"] for c in chunks) if use_retrieval else ""

    return {
        "context":       context,
        "used_retrieval": use_retrieval,
    }
