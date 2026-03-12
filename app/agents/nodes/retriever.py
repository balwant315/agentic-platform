"""
retriever.py — LangGraph retriever node.

Embeds the student's question (enriched with recent conversation context)
and queries pgvector for the most semantically similar document chunks.

Context injection policy:
  - If the nearest chunk is within RETRIEVAL_DISTANCE_THRESHOLD, the top-k
    chunks are joined and placed into state["context"] for the LLM node.
  - If all chunks exceed the threshold, context is set to "" and
    state["used_retrieval"] is False — the LLM node will answer from its
    own parametric knowledge.

This separation keeps the retriever node's concern strictly to fetching;
the LLM node decides how to use (or ignore) the context.
"""

import logging
from app.agents.state import AgentState
from app.services.rag_service import embed_query, retrieve_chunks
from app.config.settings import RETRIEVAL_DISTANCE_THRESHOLD, RETRIEVAL_TOP_K

logger = logging.getLogger(__name__)


def retriever_node(state: AgentState) -> dict:
    question = state["question"]
    history = state.get("history", [])

    # Enrich the query with the last two user turns so the embedding
    # captures conversational context (e.g. follow-up questions).
    if history:
        recent_user_msgs = [m["content"] for m in history[-6:] if m["role"] == "user"]
        enriched_query = " ".join(recent_user_msgs[-2:] + [question])
    else:
        enriched_query = question

    logger.debug("Retriever: enriched_query=%r", enriched_query[:120])

    query_embedding = embed_query(enriched_query)
    chunks = retrieve_chunks(query_embedding, top_k=RETRIEVAL_TOP_K)

    use_retrieval = (
        bool(chunks)
        and chunks[0]["distance"] < RETRIEVAL_DISTANCE_THRESHOLD
    )

    if chunks:
        logger.info(
            "Retriever: best_distance=%.3f used=%s chunks=%d",
            chunks[0]["distance"], use_retrieval, len(chunks),
        )
    else:
        logger.info("Retriever: no chunks returned from pgvector")

    context = "\n\n".join(c["content"] for c in chunks) if use_retrieval else ""

    return {
        "context": context,
        "used_retrieval": use_retrieval,
    }
