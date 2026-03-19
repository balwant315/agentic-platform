"""
rag_service.py — RAG retrieval service.

Thin, typed wrapper around document_store.py.  Provides clean function
signatures for the retriever node so it does not need to know the internals
of the embedding API or the pgvector query format.

embed_query  →  calls OpenRouter embeddings API (text-embedding-3-small)
retrieve_chunks  →  queries pgvector via the connection pool in vector_db.py
"""

import logging
from app.document_store import embed_text, semantic_retrieve

logger = logging.getLogger(__name__)


def embed_query(text: str) -> list[float]:
    """
    Generate a dense embedding vector for the given text.

    Uses OpenRouter's text-embedding-3-small (1536 dimensions).
    Raises an exception if the embedding API is unavailable.
    """
    logger.debug("RAG: embedding query %r", text[:80])
    return embed_text(text)


def retrieve_chunks(
    query_embedding: list[float],
    top_k: int = 3,
    tenant_id: str | None = None,
) -> list[dict]:
    """
    Retrieve the top_k most similar document chunks from pgvector.

    tenant_id — when provided (and not "default"), limits results to chunks
                belonging to that tenant.  None / "default" searches all chunks
                (backward-compatible behaviour).

    Returns a list of dicts:
        [
            {
                "chunk_id":      str,
                "parent_doc_id": str,
                "content":       str,
                "distance":      float,   # cosine distance; lower = more similar
            },
            ...
        ]
    """
    chunks = semantic_retrieve(query_embedding, top_k=top_k, tenant_id=tenant_id)
    logger.debug(
        "RAG: retrieved %d chunks (top_k=%d tenant_id=%r)",
        len(chunks), top_k, tenant_id,
    )
    return chunks
