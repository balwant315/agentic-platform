"""
observability/logger.py — Query observability logger.

Captures a structured record of every query that passes through the pipeline
and writes it to two destinations:

  1. Structured stdout log (always on)
     Uses Python's standard logging module with JSON-formatted output.
     Captured by any log aggregator (Render log drains, CloudWatch, Datadog,
     etc.) without extra setup.  Zero latency impact — no network call.

  2. PostgreSQL query_logs table (optional, enabled at import time)
     Uses the existing connection pool from vector_db.py — no new connections.
     If the table does not exist the insert is silently skipped; add the
     migration below whenever you are ready to enable persistent storage.

     Migration (run once in your Neon console or via a startup script):
     ─────────────────────────────────────────────────────────────────
     CREATE TABLE IF NOT EXISTS query_logs (
         id               BIGSERIAL PRIMARY KEY,
         logged_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
         tenant_id        TEXT,
         session_id       TEXT,
         user_query       TEXT,
         rewritten_query  TEXT,
         used_retrieval   BOOLEAN,
         context_length   INTEGER,
         retrieval_failed BOOLEAN,
         blocked          BOOLEAN,
         blocked_by       TEXT,
         answer           TEXT,
         confidence       TEXT,
         model_used       TEXT,
         latency_seconds  REAL,
         total_tokens     INTEGER
     );
     CREATE INDEX IF NOT EXISTS idx_query_logs_tenant ON query_logs (tenant_id);
     CREATE INDEX IF NOT EXISTS idx_query_logs_session ON query_logs (session_id);
     ─────────────────────────────────────────────────────────────────

Usage (call once per request, after agent_graph.invoke()):

    from app.observability.logger import log_query
    log_query(tenant_id=..., session_id=..., final_state=..., user_query=...)

Note on retrieved_chunks:
  The retriever_node joins all chunks into state["context"] before the
  evaluator/LLM nodes run.  Individual chunk objects are not preserved in
  the final state.  This logger therefore records:
    - used_retrieval  (bool)   — were any chunks within the distance threshold?
    - context_length  (int)    — character count of the joined context string,
                                  a reliable proxy for how much was retrieved.
    - retrieval_failed (bool)  — did the evaluator trigger the fallback path?
"""

import json
import logging

logger = logging.getLogger("observability.query")

# ── DB availability flag ───────────────────────────────────────────────────────
# Attempt to import the connection pool at module load time.  If vector_db fails
# to initialise (missing NEON_DB_URL, etc.) the flag stays False and all DB
# inserts are skipped — the structured log is always written regardless.

try:
    from app.vector_db import pool as _db_pool
    _DB_AVAILABLE = True
except Exception:
    _db_pool = None
    _DB_AVAILABLE = False


# ── Internal helpers ───────────────────────────────────────────────────────────

def _log_to_stdout(record: dict) -> None:
    """Emit a single JSON line at INFO level."""
    logger.info(json.dumps(record, ensure_ascii=False, default=str))


def _log_to_db(record: dict) -> None:
    """
    Insert one row into query_logs.  Silently swallows any exception so that
    a missing table or transient DB error never breaks a request.
    """
    if not _DB_AVAILABLE:
        return
    try:
        with _db_pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO query_logs (
                        tenant_id, session_id,
                        user_query, rewritten_query,
                        used_retrieval, context_length, retrieval_failed,
                        blocked, blocked_by,
                        answer, confidence, model_used,
                        latency_seconds, total_tokens
                    ) VALUES (
                        %(tenant_id)s, %(session_id)s,
                        %(user_query)s, %(rewritten_query)s,
                        %(used_retrieval)s, %(context_length)s, %(retrieval_failed)s,
                        %(blocked)s, %(blocked_by)s,
                        %(answer)s, %(confidence)s, %(model_used)s,
                        %(latency_seconds)s, %(total_tokens)s
                    )
                    """,
                    record,
                )
                conn.commit()
    except Exception as exc:
        # Table may not exist yet — log at debug, never raise.
        logger.debug("Observability DB insert skipped: %s", exc)


# ── Public API ─────────────────────────────────────────────────────────────────

def log_query(
    *,
    tenant_id:   str,
    session_id:  str,
    user_query:  str,
    final_state: dict,
) -> None:
    """
    Build an observability record from the graph's final state and write it
    to stdout (always) and the query_logs table (when available).

    Args:
        tenant_id:   From X-Tenant-ID header; "default" when absent.
        session_id:  Opaque session identifier.
        user_query:  The original raw question from the student (never modified).
        final_state: The dict returned by agent_graph.invoke().
    """
    record = {
        # ── Identity ──────────────────────────────────────────────────────
        "tenant_id":        tenant_id,
        "session_id":       session_id,

        # ── Query ─────────────────────────────────────────────────────────
        "user_query":       user_query,
        "rewritten_query":  final_state.get("rewritten_question", user_query),

        # ── Retrieval ─────────────────────────────────────────────────────
        "used_retrieval":   final_state.get("used_retrieval",   False),
        "context_length":   len(final_state.get("context", "")),   # char count
        "retrieval_failed": final_state.get("retrieval_failed", False),

        # ── Safety ────────────────────────────────────────────────────────
        "blocked":          final_state.get("blocked",    False),
        "blocked_by":       final_state.get("blocked_by", ""),

        # ── Response ──────────────────────────────────────────────────────
        "answer":           final_state.get("answer",     ""),
        "confidence":       final_state.get("confidence", ""),
        "model_used":       final_state.get("model_used", ""),

        # ── Performance ───────────────────────────────────────────────────
        "latency_seconds":  final_state.get("latency_seconds", 0),
        "total_tokens":     final_state.get("total_tokens",    0),
    }

    _log_to_stdout(record)
    _log_to_db(record)
