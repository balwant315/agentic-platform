import os
import time
import logging
from dotenv import load_dotenv
import psycopg
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector
from pgvector import Vector

load_dotenv()

logger = logging.getLogger(__name__)

DB_URL = os.getenv("NEON_DB_URL")

if not DB_URL:
    raise ValueError("NEON_DB_URL is not set")


def configure_conn(conn):
    register_vector(conn)


pool = ConnectionPool(
    conninfo=DB_URL,
    min_size=1,
    max_size=5,
    max_idle=300,           # Close connections idle for 5 minutes
    max_lifetime=3600,      # Recycle connections after 1 hour
    reconnect_timeout=30,   # Try reconnecting for up to 30 seconds
    configure=configure_conn,
    open=True,
)


def get_conn():
    return pool.connection()


def _execute_with_retry(fn, retries=3, delay=1.0):
    """Retry a DB operation on connection failure."""
    last_err = None
    for attempt in range(retries):
        try:
            return fn()
        except (psycopg.OperationalError, psycopg.InterfaceError) as e:
            last_err = e
            logger.warning(f"DB connection error (attempt {attempt + 1}/{retries}): {e}")
            pool.check()  # Prune broken connections from the pool
            time.sleep(delay)
    raise last_err


def insert_document(doc_id, title, source, tenant_id, created_by=None):
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (id, title, source, tenant_id, created_by, updated_by, created_on, updated_on)
                    VALUES (%s, %s, %s, %s, %s, %s, NOW(), NOW())
                    ON CONFLICT DO NOTHING
                    """,
                    (doc_id, title, source, tenant_id, created_by, created_by),
                )
                conn.commit()

    _execute_with_retry(_run)


def insert_chunk(chunk_id, document_id, content, embedding, tenant_id, created_by=None):
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chunks (id, document_id, content, embedding, tenant_id, created_by, updated_by, created_on, updated_on)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, NOW(), NOW())
                    ON CONFLICT DO NOTHING
                    """,
                    (chunk_id, document_id, content, Vector(embedding), tenant_id, created_by, created_by),
                )
                conn.commit()

    _execute_with_retry(_run)


def document_exists(doc_id: str) -> bool:
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM documents WHERE id = %s LIMIT 1",
                    (doc_id,),
                )
                return cur.fetchone() is not None

    return _execute_with_retry(_run)


def list_documents_paginated(page: int = 0, page_size: int = 25, filter_updater: str = None):
    """Return (total_count, rows) with pagination. filter_updater filters by updated_by."""
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                where = "WHERE d.updated_by = %s" if filter_updater else ""
                params_count = (filter_updater,) if filter_updater else ()
                cur.execute(
                    f"SELECT COUNT(DISTINCT d.id) FROM documents d {where}",
                    params_count,
                )
                total = cur.fetchone()[0]

                params_list = list(params_count) + [page_size, page * page_size]
                cur.execute(
                    f"""
                    SELECT d.id, d.title, d.source, COUNT(c.id) AS chunk_count,
                           d.created_by, d.updated_by, d.created_on, d.updated_on
                    FROM documents d
                    LEFT JOIN chunks c ON c.document_id = d.id
                    {where}
                    GROUP BY d.id, d.title, d.source, d.created_by, d.updated_by, d.created_on, d.updated_on
                    ORDER BY d.created_on DESC NULLS LAST, d.id
                    LIMIT %s OFFSET %s
                    """,
                    params_list,
                )
                return total, cur.fetchall()

    return _execute_with_retry(_run)


def delete_document(doc_id: str):
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
                cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
                conn.commit()

    _execute_with_retry(_run)


def search_similar(query_embedding, top_k=3, tenant_id: str | None = None):
    """
    Return the top_k most similar chunks ordered by cosine distance.

    tenant_id is required. Raises ValueError if None or empty.
    Every query is scoped to the given tenant — no cross-tenant access.
    """
    if not tenant_id:
        raise ValueError("tenant_id is required")

    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, document_id, content,
                           embedding <=> %s AS distance
                    FROM chunks
                    WHERE tenant_id = %s
                    ORDER BY embedding <=> %s
                    LIMIT %s
                    """,
                    (Vector(query_embedding), tenant_id,
                     Vector(query_embedding), top_k),
                )
                return cur.fetchall()

    return _execute_with_retry(_run)


# ── Admin auth ─────────────────────────────────────────────────────────────────

def get_admin_password_hash(username: str):
    """Return the stored password_hash for username, or None if not found."""
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT password_hash FROM admin_users WHERE username = %s",
                    (username,),
                )
                row = cur.fetchone()
                return row[0] if row else None

    return _execute_with_retry(_run)


def create_admin_session(token: str, username: str, expires_at):
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO admin_sessions (token, username, expires_at) VALUES (%s, %s, %s)",
                    (token, username, expires_at),
                )
                cur.execute(
                    "UPDATE admin_users SET last_login = NOW() WHERE username = %s",
                    (username,),
                )
                conn.commit()

    _execute_with_retry(_run)


def validate_admin_session(token: str):
    """Return username if token is valid and not expired, else None."""
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT username FROM admin_sessions WHERE token = %s AND expires_at > NOW()",
                    (token,),
                )
                row = cur.fetchone()
                return row[0] if row else None

    return _execute_with_retry(_run)


def delete_admin_session(token: str):
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM admin_sessions WHERE token = %s", (token,))
                conn.commit()

    _execute_with_retry(_run)


def update_admin_password(username: str, new_hash: str):
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE admin_users SET password_hash = %s WHERE username = %s",
                    (new_hash, username),
                )
                conn.commit()

    _execute_with_retry(_run)


def get_admin_type(username: str) :
    """Return the type ('master_admin', 'admin') for username, or None if not found."""
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT type FROM admin_users WHERE username = %s",
                    (username,),
                )
                row = cur.fetchone()
                return row[0] if row else None

    return _execute_with_retry(_run)


def create_admin_user(username: str, password_hash: str):
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO admin_users (username, password_hash, must_change_password, type)
                    VALUES (%s, %s, TRUE, 'admin')
                    """,
                    (username, password_hash),
                )
                conn.commit()

    _execute_with_retry(_run)


def get_admin_must_change_password(username: str) -> bool:
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT must_change_password FROM admin_users WHERE username = %s",
                    (username,),
                )
                row = cur.fetchone()
                return bool(row[0]) if row else False

    return _execute_with_retry(_run)


def set_admin_must_change_password(username: str, value: bool):
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE admin_users SET must_change_password = %s WHERE username = %s",
                    (value, username),
                )
                conn.commit()

    _execute_with_retry(_run)


def create_reset_code(code: str, username: str, expires_at):
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM reset_codes WHERE username = %s", (username,))
                cur.execute(
                    "INSERT INTO reset_codes (code, username, expires_at) VALUES (%s, %s, %s)",
                    (code, username, expires_at),
                )
                conn.commit()

    _execute_with_retry(_run)


def validate_and_consume_reset_code(code: str) :
    """Return username if code is valid and not expired/used, then mark it used."""
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT username FROM reset_codes WHERE code = %s AND expires_at > NOW() AND used = FALSE",
                    (code,),
                )
                row = cur.fetchone()
                if row:
                    cur.execute("UPDATE reset_codes SET used = TRUE WHERE code = %s", (code,))
                    conn.commit()
                    return row[0]
                return None

    return _execute_with_retry(_run)


def ensure_audit_columns():
    """Add audit columns to documents and chunks tables if they don't exist yet."""
    def _run():
        with get_conn() as conn:
            with conn.cursor() as cur:
                for stmt in [
                    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS created_by TEXT",
                    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS updated_by TEXT",
                    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS created_on TIMESTAMP WITH TIME ZONE DEFAULT NOW()",
                    "ALTER TABLE documents ADD COLUMN IF NOT EXISTS updated_on TIMESTAMP WITH TIME ZONE DEFAULT NOW()",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS created_by TEXT",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS updated_by TEXT",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS created_on TIMESTAMP WITH TIME ZONE DEFAULT NOW()",
                    "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS updated_on TIMESTAMP WITH TIME ZONE DEFAULT NOW()",
                ]:
                    cur.execute(stmt)
                conn.commit()
    try:
        _execute_with_retry(_run)
        logger.info("Audit columns ensured on documents and chunks tables.")
    except Exception as e:
        logger.warning("Could not ensure audit columns: %s", e)

ensure_audit_columns()