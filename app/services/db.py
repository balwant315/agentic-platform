"""
db.py — Database service re-export.

Centralises all database access behind a single import path.
The actual connection pool and query implementations live in vector_db.py;
this module re-exports everything so the rest of the application imports
from `app.services.db` rather than reaching directly into `app.vector_db`.

This indirection means that if the underlying DB layer is ever swapped
(e.g. from psycopg to asyncpg, or to a managed ORM), only this file and
vector_db.py need to change — not every consumer.
"""

from app.vector_db import (  # noqa: F401  (intentional re-export)
    get_conn,
    pool,
    search_similar,
    insert_document,
    insert_chunk,
    document_exists,
    list_documents_paginated,
    delete_document,
    get_admin_password_hash,
    create_admin_session,
    validate_admin_session,
    delete_admin_session,
    update_admin_password,
    get_admin_must_change_password,
    set_admin_must_change_password,
    create_reset_code,
    validate_and_consume_reset_code,
    create_admin_user,
    get_admin_type,
)
