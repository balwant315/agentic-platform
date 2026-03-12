from dotenv import load_dotenv
load_dotenv()

ingestion_running = False

import os
import uuid
import random
import string
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, List
from pydantic import Field
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Header, Depends, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
import bcrypt
from pydantic import BaseModel
from app.ingest import run_ingestion, DATA_FOLDER
from app.services.daily_learning_service import DailyLearningService
from app.config.settings import SESSION_TTL_HOURS, RESET_CODE_TTL_MINUTES
from app.vector_db import (
    list_documents_paginated, delete_document,
    get_admin_password_hash, create_admin_session,
    validate_admin_session, delete_admin_session,
    update_admin_password,
    get_admin_must_change_password, set_admin_must_change_password,
    create_reset_code, validate_and_consume_reset_code,
    create_admin_user, get_admin_type,
)
from app.api.chat import router as chat_router

logger = logging.getLogger(__name__)

# ── Request stats (in-memory) ─────────────────────────────────────────────────
request_stats: dict = {"total": 0, "blocked": 0, "errors": 0}
ip_request_counts: dict = {}

app = FastAPI(title="Learnly — AI Educational Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
# /ask and session management are now handled by the LangGraph-backed router.
app.include_router(chat_router)


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


# ── Daily learning endpoint ───────────────────────────────────────────────────

@app.get("/api/daily-learning")
async def daily_learning():
    """Return today's daily learning content (history, word, science fact, moral).

    Results are cached in memory for the remainder of the calendar day.
    """
    return DailyLearningService.get_daily_learning()


# ── Admin auth models ──────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str
    password: str


class SetInitialPasswordRequest(BaseModel):
    new_password: str


class RequestResetCodeRequest(BaseModel):
    username: str


class ResetWithCodeRequest(BaseModel):
    username: str
    code: str
    new_password: str


class CreateUserRequest(BaseModel):
    username: str
    temp_password: str


# ── Auth dependencies ─────────────────────────────────────────────────────────

def require_auth(x_admin_token: str = Header(...)):
    username = validate_admin_session(x_admin_token)
    if not username:
        raise HTTPException(status_code=401, detail="Invalid or expired session")
    return username


def require_master_auth(x_admin_token: str = Header(...)):
    username = validate_admin_session(x_admin_token)
    if not username:
        raise HTTPException(status_code=401, detail="Invalid or expired session")
    if get_admin_type(username) != "master_admin":
        raise HTTPException(status_code=403, detail="Only master admins can perform this action")
    return username


def run_ingestion_with_status(force: bool, uploaded_by: str = None):
    global ingestion_running
    ingestion_running = True
    try:
        run_ingestion(force, uploaded_by=uploaded_by)
    finally:
        ingestion_running = False


# ── Admin endpoints ───────────────────────────────────────────────────────────

@app.get("/admin/stats")
async def admin_stats(_: str = Depends(require_auth)):
    return {
        **request_stats,
        "top_ips": sorted(ip_request_counts.items(), key=lambda x: x[1], reverse=True)[:20],
    }


@app.get("/admin/ingestion-status")
async def ingestion_status(_: None = Depends(require_auth)):
    return {"running": ingestion_running}


@app.post("/admin/login")
async def admin_login(req: LoginRequest):
    password_hash = get_admin_password_hash(req.username)
    if not password_hash or not bcrypt.checkpw(req.password.encode(), password_hash.encode()):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    token = str(uuid.uuid4())
    expires_at = datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)
    create_admin_session(token, req.username, expires_at)
    must_change = get_admin_must_change_password(req.username)
    admin_type = get_admin_type(req.username)
    return {
        "token": token,
        "username": req.username,
        "must_change_password": bool(must_change),
        "is_master_admin": admin_type == "master_admin",
    }


@app.post("/admin/logout")
async def admin_logout(x_admin_token: str = Header(...)):
    delete_admin_session(x_admin_token)
    return {"ok": True}


@app.post("/admin/set-initial-password")
async def admin_set_initial_password(
    req: SetInitialPasswordRequest,
    username: str = Depends(require_auth),
):
    if not get_admin_must_change_password(username):
        raise HTTPException(status_code=403, detail="Use the reset code flow to change your password")
    if len(req.new_password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters")
    new_hash = bcrypt.hashpw(req.new_password.encode(), bcrypt.gensalt()).decode()
    update_admin_password(username, new_hash)
    set_admin_must_change_password(username, False)
    return {"ok": True}


@app.post("/admin/request-reset-code")
async def admin_request_reset_code(req: RequestResetCodeRequest):
    password_hash = get_admin_password_hash(req.username)
    if password_hash:
        code = ''.join(random.choices(string.ascii_uppercase + string.digits, k=8))
        expires_at = datetime.now(timezone.utc) + timedelta(minutes=RESET_CODE_TTL_MINUTES)
        create_reset_code(code, req.username, expires_at)
        logger.warning(
            "[RESET CODE] username=%s code=%s expires=%s",
            req.username, code, expires_at.isoformat(),
        )
        print(
            f"\n*** ADMIN RESET CODE for '{req.username}': {code}"
            f" (valid for {RESET_CODE_TTL_MINUTES} min) ***\n",
            flush=True,
        )
    return {"ok": True}


@app.post("/admin/users")
async def admin_create_user(req: CreateUserRequest, _: str = Depends(require_master_auth)):
    if len(req.username.strip()) < 2:
        raise HTTPException(status_code=400, detail="Username must be at least 2 characters")
    if len(req.temp_password) < 8:
        raise HTTPException(status_code=400, detail="Temporary password must be at least 8 characters")
    existing = get_admin_password_hash(req.username.strip())
    if existing:
        raise HTTPException(status_code=409, detail="Username already exists")
    password_hash = bcrypt.hashpw(req.temp_password.encode(), bcrypt.gensalt()).decode()
    create_admin_user(req.username.strip(), password_hash)
    return {"ok": True, "username": req.username.strip()}


@app.post("/admin/reset-with-code")
async def admin_reset_with_code(req: ResetWithCodeRequest):
    username = validate_and_consume_reset_code(req.code.upper())
    if not username or username != req.username:
        raise HTTPException(status_code=401, detail="Invalid or expired reset code")
    if len(req.new_password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters")
    new_hash = bcrypt.hashpw(req.new_password.encode(), bcrypt.gensalt()).decode()
    update_admin_password(username, new_hash)
    return {"ok": True}


@app.get("/admin/documents")
async def admin_list_documents(
    page: int = 0,
    page_size: int = 25,
    my_files: bool = False,
    username: str = Depends(require_auth),
):
    filter_updater = username if my_files else None
    total, rows = list_documents_paginated(page, page_size, filter_updater)
    is_master = get_admin_type(username) == "master_admin"
    docs = []
    for r in rows:
        doc = {
            "id": r[0],
            "title": r[1],
            "source": r[2],
            "chunks": r[3],
            "created_on": r[6].isoformat() if r[6] else None,
            "updated_on": r[7].isoformat() if r[7] else None,
        }
        if is_master:
            doc["created_by"] = r[4]
            doc["updated_by"] = r[5]
        docs.append(doc)
    return {"total": total, "docs": docs}


@app.post("/admin/upload")
async def admin_upload(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    force: bool = Form(False),
    x_admin_token: str = Header(...),
):
    """Save uploaded PDFs to the data folder then ingest them."""
    username = validate_admin_session(x_admin_token)
    if not username:
        raise HTTPException(status_code=401, detail="Invalid or expired session")

    os.makedirs(DATA_FOLDER, exist_ok=True)
    saved = []

    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"{file.filename} is not a PDF")
        dest = os.path.join(DATA_FOLDER, file.filename)
        content = await file.read()
        with open(dest, "wb") as f:
            f.write(content)
        saved.append(file.filename)

    background_tasks.add_task(run_ingestion_with_status, force, username)
    return {
        "saved": saved,
        "success": True,
        "logs": "Ingestion started in background. Check server logs for progress.",
    }


@app.post("/admin/ingest")
async def admin_ingest(
    background_tasks: BackgroundTasks,
    force: bool = False,
    username: str = Depends(require_auth),
):
    """Re-run ingestion over all files already in the data folder."""
    background_tasks.add_task(run_ingestion_with_status, force, username)
    return {
        "success": True,
        "logs": "Re-ingestion started in background. Check server logs.",
    }


@app.delete("/admin/documents/{doc_id}")
async def admin_delete_document(doc_id: str, _: None = Depends(require_master_auth)):
    delete_document(doc_id)
    pdf_path = os.path.join(DATA_FOLDER, f"{doc_id}.pdf")
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
    return {"deleted": doc_id}
