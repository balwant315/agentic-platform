"""
chat.py — /ask API router.

Handles incoming chat requests, manages in-memory session state, invokes
the LangGraph agent graph, and serialises the final state into the JSON
response format expected by the Flutter client.

Session management:
  Sessions are stored in a module-level dict keyed by session_id.
  Each session holds the trimmed conversation history (max 20 messages)
  and the student's class.  For production scale, replace with Redis.

Tenant awareness:
  Each request may carry an X-Tenant-ID header identifying the caller.
  The header value is resolved via tenant_service.get_tenant() to a tenant
  config dict, which is then expanded into a full pipeline config via
  config_loader.load_template().  Both tenant_id and config are injected
  into the initial AgentState so any node can read them without needing
  direct access to the request object.

  When X-Tenant-ID is absent the system defaults to tenant "default", which
  maps to the "education_v1" template — preserving full backward compatibility.

Graph invocation:
  The router builds an initial AgentState from the request + session data,
  calls agent_graph.invoke(), and maps the final state back to the API
  response schema.  All LLM / network exceptions bubble up here so that
  the correct HTTP status codes (429, 502, 500) are returned.
"""

import uuid
import time
import logging
from typing import Optional

from fastapi import APIRouter, Header, Request, HTTPException
from pydantic import BaseModel, Field
from openai import RateLimitError, APIStatusError

from app.agents.graph import agent_graph
from app.guardrails import REFUSAL_RESPONSE
from app.core.tenant_service import get_tenant
from app.core.config_loader import load_template
from app.observability.logger import log_query

logger = logging.getLogger(__name__)

router = APIRouter()

# ── In-memory session store ────────────────────────────────────────────────────
# { session_id: { "history": [...], "student_class": str } }
# For production, replace with a Redis-backed store with TTL.
_sessions: dict = {}


# ── Request model ──────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    student_class: Optional[str] = Field(None, alias="class")
    subject: Optional[str] = None

    class Config:
        populate_by_name = True   # also accept field name "student_class"


# ── /ask endpoint ──────────────────────────────────────────────────────────────

@router.post("/ask")
async def ask(
    req: AskRequest,
    request: Request,
    x_tenant_id: Optional[str] = Header(None, alias="X-Tenant-ID"),
) -> dict:
    session_id = req.session_id or str(uuid.uuid4())

    # ── Tenant + pipeline config resolution ────────────────────────────────
    tenant_id = (x_tenant_id or "").strip().lower() or "default"
    logger.info("Resolved tenant_id=%s", tenant_id)
    tenant    = get_tenant(tenant_id)
    config    = load_template(tenant["template"])

    # ── Session bootstrap ──────────────────────────────────────────────────
    if session_id not in _sessions:
        _sessions[session_id] = {
            "history": [],
            "student_class": req.student_class or "general",
        }

    session = _sessions[session_id]

    if req.student_class:
        session["student_class"] = req.student_class

    # ── Build initial graph state ──────────────────────────────────────────
    # Only input fields are included.  All pipeline fields (blocked, route,
    # context, answer, tool_result, model_used, etc.) are deliberately absent
    # so that every LangGraph invocation starts with a completely clean slate.
    #
    # History is passed as a shallow copy so that appends made after this
    # request completes never retroactively affect the snapshot the graph saw.
    #
    # tenant_id and config are injected here so any node can read them from
    # state without needing access to the HTTP request object.
    initial_state = {
        "question":      req.question,
        "history":       list(session["history"]),   # copy — not a reference
        "student_class": session["student_class"],
        "subject":       req.subject,
        "session_id":    session_id,
        "start_time":    time.time(),
        "tenant_id":     tenant_id,
        "config":        config,
    }

    # ── Invoke LangGraph ───────────────────────────────────────────────────
    try:
        final_state = agent_graph.invoke(initial_state)

    except RateLimitError as e:
        logger.warning("Groq rate limit hit: %s", e)
        raise HTTPException(
            status_code=429,
            detail="LLM quota exceeded. Please try again later.",
        )
    except APIStatusError as e:
        logger.error("Groq API error %s: %s", e.status_code, e.message)
        raise HTTPException(
            status_code=502,
            detail=f"AI service error: {e.message}",
        )
    except Exception as e:
        logger.error("Unexpected graph error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")

    # ── Format response ────────────────────────────────────────────────────
    blocked = final_state.get("blocked", False)

    if blocked:
        log_query(
            tenant_id=tenant_id,
            session_id=session_id,
            user_query=req.question,
            final_state=final_state,
        )
        return {
            "structured_response": {
                "answer": REFUSAL_RESPONSE,
                "confidence": "low",
                "keywords": [],
            },
            "blocked": True,
            "blocked_by": final_state.get("blocked_by", ""),
            "block_reason": final_state.get("block_reason", ""),
            "used_retrieval": False,
            "latency_seconds": round(time.time() - initial_state["start_time"], 3),
            "session_id": session_id,
            "tenant_id": tenant_id,
        }

    # ── Observability — log after graph completes, before returning ────────
    log_query(
        tenant_id=tenant_id,
        session_id=session_id,
        user_query=req.question,
        final_state=final_state,
    )

    # Persist the completed turn to session history
    session["history"].append({"role": "user", "content": req.question})
    session["history"].append({
        "role": "assistant",
        "content": final_state.get("answer", ""),
    })
    # Cap history to avoid prompt bloat on long sessions
    if len(session["history"]) > 20:
        session["history"] = session["history"][-20:]

    return {
        "structured_response": {
            "answer": final_state.get("answer", ""),
            "confidence": final_state.get("confidence", "medium"),
            "keywords": final_state.get("keywords", []),
        },
        "blocked": False,
        "used_retrieval": final_state.get("used_retrieval", False),
        "used_tool": final_state.get("used_tool", False),
        "model_used": final_state.get("model_used", ""),
        "prompt_tokens": final_state.get("prompt_tokens", 0),
        "completion_tokens": final_state.get("completion_tokens", 0),
        "total_tokens": final_state.get("total_tokens", 0),
        "latency_seconds": final_state.get("latency_seconds", 0),
        "session_id": session_id,
        "tenant_id": tenant_id,
    }
