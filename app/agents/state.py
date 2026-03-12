"""
state.py — LangGraph shared state definition.

AgentState is the single object that flows through every node in the graph.
Each node reads what it needs and returns a partial dict; LangGraph merges
updates automatically — no node needs to copy fields it did not touch.

total=False makes every field optional at the TypedDict level so that
nodes can return partial updates without satisfying all keys.
The API layer is responsible for populating the mandatory input fields
(question, history, student_class, session_id, start_time) before
invoking the graph.
"""

from typing import Optional
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):

    # ── Input (populated by the API layer before graph.invoke) ───────────────
    question: str                  # raw student question
    history: list                  # [{role, content}, ...] trimmed conversation turns
    student_class: str             # "1"–"12" or "general"
    subject: Optional[str]         # active subject filter (may be None)
    session_id: str                # opaque identifier for the session
    start_time: float              # Unix timestamp; used to compute latency

    # ── Guardrail node output ─────────────────────────────────────────────────
    blocked: bool                  # True → graph routes directly to END
    blocked_by: str                # "keyword" | "guardrail" | ""
    block_reason: str              # human-readable explanation

    # ── Retriever node output ─────────────────────────────────────────────────
    context: str                   # top-k chunks joined as a single string
    used_retrieval: bool           # False when all chunks exceeded distance threshold

    # ── LLM node output ───────────────────────────────────────────────────────
    answer: str                    # markdown-formatted answer
    confidence: str                # "low" | "medium" | "high"
    keywords: list                 # 3–4 follow-up topic phrases

    # ── Metadata (set by LLM node) ────────────────────────────────────────────
    model_used: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
