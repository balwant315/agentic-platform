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

Field ownership by node:
  API layer              → question, history, student_class, subject, session_id, start_time, tenant_id, config
  context_resolver_node      → original_question, rewritten_question
  guardrail_node             → blocked, blocked_by, block_reason
  retriever_node             → context, used_retrieval
  retrieval_evaluator_node   → retrieval_failed
  decision_node              → route, tool_name, tool_input, selected_capability
  tool_node      → tool_result, used_tool, answer, confidence, keywords, model_used, *_tokens, latency_seconds
  llm_node       → answer, confidence, keywords, model_used, *_tokens, latency_seconds
"""

from typing import Optional
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):

    # ── Input (populated by the API layer before graph.invoke) ───────────────
    question: str                  # raw student question (never modified)
    history: list                  # [{role, content}, ...] trimmed conversation turns
    student_class: str             # "1"–"12" or "general"
    subject: Optional[str]         # active subject filter (may be None)
    session_id: str                # opaque identifier for the session
    start_time: float              # Unix timestamp; used to compute latency
    tenant_id: str                 # from X-Tenant-ID header; "default" when absent
    config: dict                   # pipeline config resolved from tenant template

    # ── Context resolver node output ──────────────────────────────────────────
    original_question: str         # copy of raw question for audit / logging
    rewritten_question: str        # self-contained rewrite; equals question when no pronouns

    # ── Guardrail node output ─────────────────────────────────────────────────
    blocked: bool                  # True → graph routes directly to END
    blocked_by: str                # "keyword" | "guardrail" | ""
    block_reason: str              # human-readable explanation

    # ── Retriever node output ─────────────────────────────────────────────────
    context: str                   # top-k chunks joined as a single string
    used_retrieval: bool           # False when all chunks exceeded distance threshold

    # ── Retrieval evaluator node output ───────────────────────────────────────
    retrieval_failed: bool         # True when retrieval was weak AND fallback is enabled

    # ── Decision node output ──────────────────────────────────────────────────
    route: str                     # "capability" | "tool" | "retriever"
    selected_capability: Optional[str]  # capability name when route="capability"
    tool_name: str                 # name of the selected tool, e.g. "calculator"
    tool_input: str                # extracted input string, ready to pass to the tool

    # ── Capability node output ────────────────────────────────────────────────
    capability_result: Optional[dict]  # full result dict from capability execution

    # ── Tool node output ──────────────────────────────────────────────────────
    tool_result: str               # raw string result from tool execution
    used_tool: bool                # True when a tool node produced the final answer

    # ── Shared terminal output (llm_node OR tool_node) ────────────────────────
    answer: str                    # final answer — markdown string
    confidence: str                # "low" | "medium" | "high"
    keywords: list                 # 3–4 follow-up topic phrases

    # ── Metadata (set by whichever terminal node ran) ─────────────────────────
    model_used: str                # Groq model name, or "tool:<tool_name>"
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
