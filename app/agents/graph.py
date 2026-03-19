"""
graph.py — LangGraph StateGraph definition.

Full graph flow:

    START
      │
      ▼
  context_resolver_node    ← resolves pronouns/references using session history
      │                      sets rewritten_question (= question when no change needed)
      ▼
  guardrail_node           ← keyword blocklist + LLM safety classifier
      │                      evaluates rewritten_question (self-contained)
      ├── blocked=True ───────────────────────────────────────► END
      │
      └── blocked=False
                │
                ▼
          decision_node    ← inspects question; sets route / tool_name / tool_input
                │
                ├── route="tool" ───────────────────────────► tool_node ──► END
                │
                └── route="retriever"
                              │
                              ▼
                        retriever_node     ← pgvector RAG (tenant-filtered)
                              │
                              ▼
                  retrieval_evaluator_node ← checks used_retrieval + config.fallback
                              │
                              ├── retrieval_failed=True ──► fallback_llm_node ──► END
                              │                            (uncertainty-aware prompt)
                              └── retrieval_failed=False ─► llm_node ──────────► END
                                                           (standard prompt + context)

Benefit of this ordering:
  context_resolver runs before the guardrail so that the safety check always
  sees a complete, unambiguous question rather than a pronoun fragment.
  Tool-bound questions skip RAG entirely.  The evaluator gate means the LLM
  only receives trusted context — weak retrieval is handled transparently.

Both tool_node and llm_node write to the same state fields (answer,
confidence, keywords, model_used, *_tokens, latency_seconds) so the API
layer in chat.py requires no changes.

The compiled singleton `agent_graph` is imported by the API layer and
reused across all requests — no rebuild cost per request.
"""

import logging
from langgraph.graph import StateGraph, START, END

from app.agents.state import AgentState
from app.agents.nodes.context_resolver import context_resolver_node
from app.agents.nodes.guardrail import guardrail_node
from app.agents.nodes.retriever import retriever_node
from app.agents.nodes.retrieval_evaluator import retrieval_evaluator_node
from app.agents.nodes.decision import decision_node
from app.agents.nodes.tool_node import tool_node
from app.agents.nodes.llm import llm_node
from app.agents.nodes.fallback_llm import fallback_llm_node
from app.agents.nodes.capability_node import capability_node

logger = logging.getLogger(__name__)


# ── Routing functions ──────────────────────────────────────────────────────────

def _route_after_guardrail(state: AgentState) -> str:
    """
    Route to END immediately if the question was blocked;
    otherwise proceed to the decision node.
    """
    if state.get("blocked", False):
        logger.debug(
            "Graph routing: guardrail → END (blocked_by=%s)",
            state.get("blocked_by"),
        )
        return "end"
    logger.debug("Graph routing: guardrail → decision")
    return "decision"


def _route_after_decision(state: AgentState) -> str:
    """
    Read state["route"] set by decision_node and return the target node name.
    Defaults to "llm" (and therefore retrieval) if route is missing.
    """
    route = state.get("route", "llm")
    logger.debug("Graph routing: decision → %s", route)
    return route   # "tool" or "retriever"


def _route_after_evaluator(state: AgentState) -> str:
    """
    Route to fallback_llm when retrieval is weak and fallback is enabled;
    otherwise route to the standard llm node.
    """
    if state.get("retrieval_failed", False):
        logger.debug("Graph routing: retrieval_evaluator → fallback_llm")
        return "fallback_llm"
    logger.debug("Graph routing: retrieval_evaluator → llm")
    return "llm"


# ── Graph builder ──────────────────────────────────────────────────────────────

def _build_graph():
    builder = StateGraph(AgentState)

    # ── Register nodes ─────────────────────────────────────────────────────
    builder.add_node("context_resolver",    context_resolver_node)
    builder.add_node("guardrail",           guardrail_node)
    builder.add_node("decision",            decision_node)
    builder.add_node("capability",          capability_node)
    builder.add_node("tool",               tool_node)
    builder.add_node("retriever",           retriever_node)
    builder.add_node("retrieval_evaluator", retrieval_evaluator_node)
    builder.add_node("llm",                llm_node)
    builder.add_node("fallback_llm",       fallback_llm_node)

    # ── Entry point ────────────────────────────────────────────────────────
    builder.add_edge(START,              "context_resolver")
    builder.add_edge("context_resolver", "guardrail")

    # ── Branch 1: after guardrail ──────────────────────────────────────────
    builder.add_conditional_edges(
        "guardrail",
        _route_after_guardrail,
        {
            "decision": "decision",
            "end":      END,
        },
    )

    # ── Branch 2: after decision ───────────────────────────────────────────
    # "tool"      → tool_node  (skip RAG entirely)
    # "retriever" → retriever_node → llm_node  (full RAG + LLM path)
    builder.add_conditional_edges(
        "decision",
        _route_after_decision,
        {
            "capability": "capability",
            "tool":       "tool",
            "retriever":  "retriever",
        },
    )

    # ── LLM path: retriever → evaluator → llm or fallback_llm ────────────
    builder.add_edge("retriever", "retrieval_evaluator")
    builder.add_conditional_edges(
        "retrieval_evaluator",
        _route_after_evaluator,
        {
            "llm":          "llm",
            "fallback_llm": "fallback_llm",
        },
    )

    # ── Terminal edges ─────────────────────────────────────────────────────
    builder.add_edge("capability",   END)
    builder.add_edge("tool",         END)
    builder.add_edge("llm",          END)
    builder.add_edge("fallback_llm", END)

    return builder.compile()


# Compiled singleton — built once at import time, shared across all requests.
agent_graph = _build_graph()

logger.info(
    "LangGraph agent compiled: nodes=["
    "context_resolver, guardrail, decision, capability | tool | "
    "retriever → retrieval_evaluator → (llm | fallback_llm)"
    "]"
)
