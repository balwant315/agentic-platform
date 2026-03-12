"""
graph.py — LangGraph StateGraph definition.

Wires the three nodes together with conditional routing after the guardrail:

    START
      │
      ▼
  guardrail_node
      │
      ├── blocked=True  ──────────────────────────► END
      │
      └── blocked=False
                │
                ▼
          retriever_node
                │
                ▼
            llm_node
                │
                ▼
               END

The compiled graph is exported as `agent_graph` — a singleton that is
imported by the API layer and reused across all requests (no rebuild cost).
"""

import logging
from langgraph.graph import StateGraph, START, END

from app.agents.state import AgentState
from app.agents.nodes.guardrail import guardrail_node
from app.agents.nodes.retriever import retriever_node
from app.agents.nodes.llm import llm_node

logger = logging.getLogger(__name__)


# ── Conditional routing ────────────────────────────────────────────────────────

def _route_after_guardrail(state: AgentState) -> str:
    """
    Inspect the guardrail node's output and decide the next node.

    Returns "end"       → graph terminates, API returns the refusal message.
    Returns "retriever" → graph continues with context retrieval + LLM.
    """
    if state.get("blocked", False):
        logger.debug("Graph routing: guardrail → END (blocked_by=%s)", state.get("blocked_by"))
        return "end"
    logger.debug("Graph routing: guardrail → retriever")
    return "retriever"


# ── Graph builder ──────────────────────────────────────────────────────────────

def _build_graph():
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("llm", llm_node)

    # Entry point
    builder.add_edge(START, "guardrail")

    # Conditional branch after guardrail
    builder.add_conditional_edges(
        "guardrail",
        _route_after_guardrail,
        {
            "retriever": "retriever",
            "end": END,
        },
    )

    # Linear edges for the happy path
    builder.add_edge("retriever", "llm")
    builder.add_edge("llm", END)

    return builder.compile()


# Compiled singleton — built once at import time, shared across all requests.
agent_graph = _build_graph()

logger.info("LangGraph agent compiled successfully: nodes=[guardrail, retriever, llm]")
