"""
decision.py — LangGraph decision node.

Sits between guardrail_node and the two execution branches (tool / retriever).
Its sole job is to inspect the question and set state["route"] to either
"tool" or "retriever", along with the tool name and extracted input when
routing to a tool.

route="tool"      → tool_node executes directly (RAG is skipped entirely)
route="retriever" → retriever_node runs, then llm_node produces the answer

Routing logic:
  The node delegates entirely to the ToolRegistry, which checks each
  registered tool's can_handle() in registration order.  If any tool
  claims the question, route="tool" is set.  Otherwise route="retriever".

  This keeps the decision node thin — it contains no tool-specific logic.
  Adding a new tool capability never requires touching this file.

Design note:
  The decision node does NOT execute the tool — that is the tool_node's job.
  Separation of concerns: decide here, execute there.
"""

import logging
from app.agents.state import AgentState
from app.agents.tools.registry import tool_registry
from app.capabilities.registry import capability_registry

logger = logging.getLogger(__name__)


def decision_node(state: AgentState) -> dict:
    """
    Inspect the question and write routing metadata into state.

    Returns one of:
        {"route": "tool",      "tool_name": "<name>", "tool_input": "<expr>"}
        {"route": "retriever", "tool_name": "",        "tool_input": ""}
    """
    question = state.get("rewritten_question") or state["question"]

    # 1. Capability check (highest priority)
    capability_name = capability_registry.route(question)
    if capability_name:
        logger.info(
            "Decision: route=capability capability=%s question=%r",
            capability_name, question[:80],
        )
        return {
            "route":               "capability",
            "selected_capability": capability_name,
            "tool_name":           "",
            "tool_input":          "",
        }

    # 2. Tool check
    tool_name, tool_input = tool_registry.route(question)

    if tool_name:
        logger.info(
            "Decision: route=tool tool=%s question=%r",
            tool_name, question[:80],
        )
        return {
            "route": "tool",
            "tool_name": tool_name,
            "tool_input": tool_input,
        }

    logger.info("Decision: route=retriever question=%r", question[:80])
    return {
        "route": "retriever",
        "tool_name": "",
        "tool_input": "",
    }
