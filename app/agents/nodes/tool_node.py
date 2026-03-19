"""
tool_node.py — LangGraph tool execution node.

Reads tool_name and tool_input from state (set by decision_node), delegates
to the ToolRegistry, and writes the result back into state using the same
field names as llm_node (answer, confidence, keywords, model_used, etc.).

This means the API layer in chat.py requires zero changes — it always reads
state["answer"] regardless of which terminal node ran.

Error handling:
  Tool failures are caught here and surfaced as a graceful error answer
  rather than propagating as exceptions.  The graph always reaches END
  cleanly; the HTTP layer never sees a 500 from a tool bug.

Metadata convention:
  model_used is set to "tool:<tool_name>" so the API consumer can tell
  whether the response came from the LLM or from a tool execution.
  used_tool is set True; used_retrieval is forced False (tools don't use RAG).
"""

import time
import logging
from app.agents.state import AgentState
from app.agents.tools.registry import tool_registry

logger = logging.getLogger(__name__)


def tool_node(state: AgentState) -> dict:
    """
    Execute the tool identified by state["tool_name"] with state["tool_input"].
    Returns a partial state update compatible with the llm_node output schema.
    """
    tool_name = state.get("tool_name", "")
    tool_input = state.get("tool_input", "")
    start_time = state.get("start_time", time.time())

    logger.info("ToolNode: executing tool=%s input=%r", tool_name, tool_input[:80])

    try:
        result = tool_registry.execute(tool_name, tool_input)
        latency = round(time.time() - start_time, 3)
        logger.info("ToolNode: tool=%s latency=%.3fs", tool_name, latency)

        return {
            "tool_result": result,
            "answer": result,
            "confidence": "high",
            "keywords": [],
            "used_tool": True,
            "used_retrieval": False,
            "model_used": f"tool:{tool_name}",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_seconds": latency,
        }

    except KeyError as e:
        # Registry does not know this tool — should not happen in normal flow
        latency = round(time.time() - start_time, 3)
        logger.error("ToolNode: unknown tool=%s error=%s", tool_name, e)
        return {
            "tool_result": "",
            "answer": "I wasn't able to process that request. Please try rephrasing your question.",
            "confidence": "low",
            "keywords": [],
            "used_tool": True,
            "used_retrieval": False,
            "model_used": f"tool:{tool_name}",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_seconds": latency,
        }

    except Exception as e:
        latency = round(time.time() - start_time, 3)
        logger.error("ToolNode: unexpected error tool=%s error=%s", tool_name, e, exc_info=True)
        return {
            "tool_result": "",
            "answer": "Something went wrong while processing your request. Please try again.",
            "confidence": "low",
            "keywords": [],
            "used_tool": True,
            "used_retrieval": False,
            "model_used": f"tool:{tool_name}",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_seconds": latency,
        }
