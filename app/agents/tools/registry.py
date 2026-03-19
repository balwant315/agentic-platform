"""
registry.py — Tool registry and router.

The ToolRegistry is the single place that knows about every available tool.
The decision node asks it whether any tool can handle a question; the tool
node asks it to execute a named tool.

Usage:
    from app.agents.tools.registry import tool_registry

    # Decision node — route
    tool_name, tool_input = tool_registry.route(question)

    # Tool node — execute
    result = tool_registry.execute(tool_name, tool_input)

Adding a new tool:
    1. Create app/agents/tools/my_tool.py implementing BaseTool.
    2. Add tool_registry.register(MyTool()) at the bottom of this file.
    No other changes needed.
"""

from __future__ import annotations

import logging
from app.agents.tools.base import BaseTool
from app.agents.tools.calculator import CalculatorTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Maintains an ordered list of tools and provides route/execute helpers.

    route()   — iterates tools in registration order; returns the first match.
    execute() — dispatches to the named tool; raises KeyError on unknown name.
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool
        logger.info("ToolRegistry: registered tool '%s'", tool.name)

    def route(self, question: str) -> tuple[str | None, str]:
        """
        Check each tool in registration order.

        Returns:
            (tool_name, tool_input)  if a tool matched.
            (None, "")               if no tool matched; LLM should handle it.
        """
        for tool in self._tools.values():
            matched, tool_input = tool.can_handle(question)
            if matched:
                logger.info(
                    "ToolRegistry: routed to tool='%s' input=%r",
                    tool.name, tool_input[:80],
                )
                return tool.name, tool_input

        logger.debug("ToolRegistry: no tool matched, routing to LLM")
        return None, ""

    def execute(self, tool_name: str, tool_input: str) -> str:
        """
        Execute a registered tool by name.

        Raises:
            KeyError if tool_name is not registered.
        """
        if tool_name not in self._tools:
            raise KeyError(f"No tool registered with name '{tool_name}'")
        return self._tools[tool_name].execute(tool_input)

    @property
    def available_tools(self) -> list[str]:
        return list(self._tools.keys())


# ── Singleton ─────────────────────────────────────────────────────────────────
# Import this object everywhere — never instantiate ToolRegistry directly.

tool_registry = ToolRegistry()
tool_registry.register(CalculatorTool())
