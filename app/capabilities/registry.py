"""
capabilities/registry.py — Capability registry and router.

Mirrors the structure of app/agents/tools/registry.py so the two layers
remain consistent and easy to reason about.

The decision_node checks this registry before the ToolRegistry.  If a
capability claims the question it wins; the ToolRegistry is never consulted.
This lets capabilities take priority over tools for the same question patterns.

Adding a new capability:
    1. Create app/capabilities/my_capability.py implementing BaseCapability.
    2. Add capability_registry.register(MyCapability()) at the bottom of this file.
    No other files need to change.
"""

from __future__ import annotations

import logging
from app.capabilities.base import BaseCapability
from app.capabilities.customer_lookup import CustomerLookupCapability

logger = logging.getLogger(__name__)


class CapabilityRegistry:
    """
    Ordered registry of BaseCapability instances.

    route()   — returns the name of the first capability that claims the question,
                or None if none matched.
    execute() — delegates to the named capability's execute(state) method.
    """

    def __init__(self) -> None:
        self._capabilities: dict[str, BaseCapability] = {}

    def register(self, capability: BaseCapability) -> None:
        self._capabilities[capability.name] = capability
        logger.info(
            "CapabilityRegistry: registered '%s' — %s",
            capability.name, capability.description,
        )

    def route(self, question: str) -> str | None:
        """
        Check each capability in registration order.

        Returns:
            capability_name (str) if a capability matched.
            None                  if no capability matched.
        """
        for cap in self._capabilities.values():
            if cap.can_handle(question):
                logger.info(
                    "CapabilityRegistry: routed to capability='%s'", cap.name
                )
                return cap.name

        logger.debug("CapabilityRegistry: no capability matched")
        return None

    def execute(self, capability_name: str, state: dict) -> dict:
        """
        Execute a registered capability by name.

        Args:
            capability_name: Must be a registered capability name.
            state:           Full LangGraph AgentState dict.

        Returns:
            Partial state update dict (answer, confidence, keywords, model_used, …).

        Raises:
            KeyError if capability_name is not registered.
        """
        if capability_name not in self._capabilities:
            raise KeyError(
                f"No capability registered with name '{capability_name}'"
            )
        return self._capabilities[capability_name].execute(state)

    @property
    def available_capabilities(self) -> list[str]:
        return list(self._capabilities.keys())


# ── Singleton ──────────────────────────────────────────────────────────────────
# Import this object everywhere — never instantiate CapabilityRegistry directly.

capability_registry = CapabilityRegistry()
capability_registry.register(CustomerLookupCapability())
