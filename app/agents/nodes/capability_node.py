"""
agents/nodes/capability_node.py — Capability execution node.

Reads the selected capability name from state, delegates to the
CapabilityRegistry, and stores the result back in state.
"""

from __future__ import annotations

import logging
from app.agents.state import AgentState
from app.capabilities.registry import capability_registry

logger = logging.getLogger(__name__)


def capability_node(state: AgentState) -> dict:
    capability_name = state.get("selected_capability")

    if not capability_name:
        logger.debug("capability_node: no selected_capability in state")
        return {"capability_result": None}

    try:
        result = capability_registry.execute(capability_name, state)
        logger.info("capability_node: executed capability='%s'", capability_name)
        return {"capability_result": result}
    except KeyError:
        logger.warning("capability_node: capability '%s' not registered", capability_name)
        return {"capability_result": None}
