"""
capabilities/base.py — Abstract base class for all capabilities.

A Capability is the unit of execution in the platform's capability layer.
It sits between the decision node and the execution backends (tools, LLM,
external APIs) and differs from a BaseTool in one critical way:

    BaseTool.execute(tool_input: str) -> str
        • Receives an extracted string.
        • Stateless — has no access to session, tenant, config, or history.
        • Designed for simple, pure functions (e.g. arithmetic).

    BaseCapability.execute(state: dict) -> dict
        • Receives the full LangGraph state.
        • Has access to tenant_id, config, history, session_id, subject, etc.
        • Returns a partial state update dict (same shape as llm_node / tool_node).
        • Designed for richer operations: external API calls, multi-step logic,
          tenant-specific workflows, customer data lookups, etc.

Adding a new capability:
    1. Create app/capabilities/my_capability.py implementing BaseCapability.
    2. Add capability_registry.register(MyCapability()) in registry.py.
    No other files need to change.
"""

from __future__ import annotations
from abc import ABC, abstractmethod


class BaseCapability(ABC):

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Unique identifier for this capability.
        Used as the routing key in the CapabilityRegistry.
        Convention: snake_case, e.g. "customer_lookup".
        """

    @property
    @abstractmethod
    def description(self) -> str:
        """
        Human-readable description of what this capability does.
        Used for logging and future auto-routing / LLM-based dispatch.
        """

    @abstractmethod
    def can_handle(self, question: str) -> bool:
        """
        Return True if this capability should handle the given question.

        Keep this fast — it is called on every request before any network I/O.
        Typical implementations use regex or keyword matching.

        Args:
            question: The student's question (possibly rewritten by context_resolver).

        Returns:
            True  → this capability claims the question.
            False → pass through to the next capability or tool.
        """

    @abstractmethod
    def execute(self, state: dict) -> dict:
        """
        Handle the question and return a partial state update.

        The returned dict must contain at minimum:
            answer:      str   — the final response shown to the student
            confidence:  str   — "low" | "medium" | "high"
            keywords:    list  — 3-4 follow-up topic phrases (may be [])
            model_used:  str   — identifier string, e.g. "capability:customer_lookup"

        Optional (include when meaningful):
            prompt_tokens, completion_tokens, total_tokens, latency_seconds

        Args:
            state: The full LangGraph AgentState dict at time of execution.
                   Read tenant_id, config, history, session_id, subject, etc. freely.
                   Never mutate state directly — return a new dict.

        Returns:
            Partial state update dict merged by LangGraph into the shared state.
        """
