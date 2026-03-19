"""
core/guardrail_registry.py — Guardrail profile definitions.

Each profile sets the guardrail level consumed by guardrail_node.
The level values ("low" / "medium" / "high") are the only values that
guardrail_node reads — this registry does not change node logic.

Profiles:
    minimal  — keyword blocklist only (level="low")
                Use for: internal debug tenants, trusted API consumers.
    standard — keyword + LLM classifier (level="medium")
                Use for: general education, default deployments.
    strict   — keyword + LLM classifier with strictness addendum (level="high")
                Use for: primary-school tenants, parent-controlled accounts.

Adding a profile:
    Add an entry to _GUARDRAIL_REGISTRY.  No other file needs to change.
"""

from __future__ import annotations

_GUARDRAIL_REGISTRY: dict[str, dict] = {
    "minimal": {
        "level": "low",
    },
    "standard": {
        "level": "medium",
    },
    "strict": {
        "level": "high",
    },
}

_DEFAULT: dict = _GUARDRAIL_REGISTRY["standard"]


def get_guardrail_profile(profile_name: str) -> dict:
    """
    Return the guardrail config dict for profile_name.
    Falls back to the standard profile for unknown names.
    """
    return _GUARDRAIL_REGISTRY.get(profile_name, _DEFAULT)
