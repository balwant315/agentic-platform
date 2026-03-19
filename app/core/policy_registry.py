"""
core/policy_registry.py — Policy definitions.

A policy defines the retrieval behaviour and default guardrail profile for a
product variant.  Tenants reference a policy by name; the guardrail profile
can be overridden per-tenant in tenant_registry.py.

Fields per policy:
    retrieval.top_k      — number of pgvector chunks to fetch
    retrieval.fallback   — whether to fall back to LLM when retrieval is weak
    guardrail            — default guardrail profile name (key in guardrail_registry.py)

Adding a policy:
    Add an entry to _POLICY_REGISTRY.  No other file needs to change.
"""

from __future__ import annotations

_POLICY_REGISTRY: dict[str, dict] = {
    "education_standard": {
        "retrieval": {
            "top_k":    3,
            "fallback": True,
        },
        "guardrail": "standard",    # default profile; tenants may override
    },
    "education_lite": {
        "retrieval": {
            "top_k":    2,
            "fallback": False,
        },
        "guardrail": "standard",
    },
    # "enterprise_standard": {
    #     "retrieval": { "top_k": 5, "fallback": False },
    #     "guardrail": "minimal",
    # },
}

_DEFAULT: dict = _POLICY_REGISTRY["education_standard"]


def get_policy(policy_name: str) -> dict:
    """
    Return the policy dict for policy_name.
    Falls back to education_standard for unknown names.
    """
    return _POLICY_REGISTRY.get(policy_name, _DEFAULT)
