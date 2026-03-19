"""
core/tenant_registry.py — Tenant-to-policy mappings.

Each tenant entry declares which policy (and optionally which guardrail profile)
it uses.  config_loader.py resolves the full merged config from these entries.

Fields per tenant:
    policy      — references a key in policy_registry.py
    guardrail   — (optional) overrides the guardrail profile from the policy

Adding a tenant:
    Add an entry to _TENANT_REGISTRY.  No other file needs to change.
"""

from __future__ import annotations

_TENANT_REGISTRY: dict[str, dict] = {
    "default": {
        "policy":    "education_standard",
    },
    "school_demo": {
        "policy":    "education_standard",
    },
    "mylearnly_001": {
        "policy":    "education_standard",
        "guardrail": "strict",          # override: stricter than the policy default
    },
    "internal_debug": {
        "policy":    "education_standard",
        "guardrail": "minimal",         # override: keyword-only for trusted internal use
    },
    # "enterprise_a": {
    #     "policy":    "enterprise_standard",
    # },
}

def get_tenant_entry(tenant_id: str) -> dict:
    """
    Return the registry entry for tenant_id.
    Raises ValueError if tenant_id is missing, empty, or not registered.
    """
    if not tenant_id or not tenant_id.strip():
        raise ValueError("tenant_id is required")

    tenant_id = tenant_id.strip().lower()

    entry = _TENANT_REGISTRY.get(tenant_id)
    if entry is None:
        raise ValueError(f"Unknown tenant_id: {tenant_id}")

    return entry
