"""
config_loader.py — Merged pipeline config resolver.

Resolution chain:
    tenant_id
        → tenant_registry  (tenant entry: policy + optional guardrail override)
        → policy_registry  (retrieval config + default guardrail profile name)
        → guardrail_registry (guardrail level)
        → merged config dict

Merged config shape (unchanged — all existing nodes read this without modification):
    {
        "retrieval": {
            "top_k":    int,
            "fallback": bool,
        },
        "guardrails": {
            "level": "low" | "medium" | "high",
        },
    }

Backward-compatible shims:
    load_template(template_name)  — still works; maps legacy template names to
                                    equivalent tenant_ids so chat.py needs no change.
    resolve_config(tenant_id)     — new preferred entry point.

Both functions always return a valid dict; they never raise.
"""

from __future__ import annotations

import copy
import logging

from app.core.tenant_registry   import get_tenant_entry
from app.core.policy_registry   import get_policy
from app.core.guardrail_registry import get_guardrail_profile

logger = logging.getLogger(__name__)

# ── Legacy template → tenant_id map ───────────────────────────────────────────
# Keeps chat.py (which calls load_template(tenant["template"])) working without
# any changes.  tenant_service.py still maps tenant_id → {"template": ...}.

_TEMPLATE_TO_TENANT: dict[str, str] = {
    "education_v1": "default",
    # "enterprise_v1": "enterprise_a",
}


def resolve_config(tenant_id: str) -> dict:
    """
    Resolve a tenant_id to a merged pipeline config dict.

    Resolution order:
      1. tenant_registry  → tenant entry (policy name + optional guardrail override)
      2. policy_registry  → retrieval config + default guardrail profile name
      3. guardrail_registry → guardrail level

    Tenant's guardrail override (if present) takes precedence over the policy default.

    Returns:
        {"retrieval": {...}, "guardrails": {"level": ...}}
    """
    tenant_entry = get_tenant_entry(tenant_id)
    policy_name  = tenant_entry.get("policy", "education_standard")
    policy       = get_policy(policy_name)

    # Tenant-level guardrail override wins; otherwise use the policy's default.
    guardrail_profile_name = tenant_entry.get("guardrail") or policy.get("guardrail", "standard")
    guardrail_profile      = get_guardrail_profile(guardrail_profile_name)

    config = {
        "retrieval":  copy.deepcopy(policy["retrieval"]),
        "guardrails": copy.deepcopy(guardrail_profile),
    }

    logger.debug(
        "resolve_config: tenant=%r policy=%r guardrail=%r → level=%r",
        tenant_id, policy_name, guardrail_profile_name, guardrail_profile.get("level"),
    )
    return config


def load_template(template_name: str) -> dict:
    """
    Backward-compatible shim — maps a legacy template name to a tenant_id
    and delegates to resolve_config().

    chat.py calls this as: load_template(tenant["template"])
    No changes required in chat.py or tenant_service.py.
    """
    tenant_id = _TEMPLATE_TO_TENANT.get(template_name)

    if tenant_id is None:
        logger.warning(
            "load_template: unknown template=%r — falling back to default", template_name
        )
        tenant_id = "default"

    return resolve_config(tenant_id)
