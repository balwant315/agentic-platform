"""
tenant_service.py — Tenant resolution layer.

Resolves a tenant_id (from the X-Tenant-ID request header) into a tenant
config dict containing at minimum a "template" key, which is consumed by
config_loader.load_template().

tenant_registry.py is the single source of truth for all tenant definitions.
This module is a thin adapter that maps registry entries to the shape that
chat.py expects: {"template": "<name>"}.

Contract:
  get_tenant(tenant_id: str) -> dict
    Returns a dict with a "template" key.
    Raises ValueError for missing or unregistered tenant_ids
    (propagated from get_tenant_entry).
"""

import logging
from app.core.tenant_registry import get_tenant_entry

logger = logging.getLogger(__name__)

# ── Policy → template mapping ──────────────────────────────────────────────────
# Keeps config_loader.load_template() working without changes.
# Add a new entry here whenever a new policy is introduced.

_POLICY_TO_TEMPLATE: dict[str, str] = {
    "education_standard": "education_v1",
    "education_lite":     "education_v1",
    # "enterprise_standard": "enterprise_v1",
}


def get_tenant(tenant_id: str) -> dict:
    """
    Resolve tenant_id to a tenant config dict.

    Args:
        tenant_id: Value from the X-Tenant-ID request header,
                   normalized (stripped, lowercased) by the caller.

    Returns:
        {"template": "<template_name>"} — consumed by config_loader.load_template().

    Raises:
        ValueError: if tenant_id is empty or not registered.
    """
    entry    = get_tenant_entry(tenant_id)
    policy   = entry.get("policy", "education_standard")
    template = _POLICY_TO_TEMPLATE.get(policy, "education_v1")

    logger.debug("get_tenant: tenant_id=%r policy=%r template=%r", tenant_id, policy, template)
    return {"template": template}
