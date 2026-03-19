"""
capabilities/customer_lookup.py — Customer lookup capability (mock).

Demonstrates how a capability differs from a tool:
  • Reads tenant_id from state — could use it to hit a tenant-specific CRM.
  • Reads session history — could personalise the response.
  • Returns a structured answer in the same format as llm_node / tool_node.

In production, replace _mock_lookup() with a real API call:
    - REST CRM endpoint (Salesforce, HubSpot, etc.)
    - Internal microservice
    - Database query via the existing connection pool

Trigger phrases (case-insensitive):
    "look up customer <name/id>"
    "find customer <name/id>"
    "customer info <name/id>"
    "customer details <name/id>"
    "who is customer <name/id>"
"""

from __future__ import annotations

import re
import time
import logging
from app.capabilities.base import BaseCapability

logger = logging.getLogger(__name__)

# Matches phrases like: "look up customer john", "find customer 12345"
_TRIGGER_RE = re.compile(
    r'\b(?:look\s+up|find|show|get|fetch|customer\s+info(?:rmation)?|'
    r'customer\s+details?|who\s+is)\s+(?:customer\s+)?(\S+)',
    re.IGNORECASE,
)

# ── Mock data store ────────────────────────────────────────────────────────────
_MOCK_CUSTOMERS: dict[str, dict] = {
    "john":  {"id": "C001", "name": "John Smith",  "plan": "Premium", "status": "Active"},
    "c001":  {"id": "C001", "name": "John Smith",  "plan": "Premium", "status": "Active"},
    "jane":  {"id": "C002", "name": "Jane Doe",    "plan": "Basic",   "status": "Active"},
    "c002":  {"id": "C002", "name": "Jane Doe",    "plan": "Basic",   "status": "Active"},
    "alice": {"id": "C003", "name": "Alice Kumar", "plan": "Trial",   "status": "Expired"},
    "c003":  {"id": "C003", "name": "Alice Kumar", "plan": "Trial",   "status": "Expired"},
}


def _mock_lookup(identifier: str) -> dict | None:
    """Return customer dict for identifier, or None if not found."""
    return _MOCK_CUSTOMERS.get(identifier.lower())


class CustomerLookupCapability(BaseCapability):

    @property
    def name(self) -> str:
        return "customer_lookup"

    @property
    def description(self) -> str:
        return (
            "Looks up customer information by name or ID. "
            "Supports tenant-specific CRM integration."
        )

    def can_handle(self, question: str) -> bool:
        return bool(_TRIGGER_RE.search(question))

    def execute(self, state: dict) -> dict:
        start = time.time()
        question  = state.get("question", "")
        tenant_id = state.get("tenant_id", "default")

        # Extract the identifier from the question
        match = _TRIGGER_RE.search(question)
        identifier = match.group(1) if match else ""

        logger.info(
            "CustomerLookup: tenant=%r identifier=%r", tenant_id, identifier
        )

        # ── Lookup (mock — swap this block for a real API call) ───────────
        customer = _mock_lookup(identifier) if identifier else None

        if customer:
            answer = (
                f"**Customer Found**\n\n"
                f"- **Name:** {customer['name']}\n"
                f"- **ID:** {customer['id']}\n"
                f"- **Plan:** {customer['plan']}\n"
                f"- **Status:** {customer['status']}"
            )
            confidence = "high"
        else:
            answer = (
                f"No customer found matching **{identifier or 'the given query'}**. "
                "Please check the name or ID and try again."
            )
            confidence = "low"

        return {
            "answer":      answer,
            "confidence":  confidence,
            "keywords":    ["customer plan", "account status", "customer ID"],
            "model_used":  f"capability:{self.name}",
            "prompt_tokens":     0,
            "completion_tokens": 0,
            "total_tokens":      0,
            "latency_seconds":   round(time.time() - start, 3),
        }
