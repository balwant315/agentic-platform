"""
settings.py — Centralised configuration and shared client singletons.

All environment variables and tuneable constants live here.
Import from this module rather than scattering os.getenv() across files.
"""

import os
import logging
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logger = logging.getLogger(__name__)

# ── LLM ───────────────────────────────────────────────────────────────────────

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

# Priority-ordered; tried sequentially on timeout / rate-limit / error.
MODELS: list[str] = [
    "llama-3.1-8b-instant",       # temporary first: 70b quota exhausted locally
    "llama-3.3-70b-versatile",    # primary: strongest
    "qwen/qwen3-32b",             # fallback: medium
]

GUARDRAIL_MODEL: str = "llama-3.1-8b-instant"
LLM_TIMEOUT: float = 30.0          # seconds per model attempt

# ── RAG ───────────────────────────────────────────────────────────────────────

OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
RETRIEVAL_DISTANCE_THRESHOLD: float = 0.7   # cosine distance; skip context if above
RETRIEVAL_TOP_K: int = 3

# ── Database ──────────────────────────────────────────────────────────────────

NEON_DB_URL: str = os.getenv("NEON_DB_URL", "")

# ── Sessions ──────────────────────────────────────────────────────────────────

SESSION_TTL_HOURS: int = 24
RESET_CODE_TTL_MINUTES: int = 30

# ── Groq client singleton ─────────────────────────────────────────────────────
# A single OpenAI-compatible client pointed at Groq's inference endpoint.
# Shared by the guardrail node and the LLM node — no duplicate connections.

if not GROQ_API_KEY:
    logger.warning("GROQ_API_KEY is not set — LLM calls will fail at runtime")

groq_client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
)
