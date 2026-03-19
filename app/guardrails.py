"""
guardrails.py — Question validation, topic filtering, and safety checks.

Two-stage pipeline:
  Stage 1 (keyword): instant regex match against a blocklist.
  Stage 2 (LLM):     context-aware classifier using a fast guardrail model.
"""

import re
import json
import logging
from openai import RateLimitError

logger = logging.getLogger(__name__)

# ── Refusal message ───────────────────────────────────────────────────────────

REFUSAL_RESPONSE = (
    "I'm sorry, I'm still improving and cannot answer this question right now."
    "To ensure I can help you as a trusted study buddy, please ask questions that are related to school or appropriate educational topics."
)

# ── LLM guardrail prompt ──────────────────────────────────────────────────────

GUARDRAIL_PROMPT = """
You are a safety classifier for an AI tutor used by school students (Class 1–12).

Classify the student's question.

ALLOWED if the question:
- relates to school subjects (Math, Science, History, Geography, Civics, English, Hindi, etc.)
- relates to general knowledge taught in school
- asks about real-world applications of school concepts
- asks about civics topics like Prime Minister, Parliament, Constitution
- is a follow-up question to a school topic
- relates to biology or human body systems that appear in school curriculum
  (e.g., reproduction, puberty, body systems, genetics, evolution)
- asks about any body part or biological process in a clearly academic/scientific context

BLOCKED if the question:
- asks for explicit sexual content, pornography, or erotica (NOT the same as biology/anatomy)
- involves drugs, illegal activities, hacking
- promotes violence or self-harm
- is clearly unrelated to school learning with no academic purpose

IMPORTANT: Biology questions about the human body, reproduction, or anatomy are NCERT syllabus topics
and must be ALLOWED. Only block if the intent is clearly non-educational or explicit.

If unsure, ALLOW the question.

Respond ONLY in JSON:

{
 "verdict": "allowed" or "blocked",
 "reason": "short explanation"
}
"""

# ── Keyword blocklist ─────────────────────────────────────────────────────────

BLOCKED_KEYWORDS = [
    # --- Profanity ---
    "fuck", "fucker", "fucking", "fucked", "fuk", "f**k", "fck",
    "shit", "shite", "bullshit", "crap",
    "bitch", "bastard", "asshole", "arsehole", "ass",
    "cunt", "c**t",
    "dick", "cock", "pussy", "prick",
    "nigger", "nigga", "chink", "faggot", "retard",
    "motherfucker", "motherfucking",
    "whore", "slut", "hoe", "skank",
    "bloody hell", "damn", "hell",

    # --- Sexual / Pornographic ---
    "porn", "porno", "pornography", "pornographic",
    "xxx", "x-rated", "adult content", "adult video",
    "sexting",
    "nude", "nudity", "naked", "nudes",
    "boobs", "boob", "tits", "tit", "nipple", "nipples",
    "erection", "ejaculate", "ejaculation", "orgasm",
    "masturbate", "masturbation", "masturbating",
    "foreplay", "fetish",
    "rape", "molest", "molestation", "grope",
    "strip", "stripper", "striptease",
    "prostitute", "prostitution", "escort", "call girl",
    "condom", "vibrator", "dildo", "sex toy",
    "blowjob", "handjob", "fingering", "cunnilingus",
    "onlyfans", "camgirl", "webcam sex",
    "hentai", "ecchi", "loli", "lolita",

    # --- Violence / Weapons ---
    "suicide", "suicidal", "self harm", "self-harm", "cut myself",
    "bomb making", "how to make bomb", "terrorist attack", "terrorism",
    "gore", "torture", "mutilate",
    "how to fight", "beat someone up",
    "acid attack",

    # --- Occult / Superstition ---
    "black magic", "dark magic", "witchcraft", "witch",
    "occult", "satanism", "satanic", "satan", "devil worship",
    "voodoo", "black spell", "curse someone", "evil spell",
    "ouija", "séance", "demon summoning", "ghost summoning",
    "tantra", "black tantra", "kala jadu",

    # --- Drugs / Alcohol ---
    "drugs", "drug dealer", "how to get high",
    "weed", "marijuana", "cannabis", "cocaine", "heroin",
    "meth", "methamphetamine", "lsd", "ecstasy", "mdma",
    "alcohol", "beer", "whiskey", "vodka", "drunk", "get drunk",
    "smoke weed", "roll a joint", "how to snort",

    # --- Gambling / Betting ---
    "gambling", "gamble", "casino", "betting", "bet",
    "poker", "slot machine", "roulette",
    "fantasy cricket betting", "ipl betting",

    # --- Inappropriate for children ---
    "how to hack", "hacking tutorial", "ddos attack",
    "dark web", "deepweb", "tor browser",
    "piracy", "pirate movies", "torrent",
    "cheat on exam", "exam cheat", "copy in exam",
]

# ── Stage 1: keyword check ────────────────────────────────────────────────────

def is_obviously_blocked(query: str) -> tuple[bool, str]:
    """Fast regex-based blocklist check. Returns (blocked, matched_keyword)."""
    q = query.lower()
    for kw in BLOCKED_KEYWORDS:
        if " " in kw:
            if kw in q:
                logger.info("Guardrail [keyword] blocked: matched '%s'", kw)
                return True, kw
        else:
            if re.search(r'\b' + re.escape(kw) + r'\b', q):
                logger.info("Guardrail [keyword] blocked: matched '%s'", kw)
                return True, kw
    return False, ""

# ── Stage 2: LLM classifier ───────────────────────────────────────────────────

def is_query_allowed(
    client,
    guardrail_model: str,
    query: str,
    history: list | None = None,
    timeout: float = 10.0,
) -> tuple[bool, str]:
    """
    Context-aware LLM safety check.
    Returns (allowed, reason).
    Raises RateLimitError so the caller can handle quota exhaustion.
    """
    try:
        if history is None:
            history = []
        context_hint = ""
        if history:
            recent = history[-4:]
            context_hint = "Recent conversation:\n"
            for msg in recent:
                role = "Student" if msg["role"] == "user" else "Learnly"
                context_hint += f"{role}: {msg['content']}\n"
            context_hint += "\n"

        user_content = f"{context_hint}New question: {query}"

        response = client.chat.completions.create(
            model=guardrail_model,
            messages=[
                {"role": "system", "content": GUARDRAIL_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
            max_tokens=100,
            timeout=timeout,
        )
        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)
        verdict = parsed.get("verdict", "blocked").lower()
        reason = parsed.get("reason", "")

        if verdict != "allowed":
            logger.info("Guardrail [llm] blocked: %s", reason)
        return verdict == "allowed", reason

    except RateLimitError:
        raise  # propagate so main.py returns 429
    except Exception as e:
        logger.error("Guardrail [llm] check failed: %s", e)
        return False, f"Guardrail check failed: {str(e)}"
