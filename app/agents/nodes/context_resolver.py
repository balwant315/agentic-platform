"""
context_resolver.py — LangGraph context resolution node.

Rewrites conversational follow-up questions into fully self-contained
queries so that the guardrail (and downstream nodes) can evaluate them
correctly without needing access to conversation history.

Why this is needed:
  Follow-up questions often use pronouns or demonstratives that only make
  sense in the context of prior turns, e.g.:
    Q1: "What is water?"
    Q2: "What is its colour?"   ← "its" refers to water

  The guardrail runs on each question in isolation.  Without resolving the
  pronoun first, it sees an ambiguous fragment and may block a perfectly safe
  follow-up question.

How it works:
  1. Heuristic scan — checks whether the question contains any unresolved
     references (pronouns / demonstratives from REFERENCE_WORDS).  If the
     question has no references, or there is no conversation history, the
     LLM call is skipped entirely and the question is used as-is.  This
     keeps latency and cost at zero for the majority of questions.

  2. LLM rewrite — when references are detected AND history is available,
     a lightweight prompt asks the LLM to substitute the references with
     the specific subject from the most recent turns.  The rewritten
     question is stored in state["rewritten_question"].

The original question is always preserved in state["original_question"].
No downstream node should modify state["question"] — it must remain the
unaltered user input throughout the entire pipeline.
"""

import re
import logging
from app.agents.state import AgentState
from app.config.settings import groq_client, GUARDRAIL_MODEL

logger = logging.getLogger(__name__)

# ── Pronoun / demonstrative heuristic ─────────────────────────────────────────
# Words that typically indicate a follow-up reference to a prior topic.
# Word-boundary matched to avoid false hits inside longer words.

REFERENCE_WORDS = {
    "it", "its", "it's",
    "that", "this", "these", "those",
    "they", "them", "their", "theirs",
    "he", "his", "him",
    "she", "her", "hers",
}

_REFERENCE_RE = re.compile(
    r'\b(' + '|'.join(re.escape(w) for w in REFERENCE_WORDS) + r')\b',
    re.IGNORECASE,
)

# ── Rewrite prompt ─────────────────────────────────────────────────────────────

_REWRITE_PROMPT = """\
You are a question rewriter for a school AI tutor.

Given recent conversation history and a new student question, rewrite the
question so it is fully self-contained — replace any pronouns or vague
references ("it", "its", "that", "this", "they", "them", etc.) with the
specific subject from the conversation.

Rules:
- Return ONLY the rewritten question.  No explanation, no prefix.
- Keep the question concise and natural.
- If the question is already self-contained, return it unchanged.
- Do not change the meaning or add new information.
"""


def _has_reference(question: str) -> bool:
    return bool(_REFERENCE_RE.search(question))


def _rewrite(question: str, history: list) -> str:
    """Call the LLM to produce a self-contained rewrite.  Returns the original
    question unchanged if the call fails or produces an empty response."""
    # Build a compact history snippet (last 4 turns at most)
    recent = history[-4:]
    history_text = ""
    for msg in recent:
        role = "Student" if msg.get("role") == "user" else "Tutor"
        history_text += f"{role}: {msg.get('content', '')}\n"

    user_content = (
        f"Conversation so far:\n{history_text}\n"
        f"New question: {question}\n\n"
        f"Rewritten question:"
    )

    try:
        response = groq_client.chat.completions.create(
            model=GUARDRAIL_MODEL,
            messages=[
                {"role": "system", "content": _REWRITE_PROMPT},
                {"role": "user",   "content": user_content},
            ],
            temperature=0.0,
            max_tokens=120,
            timeout=8.0,
        )
        rewritten = response.choices[0].message.content.strip()
        if not rewritten:
            raise ValueError("empty response")
        return rewritten
    except Exception as exc:
        logger.warning(
            "Context resolver LLM call failed (%s) — using original question", exc
        )
        return question


# ── Node ───────────────────────────────────────────────────────────────────────

def context_resolver_node(state: AgentState) -> dict:
    question = state["question"]
    history  = state.get("history", [])

    # Fast path — no pronouns or no history → nothing to resolve
    if not history or not _has_reference(question):
        logger.debug(
            "Context resolver: no rewrite needed (has_history=%s, has_ref=%s)",
            bool(history), _has_reference(question),
        )
        return {
            "original_question":  question,
            "rewritten_question": question,
        }

    # Slow path — call LLM to substitute references
    rewritten = _rewrite(question, history)

    if rewritten != question:
        logger.info(
            "Context resolver: rewritten %r → %r", question[:80], rewritten[:80]
        )
    else:
        logger.debug("Context resolver: LLM returned question unchanged")

    return {
        "original_question":  question,
        "rewritten_question": rewritten,
    }
