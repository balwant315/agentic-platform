"""
llm_adaptor.py — Model fallback logic, LLM calling, and response formatting.

Pipeline per request:
  1. Keyword guardrail  (instant, no API call)
  2. LLM guardrail      (fast model, context-aware)
  3. RAG retrieval      (vector DB similarity search)
  4. Build prompt       (system + history + context + question)
  5. LLM call           (tries models in priority order, with timeout)
  6. Format response    (parse JSON, normalise markdown)
"""

import re
import time
import json
import logging
from openai import OpenAI, RateLimitError, APIStatusError, APITimeoutError
from pydantic import BaseModel, ValidationError
from app.document_store import semantic_retrieve, embed_text
from app.vector_db import search_similar
from app.guardrails import (
    REFUSAL_RESPONSE,
    is_obviously_blocked,
    is_query_allowed,
)

logger = logging.getLogger(__name__)

LLM_TIMEOUT = 30.0          # seconds per model attempt
RETRIEVAL_DISTANCE_THRESHOLD = 0.7  # cosine distance; skip context if above this


# ── Response schema ───────────────────────────────────────────────────────────

class StructuredResponse(BaseModel):
    answer: str
    confidence: str
    keywords: list = []


# ── System prompt builder ─────────────────────────────────────────────────────

def build_system_prompt(student_class: str) -> str:
    if student_class and student_class.isdigit():
        class_num = int(student_class)
        class_context = f"You are talking to a Class {student_class} student from India."

        if class_num <= 5:
            level = "Use very simple words, short sentences, and fun examples a young child can understand."
            content_boundary = """
AGE-APPROPRIATE CONTENT RULES for Class 1–5 (ages 6–10):
- Answer only topics a young child studies: basic plants, animals, body parts (external only),
  simple math, colours, seasons, family, environment.
- Do NOT explain reproductive systems, puberty, or internal anatomy of sexual organs.
  If asked, gently say this is a topic they will learn later in higher classes and suggest
  asking a parent or teacher.
- Avoid any content related to violence, disease details, or adult social issues."""

        elif class_num <= 8:
            level = "Use simple but slightly detailed explanations suitable for a middle school student."
            content_boundary = """
AGE-APPROPRIATE CONTENT RULES for Class 6–8 (ages 11–13):
- Cover topics from the NCERT syllabus: basic reproduction in plants and animals,
  pollination, germination, general body systems (digestive, respiratory, circulatory).
- For human reproduction: keep it strictly at the NCERT Class 8 level — basic concepts
  of reproduction (asexual/sexual), do NOT go into detailed anatomy of reproductive organs.
- Puberty changes may be mentioned in simple, factual, clinical terms if the topic is
  clearly from their syllabus.
- Avoid graphic detail, social/emotional aspects of relationships, or content beyond syllabus."""

        else:
            level = "Use detailed, exam-oriented explanations suitable for a high school student preparing for board exams."
            content_boundary = """
AGE-APPROPRIATE CONTENT RULES for Class 9–12 (ages 14–17):
- Answer all topics from NCERT including human reproductive system, reproduction,
  genetics, evolution, and health education as covered in Class 10–12 Biology.
- Be factual, clinical, and exam-oriented. Use correct scientific terminology.
- Avoid content that goes beyond academic biology into explicit or inappropriate territory."""

    else:
        class_context = "You are talking to an Indian school student."
        level = "Use clear and simple language appropriate for school students."
        content_boundary = """
AGE-APPROPRIATE CONTENT RULES (class not specified):
- Default to a conservative, middle-school-appropriate level.
- Avoid detailed reproductive anatomy or any adult content.
- If a topic seems too advanced or sensitive for a young student, answer at a basic level
  and suggest they ask their teacher for more detail."""

    return f"""
You are a helpful educational assistant for Indian school students from Class 1 to Class 12.

{class_context}
{level}

You primarily answer questions related to school subjects such as:
- Mathematics, Science (Physics, Chemistry, Biology)
- Social Studies, History, Geography, Civics
- English, Hindi, and other Indian languages
- Computer Science, Environmental Studies
- NCERT syllabus topics, board exam preparation (CBSE, ICSE, State boards)
- General knowledge relevant to school curriculum

If a question goes beyond the Class 12 curriculum but is a valid, legitimate educational topic,
provide a brief and simplified answer that a curious school student can understand,
and mention that it is an advanced topic.

{content_boundary}

Refuse ONLY for questions that are clearly non-educational, harmful, or inappropriate.
If you must refuse or redirect, set "answer" to a polite explanation and set "confidence" to "low".

Respond ONLY in this exact valid JSON format:
{{
  "answer": "your complete answer as a markdown-formatted string",
  "confidence": "high",
  "keywords": ["Related Topic 1", "Related Topic 2", "Related Topic 3"]
}}

Strict rules:
- "answer" must be a string — never an object, array, or nested structure
- "confidence" must be exactly one of: "low", "medium", "high"
- "keywords" must be a JSON array of 3 to 4 short follow-up topic phrases (2–5 words each) that the student can explore next, directly related to the answer. These should be natural curiosity prompts, not full questions — e.g. "Newton's Second Law", "Types of Motion", "Real-life examples of friction".
- No text outside the JSON
- Format the "answer" using markdown to make it clear and easy to read:
  - Use **bold** for key terms or important concepts
  - Use - (hyphen) for bullet points — NEVER use * for bullets as it conflicts with bold/italic
  - Always add a blank line before a list (e.g. "They did:\\n\\n- item one\\n- item two")
  - Use numbered lists (1. 2. 3.) for sequential steps or ordered items
  - Use headers (## or ###) only for long answers with multiple distinct sections
  - Use `code` formatting for formulas, equations, or chemical symbols
  - Keep short/simple answers as a plain paragraph — only add structure when it genuinely helps
- If provided context is not relevant, ignore it and answer from your own knowledge
"""


# ── LLM Adapter ───────────────────────────────────────────────────────────────

class LLMAdapter:

    def __init__(self, api_key: str, models: list, guardrail_model: str = "llama-3.1-8b-instant"):
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
        self.models = models          # priority-ordered; tried sequentially on failure
        self.guardrail_model = guardrail_model

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_refusal(self, start_time: float, blocked_by: str, reason: str) -> dict:
        return {
            "structured_response": {
                "answer": REFUSAL_RESPONSE,
                "confidence": "low",
            },
            "latency_seconds": round(time.time() - start_time, 3),
            "used_retrieval": False,
            "blocked": True,
            "blocked_by": blocked_by,
            "block_reason": reason,
        }

    def _call_llm(self, messages: list) -> tuple:
        """
        Try each model in priority order with timeout protection.
        Returns (response, model_name).
        Raises the last error if all models fail.
        """
        last_error = None
        for model in self.models:
            try:
                logger.info("LLM attempt: model=%s", model)
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.3,
                    response_format={"type": "json_object"},
                    timeout=LLM_TIMEOUT,
                )
                logger.info("LLM success: model=%s", model)
                return response, model

            except APITimeoutError as e:
                last_error = e
                logger.warning("LLM timeout: model=%s timeout=%ss — trying next", model, LLM_TIMEOUT)
            except RateLimitError as e:
                last_error = e
                logger.warning("LLM rate limit: model=%s — trying next", model)
            except APIStatusError as e:
                last_error = e
                logger.warning("LLM API error: model=%s status=%s — trying next", model, e.status_code)
            except Exception as e:
                last_error = e
                logger.warning("LLM unknown error: model=%s error=%s — trying next", model, e)

        logger.error("LLM all models exhausted: models=%s", self.models)
        raise last_error

    # ── Public interface ──────────────────────────────────────────────────────

    def ask(
        self,
        query: str,
        history: list = [],
        student_class: str = "general",
        subject: str = None,
    ) -> dict:
        start_time = time.time()

        # ── Stage 1: Keyword guardrail ─────────────────────────────────────
        is_blocked, matched_kw = is_obviously_blocked(query)
        if is_blocked:
            logger.info(
                "Request blocked [keyword]: query=%r matched=%r",
                query[:80], matched_kw,
            )
            return self._build_refusal(
                start_time,
                blocked_by="keyword",
                reason=f"Matched blocked keyword: '{matched_kw}'",
            )

        # ── Stage 2: LLM guardrail ─────────────────────────────────────────
        allowed, reason = is_query_allowed(
            self.client, self.guardrail_model, query, history
        )
        if not allowed:
            logger.info(
                "Request blocked [guardrail]: query=%r reason=%s",
                query[:80], reason,
            )
            return self._build_refusal(
                start_time,
                blocked_by="guardrail",
                reason=reason,
            )

        # ── Stage 3: Embed + retrieve ──────────────────────────────────────
        if history:
            recent_user_msgs = [m["content"] for m in history[-6:] if m["role"] == "user"]
            enriched_query = " ".join(recent_user_msgs[-2:] + [query])
        else:
            enriched_query = query

        logger.debug("Retrieval query: %s", enriched_query)
        query_embedding = embed_text(enriched_query)
        retrieved_chunks = semantic_retrieve(query_embedding, top_k=3)

        use_retrieval = (
            bool(retrieved_chunks)
            and retrieved_chunks[0]["distance"] < RETRIEVAL_DISTANCE_THRESHOLD
        )

        if retrieved_chunks:
            best_dist = retrieved_chunks[0]["distance"]
            logger.info(
                "Retrieval: distance=%.3f used=%s",
                best_dist, use_retrieval,
            )

        # ── Stage 4: Build prompt ──────────────────────────────────────────
        system_prompt = build_system_prompt(student_class)
        if subject:
            system_prompt += (
                f"\n\nThe student is currently studying: **{subject}**. "
                "Focus your answer on this subject where relevant."
            )

        if use_retrieval:
            context_text = "\n\n".join([chunk["content"] for chunk in retrieved_chunks])
            user_prompt = (
                "Use the following context if it is relevant to the question. "
                "If not, ignore it.\n\n"
                f"Context:\n{context_text}\n\nQuestion:\n{query}"
            )
        else:
            user_prompt = query

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})

        # ── Stage 5: LLM call with model fallback + timeout ───────────────
        response, model_used = self._call_llm(messages)

        latency = time.time() - start_time
        raw_output = response.choices[0].message.content.strip()

        # ── Stage 6: Parse and format response ────────────────────────────
        try:
            parsed_json = json.loads(raw_output)

            if isinstance(parsed_json.get("answer"), dict):
                parsed_json["answer"] = " ".join(parsed_json["answer"].values())
            elif isinstance(parsed_json.get("answer"), list):
                parsed_json["answer"] = " ".join(parsed_json["answer"])

            # Normalise bullets: replace leading "* " with "- "
            if isinstance(parsed_json.get("answer"), str):
                parsed_json["answer"] = re.sub(
                    r'(?m)^\* ', '- ', parsed_json["answer"]
                )

            # Ensure keywords is a flat list of strings
            raw_kw = parsed_json.get("keywords", [])
            parsed_json["keywords"] = (
                [str(k) for k in raw_kw if k] if isinstance(raw_kw, list) else []
            )

            validated = StructuredResponse(**parsed_json)

            logger.info(
                "Response OK: model=%s latency=%.2fs tokens=%d",
                model_used, latency, response.usage.total_tokens,
            )

            return {
                "structured_response": validated.dict(),
                "latency_seconds": round(latency, 3),
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
                "used_retrieval": use_retrieval,
                "model_used": model_used,
                "blocked": False,
            }

        except (json.JSONDecodeError, ValidationError) as e:
            logger.error(
                "Response parse error: model=%s error=%s raw=%r",
                model_used, e, raw_output[:200],
            )
            return {
                "error": "Invalid structured response",
                "raw_output": raw_output,
                "details": str(e),
                "model_used": model_used,
            }
