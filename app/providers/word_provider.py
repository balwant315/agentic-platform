"""Provider for a daily Word of the Day using the Free Dictionary API."""

import logging
import random
import httpx

logger = logging.getLogger(__name__)

_DICTIONARY_API_BASE = "https://api.dictionaryapi.dev/api/v2/entries/en"

# Curated fallback vocabulary — interesting words suitable for school students
_FALLBACK_WORDS: list[dict] = [
    {"word": "Serendipity",   "meaning": "Finding something wonderful without looking for it."},
    {"word": "Eloquent",      "meaning": "Fluent and persuasive in speaking or writing."},
    {"word": "Perseverance",  "meaning": "Continued effort to do something despite difficulty."},
    {"word": "Ephemeral",     "meaning": "Lasting for a very short time."},
    {"word": "Benevolent",    "meaning": "Well-meaning and kindly; showing goodwill."},
    {"word": "Resilience",    "meaning": "The ability to recover quickly from difficulties."},
    {"word": "Inquisitive",   "meaning": "Having a curious or questioning mind."},
    {"word": "Diligent",      "meaning": "Having or showing care and effort in one's work."},
    {"word": "Tenacity",      "meaning": "The quality of being determined; not giving up easily."},
    {"word": "Ambiguous",     "meaning": "Open to more than one interpretation; not clear."},
    {"word": "Empathy",       "meaning": "The ability to understand and share the feelings of another."},
    {"word": "Integrity",     "meaning": "The quality of being honest and having strong moral principles."},
    {"word": "Magnanimous",   "meaning": "Very generous or forgiving, especially toward a rival."},
    {"word": "Ubiquitous",    "meaning": "Present, appearing, or found everywhere."},
    {"word": "Prudent",       "meaning": "Acting with care and thought for the future."},
    {"word": "Voracious",     "meaning": "Having an insatiable appetite for something, like knowledge."},
    {"word": "Altruistic",    "meaning": "Showing selfless concern for the well-being of others."},
    {"word": "Meticulous",    "meaning": "Showing great attention to detail; very careful."},
    {"word": "Phenomenon",    "meaning": "A fact or situation that is observed to exist or happen."},
    {"word": "Eloquence",     "meaning": "Fluent and effective use of language."},
]

# Words to look up via the dictionary API — interesting and school-appropriate
_LOOKUP_WORDS = [
    "curiosity", "resilience", "empathy", "integrity", "diligent",
    "perseverance", "eloquent", "benevolent", "tenacity", "inquisitive",
    "phenomenon", "altruism", "meticulous", "serendipity", "magnanimous",
]


class WordProvider:
    """Fetches a Word of the Day with its meaning."""

    @staticmethod
    def get_daily_item() -> dict:
        """Return a word and its meaning.

        Attempts the Free Dictionary API first; falls back to a local dataset.

        Returns:
            dict with keys ``word`` (str) and ``meaning`` (str).
        """
        word = random.choice(_LOOKUP_WORDS)
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(f"{_DICTIONARY_API_BASE}/{word}")
                response.raise_for_status()

            entries: list = response.json()
            if not entries:
                raise ValueError("Empty response from dictionary API")

            entry = entries[0]
            meanings: list = entry.get("meanings", [])
            if not meanings:
                raise ValueError("No meanings in API response")

            # Take the first definition of the first meaning group
            definitions: list = meanings[0].get("definitions", [])
            if not definitions:
                raise ValueError("No definitions in API response")

            meaning = definitions[0].get("definition", "").strip()
            display_word = entry.get("word", word).capitalize()
            return {"word": display_word, "meaning": meaning}

        except Exception as exc:
            logger.warning("WordProvider: API call failed for '%s' — %s", word, exc)
            fallback = random.choice(_FALLBACK_WORDS)
            return {"word": fallback["word"], "meaning": fallback["meaning"]}
