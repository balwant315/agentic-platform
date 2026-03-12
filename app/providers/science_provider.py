"""Provider for a daily Science Fact loaded from a local JSON dataset."""

import json
import logging
import random
from pathlib import Path

logger = logging.getLogger(__name__)

_DATA_FILE = Path(__file__).parent.parent / "data" / "science_facts.json"
_FALLBACK = "Light travels at approximately 299,792 kilometres per second in a vacuum."


class ScienceProvider:
    """Selects a random science fact from the local dataset."""

    @staticmethod
    def get_daily_item() -> str:
        """Return a randomly selected science fact.

        Falls back to a static fact if the data file cannot be read.
        """
        try:
            with _DATA_FILE.open(encoding="utf-8") as f:
                facts: list[str] = json.load(f)

            if not facts:
                return _FALLBACK

            return random.choice(facts)

        except Exception as exc:
            logger.warning("ScienceProvider: Failed to load science_facts.json — %s", exc)
            return _FALLBACK
