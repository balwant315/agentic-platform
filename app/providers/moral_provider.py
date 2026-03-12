"""Provider for a daily Moral of the Day loaded from a local JSON dataset."""

import json
import logging
import random
from pathlib import Path

logger = logging.getLogger(__name__)

_DATA_FILE = Path(__file__).parent.parent / "data" / "morals.json"
_FALLBACK = {
    "quote": "Kindness is a language which the deaf can hear and the blind can see.",
    "author": "Mark Twain",
}


class MoralProvider:
    """Selects a random moral quote from the local dataset."""

    @staticmethod
    def get_daily_item() -> dict:
        """Return a randomly selected moral quote with its author.

        Falls back to a static quote if the data file cannot be read.

        Returns:
            dict with keys ``quote`` (str) and ``author`` (str).
        """
        try:
            with _DATA_FILE.open(encoding="utf-8") as f:
                morals: list[dict] = json.load(f)

            if not morals:
                return _FALLBACK

            item = random.choice(morals)
            return {"quote": item["quote"], "author": item["author"]}

        except Exception as exc:
            logger.warning("MoralProvider: Failed to load morals.json — %s", exc)
            return _FALLBACK
