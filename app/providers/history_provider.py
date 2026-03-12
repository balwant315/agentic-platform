"""Provider for historical events using the muffinlabs History API."""

import logging
import httpx
from datetime import date

logger = logging.getLogger(__name__)

_HISTORY_API_URL = "https://history.muffinlabs.com/date"
_FALLBACK = "In 1969, Apollo 11 astronauts Neil Armstrong and Buzz Aldrin became the first humans to walk on the Moon."


class HistoryProvider:
    """Fetches a historical event for today's date from an external API."""

    @staticmethod
    def get_daily_item() -> str:
        """Return a historical event that happened on today's date.

        Falls back to a static message if the external API is unavailable.
        """
        try:
            today = date.today()
            url = f"{_HISTORY_API_URL}/{today.month}/{today.day}"
            with httpx.Client(timeout=5.0) as client:
                response = client.get(url)
                response.raise_for_status()

            data = response.json()
            events: list = data.get("data", {}).get("Events", [])

            if not events:
                return _FALLBACK

            # Pick the first event and format it cleanly
            event = events[0]
            year = event.get("year", "")
            text = event.get("text", "").strip()
            return f"In {year}, {text}" if year else text

        except Exception as exc:
            logger.warning("HistoryProvider: API call failed — %s", exc)
            return _FALLBACK
