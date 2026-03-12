"""Service layer for the Daily Learning feature.

Aggregates content from all providers and caches the result for the
duration of the calendar day to avoid redundant external API calls.
"""

import logging
from datetime import date, datetime, timezone
from typing import Any

from app.providers.history_provider import HistoryProvider
from app.providers.word_provider import WordProvider
from app.providers.science_provider import ScienceProvider
from app.providers.moral_provider import MoralProvider

logger = logging.getLogger(__name__)

# In-memory cache: { "daily_learning:YYYY-MM-DD": {"data": {...}, "cached_at": datetime} }
_cache: dict[str, dict[str, Any]] = {}


def _cache_key(for_date: date) -> str:
    return f"daily_learning:{for_date.isoformat()}"


def _is_cache_valid(entry: dict[str, Any]) -> bool:
    """Return True if the cached entry still belongs to today."""
    cached_at: datetime = entry["cached_at"]
    return cached_at.date() == date.today()


class DailyLearningService:
    """Orchestrates all daily learning providers and handles caching."""

    @staticmethod
    def get_daily_learning() -> dict[str, Any]:
        """Return combined daily learning content for today.

        Results are cached in memory for the remainder of the calendar day so
        that repeated calls within the same day return consistent content and
        avoid unnecessary external API requests.

        Returns:
            dict with keys:
                - ``history_today`` (str)
                - ``word_of_the_day`` (dict: word, meaning)
                - ``science_fact`` (str)
                - ``moral_of_the_day`` (dict: quote, author)
        """
        today = date.today()
        key = _cache_key(today)

        cached = _cache.get(key)
        if cached and _is_cache_valid(cached):
            logger.debug("DailyLearningService: returning cached content for %s", today)
            return cached["data"]

        logger.info("DailyLearningService: fetching fresh content for %s", today)
        data = DailyLearningService._fetch_all()

        _cache.clear()  # keep only the current day; discard any stale entries
        _cache[key] = {"data": data, "cached_at": datetime.now(timezone.utc)}

        return data

    @staticmethod
    def _fetch_all() -> dict[str, Any]:
        """Call every provider and aggregate results.

        Each provider is called independently so a failure in one does not
        prevent the others from returning their data.
        """
        results: dict[str, Any] = {}

        for label, fetch in [
            ("history_today", HistoryProvider.get_daily_item),
            ("word_of_the_day", WordProvider.get_daily_item),
            ("science_fact", ScienceProvider.get_daily_item),
            ("moral_of_the_day", MoralProvider.get_daily_item),
        ]:
            try:
                results[label] = fetch()
            except Exception as exc:
                logger.error("DailyLearningService: provider '%s' raised — %s", label, exc)
                results[label] = None  # always include the key, even on failure

        return results
