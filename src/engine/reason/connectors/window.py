"""What a review dated in the past may know: the honest time window for every source.

A review can be dated in the past (`--as-of`) to test what the system would have said
then. Every connector must then see only what existed on that date: news published
before it, weather observed before it, and no live outlook issued later.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

# A review dated within this many days of today counts as live (sources answer for today).
LIVE_SLACK_DAYS = 3
# Open-Meteo's archive trails real time by about five days.
ARCHIVE_LAG_DAYS = 6


def now() -> datetime:
    return datetime.now(UTC)


def is_past(as_of: datetime) -> bool:
    """True when the review date is clearly before today: live sources would leak the future."""
    return as_of < now() - timedelta(days=LIVE_SLACK_DAYS)


def news_window(as_of: datetime, lookback_days: int) -> tuple[date, date]:
    """First and last day of news a review may read (inclusive)."""
    end = as_of.date()
    return end - timedelta(days=lookback_days), end


def last_complete_month(as_of: datetime) -> date:
    """The last calendar month whose observed weather was complete on the review date."""
    usable = (as_of - timedelta(days=ARCHIVE_LAG_DAYS)).date()
    first_of_month = usable.replace(day=1)
    if usable.month == 12:
        following = date(usable.year + 1, 1, 1)
    else:
        following = date(usable.year, usable.month + 1, 1)
    if usable == following - timedelta(days=1):
        return first_of_month  # the whole month is already observed
    previous = first_of_month - timedelta(days=1)
    return previous.replace(day=1)


def published_in_time(published: datetime | None, as_of: datetime, past: bool) -> bool:
    """An article may be used when it was published by the review date.

    For a past review an undated article is dropped: nothing shows it existed then.
    """
    if published is None:
        return not past
    return published <= as_of + timedelta(hours=12)


__all__ = [
    "ARCHIVE_LAG_DAYS",
    "is_past",
    "last_complete_month",
    "news_window",
    "now",
    "published_in_time",
]
