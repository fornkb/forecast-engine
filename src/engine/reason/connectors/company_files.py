"""The company's own forward-looking files: no network, nothing leaves the machine.

Two kinds, both plain CSV that an admin or an ERP export can write:

  * indicator  a monthly number that may move this company's sales (tourist arrivals, a
               price index, planned promotions per month, a customer's production plan).
               Past months let Python measure how sales reacted to it (sensitivity.py);
               months ahead are the outlook. Columns: month, value[, known_at].
  * notices    dated company evidence: a distributor's promotion notice, a confirmed order
               change, a lost listing. Each row becomes a quotable source for the review,
               like a news article. Columns: date, title, text[, source, url, customer, item].

`known_at` / `date` keep a past-dated review honest: rows not yet known on the review
date are ignored.
"""

from __future__ import annotations

import csv
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from engine.reason.connectors.http import ProviderError
from engine.reason.schemas import Article, Signal

MAX_ROWS = 5000
MAX_TEXT = 1200


def _path(driver, ctx) -> Path:
    value = str(driver.params.get("file") or "").strip()
    if not value:
        raise ProviderError("set the driver's file param to a CSV path")
    path = Path(value)
    if not path.is_absolute():
        if ctx.base_dir is None:
            raise ProviderError("relative file paths need the client's project folder")
        path = ctx.base_dir / path
    if not path.exists():
        raise ProviderError(f"file not found: {path}")
    return path


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(line for line in handle if not line.lstrip().startswith("#"))
        rows = []
        for number, row in enumerate(reader):
            if number >= MAX_ROWS:
                break
            rows.append({(k or "").strip().lower(): (v or "").strip() for k, v in row.items()})
    return rows


def _day(text: str) -> date | None:
    text = text.strip()
    if not text:
        return None
    try:
        return (
            date.fromisoformat(text[:10])
            if len(text) >= 10
            else date.fromisoformat(f"{text[:7]}-01")
        )
    except ValueError:
        return None


def indicator(driver, ctx) -> list[Signal]:
    path = _path(driver, ctx)
    column = str(driver.params.get("column") or "value").strip().lower()
    label = str(driver.params.get("label") or driver.id.replace("_", " "))
    unit = str(driver.params.get("unit") or "")
    review_day = ctx.as_of.date()
    series: dict[date, float] = {}
    skipped = 0
    for row in _rows(path):
        month = _day(row.get("month", "") or row.get("period", ""))
        known = _day(row.get("known_at", ""))
        if month is None or column not in row:
            continue
        if known is not None and known > review_day:
            skipped += 1  # published after the review date: not known then
            continue
        try:
            series[month.replace(day=1)] = float(row[column])
        except ValueError:
            continue
    if not series:
        raise ProviderError(f"no usable rows in {path.name} (need month and {column} columns)")
    ahead = [m for m in ctx.months if m in series]
    parts = [f"{m:%Y-%m} {series[m]:,.4g}{unit}" for m in ahead]
    summary = (
        f"{label} from {path.name}: {len(series)} months"
        + (f"; ahead: {', '.join(parts)}" if parts else "; no values for the forecast months")
        + (f"; {skipped} rows not yet known on the review date were ignored" if skipped else "")
    )
    return [
        Signal(
            driver_id=driver.id,
            kind="indicator",
            summary=summary,
            data={
                "label": label,
                "unit": unit,
                "file": path.name,
                "series": {m.strftime("%Y-%m"): v for m, v in sorted(series.items())},
            },
            source_ref=f"company file {path.name}",
        )
    ]


def notices(driver, ctx) -> list[Signal]:
    path = _path(driver, ctx)
    lookback = int(driver.params.get("lookback_days") or 120)
    review_day = ctx.as_of.date()
    earliest = review_day - timedelta(days=lookback)
    articles = []
    for number, row in enumerate(_rows(path)):
        day = _day(row.get("date", ""))
        title = " ".join(row.get("title", "").split())[:300]
        if day is None or not title or not (earliest <= day <= review_day):
            continue
        tags = "; ".join(f"{key}: {row[key]}" for key in ("customer", "item") if row.get(key))
        text = " ".join(row.get("text", "").split())[:MAX_TEXT]
        url = row.get("url", "")
        articles.append(
            Article(
                url=url
                if url.startswith(("http://", "https://"))
                else f"file:{path.name}#{number + 2}",
                title=title,
                source=row.get("source") or "company notice",
                published=datetime.combine(day, time(), tzinfo=UTC),
                snippet=((f"[{tags}] " if tags else "") + text)[:200],
                text=(f"[{tags}] " if tags else "") + text,
            )
        )
    return [
        Signal(
            driver_id=driver.id,
            kind="news",
            summary=f"{len(articles)} company notices from {path.name} in the last {lookback} days",
            data={"query": path.name, "provider": "company file"},
            articles=articles,
            source_ref=f"company file {path.name}",
        )
    ]


__all__ = ["indicator", "notices"]
