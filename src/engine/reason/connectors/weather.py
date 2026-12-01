"""Monthly seasonal outlook vs a 10-year normal, from Open-Meteo (ECMWF SEAS5 ensemble mean),
plus every past month's observed weather vs normal (to measure how sales reacted to it).

Daily values in the client's timezone are rolled up to calendar months. The
normal comes from Open-Meteo's historical archive for the same point. The
anomaly is indicative only: regional grid, no bias correction, model vs
reanalysis. Months beyond the outlook are reported as "no outlook".
"""

from __future__ import annotations

import os
from collections import defaultdict
from datetime import date

from engine.reason.connectors.http import HttpRequest, ProviderError, get_ok
from engine.reason.connectors.window import is_past, last_complete_month, now
from engine.reason.schemas import Signal
from engine.reason.sensitivity import history_window

SEASONAL_URL = "https://seasonal-api.open-meteo.com/v1/seasonal"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_DAILY = "temperature_2m_mean,precipitation_sum"


def _days_in_month(month: date) -> int:
    following = date(month.year + month.month // 12, month.month % 12 + 1, 1)
    return (following - month).days


def _monthly(payload: dict) -> dict[date, dict]:
    """{month: {"days": n, "temp": mean °C, "rain": total mm}} from a daily payload."""
    daily = payload.get("daily") or {}
    times, temps, rains = (
        daily.get("time", []),
        daily.get("temperature_2m_mean", []),
        daily.get("precipitation_sum", []),
    )
    buckets: dict[date, dict] = defaultdict(lambda: {"days": 0, "t": 0.0, "r": 0.0})
    for day, temp, rain in zip(times, temps, rains, strict=False):
        if temp is None or rain is None:
            continue
        month = date.fromisoformat(day).replace(day=1)
        bucket = buckets[month]
        bucket["days"] += 1
        bucket["t"] += float(temp)
        bucket["r"] += float(rain)
    return {
        month: {"days": b["days"], "temp": b["t"] / b["days"], "rain": b["r"]}
        for month, b in buckets.items()
        if b["days"]
    }


def _normals(history: dict[date, dict], first_year: int, last_year: int) -> dict[int, dict]:
    normals: dict[int, dict] = {}
    for calendar_month in range(1, 13):
        past = [
            v
            for m, v in history.items()
            if m.month == calendar_month and first_year <= m.year <= last_year and v["days"] >= 28
        ]
        if past:
            normals[calendar_month] = {
                "temp": sum(v["temp"] for v in past) / len(past),
                "rain": sum(v["rain"] for v in past) / len(past),
            }
    return normals


# Several drivers often watch the same region. One download per place and period serves them
# all (Open-Meteo refuses bursts with HTTP 429). Keyed by the transport object itself, so an
# injected test transport never shares answers with another.
_MEMO: dict[tuple, dict[date, dict]] = {}
_MEMO_LIMIT = 128


def _get_monthly(ctx, url: str, params: dict, timeout: float) -> dict[date, dict]:
    key = (ctx.http, url, tuple(sorted(params.items())))
    if key not in _MEMO:
        if len(_MEMO) >= _MEMO_LIMIT:
            _MEMO.pop(next(iter(_MEMO)))
        sent = {k: v for k, v in params.items() if not k.startswith("_")}
        _MEMO[key] = _monthly(get_ok(ctx.http, HttpRequest(url, sent), timeout).json())
    return _MEMO[key]


def _archive(ctx, source, point: dict, start: date, end: date) -> dict[date, dict]:
    if end < start:
        return {}
    request = {**point, "start_date": start.isoformat(), "end_date": end.isoformat()}
    return _get_monthly(ctx, ARCHIVE_URL, request, source.timeout_seconds)


def _month_end(month: date) -> date:
    return month.replace(day=_days_in_month(month))


def fetch(driver, ctx) -> list[Signal]:
    """Outlook vs normal for the forecast months, plus past months' weather vs normal.

    The past months let Python measure how this company's sales reacted to unusual
    weather (sensitivity.py). A review dated in the past never reads a live outlook: it
    gets none, or, when `past_outlook: observed`, the weather that actually happened
    (a best-case test, labelled as such).
    """
    source = ctx.sources.weather
    region = driver.region
    if not source.enabled:
        return []
    if region is None or region.latitude is None or region.longitude is None:
        raise ProviderError("the driver's region has no latitude/longitude in the profile")
    point = {
        "latitude": f"{region.latitude:.3f}",
        "longitude": f"{region.longitude:.3f}",
        "daily": _DAILY,
        "timezone": ctx.timezone,
    }
    past = is_past(ctx.as_of)
    last_year = ctx.as_of.year - 1
    first_normal = last_year - source.normal_years + 1
    observed_until = last_complete_month(ctx.as_of)
    span = history_window(ctx.history)
    start_year = min(first_normal, span[0].year if span else first_normal)
    history = _archive(ctx, source, point, date(start_year, 1, 1), _month_end(observed_until))
    normals = _normals(history, first_normal, last_year)

    outlook: dict[date, dict] = {}
    outlook_kind = "seasonal"
    if not past:
        seasonal = {**point, "models": "ecmwf_seas5_ensemble_mean", "forecast_days": "215"}
        url = SEASONAL_URL
        if source.access == "commercial":
            key = os.environ.get(source.api_key_env)
            if not key:
                raise ProviderError(f"missing Open-Meteo key: set {source.api_key_env}")
            url, seasonal["apikey"] = url.replace("://", "://customer-", 1), key
        # The review date is part of the key: a new day may bring a new outlook.
        outlook = _get_monthly(
            ctx, url, {**seasonal, "_day": ctx.as_of.date().isoformat()}, source.timeout_seconds
        )
    elif source.past_outlook == "observed" and ctx.months:
        outlook_kind = "observed"
        # Only months already observed today; later months stay without an outlook.
        today_limit = last_complete_month(now())
        last = min(ctx.months[-1], today_limit)
        outlook = _archive(ctx, source, point, ctx.months[0], _month_end(last))
    else:
        outlook_kind = "none"

    label = {
        "seasonal": "outlook",
        "observed": "outlook (perfect-outlook test)",
        "none": "outlook",
    }[outlook_kind]
    months, parts = [], []
    for month in ctx.months:
        name = month.strftime("%Y-%m")
        value, normal = outlook.get(month), normals.get(month.month)
        if value is None or normal is None:
            months.append({"period": name, "coverage": "none"})
            parts.append(
                f"{name}: no outlook for a past review date"
                if outlook_kind == "none"
                else f"{name}: no {label}"
            )
            continue
        complete = value["days"] >= _days_in_month(month) - 1
        entry = {
            "period": name,
            "coverage": "complete" if complete else "partial",
            "temp_c": round(value["temp"], 1),
            "temp_anomaly_c": round(value["temp"] - normal["temp"], 1),
            "rain_mm": round(value["rain"], 1) if complete else None,
            "rain_normal_mm": round(normal["rain"], 1),
        }
        if complete:
            entry["rain_anomaly_mm"] = round(value["rain"] - normal["rain"], 1)
        months.append(entry)
        rain = (
            f"rain {entry['rain_mm']:.0f} mm vs normal {entry['rain_normal_mm']:.0f} mm"
            if complete
            else f"partial month ({value['days']} days)"
        )
        parts.append(
            f"{name}: {entry['temp_c']}°C ({entry['temp_anomaly_c']:+.1f} vs normal), {rain}"
        )

    first_history = span[0] if span else date(first_normal, 1, 1)
    past_months = [
        {
            "period": m.strftime("%Y-%m"),
            "temp_anomaly_c": round(v["temp"] - normals[m.month]["temp"], 2),
            "rain_anomaly_mm": round(v["rain"] - normals[m.month]["rain"], 1),
        }
        for m, v in sorted(history.items())
        if first_history <= m <= observed_until
        and v["days"] >= _days_in_month(m) - 1
        and m.month in normals
    ]
    source_name = {
        "seasonal": "seasonal outlook (ECMWF SEAS5 mean, regional, not bias-corrected",
        "observed": (
            "outlook for a perfect-outlook test (the weather that actually happened, standing in "
            "for the seasonal outlook issued on the review date"
        ),
        "none": "no outlook for a past review date (no saved seasonal forecast",
    }[outlook_kind]
    return [
        Signal(
            driver_id=driver.id,
            kind="weather",
            summary=(
                f"{region.name} {source_name}; normal = {source.normal_years}-yr archive): "
                + "; ".join(parts)
            ),
            data={
                "region": region.id,
                "region_name": region.name,
                "months": months,
                "history": past_months,
                "outlook_kind": outlook_kind,
            },
            source_ref=SEASONAL_URL if outlook_kind == "seasonal" else ARCHIVE_URL,
        )
    ]
