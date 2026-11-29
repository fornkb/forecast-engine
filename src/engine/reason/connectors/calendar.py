"""Festival and holiday dates (offline, from the `holidays` package or explicit dates).

Two things a seasonal forecast can get wrong: a festival that moves to a
different month than last year, and how big the festival effect really is. The
second is measured from the client's own history, so the model can cite a
number that came from the company's data rather than guess one.

`fetch` serves a festival driver someone put on the watch list. `moving` is the
automatic check every review runs: it tests every public holiday of the
company's country against the company's own sales, and reports only holidays
with an effect beyond normal variation that fall differently in the forecast
months. No holiday names are written into the engine.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import date, timedelta

from engine.reason.connectors.http import ProviderError
from engine.reason.forecast import analog_comparisons, analog_uplift, full_years
from engine.reason.schemas import Signal

MIN_FESTIVAL_MONTHS = 3


def festival_dates(name: str, country: str, years: range, explicit: list[str]) -> list[date]:
    if explicit:
        return sorted(date.fromisoformat(value) for value in explicit)
    try:
        import holidays
    except ImportError:
        raise ProviderError("the `holidays` package is not installed") from None
    if not country:
        raise ProviderError("festival driver needs a country (region country or `country` param)")
    found = holidays.country_holidays(country.upper(), years=list(years))
    needle = name.lower()
    return sorted(day for day, label in found.items() if needle in label.lower())


def fetch(driver, ctx) -> list[Signal]:
    params = driver.params
    name = str(params["festival"])
    explicit = params.get("dates") or []
    explicit = [explicit] if isinstance(explicit, str) else list(explicit)
    history_years = [m.year for series in ctx.history.values() for m in series]
    first = min([*history_years, ctx.months[0].year - 1])
    years = range(first, ctx.months[-1].year + 1)
    dates = festival_dates(name, str(params.get("country") or ""), years, explicit)
    if not dates:
        raise ProviderError(f"no dates found for festival '{name}'")
    by_year = {day.year: day for day in dates}
    lines, shifts = [], []
    for month in ctx.months:
        day = by_year.get(month.year)
        if day is None or day.month != month.month:
            continue
        before = by_year.get(month.year - 1)
        moved = before is not None and before.month != month.month
        shifts.append(
            {
                "month": month.strftime("%Y-%m"),
                "date": day.isoformat(),
                "last_year": before.isoformat() if before else None,
                "moved": moved,
            }
        )
        lines.append(
            f"{name} {day.isoformat()} falls in {month:%b %Y}"
            + (f"; last year it was {before.isoformat()} ({before:%b})" if before else "")
            + (" — moved month vs last year" if moved else "")
        )
    signals = [
        Signal(
            driver_id=driver.id,
            kind="calendar",
            summary="; ".join(lines) or f"{name} does not fall in the forecast months",
            data={"festival": name, "in_horizon": shifts},
            source_ref="holidays" if not explicit else "profile dates",
        )
    ]
    festival_months = [day.replace(day=1) for day in dates]
    for family_id in driver.families:
        history = ctx.history.get(family_id, {})
        past = [month for month in festival_months if month in history]
        measured = analog_uplift(history, past) if past else None
        if measured is None:
            continue
        uplift, used = measured
        if used < MIN_FESTIVAL_MONTHS:
            continue  # two festival months of history measure noise, not the festival
        signals.append(
            Signal(
                driver_id=driver.id,
                kind="measured",
                summary=(
                    f"Measured in this company's sales: {family_id} ran {uplift:+.1f}% in "
                    f"{name} months vs the same months without {name} ({used} months of history)"
                ),
                data={"family_id": family_id, "uplift_pct": uplift, "months_used": used},
                source_ref="client sales history",
            )
        )
    return signals


# --------------------------------------------------------------------------- automatic check

# When a holiday's sales happen, relative to its date (first day, last day). The data picks one.
WINDOWS: dict[str, tuple[int, int]] = {
    "on the day": (0, 0),
    "in the week before": (-7, -1),
    "in the 2 weeks before": (-14, -1),
    "in the 3 weeks before": (-21, -1),
    "in the 4 weeks before": (-28, -1),
    "in the week after": (0, 6),
}
# Chance of reporting a holiday with no real effect, across everything tested in one review.
FALSE_ALARM = 0.05
FAMILY_SIGMAS = 2.0  # a family's own effect must be this many standard errors from zero
# With several product families, a holiday must show in at least this many of them: an
# effect in one family alone is more likely a one-off in that family (weather, a big order).
MIN_FAMILIES = 2
MIN_SHIFT_PCT = 1.0  # smaller month-to-month shifts are not worth a finding
MAX_HOLIDAYS = 4
MIN_MONTHS = 12
MIN_DEGREES = 5  # months left over to judge normal variation, after the comparisons


def _name(label: str) -> str:
    """'Diwali (Deepavali)' -> 'Diwali'; 'Id-ul-Fitr (estimated)' -> 'Id-ul-Fitr'."""
    return " ".join(re.sub(r"[(].*?[)]", " ", label).split())


def public_holidays(country: str, years: range) -> dict[str, list[date]]:
    """Every public holiday with a date in each of these years, by name."""
    try:
        import holidays
    except ImportError:
        raise ProviderError("the `holidays` package is not installed") from None
    try:
        found = holidays.country_holidays(country.upper(), years=list(years))
    except (KeyError, NotImplementedError):
        raise ProviderError(f"no public-holiday calendar for country '{country}'") from None
    dates: dict[str, set[date]] = defaultdict(set)
    for day, label in found.items():
        for part in str(label).split(";"):  # two holidays on one day share one label
            if name := _name(part):
                dates[name].add(day)
    # A holiday missing from some years would look like a holiday that moved.
    wanted = set(years)
    return {name: sorted(days) for name, days in dates.items() if {d.year for d in days} >= wanted}


def exposure(dates: list[date], window: tuple[int, int]) -> dict[date, float]:
    """Share of each holiday period that falls in each month (one whole period = 1.0)."""
    first, last = window
    shares: dict[date, float] = defaultdict(float)
    for day in dates:
        span = [day + timedelta(days=offset) for offset in range(first, last + 1)]
        for when in span:
            shares[when.replace(day=1)] += 1 / len(span)
    return dict(shares)


def chi2_sf(x: float, k: int) -> float:
    """P(X > x) for a chi-square variable with k degrees of freedom."""
    if x <= 0 or k <= 0:
        return 1.0
    half = x / 2
    if k % 2 == 0:
        term = total = 1.0
        for i in range(1, k // 2):
            term *= half / i
            total += term
        return min(1.0, math.exp(-half) * total)
    total = math.erfc(math.sqrt(half))
    term = 2 * math.sqrt(half / math.pi)
    for i in range(1, (k + 1) // 2):
        total += math.exp(-half) * term
        term *= half / (i + 0.5)
    return min(1.0, total)


Fit = tuple[float, float, list[tuple[date, float]]]


def _fit(
    rows: list[tuple[date, float, list[int]]], shares: dict[date, float], residual
) -> Fit | None:
    """Least-squares effect of one whole holiday period on a month's uplift.

    Each month's uplift (vs the same month in other years) is set against how much more
    of the holiday period it held than those years did. Returns (effect %, standard error,
    [(month, exposure difference)]), or None when the holiday never falls differently.
    """
    pairs = []
    for month, _, years in rows:
        past = sum(shares.get(date(y, month.month, 1), 0.0) for y in years) / len(years)
        pairs.append((month, residual[month], shares.get(month, 0.0) - past))
    spread = sum(d * d for _, _, d in pairs)
    # Months of one calendar month are compared with each other, so each calendar month
    # uses up one degree of freedom (with two years, Nov 2024 and Nov 2025 are one fact).
    degrees = len(pairs) - 1 - len({month.month for month, _, _ in pairs})
    if spread < 1e-6 or len(pairs) < MIN_MONTHS or degrees < MIN_DEGREES:
        return None
    effect = sum(u * d for _, u, d in pairs) / spread
    variance = sum((u - effect * d) ** 2 for _, u, d in pairs) / degrees
    if variance <= 0:
        return None
    return effect, (variance / spread) ** 0.5, [(m, d) for m, _, d in pairs]


def _pick(rows, residual, candidates, tests: int, chosen: list) -> tuple | None:
    """The holiday (and sales window) that best explains what is left, if it beats chance."""
    best = None
    needed = MIN_FAMILIES if len(rows) > MIN_FAMILIES else 1
    for name, label, shares in candidates:
        if any(name == picked[0] for picked in chosen):
            continue
        fits = {f: fit for f in rows if (fit := _fit(rows[f], shares, residual[f]))}
        if sum(abs(effect) >= FAMILY_SIGMAS * se for effect, se, _ in fits.values()) < needed:
            continue
        chi = sum((effect / se) ** 2 for effect, se, _ in fits.values())
        # Bonferroni: the chance that the best of `tests` holiday/window pairs looks this
        # strong with no real effect behind it.
        p = chi2_sf(chi, len(fits)) * tests
        if best is None or p < best[0]:
            best = (p, name, label, shares, fits)
    return best if best is not None and best[0] < FALSE_ALARM else None


def moving(driver, ctx) -> list[Signal]:
    """Public holidays whose effect on this company's sales is measurable and moves."""
    country = str(driver.params.get("country") or "")
    if not country:
        raise ProviderError("the holiday check needs the company's country (a region country)")
    known = set()
    for value in driver.params.get("exclude_months", []):
        try:
            known.add(date.fromisoformat(f"{str(value)[:7]}-01"))
        except ValueError:
            continue
    skip = [str(name).lower() for name in driver.params.get("skip", []) if str(name).strip()]
    history = {f: ctx.history[f] for f in driver.families if ctx.history.get(f)}
    if not history or not ctx.months:
        raise ProviderError("no sales history to measure holidays against")
    first = min(month.year for series in history.values() for month in series)
    calendar = {
        name: days
        for name, days in public_holidays(country, range(first, ctx.months[-1].year + 1)).items()
        if not any(word in name.lower() or name.lower() in word for word in skip)
    }

    # Each family's single-month uplifts. Months the watch list marks as unusual for other
    # reasons (its analog months) are left out, so they are not mistaken for a holiday.
    rows = {
        family: [
            found
            for month in sorted(series)
            if month not in known
            for found in analog_comparisons(series, [month], known - {month})
        ]
        for family, series in history.items()
    }
    residual = {family: {m: u for m, u, _ in found} for family, found in rows.items()}
    candidates = [
        (name, label, exposure(days, window))
        for name, days in calendar.items()
        for label, window in WINDOWS.items()
    ]
    tests = sum(
        1 for _, _, shares in candidates if any(_fit(rows[f], shares, residual[f]) for f in rows)
    )
    chosen = []
    while tests and len(chosen) < MAX_HOLIDAYS:
        best = _pick(rows, residual, candidates, tests, chosen)
        if best is None:
            break
        _, name, label, shares, fits = best
        chosen.append((name, label, shares, fits))
        for family, (effect, _, diffs) in fits.items():
            for month, diff in diffs:  # take this holiday out before testing the next one
                residual[family][month] -= effect * diff

    signals, found_lines = [], []
    for name, label, shares, fits in chosen:
        moved = False
        for family, (effect, se, diffs) in fits.items():
            if abs(effect) < FAMILY_SIGMAS * se:
                continue  # the holiday matters overall, but not measurably for this family
            series = history[family]
            years = full_years(series)
            for month in ctx.months:
                past_years = [
                    y
                    for y in sorted(years)
                    if y != month.year
                    and date(y, month.month, 1) in series
                    and date(y, month.month, 1) not in known
                ]
                if not past_years:
                    continue
                now = shares.get(month, 0.0)
                past = sum(shares.get(date(y, month.month, 1), 0.0) for y in past_years) / len(
                    past_years
                )
                shift = round(effect * (now - past), 1)
                if abs(shift) < MIN_SHIFT_PCT:
                    continue
                moved = True
                last = shares.get(date(month.year - 1, month.month, 1), 0.0)
                spread = abs(now - past) * FAMILY_SIGMAS * se
                low, high = sorted((round(shift - spread, 1), round(shift + spread, 1)))
                versus = "those years" if len(past_years) > 1 else str(past_years[0])
                compared = (
                    f"{past:.0%} in {past_years[0]}"
                    if len(past_years) == 1
                    else f"{past:.0%} on average in {', '.join(str(y) for y in past_years)}"
                    + (f" ({last:.0%} in {month.year - 1})" if month.year - 1 in past_years else "")
                )
                signals.append(
                    Signal(
                        driver_id=driver.id,
                        kind="measured",
                        summary=(
                            f"Measured in this company's sales: {family} sales change "
                            f"{effect:+.1f}% (±{FAMILY_SIGMAS * se:.1f}%) when a whole {name} "
                            f"period falls in one month (sales {label} {name}, "
                            f"{len(diffs)} months of history). {month:%b %Y} holds "
                            f"{now:.0%} of the {name} period vs {compared}: "
                            f"{shift:+.1f}% vs {versus} "
                            f"(likely {low:+.1f}% to {high:+.1f}%)"
                        ),
                        data={
                            "family_id": family,
                            "uplift_pct": shift,
                            "months": [month.strftime("%Y-%m")],
                            "periods": [f"{name}:{month:%Y-%m}"],
                            "signed": True,
                            "significant": True,
                            "holiday": name,
                            "window": label,
                            "effect_pct": round(effect, 1),
                            "margin_pct": round(FAMILY_SIGMAS * se, 1),
                            "months_used": len(diffs),
                            "share": round(now, 2),
                            "share_past": round(past, 2),
                            "share_last_year": round(last, 2),
                            "shift_low_pct": low,
                            "shift_high_pct": high,
                        },
                        source_ref="client sales history + public holiday calendar",
                    )
                )
        found_lines.append(
            f"{name} (sales {label} it"
            + ("" if moved else "; no change in the forecast months")
            + ")"
        )
    moving_names = sorted({s.data["holiday"] for s in signals})
    summary = (
        f"Tested {len(calendar)} public holidays of {country.upper()} against this company's "
        "sales. "
        + (
            f"Measurable effect: {'; '.join(found_lines)}."
            if found_lines
            else "None had an effect beyond normal variation."
        )
        + (
            f" Falls differently in the forecast months than in past years: "
            f"{', '.join(moving_names)}."
            if moving_names
            else ""
        )
    )
    return [
        Signal(
            driver_id=driver.id,
            kind="calendar",
            summary=summary,
            data={
                "country": country.upper(),
                "tested": len(calendar),
                "found": [picked[0] for picked in chosen],
                "in_horizon": moving_names,
            },
            source_ref="public holiday calendar",
        ),
        *signals,
    ]
