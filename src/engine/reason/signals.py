"""Collect signals for every driver and decide what changed since the last run.

No model calls happen here. A driver whose signals did not change keeps last
month's finding at zero cost, which is the second largest saving after
reasoning per family:
  * news     changed when an article URL appears that no earlier run has seen
  * enso     changed when the NOAA alert status changes
  * weather  changed when a month's temperature or rain anomaly moves a bucket
  * calendar changed when festival months in the horizon change, or when the
             automatic holiday check finds a different set of moving holidays
  * measured changed when a measured effect moves by a full percent (this includes the
             automatic reaction of sales to unusual weather in a weather driver's region)
"""

from __future__ import annotations

from datetime import date

from engine.reason import sensitivity
from engine.reason import store as records
from engine.reason.connectors import CONNECTORS, NETWORK, Context, ProviderError
from engine.reason.connectors.scenario import ScenarioPack
from engine.reason.forecast import analog_uplifts, month_noise
from engine.reason.profile import ResolvedDriver
from engine.reason.schemas import DriverState, ReasonRun, Signal, digest
from engine.store.duckdb_store import EngineStore

MAX_SEEN_URLS = 500
# Analog months that moved by at least this much both up and down are not one effect
# (set above typical month-to-month noise, so a noisy but real dip still counts).
MIXED_PCT = 4.0
# A measured effect must exceed this many standard errors of ordinary monthly noise.
NOISE_SIGMAS = 2.0
# Failures caused by the profile's own setup (mixed analog months, a country without a
# holiday calendar): reported as setup notes, not as a source that failed this month.
SETUP_KINDS = frozenset({"measured", "holidays"})


def _rain_bucket(entry: dict) -> str:
    if entry.get("rain_mm") is None or not entry.get("rain_normal_mm"):
        return "?"
    ratio = entry["rain_mm"] / entry["rain_normal_mm"]
    return next(
        label
        for limit, label in (
            (0.5, "vdry"),
            (0.8, "dry"),
            (1.2, "norm"),
            (1.5, "wet"),
            (99e9, "vwet"),
        )
        if ratio < limit
    )


def fingerprint(signals: list[Signal]) -> str:
    """What counts as "changed" for everything except news (news uses seen URLs)."""
    parts = []
    for signal in signals:
        if not signal.ok:
            parts.append(("error", signal.error))
        elif signal.kind == "enso":
            parts.append(("enso", str(signal.data.get("status", "")).lower()))
        elif signal.kind == "weather":
            parts.append(
                (
                    "weather",
                    [
                        (m["period"], round(2 * m.get("temp_anomaly_c", 0)) / 2, _rain_bucket(m))
                        for m in signal.data.get("months", [])
                        if m.get("coverage") != "none"
                    ],
                )
            )
        elif signal.kind == "calendar":
            parts.append(("calendar", signal.data.get("in_horizon")))
        elif signal.kind == "indicator":
            parts.append(("indicator", sorted((signal.data.get("series") or {}).items())))
        elif signal.kind == "measured":
            parts.append(
                (
                    "measured",
                    signal.data.get("family_id"),
                    signal.data.get("variable", ""),
                    round(signal.data.get("uplift_pct", 0)),
                    sorted(
                        (month, round(entry.get("pct", 0)))
                        for month, entry in (signal.data.get("by_month") or {}).items()
                    ),
                )
            )
    return digest(sorted(parts, key=str))


def measured_from_params(driver: ResolvedDriver, ctx: Context) -> list[Signal]:
    """`analog_periods: [2024-03, 2024-04]` on any driver = "measure what happened last time"."""
    periods = driver.params.get("analog_periods")
    if not periods:
        return []
    months = []
    for value in [periods] if isinstance(periods, str) else periods:
        try:  # written by people and by the onboarding model: skip anything not YYYY-MM
            months.append(date.fromisoformat(f"{str(value).strip()[:7]}-01"))
        except ValueError:
            continue
    if not months:
        return []
    label = driver.params.get("analog_label", "the analog months")
    if isinstance(label, list):
        label = ", ".join(str(x) for x in label)
    signals = []
    for family_id in driver.families:
        per_month = analog_uplifts(ctx.history.get(family_id, {}), months)
        if not per_month:
            continue
        values = [u for _, u in per_month]
        if max(values) >= MIXED_PCT and min(values) <= -MIXED_PCT:
            # An average of a rise and a fall is no effect at all: say so instead.
            detail = ", ".join(f"{m:%Y-%m} {u:+.1f}%" for m, u in per_month)
            signals.append(
                Signal(
                    driver_id=driver.id,
                    kind="measured",
                    summary=f"{family_id}: not measured",
                    data={"family_id": family_id},
                    ok=False,
                    error=(
                        f"{family_id} moved in opposite directions in the listed months "
                        f"({detail}); list months of one direction in analog_periods"
                    ),
                    source_ref="client sales history",
                )
            )
            continue
        uplift, used = round(sum(values) / len(values), 1), len(values)
        # Is it more than ordinary month-to-month wandering? An average of n months
        # wanders by noise / sqrt(n); an effect counts as measured beyond ~2 of those.
        noise = month_noise(ctx.history.get(family_id, {}), set(months))
        margin = None if noise is None else round(NOISE_SIGMAS * noise / used**0.5, 1)
        significant = margin is None or abs(uplift) >= margin
        if margin is None:
            verdict = "normal variation could not be measured (too little history)"
        elif significant:
            verdict = f"beyond normal variation (±{margin:g}% for {used} month(s))"
        else:
            verdict = (
                f"within normal variation (±{margin:g}% for {used} month(s)): "
                "not a reliable measure of this effect"
            )
        signals.append(
            Signal(
                driver_id=driver.id,
                kind="measured",
                summary=(
                    f"Measured in this company's sales: {family_id} ran {uplift:+.1f}% in "
                    f"{label} ({', '.join(m.strftime('%Y-%m') for m in months)}) vs the same "
                    f"months in other years, trend removed ({used} months); {verdict}"
                ),
                data={
                    "family_id": family_id,
                    "uplift_pct": uplift,
                    "months_used": used,
                    "periods": [m.strftime("%Y-%m") for m, _ in per_month],
                    "noise_pct": noise,
                    "margin_pct": margin,
                    "significant": significant,
                },
                source_ref="client sales history",
            )
        )
    return signals


def _series(entries: list[dict], key: str) -> dict[date, float]:
    out = {}
    for entry in entries:
        value = entry.get(key)
        if value is None or entry.get("coverage") == "none":
            continue
        out[date.fromisoformat(f"{entry['period']}-01")] = float(value)
    return out


MONTH_NAMES = {
    name: number
    for number in range(1, 13)
    for name in (
        date(2000, number, 1).strftime("%b").lower(),
        date(2000, number, 1).strftime("%B").lower(),
    )
}


def driver_months(driver: ResolvedDriver) -> set[int] | None:
    """The calendar months a driver's mechanism applies to (`months` param), or None = all.

    Accepts numbers or month names: [11, 12, 1, 2], "11,12,1,2", "Nov, Dec, Jan, Feb".
    """
    value = driver.params.get("months")
    if value in (None, "", []):
        return None
    items = value if isinstance(value, list) else str(value).split(",")
    found = set()
    for item in items:
        text = str(item).strip().lower()
        if text.isdigit() and 1 <= int(text) <= 12:
            found.add(int(text))
        elif text[:3] in MONTH_NAMES:
            found.add(MONTH_NAMES[text[:3]])
    return found or None


def _scoped(driver: ResolvedDriver, months: list[date]) -> list[date]:
    allowed = driver_months(driver)
    return months if allowed is None else [m for m in months if m.month in allowed]


WEATHER_WORDS = {
    "temperature": "temp",
    "temp": "temp",
    "heat": "temp",
    "cold": "temp",
    "rain": "rain",
    "rainfall": "rain",
    "precipitation": "rain",
}
NO_MEASURE = {"none", "off", "no", "false"}


def driver_weather(driver: ResolvedDriver) -> tuple[list[str], bool]:
    """Which weather a driver's mechanism is about (`measure` param), and whether it said so.

    "temperature", "rain", "temperature,rain" or a list; "none" = measure no reaction (a
    mechanism about supply or cost, not about how much customers buy). Unset = both.
    """
    value = driver.params.get("measure")
    if value is False:  # YAML reads a bare `no` / `off` as false
        return [], True
    if value in (None, "", []):
        return ["temp", "rain"], False
    items = value if isinstance(value, list) else str(value).replace(";", ",").split(",")
    words = [str(item).strip().lower() for item in items]
    if any(word in NO_MEASURE for word in words):
        return [], True
    found = list(dict.fromkeys(WEATHER_WORDS[w] for w in words if w in WEATHER_WORDS))
    return (found, True) if found else (["temp", "rain"], False)


def reactions_from_weather(
    driver: ResolvedDriver, signals: list[Signal], ctx: Context
) -> list[sensitivity.Reaction]:
    """How each family's sales reacted to unusual weather in the driver's region in past
    months, in the mechanism's own months, for the weather it is about. Both directions."""
    wanted, said = driver_weather(driver)
    months = _scoped(driver, ctx.months)
    if not wanted or not months:
        return []
    found = []
    for signal in signals:
        if signal.kind != "weather" or not signal.ok or not signal.data.get("history"):
            continue
        place = f"{signal.data.get('region_name') or signal.data.get('region')} weather"
        label = (
            "outlook (perfect-outlook test)"
            if signal.data.get("outlook_kind") == "observed"
            else "outlook"
        )
        history = signal.data["history"]
        outlook = signal.data.get("months", [])
        variables = {
            "temp": sensitivity.Variable(
                key="temp",
                label="temperature",
                unit="°C",
                place=place,
                history=_series(history, "temp_anomaly_c"),
                outlook=_series(outlook, "temp_anomaly_c"),
                outlook_label=label,
                poolable=True,
            ),
            "rain": sensitivity.Variable(
                key="rain",
                label="rain",
                unit=" mm",
                place=place,
                history=_series(history, "rain_anomaly_mm"),
                outlook=_series(outlook, "rain_anomaly_mm"),
                outlook_label=label,
                step=10.0,
                poolable=True,
            ),
        }
        for key in wanted:
            found += sensitivity.plan(
                driver.id,
                driver.families,
                variables[key],
                months,
                signal.source_ref,
                season=driver_months(driver),
                # Unasked rain with no usable reaction adds noise, not evidence: drop it. A
                # check the mechanism asked for stays visible, so "checked" is shown.
                show_empty=said or key == "temp",
            )
    return found


def reactions_from_indicator(
    driver: ResolvedDriver, signals: list[Signal], ctx: Context
) -> list[sensitivity.Reaction]:
    """How each family's sales reacted to a company indicator running above or below its own
    trend and season, applied to the indicator's values for the forecast months."""
    span = sensitivity.history_window(ctx.history)
    months = _scoped(driver, ctx.months)
    if span is None or not months:
        return []
    found = []
    for signal in signals:
        if signal.kind != "indicator" or not signal.ok:
            continue
        series = {
            date.fromisoformat(f"{month}-01"): float(value)
            for month, value in signal.data.get("series", {}).items()
        }
        history, ahead = sensitivity.surprises(series, span[1])
        step = driver.params.get("step")
        found += sensitivity.plan(
            driver.id,
            driver.families,
            sensitivity.Variable(
                key="indicator",
                label=str(signal.data.get("label") or driver.id),
                unit=str(signal.data.get("unit") or ""),
                place=f"company file {signal.data.get('file')}",
                history=history,
                outlook={m: v for m, v in ahead.items() if m in months},
                outlook_label="value ahead",
                step=float(step) if step else 1.0,
            ),
            months,
            signal.source_ref,
            season=driver_months(driver),
        )
    return found


def measured_from_weather(driver: ResolvedDriver, signals: list[Signal], ctx: Context):
    """Weather reactions of one driver judged on their own (`collect` judges all together)."""
    return sensitivity.finish(reactions_from_weather(driver, signals, ctx), ctx.history)


def measured_from_indicator(driver: ResolvedDriver, signals: list[Signal], ctx: Context):
    """Indicator reactions of one driver judged on their own (`collect` judges all together)."""
    return sensitivity.finish(reactions_from_indicator(driver, signals, ctx), ctx.history)


def _fetch(
    name: str, driver: ResolvedDriver, ctx: Context, store: EngineStore, cache_hours: int
) -> tuple[list[Signal], bool]:
    key = digest(
        [
            name,
            driver.id,
            driver.query,
            driver.params,
            ctx.months,
            ctx.as_of.date(),
            ctx.timezone,
            ctx.sources.model_dump(mode="json"),
        ]
    )
    cached = records.cache_get(store, key, cache_hours) if name in NETWORK else None
    if cached is not None:
        return cached, True
    signals = CONNECTORS[name](driver, ctx)
    # Only complete answers are cached: a failed search must be retried next time, not
    # replayed from the cache for hours.
    if name in NETWORK and all(signal.ok for signal in signals):
        records.cache_put(store, key, signals)
    return signals, False


def collect(
    drivers: list[ResolvedDriver],
    ctx: Context,
    store: EngineStore,
    previous: ReasonRun | None,
    *,
    scenario: ScenarioPack | None = None,
    cache_hours: int = 12,
) -> tuple[list[DriverState], dict]:
    """Return one DriverState per driver plus counts of live fetches and cache hits."""
    before = {state.driver_id: state for state in (previous.drivers if previous else [])}
    states, stats = [], {"fetched": 0, "cached": 0, "scenario": 0, "errors": 0}
    gathered: list[tuple[ResolvedDriver, list[Signal]]] = []
    reactions: list[sensitivity.Reaction] = []
    for driver in drivers:
        signals: list[Signal] = []
        if driver.error:
            signals.append(
                Signal(
                    driver_id=driver.id,
                    kind="news",
                    summary="driver not usable",
                    ok=False,
                    error=driver.error,
                )
            )
        else:
            for name in driver.template.connectors:
                if scenario is not None and name in NETWORK:
                    signals += scenario.signals(driver.id, "news" if name == "scan" else name)
                    stats["scenario"] += 1
                    continue
                try:
                    found, hit = _fetch(name, driver, ctx, store, cache_hours)
                    signals += found
                    stats["cached" if hit else "fetched"] += 1
                except (ProviderError, ValueError, KeyError) as exc:
                    stats["errors"] += 1
                    signals.append(
                        Signal(
                            driver_id=driver.id,
                            kind=name,
                            summary=f"{name} failed",
                            ok=False,
                            error=str(exc)[:200],
                        )
                    )
            signals += measured_from_params(driver, ctx)
            reactions += reactions_from_weather(driver, signals, ctx)
            reactions += reactions_from_indicator(driver, signals, ctx)
        gathered.append((driver, signals))

    # Every reaction tested in this review is judged together: the more tests on a family,
    # the higher the bar for calling one of them clear (sensitivity.finish).
    measured: dict[str, list[Signal]] = {}
    for signal in sensitivity.finish(reactions, ctx.history):
        measured.setdefault(signal.driver_id, []).append(signal)

    for driver, found in gathered:
        signals = found + measured.get(driver.id, [])
        old = before.get(driver.id)
        seen_before = set(old.seen_urls) if old else set()
        urls = [a.url for s in signals if s.ok for a in s.articles]
        new_urls = [url for url in urls if url not in seen_before]
        mark = fingerprint(signals)
        usable = [s for s in signals if s.ok and (s.kind != "news" or s.articles)]
        if not any(s.ok for s in signals):
            status = "error"
        elif not usable:
            status = "no_data"
        elif old is None or new_urls or mark != old.fingerprint:
            status = "changed"
        else:
            status = "unchanged"
        seen = list(dict.fromkeys([*urls, *(old.seen_urls if old else [])]))[:MAX_SEEN_URLS]
        states.append(
            DriverState(
                driver_id=driver.id,
                status=status,
                fingerprint=mark,
                signals=signals,
                seen_urls=seen,
            )
        )
    return states, stats


def new_articles(state: DriverState, previous: ReasonRun | None):
    """Articles a model has not seen in an earlier run (old ones were already reasoned about)."""
    old = next(
        (s for s in (previous.drivers if previous else []) if s.driver_id == state.driver_id), None
    )
    seen = set(old.seen_urls) if old else set()
    return [a for s in state.signals if s.ok for a in s.articles if a.url not in seen]


__all__ = ["collect", "fingerprint", "new_articles"]
