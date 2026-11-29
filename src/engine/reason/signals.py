"""Collect signals for every driver and decide what changed since the last run.

No model calls happen here. A driver whose signals did not change keeps last
month's finding at zero cost, which is the second largest saving after
reasoning per family:
  * news     changed when an article URL appears that no earlier run has seen
  * enso     changed when the NOAA alert status changes
  * weather  changed when a month's temperature or rain anomaly moves a bucket
  * calendar changed when festival months in the horizon change, or when the
             automatic holiday check finds a different set of moving holidays
  * measured changed when a measured effect moves by a full percent
"""

from __future__ import annotations

from datetime import date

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
        elif signal.kind == "measured":
            parts.append(
                ("measured", signal.data.get("family_id"), round(signal.data.get("uplift_pct", 0)))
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
