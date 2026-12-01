"""How strongly this company's sales react to an outside number that moves away from normal.

The forecasting model already knows what is normal (season and trend). What it cannot see
is a surprise: a month hotter than usual, a tourist season above normal. Here Python
measures, from the company's own past months, how much a family's sales moved for each
unit of surprise, then applies that to the outlook:

    change in sales ≈ how unusual the outside number will be × how strongly sales react

The fit is plain least squares on log sales with a trend and one dummy per calendar month,
so normal seasonality and growth are taken out first. The reaction is estimated only in the
calendar months the mechanism names (its season: a winter effect is not diluted by summer
months), or, when it names none, in a window around each forecast month, using every year of
history. Both directions count: a month colder than normal moves sales the opposite way to a
warmer one.

Three guards keep chance from passing as an effect:
  * one mechanism, one test: a driver that names its season and its outside number (which
    weather) is measured once, not in every window and for every number; copies of one check
    in several regions are averaged and measured once;
  * the bar for "clear" rises with how many reactions were tested on a family in one review
    (Bonferroni, as in the holiday check): test thirty weather series against one family and
    one or two will look strong by chance alone;
  * a reaction's size is pulled toward zero by its own noise (an estimate barely above its
    standard error is mostly noise), so a borderline reaction cannot set a large change.

No model calls. Results are signals the review cites (M ids), with their uncertainty.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date

import numpy as np

from engine.reason.forecast import add_months
from engine.reason.schemas import Signal

# Calendar months either side of a forecast month whose history is used for its reaction
# (only for a driver that names no season).
WINDOW_HALF = 2
# The chance, across every reaction tested on one family in one review, that a reaction
# called "clear" is a fluke. "Weak" is the same test at a looser level. With a single test
# these are about |t| >= 2.0 and |t| >= 1.5.
CLEAR_CHANCE = 0.05
WEAK_CHANCE = 0.15
MIN_WINDOW_POINTS = 6  # surprises seen in the window
MIN_DOF = 6
MIN_YEARS = 2  # distinct years the window covers
# Implied changes smaller than this (percent) are not worth a finding.
MIN_EFFECT_PCT = 0.5


@dataclass(frozen=True)
class Fit:
    pct_per_unit: float  # % change in sales per +1 unit of surprise
    se: float  # standard error of pct_per_unit
    points: int  # history months in the window with a known surprise
    dof: int

    @property
    def t(self) -> float:
        return abs(self.pct_per_unit) / self.se if self.se > 0 else math.inf

    @property
    def p(self) -> float:
        """Two-sided chance of a reaction at least this strong with no reaction behind it."""
        if not math.isfinite(self.t):
            return 0.0
        from scipy.stats import t as student

        return float(2 * student.sf(self.t, self.dof))

    def verdict(self, tests: int = 1) -> str:
        """clear / weak / none, allowing for `tests` reactions tried on the same family."""
        chance = self.p * max(tests, 1)
        if chance < CLEAR_CHANCE:
            return "clear"
        return "weak" if chance < WEAK_CHANCE else "none"

    @property
    def kept(self) -> float:
        """Share of the estimate kept after allowing for its noise: 1 - 1/t², 0 when |t| <= 1.

        The empirical-Bayes estimate for one number under a normal prior whose spread is
        judged from that number itself: one standard error from zero is all noise, two keep
        75%, four keep 94%.
        """
        t = self.t
        if not math.isfinite(t):
            return 1.0
        return max(0.0, 1.0 - 1.0 / (t * t)) if t > 1 else 0.0


def window(month: int, half: int = WINDOW_HALF) -> set[int]:
    return {(month - 1 + offset) % 12 + 1 for offset in range(-half, half + 1)}


def bar(tests: int) -> float:
    """About how many standard errors a reaction needs to be clear among `tests` tests."""
    from scipy.stats import norm

    return float(norm.isf(CLEAR_CHANCE / (2 * max(tests, 1))))


def anomalies(series: dict[date, float], months_for_normal: set[date] | None = None):
    """Each month's value minus the mean of the same calendar month (the series' own normal).

    `months_for_normal` limits which months define the normal (history only, never the
    outlook). Returns (anomaly by month, normal by calendar month).
    """
    pool = months_for_normal if months_for_normal is not None else set(series)
    by_month: dict[int, list[float]] = {}
    for month, value in series.items():
        if month in pool:
            by_month.setdefault(month.month, []).append(value)
    normal = {m: sum(v) / len(v) for m, v in by_month.items() if v}
    return (
        {m: v - normal[m.month] for m, v in series.items() if m.month in normal},
        normal,
    )


def surprises(
    series: dict[date, float], history_end: date
) -> tuple[dict[date, float], dict[date, float]]:
    """Split a monthly number into past surprises and expected surprises ahead.

    "Normal" is the number's own trend and calendar-month pattern, fitted on the months up
    to `history_end` (least squares), so a steadily rising price or a seasonal tourist flow
    is not a surprise; only the part above or below that pattern is. With under 24 months
    of history the normal is the calendar-month mean (or the overall mean).
    Returns (history surprises, outlook surprises for months after `history_end`).
    """
    past = sorted(m for m in series if m <= history_end)
    if not past:
        return {}, {}
    start = past[0]

    def trend(month: date) -> float:
        return float((month.year - start.year) * 12 + month.month - start.month)

    calendar = sorted({m.month for m in past})
    if len(past) >= 24 and len(calendar) == 12:
        matrix = np.array(
            [[trend(m)] + [1.0 if m.month == k else 0.0 for k in calendar] for m in past]
        )
        beta, *_ = np.linalg.lstsq(matrix, np.array([series[m] for m in past]), rcond=None)

        def normal(month: date) -> float:
            row = [trend(month)] + [1.0 if month.month == k else 0.0 for k in calendar]
            return float(np.dot(beta, row))

    else:
        by_month: dict[int, list[float]] = {}
        for month in past:
            by_month.setdefault(month.month, []).append(series[month])
        overall = sum(series[m] for m in past) / len(past)

        def normal(month: date) -> float:
            values = by_month.get(month.month)
            return sum(values) / len(values) if values else overall

    history = {m: series[m] - normal(m) for m in past}
    ahead = {m: v - normal(m) for m, v in series.items() if m > history_end}
    return history, ahead


def fit_reaction(
    sales: dict[date, float],
    surprise: dict[date, float],
    calendar_months: set[int],
) -> Fit | None:
    """Least-squares reaction of log sales to `surprise` inside `calendar_months`.

    None when the history cannot support an estimate (too few months, years or points).
    """
    months = sorted(m for m, v in sales.items() if v > 0)
    if len(months) < 24:
        return None
    start = months[0]
    rows, y = [], []
    used_months = sorted({m.month for m in months})
    inside = 0
    years = set()
    for month in months:
        x = surprise.get(month)
        in_window = month.month in calendar_months and x is not None
        if in_window:
            inside += 1
            years.add(month.year)
        trend = (month.year - start.year) * 12 + month.month - start.month
        rows.append(
            [float(trend)]
            + [1.0 if month.month == m else 0.0 for m in used_months]
            + [x if in_window else 0.0]
        )
        y.append(math.log(sales[month]))
    if inside < MIN_WINDOW_POINTS or len(years) < MIN_YEARS:
        return None
    matrix, target = np.array(rows), np.array(y)
    dof = len(y) - matrix.shape[1]
    if dof < MIN_DOF or not np.any(matrix[:, -1]):
        return None
    beta, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    residual = target - matrix @ beta
    variance = float(residual @ residual) / dof
    covariance = variance * np.linalg.pinv(matrix.T @ matrix)
    se = math.sqrt(max(float(covariance[-1, -1]), 0.0))
    if not math.isfinite(se) or se == 0 or not math.isfinite(beta[-1]):
        return None
    return Fit(
        pct_per_unit=round(100 * float(beta[-1]), 2),
        se=round(100 * se, 2),
        points=inside,
        dof=dof,
    )


def implied(fit: Fit, surprise: float) -> tuple[float, float, float]:
    """(change %, low %, high %) for a surprise of this size: the reaction pulled toward zero
    by its noise (`Fit.kept`), plus or minus one standard error of that estimate."""
    kept = fit.kept
    centre, spread = fit.pct_per_unit * kept, fit.se * math.sqrt(kept)

    def pct(per_unit: float) -> float:
        return round(100 * (math.exp(per_unit / 100 * surprise) - 1), 1)

    one, two = pct(centre - spread), pct(centre + spread)
    return pct(centre), min(one, two), max(one, two)


def span_name(months: frozenset[int] | set[int]) -> str:
    """Calendar months in reading order: "Nov–Feb" for 11, 12, 1, 2; "Apr, Jun" for 4, 6."""

    def name(month: int) -> str:
        return f"{date(2000, month, 1):%b}"

    if len(months) >= 12:
        return "all months"
    starts = [m for m in sorted(months) if (m - 2) % 12 + 1 not in months]
    if len(starts) != 1:
        return ", ".join(name(m) for m in sorted(months))
    first = starts[0]
    last = (first - 1 + len(months) - 1) % 12 + 1
    return name(first) if first == last else f"{name(first)}–{name(last)}"


@dataclass(frozen=True)
class Variable:
    """One outside number: its history and outlook, both as surprises vs its own normal."""

    key: str  # e.g. "temp", "rain", "indicator"
    label: str  # "temperature", "rain"
    unit: str  # "°C", "mm"
    place: str  # "Delhi NCR weather", "tourist arrivals file"
    history: dict[date, float]  # past months' surprise
    outlook: dict[date, float]  # forecast months' expected surprise
    outlook_label: str = "outlook"
    step: float = 1.0  # the "per +step" shown to people (10 mm reads better than 1 mm)
    # The same number read in several places may be averaged into one (weather can be;
    # two different company files cannot).
    poolable: bool = False


@dataclass(frozen=True)
class Reaction:
    """A planned measurement: one driver x family x outside number. Fitted and judged in
    `finish`, together with every other reaction of the review."""

    driver_id: str
    family_id: str
    variable: Variable
    months: tuple[date, ...]  # forecast months it applies to
    season: frozenset[int] | None  # the mechanism's own calendar months, if it names them
    source_ref: str
    show_empty: bool = True  # keep a "none measured" signal (so "checked" is visible)

    def span(self, month: date) -> frozenset[int]:
        """Calendar months whose history measures the reaction for this forecast month."""
        return self.season or frozenset(window(month.month))

    def copy_key(self) -> tuple | None:
        """Reactions with the same key are one check copied to several places."""
        if not self.variable.poolable:
            return None
        return (self.family_id, self.variable.key, self.months, self.season)


def plan(
    driver_id: str,
    families: list[str],
    variable: Variable,
    forecast_months: list[date],
    source_ref: str,
    season: set[int] | None = None,
    show_empty: bool = True,
) -> list[Reaction]:
    """One planned reaction per family: measured once over `season` when the driver names
    one, otherwise in a window around each forecast month."""
    return [
        Reaction(
            driver_id,
            family_id,
            variable,
            tuple(forecast_months),
            frozenset(season) if season else None,
            source_ref,
            show_empty,
        )
        for family_id in families
    ]


def _average(series: list[dict[date, float]]) -> dict[date, float]:
    common = set.intersection(*(set(s) for s in series)) if series else set()
    return {m: sum(s[m] for s in series) / len(series) for m in sorted(common)}


def _pooled(copies: list[Reaction]) -> Reaction:
    """One check copied to several places, measured once against their average."""
    by_place = {r.variable.place: r.variable for r in copies}
    first = copies[0]
    if len(by_place) == 1:
        return first
    variables = list(by_place.values())
    variable = replace(
        first.variable,
        place=", ".join(by_place) + ", averaged",
        history=_average([v.history for v in variables]),
        outlook=_average([v.outlook for v in variables]),
    )
    return replace(first, variable=variable, show_empty=any(r.show_empty for r in copies))


def finish(
    reactions: list[Reaction], sales_by_family: dict[str, dict[date, float]]
) -> list[Signal]:
    """Fit and judge every reaction planned in one review.

    Copies of one check (same family, weather and months, different places) are pooled and
    measured once. The bar for "clear" then rises with how many distinct reactions were
    tested on each family: the more tested, the more likely one looks strong by chance.
    """
    groups: dict[object, list[Reaction]] = {}
    for number, reaction in enumerate(reactions):
        groups.setdefault(reaction.copy_key() or number, []).append(reaction)
    measured: list[tuple[Reaction, list[Reaction], dict[date, Fit | None]]] = []
    for copies in groups.values():
        lead = _pooled(copies)
        sales = sales_by_family.get(lead.family_id, {})
        cache: dict[frozenset[int], Fit | None] = {}
        fits = {}
        for month in lead.months:
            span = lead.span(month)
            if span not in cache:
                cache[span] = fit_reaction(sales, lead.variable.history, set(span))
            fits[month] = cache[span]
        measured.append((lead, copies, fits))

    tests: dict[str, set] = defaultdict(set)
    for lead, _, fits in measured:
        tests[lead.family_id] |= {
            (lead.variable.key, lead.variable.place, lead.span(month))
            for month, fit in fits.items()
            if fit is not None
        }
    out: dict[int, Signal] = {}
    position = {id(reaction): number for number, reaction in enumerate(reactions)}
    for lead, copies, fits in measured:
        signal = _signal(lead, fits, max(1, len(tests[lead.family_id])))
        if not (signal.data["by_month"] or lead.show_empty):
            continue
        out[position[id(copies[0])]] = signal
        for copy in copies[1:]:
            out[position[id(copy)]] = _copy_note(copy, copies[0], lead)
    return [out[number] for number in sorted(out)]


def _copy_note(copy: Reaction, first: Reaction, lead: Reaction) -> Signal:
    return Signal(
        driver_id=copy.driver_id,
        kind="measured",
        summary=(
            f"Measured once together with {first.driver_id}: the same check of how "
            f"{copy.family_id} reacts to {copy.variable.label} in the same months, against the "
            f"{lead.variable.place} (see that driver's measured line). One cause, one measure."
        ),
        data={
            "family_id": copy.family_id,
            "basis_kind": "reaction",
            "variable": copy.variable.key,
            "months": [],
            "by_month": {},
            "signed": True,
            "uplift_pct": 0.0,
            "significant": False,
            "max_effect_pct": 0.0,
            "pooled_with": first.driver_id,
        },
        source_ref=copy.source_ref,
    )


def measure(
    driver_id: str,
    families: list[str],
    sales_by_family: dict[str, dict[date, float]],
    variable: Variable,
    forecast_months: list[date],
    source_ref: str,
    season: set[int] | None = None,
) -> list[Signal]:
    """`plan` then `finish` for one driver on its own (the bar counts only its own tests)."""
    return finish(
        plan(driver_id, families, variable, forecast_months, source_ref, season),
        sales_by_family,
    )


def _signal(reaction: Reaction, fits: dict[date, Fit | None], tests: int) -> Signal:
    """The reaction per forecast month and its implication, in words and data.

    A family with no measurable reaction still gets a short "none measured" signal, so the
    review can say it was checked rather than stay silent.
    """
    variable, family_id = reaction.variable, reaction.family_id
    by_month: dict[str, dict] = {}
    lines, unclear = [], []
    for month in sorted(fits):
        fit = fits[month]
        label = month.strftime("%Y-%m")
        ahead = variable.outlook.get(month)
        if fit is None:
            unclear.append(f"{label}: too little history")
            continue
        verdict = fit.verdict(tests)
        per_step = round(fit.pct_per_unit * variable.step, 1)
        se_step = round(fit.se * variable.step, 1)
        reaction_text = (
            f"{per_step:+.1f}% per +{variable.step:g}{variable.unit} "
            f"(±{se_step:.1f}, {fit.points} past months in "
            f"{span_name(reaction.span(month))}, "
            + ("weak: may be chance" if verdict == "weak" else verdict)
            + ")"
        )
        if verdict == "none":
            unclear.append(f"{label}: no measurable reaction ({reaction_text})")
            continue
        if ahead is None:
            unclear.append(f"{label}: reaction {reaction_text} but no {variable.outlook_label}")
            continue
        pct, low, high = implied(fit, ahead)
        by_month[label] = {
            "pct": pct,
            "low": low,
            "high": high,
            "surprise": round(ahead, 2),
            "pct_per_unit": fit.pct_per_unit,
            "se": fit.se,
            "t": round(fit.t, 2),
            "kept": round(fit.kept, 2),
            "verdict": verdict,
        }
        lines.append(
            f"{label}: {variable.outlook_label} {ahead:+.1f}{variable.unit} vs normal, "
            f"reaction {reaction_text} → about {pct:+.1f}% ({low:+.1f}% to {high:+.1f}%)"
        )
    clear = {
        k: v
        for k, v in by_month.items()
        if v["verdict"] == "clear" and abs(v["pct"]) >= MIN_EFFECT_PCT
    }
    if lines:
        summary = (
            f"Measured in this company's sales: how {family_id} reacted to {variable.label} "
            f"above or below normal ({variable.place}), season and trend removed. "
            + "; ".join(lines)
        )
        if unclear:
            summary += ". Other months: " + "; ".join(unclear)
    else:
        summary = (
            f"Measured in this company's sales: no usable reaction of {family_id} to "
            f"{variable.label} ({variable.place}). " + "; ".join(unclear)
        )
    if tests > 1:
        summary += (
            f". {tests} reactions were tested on {family_id} in this review, so clear means "
            f"about {bar(tests):.1f} standard errors or more; sizes are already reduced for noise"
        )
    biggest = max((abs(v["pct"]) for v in clear.values()), default=0.0)
    return Signal(
        driver_id=reaction.driver_id,
        kind="measured",
        summary=summary,
        data={
            "family_id": family_id,
            "basis_kind": "reaction",
            "variable": variable.key,
            # Months with a clear effect, each with its own sign (see adjust.py).
            "months": sorted(clear),
            "by_month": by_month,
            "signed": True,
            "uplift_pct": max((v["pct"] for v in clear.values()), key=abs, default=0.0),
            "significant": bool(clear),
            "max_effect_pct": biggest,
            "tests": tests,
        },
        source_ref=reaction.source_ref,
    )


def history_window(history: dict[str, dict[date, float]]) -> tuple[date, date] | None:
    """First and last month of sales history across families (for which past weather to read)."""
    months = [m for values in history.values() for m in values]
    if not months:
        return None
    return min(months), max(months)


def months_between(first: date, last: date) -> list[date]:
    out, month = [], first
    while month <= last:
        out.append(month)
        month = add_months(month, 1)
    return out


__all__ = [
    "Fit",
    "Reaction",
    "Variable",
    "anomalies",
    "bar",
    "finish",
    "fit_reaction",
    "history_window",
    "implied",
    "measure",
    "months_between",
    "plan",
    "span_name",
    "window",
]
