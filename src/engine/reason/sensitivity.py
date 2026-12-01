"""How strongly this company's sales react to an outside number that moves away from normal.

The forecasting model already knows what is normal (season and trend). What it cannot see
is a surprise: a month hotter than usual, a tourist season above normal. Here Python
measures, from the company's own past months, how much a family's sales moved for each
unit of surprise, then applies that to the outlook:

    change in sales ≈ how unusual the outside number will be × how strongly sales react

The fit is plain least squares on log sales with a trend and one dummy per calendar month,
so normal seasonality and growth are taken out first. The reaction is estimated only in a
window of calendar months around each forecast month (a winter effect is not diluted by
summer months), using every year of history. Both directions count: a month colder than
normal moves sales the opposite way to a warmer one.

No model calls. Results are signals the review cites (M ids), with their uncertainty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np

from engine.reason.forecast import add_months
from engine.reason.schemas import Signal

# Calendar months either side of a forecast month whose history is used for its reaction.
WINDOW_HALF = 2
# |estimate| / standard error at or above this = a clear effect; below WEAK = none measured.
CLEAR_T = 2.0
WEAK_T = 1.5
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
    def verdict(self) -> str:
        if self.t >= CLEAR_T:
            return "clear"
        return "weak" if self.t >= WEAK_T else "none"


def window(month: int, half: int = WINDOW_HALF) -> set[int]:
    return {(month - 1 + offset) % 12 + 1 for offset in range(-half, half + 1)}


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
    """(change %, low %, high %) for a surprise of this size, from the fitted reaction."""

    def pct(per_unit: float) -> float:
        return round(100 * (math.exp(per_unit / 100 * surprise) - 1), 1)

    one, two = pct(fit.pct_per_unit - fit.se), pct(fit.pct_per_unit + fit.se)
    return pct(fit.pct_per_unit), min(one, two), max(one, two)


def _month_names(month: int, half: int = WINDOW_HALF) -> str:
    """The window around a month in calendar order: Oct–Feb for December."""
    first = (month - 1 - half) % 12 + 1
    last = (month - 1 + half) % 12 + 1
    return f"{date(2000, first, 1):%b}–{date(2000, last, 1):%b}"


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


def measure(
    driver_id: str,
    families: list[str],
    sales_by_family: dict[str, dict[date, float]],
    variable: Variable,
    forecast_months: list[date],
    source_ref: str,
) -> list[Signal]:
    """One `measured` signal per family: the reaction per forecast month and its implication.

    Families whose sales show no measurable reaction get a short "none measured" signal, so
    the review can say it was checked rather than stay silent.
    """
    signals = []
    for family_id in families:
        sales = sales_by_family.get(family_id, {})
        by_month: dict[str, dict] = {}
        lines, unclear = [], []
        fits: dict[int, Fit | None] = {}
        for month in forecast_months:
            if month.month not in fits:
                fits[month.month] = fit_reaction(sales, variable.history, window(month.month))
            fit = fits[month.month]
            label = month.strftime("%Y-%m")
            ahead = variable.outlook.get(month)
            if fit is None:
                unclear.append(f"{label}: too little history")
                continue
            per_step = round(fit.pct_per_unit * variable.step, 1)
            se_step = round(fit.se * variable.step, 1)
            reaction = (
                f"{per_step:+.1f}% per +{variable.step:g}{variable.unit} "
                f"(±{se_step:.1f}, {fit.points} past months in "
                f"{_month_names(month.month)}, {fit.verdict})"
            )
            if fit.verdict == "none":
                unclear.append(f"{label}: no measurable reaction ({reaction})")
                continue
            if ahead is None:
                unclear.append(f"{label}: reaction {reaction} but no {variable.outlook_label}")
                continue
            pct, low, high = implied(fit, ahead)
            entry = {
                "pct": pct,
                "low": low,
                "high": high,
                "surprise": round(ahead, 2),
                "pct_per_unit": fit.pct_per_unit,
                "se": fit.se,
                "verdict": fit.verdict,
            }
            by_month[label] = entry
            lines.append(
                f"{label}: {variable.outlook_label} {ahead:+.1f}{variable.unit} vs normal, "
                f"reaction {reaction} → about {pct:+.1f}% ({low:+.1f}% to {high:+.1f}%)"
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
        biggest = max((abs(v["pct"]) for v in clear.values()), default=0.0)
        signals.append(
            Signal(
                driver_id=driver_id,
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
                },
                source_ref=source_ref,
            )
        )
    return signals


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
    "Variable",
    "anomalies",
    "fit_reaction",
    "history_window",
    "implied",
    "measure",
    "months_between",
    "window",
]
