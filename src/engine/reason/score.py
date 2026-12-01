"""Score a saved review against what actually sold: did the AI adjustment help?

For a review of past months (a replay made with `engine forecast --cutoff` and
`engine reason --as-of`), the store already holds the actual sales. Three forecasts of the
same rows are compared:

  * model     the statistical forecast (sales history only);
  * rules     the middle of the rule-based what-if band (the earlier method);
  * ai        the AI-adjusted forecast.

Scored per family-month (the level the review reasons at). Months without actuals are
left out and counted. The months the adjustment changed are also scored on their own,
since unchanged months tie by construction.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

from engine.reason.schemas import ReasonRun
from engine.store.duckdb_store import EngineStore

METHODS = ("model", "rules", "ai")


@dataclass(frozen=True)
class ScoreRow:
    family_id: str
    period: date
    actual: float
    model: float
    rules: float
    ai: float

    @property
    def changed(self) -> bool:
        return abs(self.ai - self.model) > 0.5

    def error(self, method: str) -> float:
        return abs(getattr(self, method) - self.actual)


@dataclass
class Score:
    rows: list[ScoreRow]
    missing_months: list[date] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def _subset(self, changed_only: bool) -> list[ScoreRow]:
        return [r for r in self.rows if r.changed] if changed_only else self.rows

    def wape(self, method: str, changed_only: bool = False) -> float | None:
        rows = self._subset(changed_only)
        actual = sum(r.actual for r in rows)
        if not rows or actual <= 0:
            return None
        return sum(r.error(method) for r in rows) / actual

    def bias(self, method: str, changed_only: bool = False) -> float | None:
        rows = self._subset(changed_only)
        actual = sum(r.actual for r in rows)
        if not rows or actual <= 0:
            return None
        return sum(getattr(r, method) - r.actual for r in rows) / actual

    def closer(self) -> tuple[int, int, int]:
        """Changed family-months where the AI was closer than the model, further, or level."""
        better = worse = level = 0
        for row in self._subset(True):
            ai, model = row.error("ai"), row.error("model")
            if abs(ai - model) < 0.5:
                level += 1
            elif ai < model:
                better += 1
            else:
                worse += 1
        return better, worse, level

    def as_dict(self) -> dict:
        better, worse, level = self.closer()
        return {
            "family_months_scored": len(self.rows),
            "family_months_changed": len(self._subset(True)),
            "missing_months": [m.isoformat() for m in self.missing_months],
            "wape": {m: self.wape(m) for m in METHODS},
            "wape_changed_months": {m: self.wape(m, True) for m in METHODS},
            "bias": {m: self.bias(m) for m in METHODS},
            "ai_closer_than_model": better,
            "ai_further_than_model": worse,
            "ai_level_with_model": level,
            "warnings": self.warnings,
            "rows": [
                {
                    "family_id": r.family_id,
                    "period": r.period.isoformat(),
                    "actual": r.actual,
                    "model": r.model,
                    "rules": r.rules,
                    "ai": r.ai,
                    "changed": r.changed,
                }
                for r in self.rows
            ],
        }


def score_run(store: EngineStore, run: ReasonRun) -> Score | None:
    """None when no forecast month of this review has actual sales yet."""
    if not run.bands:
        return None
    fact = store.load_fact()
    if fact.is_empty():
        return None
    series = {b.series_id for b in run.bands}
    months = set(run.months)
    actual: dict[tuple[str, date], float] = defaultdict(float)
    seen: set[date] = set()
    family_of = {b.series_id: b.family_id for b in run.bands}
    for record in fact.select("series_id", "period", "quantity").iter_rows(named=True):
        if record["period"] in months and record["series_id"] in series:
            actual[family_of[record["series_id"]], record["period"]] += float(record["quantity"])
            seen.add(record["period"])
    if not seen:
        return None
    totals: dict[tuple[str, date], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    adjusted = {(r.series_id, r.period): r.adjusted for r in run.adjusted}
    for band in run.bands:
        if band.period not in seen:
            continue
        cell = totals[band.family_id, band.period]
        cell[0] += band.baseline
        cell[1] += (band.low + band.high) / 2
        cell[2] += adjusted.get((band.series_id, band.period), band.baseline)
    rows = [
        ScoreRow(
            family_id=family,
            period=period,
            actual=round(actual.get((family, period), 0.0), 2),
            model=round(values[0], 2),
            rules=round(values[1], 2),
            ai=round(values[2], 2),
        )
        for (family, period), values in sorted(totals.items(), key=lambda kv: (kv[0][1], kv[0][0]))
    ]
    warnings = []
    if run.months and run.as_of >= run.months[0]:
        warnings.append(
            f"The review is dated {run.as_of:%d %b %Y}, on or after the first scored month "
            "began: news from inside that month may have been available."
        )
    if run.adjuster_status not in ("ran", "reused", "no_findings"):
        warnings.append("The adjuster did not run for this review: AI equals the model forecast.")
    return Score(rows, sorted(months - seen), warnings)


__all__ = ["METHODS", "Score", "ScoreRow", "score_run"]
