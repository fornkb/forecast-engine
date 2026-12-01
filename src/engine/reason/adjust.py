"""Python checks the model's answer and computes the numbers. The model never does arithmetic.

Checks per finding (anything that fails is fixed visibly, never silently):
  * driver, family and months must exist in this run          → dropped otherwise
  * citations must be packet ids                               → unknown ids removed
  * sourced: the quote must really appear in a cited article   → else downgraded to judgment
  * measured: must cite a measured effect for that family      → else downgraded to judgment
  * measured: that effect must exceed normal monthly noise       → else downgraded to judgment
  * measured, dated (a holiday that moved): only its months and its direction
  * judgment: capped at ±max_judgment_pct
  * supply_risk / cost / already-in-forecast / tier none       → no quantity change
New factors (from the open news scan) are stricter, because no driver vouches for them:
  * the quote must appear in a cited article or earlier finding → dropped otherwise
  * they cannot be "measured"                                   → downgraded to judgment
  * judgment is capped at ±max_new_factor_pct
Bands: baseline × (1 + Σ low%) to baseline × (1 + Σ high%) per SKU-month, never below 0,
with two guards against stacking (planner-edited findings are exempt):
  * findings resting on the same measured effect count once (their ranges merged, not summed)
  * all AI-judgment findings together move a family-month by at most ±max_judgment_pct
"""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import date

from engine.reason.forecast import ForecastView
from engine.reason.schemas import (
    Band,
    FamilySummary,
    Finding,
    NewFactorOut,
    Override,
    QuietOut,
    ReasoningOut,
    Reference,
)

NEW_PREFIX = "new:"


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9%]+", text.lower()))


def _month(value: str) -> date | None:
    try:
        year, month = value.strip()[:7].split("-")
        return date(int(year), int(month), 1)
    except ValueError:
        return None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "factor"


def _quoted(quote: str, keys: list[str], references: dict[str, Reference]) -> bool:
    text = _norm(quote)
    return len(text) >= 12 and any(
        text in _norm(references[key].text) for key in keys if key[0] in "ASP"
    )


def _check_reaction(reactions, when, low, high, up, flags):
    """A measured reaction to an outside number (weather, an indicator) has its own size and
    sign in each month: keep only the months it supports in this direction, near its size."""
    allowed = {
        month
        for m in reactions
        for value in m.get("months", [])
        if (month := _month(value)) and (m["by_month"][value]["pct"] > 0) == up
    }
    kept = [month for month in when if month in allowed]
    if not kept:
        flags.append("measured_reaction_does_not_support_these_months")
        return when, low, high, "", "judgment"
    if len(kept) < len(when):
        flags.append("months_limited_to_measure")
    sizes = [
        abs(m["by_month"][value]["pct"])
        for m in reactions
        for value in m.get("months", [])
        if _month(value) in kept
    ]
    limit = max(1.0, 1.5 * max(sizes))
    if max(abs(low), abs(high)) > limit:
        low, high = max(low, -limit), min(high, limit)
        flags.append(f"capped_to_measured_{limit:g}pct")
    directed = (max(low, 0.0), max(high, 0.0)) if up else (min(low, 0.0), min(high, 0.0))
    if directed != (low, high):
        low, high = directed
        flags.append("range_kept_to_measured_direction")
    basis = "measured:" + "|".join(
        sorted(
            f"{m['family_id']}:{m.get('variable', 'reaction')}:"
            + ",".join(v for v in m.get("months", []) if _month(v) in kept)
            for m in reactions
        )
    )
    return kept, low, high, basis, "measured"


def _check_effect(match, when, low, high, up, flags):
    """A measured past effect (analog months, a holiday that moved)."""
    # A measure with a fixed sign and months (a holiday that moved) supports only that
    # direction, and only in those months.
    if any(m.get("signed") for m in match):
        same = [m for m in match if not m.get("signed") or (m["uplift_pct"] > 0) == up]
        if len(same) < len(match):
            flags.append("opposite_measure_ignored")
        match = same
    dated = [m for m in match if m.get("months")]
    if dated:
        allowed = {month for m in dated for value in m["months"] if (month := _month(value))}
        if set(when) & allowed:
            if not set(when) <= allowed:
                when = [month for month in when if month in allowed]
                flags.append("months_limited_to_measure")
            match = dated
        else:
            match = [m for m in match if not m.get("months")]
    if not match:
        flags.append("measured_without_matching_measure_downgraded")
        return when, low, high, "", "judgment"
    basis = "measured:" + "|".join(
        sorted(
            f"{m['family_id']}:{','.join(m.get('periods') or [str(m['uplift_pct'])])}"
            for m in match
        )
    )
    limit = max(1.0, 1.5 * max(abs(m["uplift_pct"]) for m in match))
    noise = not any(m.get("significant", True) for m in match)
    # (the cap still applies after a noise downgrade: the history is the only size we have)
    if max(abs(low), abs(high)) > limit:
        low, high = max(low, -limit), min(high, limit)
        flags.append(f"capped_to_measured_{limit:g}pct")
    if all(m.get("signed") for m in match):
        kept = (max(low, 0.0), max(high, 0.0)) if up else (min(low, 0.0), min(high, 0.0))
        if kept != (low, high):
            low, high = kept
            flags.append("range_kept_to_measured_direction")
    if noise:
        # Inside ordinary month-to-month noise: real history, but no reliable size.
        flags.append("measured_effect_within_noise")
        return when, low, high, basis, "judgment"
    return when, low, high, basis, "measured"


def _validate(
    raw,
    driver_id: str,
    references: dict[str, Reference],
    months: list[date],
    cap: float,
    measured: dict[str, dict],
    notes: list[str],
    label: str,
) -> Finding | None:
    when = sorted({m for value in raw.months if (m := _month(value)) in months})
    if not when:
        notes.append(f"dropped {label}/{raw.family_id}: no forecast month")
        return None
    flags = []
    cited = [key for key in raw.citations if key in references]
    if len(cited) < len(raw.citations):
        flags.append("unknown_citation_removed")
    low, high, tier = float(raw.low_pct), float(raw.high_pct), raw.evidence_tier
    if low > high:
        low, high = high, low
        flags.append("low_high_swapped")
    if tier == "sourced" and not _quoted(raw.quote, [k for k in cited if k[0] in "AS"], references):
        tier = "judgment"
        flags.append("quote_not_found_downgraded")
    basis = ""
    if tier == "measured":
        # A copy measured together with another driver points to that measure; it is not
        # one itself.
        match = [
            measured[key]
            for key in cited
            if key in measured
            and measured[key].get("family_id") == raw.family_id
            and not measured[key].get("pooled_with")
        ]
        up = raw.direction == "up" or (raw.direction != "down" and low + high >= 0)
        reactions = [m for m in match if m.get("by_month")]
        check_measure = _check_reaction if reactions else _check_effect
        when, low, high, basis, tier = check_measure(reactions or match, when, low, high, up, flags)
    if tier == "judgment" and max(abs(low), abs(high)) > cap:
        low, high = max(low, -cap), min(high, cap)
        flags.append(f"judgment_capped_{cap:g}pct")
    if raw.channel != "demand" or raw.already_in_forecast or tier == "none":
        if low or high:
            flags.append("no_quantity_change")
        low = high = 0.0
    if not cited:
        # No source this run can show = no number: the finding stays visible, unsized.
        flags.append("no_valid_citation")
        if low or high:
            flags.append("no_quantity_change")
        low = high = 0.0
    return Finding(
        finding_id="",
        driver_id=driver_id,
        family_id=raw.family_id,
        channel=raw.channel,
        direction=raw.direction,
        months=when,
        low_pct=round(max(low, -100.0), 2),
        high_pct=round(max(high, -100.0), 2),
        tier=tier,
        quote=raw.quote if tier == "sourced" else "",
        citations=cited,
        reasoning=" ".join(raw.reasoning.split())[:600],
        confidence=raw.confidence,
        already_in_forecast=raw.already_in_forecast,
        flags=flags,
        # Kept after a noise downgrade too, so copies of one effect are still counted once.
        basis=basis,
    )


def check_new(
    items: list[NewFactorOut],
    references: dict[str, Reference],
    family_ids: list[str],
    months: list[date],
    new_cap: float,
    watched: set[str],
) -> tuple[list[Finding], list[str]]:
    """New factors from the open scan: kept only when a cited item really says it."""
    findings, notes = [], []
    for raw in items:
        name = " ".join(raw.name.split())[:80] or "Unnamed factor"
        if raw.family_id not in family_ids:
            notes.append(f"dropped new factor '{name}': unknown family {raw.family_id}")
            continue
        if _slug(name) in watched:
            notes.append(f"dropped new factor '{name}': already a watched driver")
            continue
        cited = [key for key in raw.citations if key in references and key[0] in "ASP"]
        if not _quoted(raw.quote, cited, references):
            notes.append(f"dropped new factor '{name}': its quote is not in any cited item")
            continue
        flags = []
        tier = raw.evidence_tier
        if tier == "measured":
            tier = "judgment"
            flags.append("new_factor_cannot_be_measured")
        candidate = raw.model_copy(update={"evidence_tier": tier})
        finding = _validate(
            candidate, NEW_PREFIX + _slug(name), references, months, new_cap, {}, notes, name
        )
        if finding is None:
            continue
        findings.append(
            finding.model_copy(
                update={
                    "flags": [*flags, *finding.flags],
                    "quote": " ".join(raw.quote.split())[:300],
                    "new_factor": name,
                    "watch_query": " ".join(raw.watch_query.split())[:80],
                }
            )
        )
    return findings, notes


def check(
    out: ReasoningOut,
    references: dict[str, Reference],
    families_by_driver: dict[str, list[str]],
    months: list[date],
    cap: float,
    measured: dict[str, dict],
) -> tuple[list[Finding], list[QuietOut], list[str]]:
    """Validated watched-driver findings, quiet drivers, and notes about anything dropped."""
    findings, notes = [], []
    for raw in out.findings:
        if raw.driver_id not in families_by_driver:
            notes.append(f"dropped finding for unknown driver {raw.driver_id}")
            continue
        if raw.family_id not in families_by_driver[raw.driver_id]:
            notes.append(
                f"dropped {raw.driver_id} finding for family {raw.family_id} it does not cover"
            )
            continue
        finding = _validate(
            raw, raw.driver_id, references, months, cap, measured, notes, raw.driver_id
        )
        if finding is not None:
            findings.append(finding)
    quiet = [q for q in out.no_change if q.driver_id in families_by_driver]
    return findings, quiet, notes


def number(findings: list[Finding]) -> list[Finding]:
    return [f.model_copy(update={"finding_id": f"F{i}"}) for i, f in enumerate(findings, 1)]


def effective(findings: list[Finding], overrides: list[Override]) -> list[Finding]:
    """Apply the planner's accept / edit / dismiss decisions (latest per finding)."""
    by_id = {o.finding_id: o for o in overrides}
    result = []
    for finding in findings:
        decision = by_id.get(finding.finding_id)
        if decision is None:
            result.append(finding)
        elif decision.action == "dismiss":
            result.append(finding.model_copy(update={"flags": [*finding.flags, "dismissed"]}))
        elif decision.action == "edit":
            low, high = sorted((decision.low_pct or 0.0, decision.high_pct or 0.0))
            result.append(
                finding.model_copy(
                    update={
                        "low_pct": low,
                        "high_pct": high,
                        "flags": [*finding.flags, f"edited_by_{decision.actor}"],
                    }
                )
            )
        else:
            result.append(
                finding.model_copy(
                    update={"flags": [*finding.flags, f"accepted_by_{decision.actor}"]}
                )
            )
    return result


def active(finding: Finding) -> bool:
    return bool(
        finding.channel == "demand"
        and "dismissed" not in finding.flags
        and (finding.low_pct or finding.high_pct)
    )


def _edited(finding: Finding) -> bool:
    return any(flag.startswith("edited_by_") for flag in finding.flags)


def _combine(items: list[Finding], cap: float | None) -> tuple[float, float, list[str], list[str]]:
    """Total low/high % for one family-month, the finding ids counted, and notes."""
    notes: list[str] = []
    by_basis: dict[str, list[Finding]] = defaultdict(list)
    plain: list[Finding] = []
    for finding in items:
        if finding.basis and not _edited(finding):
            by_basis[finding.basis].append(finding)
        else:
            plain.append(finding)
    low = high = j_low = j_high = 0.0
    counted = [f.finding_id for f in plain]
    for group in by_basis.values():
        # One past effect, however many drivers cite it: merge the ranges, never add them.
        g_low, g_high = min(f.low_pct for f in group), max(f.high_pct for f in group)
        if all(f.tier == "judgment" for f in group):  # measured, but within noise
            j_low, j_high = j_low + g_low, j_high + g_high
        else:
            low, high = low + g_low, high + g_high
        counted += [f.finding_id for f in group]
        if len(group) > 1:
            notes.append(
                f"{', '.join(sorted({f.driver_id for f in group}))} rest on the same measured "
                "effect; counted once"
            )
    judged = [f for f in plain if f.tier == "judgment" and not _edited(f)]
    rest = [f for f in plain if f not in judged]
    low += sum(f.low_pct for f in rest)
    high += sum(f.high_pct for f in rest)
    j_low += sum(f.low_pct for f in judged)
    j_high += sum(f.high_pct for f in judged)
    if cap is not None and (j_low < -cap or j_high > cap):
        notes.append(f"AI judgment findings together capped at ±{cap:g}%")
        j_low, j_high = max(j_low, -cap), min(j_high, cap)
    return low + j_low, high + j_high, counted, notes


def bands(
    view: ForecastView, findings: list[Finding], cap: float | None = None
) -> tuple[list[Band], list[FamilySummary], list[str]]:
    effects: dict[tuple[str, date], list[Finding]] = defaultdict(list)
    for finding in findings:
        if active(finding):
            for month in finding.months:
                effects[finding.family_id, month].append(finding)
    combined = {key: _combine(items, cap) for key, items in effects.items()}
    rows = []
    for row in view.rows:
        low, high, counted, _ = combined.get((row.family_id, row.period), (0.0, 0.0, [], []))
        rows.append(
            Band(
                series_id=row.series_id,
                family_id=row.family_id,
                period=row.period,
                baseline=row.baseline,
                low=max(0.0, row.baseline * (1 + low / 100)),
                high=max(0.0, row.baseline * (1 + high / 100)),
                finding_ids=counted,
            )
        )
    totals: dict[tuple[str, date], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for band in rows:
        totals[band.family_id, band.period][0] += band.low
        totals[band.family_id, band.period][1] += band.high
    families = []
    for family in view.families:
        months = [
            m.model_copy(
                update={
                    "low": round(totals[family.family_id, m.period][0], 2),
                    "high": round(totals[family.family_id, m.period][1], 2),
                }
            )
            for m in family.months
        ]
        families.append(family.model_copy(update={"months": months}))
    notes = [
        f"{family} {month:%Y-%m}: {note}"
        for (family, month), (_, _, _, items) in sorted(combined.items())
        for note in items
    ]
    notes += [
        f"{len(items)} drivers stack on {family} in {month:%Y-%m}; "
        "check they are not the same effect"
        for (family, month), items in effects.items()
        if len({f.driver_id for f in items}) >= 3
    ]
    return rows, families, notes
