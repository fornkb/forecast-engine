"""The review page groups findings by cause: one card per cause, signals folded below."""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

from engine.reason.schemas import Finding, Region
from engine.web.insights import cause_groups, effect_text, month_ranges

FEB, MAR, APR = date(2027, 2, 1), date(2027, 3, 1), date(2027, 4, 1)


def _finding(fid, driver, family, channel="cost", low=0.0, high=0.0, months=(MAR,), **extra):
    values = {
        "finding_id": fid,
        "driver_id": driver,
        "family_id": family,
        "channel": channel,
        "direction": extra.pop("direction", "up"),
        "months": list(months),
        "low_pct": low,
        "high_pct": high,
        "tier": extra.pop("tier", "none"),
        "reasoning": extra.pop("reasoning", f"{driver} for {family}"),
        "confidence": "medium",
        **extra,
    }
    return Finding.model_validate(values)


def _run(findings):
    families = [
        SimpleNamespace(family_id=fid, name=name)
        for fid, name in (("oil", "Mustard oil"), ("palm", "Palmolein"), ("soy", "Soybean oil"))
    ]
    return SimpleNamespace(findings=findings, families=families)


REGIONS = [
    Region(id="rajasthan", name="Rajasthan", country="IN"),
    Region(id="madhya_pradesh", name="Madhya Pradesh", country="IN"),
    Region(id="delhi_ncr", name="Delhi NCR", country="IN"),
]


def test_one_cause_is_one_group_and_regional_copies_merge():
    run = _run(
        [
            _finding("F1", "import_exchange_rate", "palm", reasoning="Rupee weaker"),
            _finding("F2", "import_exchange_rate", "soy", reasoning="Rupee weaker"),
            _finding("F3", "rajasthan_mustard_weather", "oil", "supply_risk"),
            _finding("F4", "madhya_pradesh_mustard_weather", "oil", "supply_risk"),
            _finding("F5", "delhi_cold_demand", "oil", "demand", 2, 6, tier="judgment"),
        ]
    )
    groups = {g.key: g for g in cause_groups(run, REGIONS)}
    assert set(groups) == {
        "cause-import-exchange-rate",
        "cause-mustard-weather",
        "cause-cold-demand",
    }
    rupee = groups["cause-import-exchange-rate"]
    assert rupee.families == ["Palmolein", "Soybean oil"] and rupee.notes == []  # same reason
    weather = groups["cause-mustard-weather"]
    assert weather.title == "Mustard Weather" and weather.regions == ["Madhya Pradesh", "Rajasthan"]
    assert [r.region for r in weather.rows] == ["Rajasthan", "Madhya Pradesh"]
    assert len(weather.notes) == 2  # the two regions give their own reasons
    # A regional driver alone keeps its own name.
    assert groups["cause-cold-demand"].title == "Delhi Cold Demand"


def test_changes_come_first_then_signals_then_settled():
    run = _run(
        [
            _finding("F1", "resin", "palm"),
            _finding("F2", "heat", "oil", "demand", -9, -3, direction="down", tier="judgment"),
            _finding("F3", "heat", "palm", "demand", 0, 0, direction="none"),
            _finding("F4", "season", "soy", "demand", 0, 0, already_in_forecast=True),
            _finding("F5", "strike", "soy", "demand", -5, -2, new_factor="Port strike"),
        ]
    )
    groups = cause_groups(run, [])
    assert [(g.title, g.section) for g in groups] == [
        ("Heat", "changes"),  # largest change first
        ("Port strike", "changes"),
        ("Resin", "signals"),
        ("Season", "settled"),
    ]
    heat = groups[0]
    assert heat.effect == "Down 3–9% in Mar 2027" and heat.lead.finding_id == "F2"
    assert groups[1].new_factor and groups[1].key == "cause-new-port-strike"


def test_a_dismissed_cause_keeps_its_place_and_shows_its_state():
    run = _run(
        [
            _finding("F1", "heat", "oil", "demand", 2, 5, flags=["dismissed"]),
            _finding("F2", "heat", "palm", "demand", 1, 3, flags=["accepted_by_Asha"]),
        ]
    )
    (heat,) = cause_groups(run, [])
    assert heat.section == "changes" and heat.state == "decided" and heat.open_ids == []
    assert heat.effect == "Up 1–3% in Mar 2027"  # the dismissed family no longer counts


def test_effect_and_month_text():
    holi = [
        _finding("F1", "_calendar", "palm", "demand", -9, -3, months=[FEB], direction="down"),
        _finding("F2", "_calendar", "palm", "demand", 3, 9, months=[MAR]),
    ]
    assert effect_text(holi) == "Up 3–9% in Mar 2027 · Down 3–9% in Feb 2027"
    assert effect_text([_finding("F3", "x", "oil")]) == "No quantity change"
    assert month_ranges([MAR, FEB, APR]) == "Feb–Apr 2027"
    assert month_ranges([date(2026, 12, 1), date(2027, 1, 1), APR]) == (
        "Dec 2026 – Jan 2027, Apr 2027"
    )


def test_the_headline_counts_causes_not_families():
    from engine.reason.causes import tag
    from engine.reason.outcome import outcome

    findings = tag(
        [
            _finding("F1", "import_exchange_rate", "palm"),
            _finding("F2", "import_exchange_rate", "soy"),
            _finding("F3", "rajasthan_mustard_weather", "oil", "supply_risk"),
            _finding("F4", "madhya_pradesh_mustard_weather", "oil", "supply_risk"),
            _finding("F5", "_calendar", "palm", "demand", 1, 6, basis="measured:palm:Holi:2027-03"),
            _finding("F6", "_calendar", "soy", "demand", 1, 3, basis="measured:soy:Holi:2027-03"),
        ],
        REGIONS,
    )
    assert findings[3].cause == "mustard-weather" and findings[3].cause_region == "Madhya Pradesh"
    run = SimpleNamespace(findings=findings, drivers=[], status="complete", not_assessed=[])
    result = outcome(run)
    assert (result.changes, result.signals) == (1, 2)
    assert result.headline.startswith("1 change to the demand forecast, plus 2 signals")
