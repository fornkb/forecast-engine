"""The automatic holiday check: moving public holidays measured in the company's own sales."""

from __future__ import annotations

import random
from datetime import date
from types import SimpleNamespace

import pytest
from reason_kit import FakeModel, make_client, seed_store, write_pack

from engine.reason.connectors import calendar
from engine.reason.connectors.http import ProviderError
from engine.reason.schemas import ReasoningOut, Reference

HORIZON = [date(2026, 11, 1), date(2026, 12, 1)] + [date(2027, m, 1) for m in (1, 2, 3, 4)]
HISTORY = [date(2023 + i // 12, i % 12 + 1, 1) for i in range(46)]  # 2023-01..2026-10
SEASON = [1.0, 0.9, 1.1, 1.0, 0.95, 0.85, 0.8, 0.85, 0.95, 1.2, 1.15, 1.05]


def _holi_share() -> dict[date, float]:
    days = calendar.public_holidays("IN", range(2022, 2028))["Holi"]
    return calendar.exposure(days, calendar.WINDOWS["in the week before"])


def _history(effect: dict[str, float], seed: int = 7) -> dict[str, dict[date, float]]:
    """Three families with season, growth and 2% noise; `effect` = Holi lift per family."""
    rng, share = random.Random(seed), _holi_share()
    out = {}
    for family, base in (("a", 100.0), ("b", 60.0), ("c", 40.0)):
        out[family] = {
            month: base
            * SEASON[month.month - 1]
            * (1 + 0.01 * n)
            * (1 + effect.get(family, 0.0) * share.get(month, 0.0))
            * (1 + rng.gauss(0, 0.02))
            for n, month in enumerate(HISTORY)
        }
    return out


def _check(history, **params):
    driver = SimpleNamespace(
        id="_calendar",
        families=list(history),
        params={"country": "IN", "exclude_months": [], "skip": [], **params},
    )
    return calendar.moving(driver, SimpleNamespace(history=history, months=HORIZON))


def test_holiday_names_are_cleaned_and_must_exist_every_year():
    found = calendar.public_holidays("IN", range(2024, 2028))
    assert "Diwali" in found and "Diwali (Deepavali)" not in found
    assert all({d.year for d in days} >= {2024, 2025, 2026, 2027} for days in found.values())
    assert found["Holi"][-1] == date(2027, 3, 22)
    with pytest.raises(ProviderError):
        calendar.public_holidays("XX", range(2024, 2026))


def test_a_holiday_period_is_split_across_the_months_it_touches():
    shares = calendar.exposure([date(2026, 3, 4)], (-7, -1))  # 25 Feb .. 3 Mar
    assert shares[date(2026, 2, 1)] == pytest.approx(4 / 7)
    assert shares[date(2026, 3, 1)] == pytest.approx(3 / 7)
    assert calendar.exposure([date(2026, 3, 4)], (0, 0)) == {date(2026, 3, 1): 1.0}


def test_chi_square_tail_matches_tables():
    for x, k in ((3.841, 1), (5.991, 2), (7.815, 3), (11.070, 5), (22.458, 6)):
        expected = 0.001 if k == 6 else 0.05
        assert calendar.chi2_sf(x, k) == pytest.approx(expected, rel=0.01)


def test_a_holiday_that_moves_is_found_and_sized_per_month():
    summary, *measures = _check(_history({"a": 0.25, "b": 0.25, "c": 0.25}))
    assert summary.kind == "calendar" and summary.data["found"] == ["Holi"]
    assert summary.data["in_horizon"] == ["Holi"]
    by_month = {}
    for signal in measures:
        assert signal.kind == "measured" and signal.data["signed"]
        by_month.setdefault(signal.data["months"][0], []).append(signal.data["uplift_pct"])
    # Holi 2026 (4 Mar) pulled buying into February; Holi 2027 (22 Mar) keeps it in March.
    assert set(by_month) == {"2027-02", "2027-03"}
    assert all(v < -1 for v in by_month["2027-02"]) and all(v > 1 for v in by_month["2027-03"])
    assert len(by_month["2027-03"]) >= 2  # at least two families
    assert "Mar 2027 holds 100% of the Holi period" in next(
        s.summary for s in measures if s.data["months"] == ["2027-03"]
    )


def test_noise_alone_finds_no_holiday():
    summary, *measures = _check(_history({}))
    assert measures == [] and summary.data["found"] == []
    assert "None had an effect beyond normal variation" in summary.summary


def test_an_effect_in_one_family_only_is_not_reported():
    summary, *measures = _check(_history({"a": 0.25}))
    assert measures == [] and "Holi" not in summary.data["found"]


def test_holidays_already_on_the_watch_list_are_skipped():
    summary, *measures = _check(_history({"a": 0.25, "b": 0.25, "c": 0.25}), skip=["holi"])
    assert "Holi" not in summary.data["found"] and measures == []


def test_check_needs_a_country():
    with pytest.raises(ProviderError):
        _check(_history({}), country="")


# --------------------------------------------------------------------------- validation

MONTHS = [date(2027, 2, 1), date(2027, 3, 1)]


def _measure(month: str, shift: float) -> dict:
    return {
        "family_id": "bottles",
        "uplift_pct": shift,
        "months": [month],
        "periods": [f"Holi:{month}"],
        "signed": True,
        "significant": True,
    }


def _finding(direction, months, low, high, citations):
    return ReasoningOut.model_validate(
        {
            "summary": "",
            "findings": [
                {
                    "driver_id": "_calendar", "family_id": "bottles", "channel": "demand",
                    "direction": direction, "months": months, "low_pct": low, "high_pct": high,
                    "evidence_tier": "measured", "quote": "", "citations": citations,
                    "already_in_forecast": False, "confidence": "high", "reasoning": "Holi",
                }
            ],
            "new_factors": [],
            "no_change": [],
        }
    )  # fmt: skip


def _validate(out):
    from engine.reason.adjust import check

    refs = {
        key: Reference(id=key, driver_id="_calendar", kind="measured", title="m", text="m")
        for key in ("M1", "M2")
    }
    measured = {"M1": _measure("2027-02", -4.0), "M2": _measure("2027-03", 6.0)}
    findings, _, _ = check(out, refs, {"_calendar": ["bottles"]}, MONTHS, 10, measured)
    return findings


def test_a_holiday_measure_supports_only_its_month_and_direction():
    (finding,) = _validate(_finding("up", ["2027-02", "2027-03"], -2, 12, ["M2"]))
    assert finding.tier == "measured" and finding.months == [date(2027, 3, 1)]
    assert (finding.low_pct, finding.high_pct) == (0.0, 9.0)  # sign kept, 1.5x the measure
    assert "months_limited_to_measure" in finding.flags
    assert finding.basis == "measured:bottles:Holi:2027-03"


def test_citing_the_opposite_month_does_not_count_as_measured():
    (finding,) = _validate(_finding("up", ["2027-02"], 2, 6, ["M1"]))
    assert finding.tier == "judgment" and "opposite_measure_ignored" in finding.flags


def test_finding_title_names_the_holiday():
    from engine.reason.report import finding_title

    (finding,) = _validate(_finding("down", ["2027-02"], -5, -2, ["M1"]))
    assert finding_title(finding) == "Holiday dates: Holi"


# --------------------------------------------------------------------------- whole review


def _with_holi(month: date, base: float) -> float:
    """The kit's seasonal history plus a Holi effect and a little noise."""
    from reason_kit import history_values

    share = _holi_share().get(month, 0.0)
    wobble = random.Random(f"{month}{base}").gauss(0, 0.02)
    return history_values(month, base) * (1 + 0.3 * share) * (1 + wobble)


class _HolidayModel(FakeModel):
    """FakeModel plus one finding for each March holiday measure it is shown."""

    def generate(self, **kwargs):
        result = super().generate(**kwargs)
        prompt = kwargs["prompt"]
        if kwargs["schema"] is not ReasoningOut or "[_calendar]" not in prompt:
            return result
        extra = []
        for line in prompt.splitlines():
            parts = line.split()
            if len(parts) > 6 and parts[0].startswith("M") and "Mar 2027 holds" in line:
                family = line.split("company's sales: ")[1].split()[0]
                extra.append(
                    {
                        "driver_id": "_calendar", "family_id": family, "channel": "demand",
                        "direction": "up", "months": ["2027-03"], "low_pct": 1, "high_pct": 50,
                        "evidence_tier": "measured", "quote": "", "citations": [parts[0]],
                        "already_in_forecast": False, "confidence": "high",
                        "reasoning": "Holi falls fully in March this year.",
                    }
                )  # fmt: skip
        old = result.data.model_dump()
        data = ReasoningOut.model_validate({**old, "findings": [*old["findings"], *extra]})
        return result.__class__(**{**result.__dict__, "data": data})


def test_review_includes_holiday_findings_from_the_check(tmp_path):
    from engine.reason.outcome import checks
    from engine.reason.run import Options, run_review

    client = make_client(tmp_path, calendar=True)
    store, _ = seed_store(tmp_path, values=_with_holi)
    model = _HolidayModel()
    run = run_review(client, store, None, Options(scenario=write_pack(tmp_path), client=model))

    state = next(s for s in run.drivers if s.driver_id == "_calendar")
    assert state.signals[0].kind == "calendar" and "Holi" in state.signals[0].data["found"]
    ((_, prompt),) = model.prompts
    assert "[_calendar] calendar" in prompt and "Mar 2027 holds" in prompt
    holiday = [f for f in run.findings if f.driver_id == "_calendar"]
    assert holiday and all(f.tier == "measured" and f.months == [date(2027, 3, 1)] for f in holiday)
    assert all(0 < f.high_pct < 50 for f in holiday)  # capped near the measured shift
    assert any(c.label == "holiday dates check" and c.ok for c in checks(run))
    assert run.status == "complete"


def test_review_skips_the_model_when_no_holiday_is_measurable(tmp_path):
    from engine.reason.run import Options, run_review

    client = make_client(tmp_path, calendar=True)
    store, _ = seed_store(tmp_path)  # the kit's history has no holiday effects (and no noise)
    model = FakeModel()
    run = run_review(client, store, None, Options(scenario=write_pack(tmp_path), client=model))
    state = next(s for s in run.drivers if s.driver_id == "_calendar")
    assert state.signals[0].data["found"] == []
    ((_, prompt),) = model.prompts
    assert "[_calendar]" not in prompt and run.status == "complete"
