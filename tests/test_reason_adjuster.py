"""The adjuster call: checked findings -> AI-adjusted forecast, with Python honesty checks."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from reason_kit import FakeModel, make_client, seed_store, write_pack

from engine.reason import adjuster
from engine.reason.forecast import load_forecast
from engine.reason.profile import load_profile
from engine.reason.report import render_html, render_markdown
from engine.reason.run import Options, apply_override, run_review
from engine.reason.schemas import AdjustOut, Finding, Override

APRIL, MARCH = date(2027, 4, 1), date(2027, 3, 1)


def _run(client, store, pack, model=None, **kwargs):
    return run_review(client, store, None, Options(scenario=pack, client=model, **kwargs))


def test_adjuster_writes_the_adjusted_forecast_and_python_checks_it(tmp_path):
    client = make_client(tmp_path, adjuster=True)
    store, run_id = seed_store(tmp_path)
    before = store.load_forecasts(run_id)
    model = FakeModel()
    run = _run(client, store, write_pack(tmp_path), model)

    assert [name for name, _ in model.prompts] == ["reason", "adjust"]
    adjust_prompt = model.prompts[1][1]
    # The adjuster sees the forecast, the history and only demand findings with evidence.
    assert "HISTORY" in adjust_prompt and "FORECAST" in adjust_prompt
    assert "CHECKED FINDINGS" in adjust_prompt and "resin" not in adjust_prompt.split("CHECKED")[1]
    assert "C1" in adjust_prompt  # customers and their shares are listed

    assert run.adjuster_status == "ran" and len(run.calls) == 2
    by_family = {(a.family_id, a.period): a for a in run.adjustments}
    bottles = by_family["bottles", APRIL]
    assert bottles.change_pct == pytest.approx(6) and bottles.basis == "measured"
    jars = by_family["jars", APRIL]
    # The finding behind it is an AI judgment, so a "measured" claim is relabelled.
    assert jars.basis == "ai_estimate" and "basis_relabelled_ai_estimate" in jars.flags
    assert len(run.adjustments) == 2  # the three bad changes were dropped, visibly
    assert any("F99" in g or "no checked finding" in g for g in run.gaps)
    assert any("not a forecast family" in g for g in run.gaps)
    assert any("names no customer" in g for g in run.gaps)

    rows = {(r.series_id, r.period): r for r in run.adjusted}
    assert rows["B1", APRIL].adjusted == pytest.approx(106)
    assert rows["J1", APRIL].adjusted == pytest.approx(210)
    assert rows["B1", MARCH].adjusted == rows["B1", MARCH].baseline == 100
    family = next(f for f in run.families if f.family_id == "bottles")
    april = next(m for m in family.months if m.period == APRIL)
    assert april.adjusted == pytest.approx(159) and april.baseline == 150
    assert bottles.baseline == 150 and bottles.adjusted == pytest.approx(159)
    assert store.load_forecasts(run_id).equals(before)  # the stored forecast is untouched

    page = render_html(run)
    assert "AI-adjusted" in page and "Sized from" in page
    assert "AI-adjusted" in render_markdown(run)


def test_nothing_new_reuses_the_adjustment_without_a_call(tmp_path):
    client = make_client(tmp_path, adjuster=True)
    store, _ = seed_store(tmp_path)
    pack = write_pack(tmp_path)
    first = _run(client, store, pack, FakeModel())
    second = _run(client, store, pack, model=None, full=False)
    assert second.calls == [] and second.adjuster_status == "reused"
    assert {(r.series_id, r.period, r.adjusted) for r in second.adjusted} == {
        (r.series_id, r.period, r.adjusted) for r in first.adjusted
    }


def test_dismissing_a_finding_removes_its_adjustment_without_a_call(tmp_path):
    client = make_client(tmp_path, adjuster=True)
    store, _ = seed_store(tmp_path)
    run = _run(client, store, write_pack(tmp_path), FakeModel())
    nino = next(f for f in run.findings if (f.driver_id, f.family_id) == ("el_nino", "bottles"))
    updated = apply_override(
        client,
        store,
        Override(
            reason_id=run.reason_id,
            finding_id=nino.finding_id,
            action="dismiss",
            actor="planner",
            at=datetime.now(UTC),
        ),
    )
    rows = {(r.series_id, r.period): r for r in updated.adjusted}
    assert rows["B1", APRIL].adjusted == 100  # back to the model's forecast
    assert rows["J1", APRIL].adjusted == pytest.approx(210)  # the other change stays
    gone = next(a for a in updated.adjustments if a.family_id == "bottles")
    assert "finding_dismissed" in gone.flags


def test_call_budget_keeps_room_for_the_adjuster_or_says_it_was_skipped(tmp_path):
    client = make_client(tmp_path, adjuster=True, max_calls_per_run=1)
    store, _ = seed_store(tmp_path)
    run = _run(client, store, write_pack(tmp_path), FakeModel())
    assert [c.stage for c in run.calls] == ["reason"]
    assert run.adjuster_status == "skipped" and any("call budget" in g for g in run.gaps)
    assert run.adjusted == [] and run.adjustments == []

    dry_client = make_client(tmp_path / "b", adjuster=True)
    store2, _ = seed_store(tmp_path / "b")
    dry = _run(dry_client, store2, write_pack(tmp_path / "b"), model=None, dry_run=True)
    assert dry.estimate["calls"] == 2  # review + adjuster


def _finding(fid: str, family: str, direction: str, low: float, high: float, tier="judgment"):
    return Finding(
        finding_id=fid,
        driver_id="d",
        family_id=family,
        channel="demand",
        direction=direction,
        months=[APRIL],
        low_pct=low,
        high_pct=high,
        tier=tier,
        citations=["A1"],
        reasoning="r",
        confidence="medium",
    )


def _view(tmp_path):
    client = make_client(tmp_path)
    store, run_id = seed_store(tmp_path)
    return load_forecast(client, store, load_profile(client), run_id)


def test_honesty_checks_direction_cap_customers_and_scope(tmp_path):
    view = _view(tmp_path)
    findings = [_finding("F1", "bottles", "up", 2, 8), _finding("F2", "jars", "down", -6, -1)]

    def change(**kw):
        base = {
            "family_id": "bottles",
            "month": "2027-04",
            "customers": [],
            "change_pct": 5,
            "low_pct": 2,
            "high_pct": 8,
            "finding_ids": ["F1"],
            "basis": "ai_estimate",
            "reasoning": "x",
        }
        return {**base, **kw}

    out = AdjustOut.model_validate(
        {
            "summary": "",
            "changes": [
                change(customers=["c1"]),  # one customer only (case-insensitive name)
                change(family_id="jars", change_pct=4, low_pct=1, high_pct=6, finding_ids=["F2"]),
                change(
                    family_id="jars", change_pct=-80, low_pct=-90, high_pct=-70, finding_ids=["F2"]
                ),
                change(month="2027-03"),  # F1 does not cover March
            ],
        }
    )
    kept, notes = adjuster.check(out, findings, view, 50)
    assert [a.customers for a in kept] == [["C1"], []]
    capped = kept[1]
    assert capped.change_pct == -50 and capped.low_pct == -50 and "capped_50pct" in capped.flags
    assert any("against the direction" in n for n in notes)
    assert any("no checked finding" in n for n in notes)

    rows, sized, families = adjuster.apply(view, kept)
    by_row = {(r.series_id, r.period): r for r in rows}
    assert by_row["B1", APRIL].adjusted == pytest.approx(105)  # customer C1
    assert by_row["B2", APRIL].adjusted == 50  # customer C2 is untouched
    assert by_row["J1", APRIL].adjusted == pytest.approx(100)  # -50%
    assert sized[0].baseline == 100 and sized[0].adjusted == pytest.approx(105)
    assert all(r.adjusted >= 0 and r.low <= r.adjusted <= r.high for r in rows)


def test_direction_only_findings_reach_the_adjuster_but_cost_findings_do_not():
    sized = _finding("F1", "bottles", "up", 2, 8)
    direction_only = _finding("F2", "bottles", "down", 0, 0, tier="none")
    cost = sized.model_copy(update={"finding_id": "F3", "channel": "cost"})
    unsourced = sized.model_copy(update={"finding_id": "F4", "citations": []})
    priced_in = sized.model_copy(update={"finding_id": "F5", "already_in_forecast": True})
    assert [
        f.finding_id
        for f in adjuster.candidates([sized, direction_only, cost, unsourced, priced_in])
    ] == ["F1", "F2"]


def test_a_change_past_its_measured_size_is_not_called_measured(tmp_path):
    view = _view(tmp_path)
    findings = [_finding("F1", "bottles", "up", 2, 4, tier="measured")]

    def change(pct):
        return {
            "family_id": "bottles",
            "month": "2027-04",
            "customers": [],
            "change_pct": pct,
            "low_pct": pct - 1,
            "high_pct": pct + 1,
            "finding_ids": ["F1"],
            "basis": "measured",
            "reasoning": "x",
        }

    within = AdjustOut.model_validate({"summary": "", "changes": [change(4.5)]})
    beyond = AdjustOut.model_validate({"summary": "", "changes": [change(12)]})
    (kept,), _ = adjuster.check(within, findings, view, 50)
    assert kept.basis == "measured"
    (kept,), _ = adjuster.check(beyond, findings, view, 50)
    assert kept.basis == "ai_estimate" and kept.change_pct == 12  # the number stays the AI's
    assert "beyond_measured_size_relabelled_ai_estimate" in kept.flags


class _AdjusterTimesOut(FakeModel):
    """The review call answers; the adjuster call times out until `fail` is cleared."""

    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    def generate(self, *, schema, **kwargs):
        if schema is AdjustOut and self.fail:
            from engine.reason.llm import LLMError

            self.prompts.append((kwargs.get("name", ""), ""))
            raise LLMError("openai_network_error", retryable=True)
        return super().generate(schema=schema, **kwargs)


def test_a_failed_adjuster_call_is_retried_not_served_from_the_saved_run(tmp_path):
    """A review whose adjuster call failed (a timeout) is not a finished answer: running the
    same review again must try the adjuster again instead of returning the unadjusted run."""
    client, (store, _) = make_client(tmp_path, adjuster=True), seed_store(tmp_path)
    pack = write_pack(tmp_path)
    model = _AdjusterTimesOut()
    for full in (False, True):  # "reassess all" repeats the very same inputs
        model.fail = True
        first = _run(client, store, pack, model, full=full)
        assert first.adjuster_status == "failed" and first.adjusted == []
        model.fail = False
        second = _run(client, store, pack, model, full=full)
        assert second.adjuster_status == "ran" and second.adjusted, full
