"""End-to-end reasoning runs on a tiny client, with a fake model and a scenario pack."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from reason_kit import FakeModel, article, make_client, seed_store, write_pack

from engine.reason import store as records
from engine.reason.outcome import outcome
from engine.reason.profile import SCAN_ID
from engine.reason.report import render_html, render_markdown
from engine.reason.run import Options, apply_override, run_review
from engine.reason.schemas import Override, ReasoningError, ReasoningOut


def _run(client, store, pack, model=None, **kwargs):
    return run_review(client, store, None, Options(scenario=pack, client=model, **kwargs))


def test_one_call_checks_and_bands(tmp_path):
    client, (store, run_id) = make_client(tmp_path), seed_store(tmp_path)
    before = store.load_forecasts(run_id)
    model = FakeModel()
    run = _run(client, store, write_pack(tmp_path), model)

    assert [name for name, _ in model.prompts] == ["reason"]  # few articles: no triage call
    assert run.status == "complete" and len(run.calls) == 1 and run.calls[0].cost is not None
    by_key = {(f.driver_id, f.family_id): f for f in run.findings}
    nino = by_key["el_nino", "bottles"]
    assert nino.tier == "measured" and "unknown_citation_removed" in nino.flags
    assert [m.isoformat() for m in nino.months] == ["2027-04-01"]  # 2030 month dropped
    jars = by_key["el_nino", "jars"]
    assert jars.tier == "judgment" and "quote_not_found_downgraded" in jars.flags
    assert jars.high_pct == 10  # judgment cap
    resin = by_key["resin", "bottles"]
    assert resin.channel == "cost" and resin.low_pct == resin.high_pct == 0
    assert [q.driver_id for q in run.quiet] == ["rules"]

    bands = {(b.series_id, b.period.month): b for b in run.bands}
    assert bands["B1", 4].low == pytest.approx(103) and bands["B1", 4].high == pytest.approx(109)
    assert bands["B1", 3].low == bands["B1", 3].high == 100  # cost finding moves nothing
    assert bands["J1", 4].high == pytest.approx(220) and bands["J1", 4].low == 200
    assert store.load_forecasts(run_id).equals(before)  # stored forecast untouched

    page = render_html(run)
    assert "<script>alert" not in page and "&lt;script&gt;" in page
    assert "Bottles" in page and "What-if band" in page and "Scenario data" in page
    assert "## Bottles" in render_markdown(run)


def test_nothing_new_costs_nothing_and_same_inputs_return_saved_run(tmp_path):
    client, (store, _) = make_client(tmp_path), seed_store(tmp_path)
    pack = write_pack(tmp_path)
    first = _run(client, store, pack, FakeModel())
    second = _run(client, store, pack, model=None)  # no model available, none needed
    assert second.calls == [] and {d.status for d in second.drivers} == {"unchanged"}
    carried = {(f.driver_id, f.family_id): f for f in second.findings}
    assert carried["el_nino", "bottles"].carried_from == first.reason_id
    # The carried finding still points at the same sources, copied into the new run.
    before = {r.id: r for r in first.references}
    after = {r.id: r for r in second.references}
    original = next(
        f for f in first.findings if (f.driver_id, f.family_id) == ("el_nino", "bottles")
    )
    kept = carried["el_nino", "bottles"]
    assert kept.citations and len(kept.citations) == len(original.citations)
    assert [after[k].title for k in kept.citations] == [before[k].title for k in original.citations]
    assert {b.high for b in second.bands} == {b.high for b in first.bands}
    third = _run(client, store, pack, model=None)
    assert third.reason_id == second.reason_id and third.calls == []


def test_new_article_reassesses_only_its_driver(tmp_path):
    client, (store, _) = make_client(tmp_path), seed_store(tmp_path)
    _run(client, store, write_pack(tmp_path), FakeModel())
    extra = [
        {
            "url": "https://news.example/resin2",
            "title": "Resin supply tightens further now",
            "source": "news.example",
            "published": "2027-02-25T00:00:00Z",
            "snippet": "",
        }
    ]
    model = FakeModel()
    run = _run(client, store, write_pack(tmp_path, extra_resin=extra), model)
    assert {d.driver_id: d.status for d in run.drivers} == {
        "el_nino": "unchanged",
        "resin": "changed",
        "rules": "unchanged",
    }
    ((_, prompt),) = model.prompts
    assert "[resin]" in prompt and "[el_nino]" not in prompt
    assert "Resin supply tightens" in prompt and "PET resin prices rise" not in prompt
    assert any(f.driver_id == "el_nino" and f.carried_from for f in run.findings)


def test_triage_only_when_many_articles(tmp_path):
    client = make_client(tmp_path, triage_threshold=3, max_articles=4)
    store, _ = seed_store(tmp_path)
    model = FakeModel()
    run = _run(client, store, write_pack(tmp_path, many=6), model)
    assert [name for name, _ in model.prompts] == ["triage", "reason"]
    assert [c.model for c in run.calls] == ["small", "big"]
    reason_prompt = model.prompts[1][1]
    assert len([line for line in reason_prompt.splitlines() if line.strip().startswith("A")]) <= 4


def test_zero_call_budget_and_dry_run_spend_nothing(tmp_path):
    client, (store, _) = make_client(tmp_path, max_calls_per_run=0), seed_store(tmp_path)
    run = _run(client, store, write_pack(tmp_path), model=None)
    assert run.calls == [] and run.status == "partial"
    assert {item.split(":")[0] for item in run.not_assessed} == {"el_nino", "resin", "rules"}

    client2 = make_client(tmp_path / "b")
    store2, _ = seed_store(tmp_path / "b")
    dry = _run(client2, store2, write_pack(tmp_path / "b"), model=None, dry_run=True)
    assert dry.status == "dry_run" and dry.calls == [] and dry.estimate["calls"] == 1
    assert dry.estimate["input_tokens"] > 0 and records.latest_run(store2) is None


def test_override_recomputes_bands_without_a_call(tmp_path):
    client, (store, _) = make_client(tmp_path), seed_store(tmp_path)
    run = _run(client, store, write_pack(tmp_path), FakeModel())
    target = next(f for f in run.findings if f.driver_id == "el_nino" and f.family_id == "bottles")
    now = datetime.now(UTC)
    edited = apply_override(
        client,
        store,
        Override(
            reason_id=run.reason_id,
            finding_id=target.finding_id,
            action="edit",
            low_pct=1,
            high_pct=2,
            actor="planner",
            at=now,
        ),
    )
    band = next(b for b in edited.bands if b.series_id == "B1" and b.period.month == 4)
    assert (band.low, band.high) == (pytest.approx(101), pytest.approx(102))
    dismissed = apply_override(
        client,
        store,
        Override(
            reason_id=run.reason_id,
            finding_id=target.finding_id,
            action="dismiss",
            actor="planner",
            at=now,
        ),
    )
    band = next(b for b in dismissed.bands if b.series_id == "B1" and b.period.month == 4)
    assert band.low == band.high == 100
    assert len(records.call_ledger(store)) == 1
    with pytest.raises(ReasoningError):
        apply_override(
            client,
            store,
            Override(reason_id=run.reason_id, finding_id="F99", action="accept", actor="p", at=now),
        )


def test_weekly_forecasts_are_rejected(tmp_path):
    client = make_client(tmp_path)
    weekly = client.model_copy(
        update={"calendar": client.calendar.model_copy(update={"granularity": "weekly"})}
    )
    weekly._profile_dir = client.profile_dir
    store, _ = seed_store(tmp_path)
    with pytest.raises(ReasoningError, match="monthly"):
        _run(weekly, store, write_pack(tmp_path), FakeModel())


def test_reasoning_must_be_enabled(tmp_path):
    client = make_client(tmp_path)
    off = client.model_copy(
        update={"reasoning": client.reasoning.model_copy(update={"enabled": False})}
    )
    store, _ = seed_store(tmp_path)
    with pytest.raises(ReasoningError, match="not enabled"):
        _run(off, store, write_pack(tmp_path), FakeModel())


# --------------------------------------------------------------------------- open scan


def _with(pack, **drivers):
    document = json.loads(pack.read_text(encoding="utf-8"))
    document["drivers"].update(drivers)
    pack.write_text(json.dumps(document), encoding="utf-8")
    return pack


SCAN = [
    {
        "kind": "news",
        "summary": "open search",
        "data": {"query": "bottled water India"},
        "articles": [
            article(
                "https://news.example/port",
                "Port workers begin an indefinite strike at the main harbour",
                "Imports of caps and closures are stuck.",
            )
        ],
    }
]


def test_open_scan_raises_a_new_factor_under_stricter_checks(tmp_path):
    client, (store, _) = make_client(tmp_path), seed_store(tmp_path)
    model = FakeModel()
    run = _run(client, store, _with(write_pack(tmp_path), **{SCAN_ID: SCAN}), model)

    ((_, prompt),) = model.prompts
    assert "OTHER NEWS" in prompt and "Port workers begin" in prompt
    new = [f for f in run.findings if f.new_factor]
    assert [f.new_factor for f in new] == ["Port strike"]  # the invented one is dropped
    port = new[0]
    assert port.driver_id == "new:port_strike" and port.watch_query == "port strike"
    assert (port.low_pct, port.high_pct) == (-5, -2)  # new-factor cap, not the 10% one
    assert "judgment_capped_5pct" in port.flags and port.quote.startswith("Port workers")
    assert any("Invented boom" in g and "quote" in g for g in run.gaps)
    band = next(b for b in run.bands if b.series_id == "J1" and b.period.month == 3)
    assert band.low == pytest.approx(190) and band.high == pytest.approx(196)
    result = outcome(run)
    assert result.kind == "changes" and result.complete and result.new_factors == 1
    assert "1 new factor not on the watch list" in result.headline

    # Nothing new in the scan next month: the new factor is carried, no call needed.
    again = _run(client, store, _with(write_pack(tmp_path), **{SCAN_ID: SCAN}), model=None)
    assert again.calls == []
    assert any(f.new_factor == "Port strike" and f.carried_from for f in again.findings)


class QuietModel(FakeModel):
    """Finds nothing: the normal answer in most months."""

    def generate(self, **kwargs):
        result = super().generate(**kwargs)
        if kwargs["schema"] is ReasoningOut:
            quiet = ReasoningOut(
                summary="Nothing important changed.", findings=[], new_factors=[], no_change=[]
            )
            return result.__class__(**{**result.__dict__, "data": quiet})
        return result


def test_nothing_changed_is_a_normal_complete_result(tmp_path):
    client, (store, _) = make_client(tmp_path), seed_store(tmp_path)
    run = _run(client, store, _with(write_pack(tmp_path), **{SCAN_ID: SCAN}), QuietModel())
    result = outcome(run)
    assert run.status == "complete" and result.kind == "nothing" and result.complete
    assert result.headline.startswith("Nothing important changed.")


def test_failed_search_is_named_and_never_called_nothing(tmp_path):
    client, (store, _) = make_client(tmp_path), seed_store(tmp_path)
    failed = [
        {
            "kind": "news",
            "summary": "open search failed",
            "data": {"query": "bottled water India"},
            "ok": False,
            "error": "GDELT news is limiting requests from this network.",
        }
    ]
    model = QuietModel()
    run = _run(client, store, _with(write_pack(tmp_path), **{SCAN_ID: failed}), model)
    result = outcome(run)
    assert run.status == "partial" and not result.complete and result.kind == "nothing"
    assert "could not be checked" in result.headline
    assert not result.headline.startswith("Nothing important changed")
    assert [c.label for c in result.failed] == ["open news search 'bottled water India'"]
    assert result.failed_groups == [
        (
            "GDELT news is limiting requests from this network.",
            ["Open news search 'bottled water India'"],
        )
    ]
    assert any(g.startswith("could not check open news search") for g in run.gaps)
    ((_, prompt),) = model.prompts
    assert "SOURCES UNAVAILABLE THIS MONTH" in prompt and "limiting requests" in prompt


# --------------------------------------------------------------------------- stacking guards


def test_same_measured_effect_counts_once_and_judgment_is_capped_in_total(tmp_path):
    from datetime import date

    from engine.reason.adjust import bands
    from engine.reason.forecast import load_forecast
    from engine.reason.profile import load_profile
    from engine.reason.schemas import Finding

    client, (store, run_id) = make_client(tmp_path), seed_store(tmp_path)
    view = load_forecast(client, store, load_profile(client), run_id)
    april = [date(2027, 4, 1)]

    def finding(fid, driver, low, high, tier, basis="", flags=()):
        return Finding(
            finding_id=fid,
            driver_id=driver,
            family_id="bottles",
            channel="demand",
            direction="up",
            months=april,
            low_pct=low,
            high_pct=high,
            tier=tier,
            reasoning="x",
            confidence="low",
            basis=basis,
            flags=list(flags),
        )

    same = "measured:bottles:2025-04"
    four_regions = [finding(f"F{i}", f"cold_{i}", 2, 4.2, "measured", same) for i in range(1, 5)]
    rows, _, notes = bands(view, four_regions, cap=10)
    b1 = next(b for b in rows if b.series_id == "B1" and b.period == april[0])
    assert (b1.low, b1.high) == (pytest.approx(102), pytest.approx(104.2))  # once, not 4x
    assert any("same measured effect; counted once" in n for n in notes)

    judged = [finding(f"J{i}", f"guess_{i}", 0, 6, "judgment") for i in range(1, 4)]
    rows, _, notes = bands(view, judged, cap=10)
    b1 = next(b for b in rows if b.series_id == "B1" and b.period == april[0])
    assert b1.high == pytest.approx(110)  # 3 x 6% of judgment capped at 10% in total
    assert any("capped at ±10%" in n for n in notes)

    # A planner's own edit is a decision, not a guess: it is never capped or merged.
    edited = [*judged, finding("E1", "planner", 0, 5, "judgment", flags=["edited_by_Asha"])]
    rows, _, _ = bands(view, edited, cap=10)
    b1 = next(b for b in rows if b.series_id == "B1" and b.period == april[0])
    assert b1.high == pytest.approx(115)


def test_measured_findings_record_their_basis(tmp_path):
    client, (store, _) = make_client(tmp_path), seed_store(tmp_path)
    run = _run(client, store, write_pack(tmp_path), FakeModel())
    nino = next(f for f in run.findings if (f.driver_id, f.family_id) == ("el_nino", "bottles"))
    assert nino.tier == "measured" and nino.basis == "measured:bottles:2025-04"
    assert all(not f.basis for f in run.findings if f.tier != "measured")


def test_signals_that_move_nothing_are_not_called_changes(tmp_path):
    client, (store, _) = make_client(tmp_path), seed_store(tmp_path)
    run = _run(client, store, write_pack(tmp_path), FakeModel())
    only_alerts = run.model_copy(
        update={"findings": [f for f in run.findings if f.channel != "demand"]}
    )
    result = outcome(only_alerts)
    assert result.kind == "signals" and result.changes == 0 and result.signals >= 1
    assert result.headline.startswith("No change to the demand forecast")
    moving = outcome(run)
    assert moving.kind == "changes" and moving.changes >= 1
    assert "to the demand forecast, plus" in moving.headline


def test_review_months_setting_limits_the_review(tmp_path):
    client, (store, _) = make_client(tmp_path), seed_store(tmp_path)
    reasoning = client.reasoning.model_copy(update={"review_months": 1})
    client = client.model_copy(update={"reasoning": reasoning})
    client._profile_dir = tmp_path / "config" / "clients"
    run = _run(client, store, write_pack(tmp_path), FakeModel())
    assert len(run.months) == 1 and all(len(f.months) == 1 for f in run.findings)
    whole = _run(client, store, write_pack(tmp_path), FakeModel(), months=2)
    assert len(whole.months) == 2 and whole.reason_id != run.reason_id


def test_decision_on_a_shorter_review_keeps_its_months(tmp_path):
    """A planner's decision recomputes a review limited to the next month on that month only:
    the bands, families and adjusted rows must not spread to the rest of the horizon."""
    client, (store, _) = make_client(tmp_path, adjuster=True), seed_store(tmp_path)
    run = _run(client, store, write_pack(tmp_path), FakeModel(), months=1)
    assert len(run.months) == 1
    target = run.findings[0]
    decided = apply_override(
        client,
        store,
        Override(
            reason_id=run.reason_id,
            finding_id=target.finding_id,
            action="accept",
            actor="planner",
            at=datetime.now(UTC),
        ),
    )
    assert {b.period for b in decided.bands} == set(run.months)
    assert {r.period for r in decided.adjusted} <= set(run.months)
    assert all([m.period for m in f.months] == run.months for f in decided.families)
