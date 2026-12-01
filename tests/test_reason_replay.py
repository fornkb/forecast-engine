"""Honest replays: a review dated in the past sees only what was known then, and is scored
against what actually sold."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import polars as pl
import pytest
from reason_kit import FakeModel, make_client, seed_store, write_pack
from typer.testing import CliRunner

from engine import cli as engine_cli
from engine.reason.config import SourcesConfig
from engine.reason.connectors import Context, news
from engine.reason.connectors.http import HttpResponse
from engine.reason.forecast import load_forecast
from engine.reason.profile import load_profile
from engine.reason.report import render_html, render_markdown
from engine.reason.run import Options, run_review
from engine.reason.schemas import AdjustedRow, ReasoningError
from engine.reason.score import score_run

PAST = datetime(2025, 6, 2, 12, tzinfo=UTC)


def _ctx(http, as_of=PAST, **news_settings) -> Context:
    return Context(
        as_of=as_of,
        timezone="UTC",
        months=[date(2025, 7, 1)],
        sources=SourcesConfig.model_validate({"news": news_settings}),
        http=http,
    )


class _Driver:
    id = "duty"
    query = "edible oil import duty"
    params = {"country": "IN"}


def test_past_review_asks_google_for_that_window_and_drops_later_news():
    seen = {}
    feed = """<rss><channel>
      <item><title>Duty cut announced - Paper</title><link>https://p.example/a</link>
        <pubDate>Fri, 30 May 2025 10:00:00 GMT</pubDate><source url="https://p.example">Paper</source></item>
      <item><title>Prices fall after duty cut - Paper</title><link>https://p.example/b</link>
        <pubDate>Tue, 10 Jun 2025 10:00:00 GMT</pubDate><source url="https://p.example">Paper</source></item>
      <item><title>Undated commentary on duties - Paper</title><link>https://p.example/c</link>
        <source url="https://p.example">Paper</source></item>
    </channel></rss>"""

    def http(request, timeout):
        seen.update(request.params)
        return HttpResponse(200, feed.encode())

    (signal,) = news.fetch(_Driver(), _ctx(http, provider="google", lookback_days=30))
    assert "after:2025-05-03 before:2025-06-03" in seen["q"] and "when:" not in seen["q"]
    assert [a.title for a in signal.articles] == ["Duty cut announced"]


def test_past_review_uses_date_windows_for_gdelt_and_brave(monkeypatch):
    seen = {}

    def gdelt(request, timeout):
        seen.update(request.params)
        return HttpResponse(200, json.dumps({"articles": []}).encode())

    news.fetch(_Driver(), _ctx(gdelt, provider="gdelt", lookback_days=10))
    assert seen["startdatetime"] == "20250523000000" and seen["enddatetime"] == "20250602235959"
    assert "timespan" not in seen

    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "test-key")
    seen.clear()

    def brave(request, timeout):
        seen.update(request.params)
        return HttpResponse(200, json.dumps({"results": []}).encode())

    news.fetch(_Driver(), _ctx(brave, provider="brave", lookback_days=10))
    assert seen["freshness"] == "2025-05-23to2025-06-02"


def _replay_store(tmp_path):
    """History to 2027-02 in the store, but a forecast made at a 2026-12 cutoff."""
    store, _ = seed_store(tmp_path)
    months = [date(2027, 1, 1), date(2027, 2, 1)]
    baseline = {"B1": 100.0, "B2": 50.0, "J1": 200.0}
    points = pl.DataFrame(
        {
            "series_id": [s for s in baseline for _ in months],
            "period": months * len(baseline),
            "horizon": [1, 2] * len(baseline),
            "cutoff_period": [date(2026, 12, 1)] * (2 * len(baseline)),
            "model": ["m"] * (2 * len(baseline)),
            "forecast": [baseline[s] for s in baseline for _ in months],
            "q10": [0.8 * baseline[s] for s in baseline for _ in months],
            "q90": [1.2 * baseline[s] for s in baseline for _ in months],
        }
    )
    run_id = store.start_run("forecast", {"horizon": 2})
    store.write_forecasts(run_id, points)
    store.write_forecast_quantiles(run_id, points, [0.1, 0.9])
    return store, run_id


def test_review_history_stops_at_the_forecast_cutoff(tmp_path):
    client = make_client(tmp_path)
    store, run_id = _replay_store(tmp_path)
    view = load_forecast(client, store, load_profile(client), run_id)
    latest = max(m for values in view.history.values() for m in values)
    assert latest == date(2026, 12, 1)  # Jan and Feb 2027 sales exist but are never shown


def test_score_compares_model_rule_band_and_ai_against_actuals(tmp_path):
    client = make_client(tmp_path, adjuster=True)
    store, run_id = _replay_store(tmp_path)
    model = FakeModel()
    # The fake model's findings name 2027-03/04, outside this forecast: no adjustment, so
    # scoring must show AI == model and say why nothing changed.
    run = run_review(client, store, run_id, Options(scenario=write_pack(tmp_path), client=model))
    score = score_run(store, run)
    assert score is not None and len(score.rows) == 4  # 2 families x 2 months
    jan = next(r for r in score.rows if r.family_id == "bottles" and r.period.month == 1)
    assert jan.actual == pytest.approx(150) and jan.model == 150 and jan.ai == jan.model
    assert score.wape("model") == pytest.approx(score.wape("ai"))
    assert "Scored against actual sales" in render_html(run, score)
    assert "## Scored against actual sales" in render_markdown(run, score)
    assert score.as_dict()["family_months_scored"] == 4


def test_score_counts_where_the_adjustment_helped(tmp_path):
    client = make_client(tmp_path)
    store, run_id = _replay_store(tmp_path)
    run = run_review(
        client, store, run_id, Options(scenario=write_pack(tmp_path), client=FakeModel())
    )
    # Pretend the adjuster raised bottles in January by 10% when actual equals the forecast.
    rows = [
        AdjustedRow(
            series_id=b.series_id,
            family_id=b.family_id,
            period=b.period,
            baseline=b.baseline,
            adjusted=b.baseline * (1.1 if b.family_id == "bottles" and b.period.month == 1 else 1),
            low=b.baseline,
            high=b.baseline,
        )
        for b in run.bands
    ]
    score = score_run(store, run.model_copy(update={"adjusted": rows, "adjuster_status": "ran"}))
    better, worse, level = score.closer()
    assert (better, worse, level) == (0, 1, 0)
    assert score.wape("ai", changed_only=True) > score.wape("model", changed_only=True)


def test_forecast_cutoff_replays_a_past_forecast(tmp_path, monkeypatch):
    client = make_client(tmp_path)
    store, _ = seed_store(tmp_path)
    monkeypatch.setattr(engine_cli, "_load", lambda client_id: (client, store))
    result = CliRunner().invoke(
        engine_cli.app,
        [
            "forecast",
            "--client",
            "testwater",
            "--cutoff",
            "2026-10",
            "--horizon",
            "2",
            "--model",
            "naive",
        ],
    )
    assert result.exit_code == 0, result.output
    run_id = store.latest_run("forecast")
    stored = store.load_forecasts(run_id)
    assert set(stored["cutoff_period"].to_list()) == {date(2026, 10, 1)}
    assert sorted(set(stored["period"].to_list())) == [date(2026, 11, 1), date(2026, 12, 1)]


def test_past_review_refuses_a_forecast_made_from_later_sales(tmp_path, monkeypatch):
    """A review dated in the past must not review a forecast whose sales history runs past
    that date: the history, the measured effects and the forecast itself would all use sales
    that were not known yet. A forecast made at an earlier cutoff is accepted."""
    client = make_client(tmp_path)
    store, latest = seed_store(tmp_path)  # sales and forecast cutoff run to 2027-02
    with pytest.raises(ReasoningError, match="cutoff"):
        run_review(
            client,
            store,
            None,
            Options(scenario=write_pack(tmp_path), client=FakeModel(), as_of=date(2026, 5, 3)),
        )
    monkeypatch.setattr(engine_cli, "_load", lambda client_id: (client, store))
    result = CliRunner().invoke(
        engine_cli.app,
        ["forecast", "--client", "testwater", "--cutoff", "2026-04", "--horizon", "2",
         "--model", "naive"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    run = run_review(
        client,
        store,
        None,
        Options(scenario=write_pack(tmp_path), client=FakeModel(), as_of=date(2026, 5, 3)),
    )
    assert run.forecast_run_id != latest and run.as_of == date(2026, 5, 3)
