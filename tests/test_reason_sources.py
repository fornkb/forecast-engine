"""Connectors, change detection, measured effects and the company profile (no network)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from reason_kit import PROFILE, make_client, seed_store

from engine.reason.config import SourcesConfig
from engine.reason.connectors import Context, calendar, enso, news, weather
from engine.reason.connectors.http import HttpResponse, ProviderError
from engine.reason.forecast import analog_uplift, assign_family
from engine.reason.profile import (
    draft_profile,
    from_draft,
    load_catalog,
    load_profile,
    resolve,
    save_profile,
)
from engine.reason.schemas import CompanyProfile, ProfileDraftOut, Signal
from engine.reason.signals import fingerprint, measured_from_params

FIXTURE = Path(__file__).parent / "fixtures" / "reasoning" / "noaa_enso.html"
MONTHS = [date(2027, 3, 1), date(2027, 4, 1)]


def ctx(http, **sources) -> Context:
    return Context(
        as_of=datetime(2027, 2, 26, 12, tzinfo=UTC),
        timezone="Asia/Kolkata",
        months=MONTHS,
        sources=SourcesConfig.model_validate(sources),
        http=http,
    )


def driver(template: str, params: dict, families=("bottles",)):
    profile = CompanyProfile.model_validate(PROFILE)
    from engine.reason.schemas import Driver

    item = Driver(id="d", template=template, families=list(families), params=params)
    return resolve(profile, load_catalog(), item)


def test_gdelt_dedupes_syndicated_copies_and_reports_bad_queries():
    body = {
        "articles": [
            {
                "url": "https://a.example/1?utm_source=x",
                "title": "Resin prices jump in India",
                "seendate": "20270220T101500Z",
                "domain": "a.example",
                "sourcecountry": "India",
            },
            {
                "url": "https://b.example/2",
                "title": "Resin prices jump in India!",
                "seendate": "20270220T111500Z",
                "domain": "b.example",
            },
            {
                "url": "https://c.example/3",
                "title": "Freight rates ease at western ports",
                "seendate": "bad",
                "domain": "c.example",
            },
        ]
    }
    seen = {}

    def http(request, timeout):
        seen.update(request.params)
        return HttpResponse(200, json.dumps(body).encode())

    (signal,) = news.fetch(driver("commodity_news", {"commodity": "PET resin"}), ctx(http))
    assert seen["query"].startswith("PET resin price") and "sourcelang:english" in seen["query"]
    assert [a.url for a in signal.articles] == ["https://a.example/1", "https://c.example/3"]
    assert signal.articles[0].published.day == 20 and signal.articles[1].published is None
    with pytest.raises(ProviderError, match="GDELT"):
        news.fetch(
            driver("commodity_news", {"commodity": "x"}),
            ctx(lambda r, t: HttpResponse(200, b"Your query was too short")),
        )


def test_enso_parses_status_and_issue_date():
    page = (
        "<html><b>DIAGNOSTIC DISCUSSION issued by CLIMATE PREDICTION CENTER/NCEP/NWS "
        "12 November 2026</b> ENSO Alert System Status: El Ni&ntilde;o Advisory "
        "Synopsis: El Ni&ntilde;o is likely to continue (79% chance). More text.</html>"
    )
    data = enso.parse(page)
    assert data == {
        "issue_date": "2026-11-12",
        "status": "El Niño Advisory",
        "synopsis": "El Niño is likely to continue (79% chance). More text.",
    }
    assert (
        enso.parse(FIXTURE.read_text(encoding="utf-8", errors="replace"))["status"] == "not stated"
    )


def test_weather_monthly_anomaly_and_missing_months():
    def daily(start: date, days: int, temp: float, rain: float) -> dict:
        times = [date.fromordinal(start.toordinal() + i).isoformat() for i in range(days)]
        return {
            "daily": {
                "time": times,
                "temperature_2m_mean": [temp] * days,
                "precipitation_sum": [rain] * days,
            }
        }

    seasonal = daily(date(2027, 3, 1), 31, 30.0, 0.1)  # March only: April has no outlook
    archive = {"daily": {k: [] for k in ("time", "temperature_2m_mean", "precipitation_sum")}}
    for year in range(2017, 2027):
        part = daily(date(year, 3, 1), 31, 28.0, 0.2)["daily"]
        for key in archive["daily"]:
            archive["daily"][key] += part[key]

    def http(request, timeout):
        return HttpResponse(
            200, json.dumps(seasonal if "seasonal" in request.url else archive).encode()
        )

    (signal,) = weather.fetch(driver("seasonal_weather", {"region": "r1"}), ctx(http))
    march, april = signal.data["months"]
    assert march["temp_anomaly_c"] == 2.0 and march["rain_mm"] == pytest.approx(3.1)
    assert march["rain_normal_mm"] == pytest.approx(6.2) and april["coverage"] == "none"
    assert "no outlook" in signal.summary


def test_festival_shift_and_measured_uplift():
    history = {
        date(y, m, 1): (150.0 if (y, m) in {(2024, 10), (2025, 11)} else 100.0)
        for y in (2024, 2025, 2026)
        for m in range(1, 13)
    }
    item = driver(
        "festival",
        {"festival": "Diwali", "dates": ["2024-10-31", "2025-11-12", "2026-10-25", "2027-11-02"]},
        families=("bottles",),
    )
    context = Context(
        as_of=datetime(2026, 9, 1, tzinfo=UTC),
        timezone="Asia/Kolkata",
        months=[date(2026, 10, 1), date(2026, 11, 1)],
        sources=SourcesConfig(),
        history={"bottles": history},
    )
    signals = calendar.fetch(item, context)
    shift = signals[0].data["in_horizon"]
    assert shift == [
        {"month": "2026-10", "date": "2026-10-25", "last_year": "2025-11-12", "moved": True}
    ]
    measured = next(s for s in signals if s.kind == "measured")
    assert measured.data["family_id"] == "bottles" and measured.data["uplift_pct"] > 30


def test_analog_uplift_removes_trend():
    history = {}
    for year, level in ((2024, 100.0), (2025, 110.0), (2026, 121.0)):
        for month in range(1, 13):
            lift = 1.2 if (year, month) == (2025, 4) else 1.0
            history[date(year, month, 1)] = level * lift
    uplift, used = analog_uplift(history, [date(2025, 4, 1)])
    assert used == 1 and uplift == pytest.approx(20.0)  # 20% lift, 10%/yr growth removed
    assert analog_uplift(history, [date(2023, 4, 1)]) is None


def test_fingerprint_ignores_small_weather_moves_but_not_status_changes():
    def weather_signal(anomaly):
        return Signal(
            driver_id="d",
            kind="weather",
            summary="w",
            data={
                "months": [
                    {
                        "period": "2027-03",
                        "coverage": "complete",
                        "temp_anomaly_c": anomaly,
                        "rain_mm": 5,
                        "rain_normal_mm": 5,
                    }
                ]
            },
        )

    assert fingerprint([weather_signal(1.1)]) == fingerprint([weather_signal(1.2)])
    assert fingerprint([weather_signal(1.1)]) != fingerprint([weather_signal(2.0)])
    status = [Signal(driver_id="d", kind="enso", summary="x", data={"status": "Watch"})]
    other = [Signal(driver_id="d", kind="enso", summary="y", data={"status": "Advisory"})]
    assert fingerprint(status) != fingerprint(other)


def test_profile_resolution_and_family_rules(tmp_path):
    profile = CompanyProfile.model_validate(PROFILE)
    assert assign_family(profile, "X", "JAR-20", "ZZ") == "jars"
    assert assign_family(profile, "X", "OTHER", "BTL") == "bottles"
    assert assign_family(profile, "X", "OTHER", "ZZ") == "unassigned"
    resin = driver("commodity_news", {"commodity": "PET resin"})
    assert resin.query == "PET resin price" and resin.error is None
    enso_driver = driver("enso", {}, families=("*",))
    assert "India" in enso_driver.query and enso_driver.families == ["bottles", "jars"]
    assert "missing params: topic" in driver("policy_news", {}).error
    assert driver("nope", {}).error.startswith("unknown template")
    assert {"enso", "festival", "commodity_news", "seasonal_weather"} <= load_catalog().keys()


def test_onboarding_draft_is_checked_and_saved(tmp_path):
    client = make_client(tmp_path)
    store, _ = seed_store(tmp_path)
    draft = ProfileDraftOut.model_validate(
        {
            "company_name": "TestWater",
            "summary": "Water.",
            "scan_topics": ["bottled water India"],
            "questions": ["What is JR?"],
            "regions": [{"id": "r1", "name": "R", "country": "IN", "latitude": 1, "longitude": 2}],
            "families": [
                {
                    "id": "Bottled Water",
                    "name": "Bottles",
                    "description": "",
                    "item_groups": ["BTL", "GHOST"],
                    "inputs": ["PET"],
                    "regions": ["r1"],
                    "customers": "",
                }
            ],
            "drivers": [
                {
                    "id": "El Nino",
                    "template": "enso",
                    "families": ["Bottled Water"],
                    "mechanism": "Hot.",
                    "params": [{"name": "analog_periods", "value": "2025-04, 2025-05"}],
                },
                {
                    "id": "made up",
                    "template": "astrology",
                    "families": [],
                    "mechanism": "",
                    "params": [],
                },
            ],
        }
    )

    class Model:
        provider = "openai"
        prompt = ""

        def generate(self, **kwargs):
            from engine.reason.llm.base import LLMResult
            from engine.reason.schemas import Usage

            Model.prompt = kwargs["prompt"]
            return LLMResult(
                data=draft,
                text=draft.model_dump_json(),
                usage=Usage(),
                provider="openai",
                model="m",
                request_hash="h",
            )

    profile, _ = draft_profile(client, store, Model(), "m", 1000, about="We bottle water.")
    assert "BTL" in Model.prompt and "We bottle water." in Model.prompt and "enso" in Model.prompt
    assert [f.id for f in profile.families] == ["bottled_water"]
    assert profile.families[0].match.item_group == ["BTL"]
    assert [d.id for d in profile.drivers] == ["el_nino"]
    assert profile.drivers[0].params["analog_periods"] == ["2025-04", "2025-05"]
    assert "GHOST" in profile.notes and "astrology" in profile.notes
    path = save_profile(client, store, profile, "admin")
    assert path.exists() and load_profile(client).open_questions == ["What is JR?"]
    assert from_draft(draft, load_catalog(), {"BTL"}).status == "draft"


def test_gdelt_live_requests_are_paced_and_retried_after_429(monkeypatch):
    """GDELT allows one request every ~5 s; a 429 is retried instead of losing the driver."""
    answers = [HttpResponse(429, b"Please limit requests"), HttpResponse(200, b'{"articles": []}')]
    calls = []

    def live(request, timeout):
        calls.append(request.url)
        return answers.pop(0)

    monkeypatch.setattr(news, "http_get", live)  # treat the fake as the real transport
    monkeypatch.setattr(news, "GDELT_GAP_SECONDS", 0.0)
    (signal,) = news.fetch(driver("commodity_news", {"commodity": "PET resin"}), ctx(live))
    assert signal.ok and len(calls) == 2


def test_gdelt_pauses_after_repeated_429(monkeypatch):
    calls = []

    def limited(request, timeout):
        calls.append(request.url)
        return HttpResponse(429, b"Please limit requests")

    monkeypatch.setattr(news, "http_get", limited)
    monkeypatch.setattr(news, "GDELT_GAP_SECONDS", 0.0)
    monkeypatch.setattr(news, "_gdelt_paused_until", 0.0)
    item = driver("commodity_news", {"commodity": "PET resin"})
    for _ in range(2):  # the collector turns this error into a visible gap on the driver
        with pytest.raises(ProviderError, match="limiting requests"):
            news.fetch(item, ctx(limited))
    assert len(calls) == 3  # three tries on the first driver, none on the second


# --------------------------------------------------------------------------- regions, analogs


def test_region_must_be_one_known_region_never_a_silent_fallback():
    from engine.reason.profile import load_catalog, resolve, setup_problems
    from engine.reason.schemas import Driver

    profile = CompanyProfile.model_validate(
        {
            "company": {
                "name": "X",
                "regions": [
                    {"id": "rajasthan", "name": "Rajasthan", "country": "IN"},
                    {"id": "haryana", "name": "Haryana", "country": "IN"},
                ],
            },
            "families": [{"id": "f", "name": "F"}],
        }
    )
    catalog = load_catalog()

    def run(region):
        driver = Driver(id="w", template="seasonal_weather", params={"region": region})
        return resolve(profile, catalog, driver)

    assert run("haryana").region.id == "haryana" and run("haryana").error is None
    assert run("Haryana").region.id == "haryana"  # by name, any case
    assert run(["haryana"]).region.id == "haryana"
    for bad in (["Haryana", "India"], "Madhya Pradesh", ""):
        resolved = run(bad)
        assert resolved.region is None and "region must be one region id" in resolved.error
    missing = resolve(profile, catalog, Driver(id="w", template="seasonal_weather"))
    assert "missing params: region" in missing.error
    broken = profile.model_copy(
        update={"drivers": [Driver(id="w", template="seasonal_weather", params={"region": "MP"})]}
    )
    assert "- w: region must be one region id" in setup_problems(broken, catalog)


def test_draft_splits_only_list_params():
    from engine.reason.profile import from_draft, load_catalog

    draft = ProfileDraftOut.model_validate(
        {
            "company_name": "X",
            "summary": "",
            "regions": [],
            "families": [],
            "drivers": [
                {
                    "id": "w",
                    "template": "commodity_news",
                    "families": [],
                    "mechanism": "",
                    "params": [
                        {"name": "commodity", "value": "palm oil, palm stearin"},
                        {"name": "analog_periods", "value": "2024-10, 2024-11"},
                    ],
                }
            ],
            "scan_topics": [],
            "questions": [],
        }
    )
    params = from_draft(draft, load_catalog(), set()).drivers[0].params
    assert params["commodity"] == "palm oil, palm stearin"
    assert params["analog_periods"] == ["2024-10", "2024-11"]


def test_analog_months_moving_both_ways_are_not_one_measured_effect():
    from types import SimpleNamespace

    from engine.reason.profile import ResolvedDriver
    from engine.reason.schemas import Driver, DriverTemplate

    history = {date(year, month, 1): 100.0 for year in (2023, 2024, 2025) for month in range(1, 13)}
    history[date(2024, 9, 1)] = 112.0  # buy-ahead
    history[date(2024, 11, 1)] = 85.0  # the drop that followed
    template = DriverTemplate(id="t", kind="policy", description="", connectors=[])

    def measured(periods):
        driver = Driver(id="duty", template="t", params={"analog_periods": periods})
        resolved = ResolvedDriver(driver, template, ["f"], driver.params)
        return measured_from_params(resolved, SimpleNamespace(history={"f": history}))

    (mixed,) = measured(["2024-09", "2024-11"])
    assert not mixed.ok and "opposite directions" in mixed.error and "2024-09 +" in mixed.error
    (drop,) = measured(["2024-11"])
    assert drop.ok and drop.data["uplift_pct"] < -10


GOOGLE_FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>"PET resin price" - Google News</title>
<item><title>Resin prices jump in India - Plastics Daily</title>
<link>https://news.google.com/rss/articles/abc?oc=5</link>
<pubDate>Fri, 20 Feb 2027 10:15:00 GMT</pubDate>
<source url="https://plastics.example">Plastics Daily</source></item>
<item><title>Resin prices jump in India - Another Wire</title>
<link>https://news.google.com/rss/articles/def</link>
<pubDate>not a date</pubDate>
<source url="https://wire.example">Another Wire</source></item>
<item><title>No link at all</title></item>
</channel></rss>"""


def test_google_news_rss_parses_headlines_dates_and_edition():
    seen = {}

    def http(request, timeout):
        seen.update(request.params)
        return HttpResponse(200, GOOGLE_FEED)

    sources = {"news": {"provider": "google", "lookback_days": 30}}
    (signal,) = news.fetch(
        driver("commodity_news", {"commodity": "PET resin"}), ctx(http, **sources)
    )
    assert seen["q"] == "PET resin price when:30d"
    assert (seen["gl"], seen["hl"], seen["ceid"]) == ("IN", "en-IN", "IN:en")  # driver's country
    (first,) = signal.articles  # the syndicated copy is deduped; the linkless item skipped
    assert first.title == "Resin prices jump in India" and first.source == "Plastics Daily"
    assert first.published.day == 20 and first.url.startswith("https://news.google.com/")
    with pytest.raises(ProviderError, match="unreadable"):
        news.fetch(
            driver("commodity_news", {"commodity": "x"}),
            ctx(lambda r, t: HttpResponse(200, b"<html>blocked"), **sources),
        )
    edition = {"news": {"provider": "google", "edition": "GB:en"}}
    news.fetch(driver("commodity_news", {"commodity": "x"}), ctx(http, **edition))
    assert seen["ceid"] == "GB:en"


def test_failed_fetches_are_never_cached(tmp_path):
    from engine.reason.signals import _fetch
    from engine.store import EngineStore

    store = EngineStore("t", root=tmp_path)
    store.init_schema()
    calls = []

    def http(request, timeout):
        calls.append(request)
        return HttpResponse(429, b"")

    scan = driver("topic_news", {"topic": "x"})
    scan = scan.__class__(
        scan.driver, scan.template.model_copy(update={"connectors": ["scan"]}), scan.families,
        {"queries": ["a", "b"], "country": "IN"}, "a | b",
    )  # fmt: skip
    sources = {"news": {"provider": "google"}, "cache_hours": 12}
    first, _ = _fetch("scan", scan, ctx(http, **sources), store, 12)
    assert [s.ok for s in first] == [False, False]
    second, hit = _fetch("scan", scan, ctx(http, **sources), store, 12)
    assert not hit and len(calls) == 4  # tried again, not replayed from the cache


def _noisy_history(lift: dict | None = None) -> dict:
    """Three flat years with a repeatable ±5% wobble, plus optional lifted months."""
    wobble = [5, -4, 3, -5, 4, -3, 5, -4, 3, -5, 4, -3]
    history = {}
    for year in (2023, 2024, 2025):
        for month in range(1, 13):
            history[date(year, month, 1)] = 100.0 * (1 + wobble[(month + year) % 12] / 100)
    for month, factor in (lift or {}).items():
        history[month] *= factor
    return history


def test_month_noise_matches_the_wobble_and_needs_enough_history():
    from engine.reason.forecast import month_noise

    noise = month_noise(_noisy_history())
    assert 5 < noise < 12  # a ±5% wobble, measured month against month
    short = {m: v for m, v in _noisy_history().items() if m.year == 2025}
    assert month_noise(short) is None


def test_measured_effect_must_clear_normal_noise():
    from types import SimpleNamespace

    from engine.reason.profile import ResolvedDriver
    from engine.reason.schemas import Driver, DriverTemplate

    template = DriverTemplate(id="t", kind="weather", description="", connectors=[])

    def measured(history, periods):
        driver = Driver(id="w", template="t", params={"analog_periods": periods})
        resolved = ResolvedDriver(driver, template, ["f"], driver.params)
        (signal,) = measured_from_params(resolved, SimpleNamespace(history={"f": history}))
        return signal

    small = measured(_noisy_history({date(2024, 1, 1): 1.04}), ["2024-01"])
    assert not small.data["significant"] and "within normal variation" in small.summary
    months = [date(2024, m, 1) for m in (9, 10, 11, 12)]
    big = measured(
        _noisy_history(dict.fromkeys(months, 0.85)), [f"2024-{m:02d}" for m in (9, 10, 11, 12)]
    )
    assert big.data["significant"] and "beyond normal variation" in big.summary
    assert big.data["margin_pct"] < small.data["margin_pct"]  # four months: a tighter margin


def test_measured_finding_within_noise_is_downgraded_but_still_bounded():
    from engine.reason.adjust import check
    from engine.reason.schemas import ReasoningOut, Reference

    refs = {"M1": Reference(id="M1", driver_id="cold", kind="measured", title="m", text="m")}
    measure = {
        "family_id": "bottles",
        "uplift_pct": 4.2,
        "periods": ["2024-01"],
        "significant": False,
    }
    out = ReasoningOut.model_validate(
        {
            "summary": "",
            "findings": [
                {
                    "driver_id": "cold", "family_id": "bottles", "channel": "demand",
                    "direction": "up", "months": ["2027-03"], "low_pct": 2, "high_pct": 9,
                    "evidence_tier": "measured", "quote": "", "citations": ["M1"],
                    "already_in_forecast": False, "confidence": "medium", "reasoning": "cold",
                }
            ],
            "new_factors": [],
            "no_change": [],
        }
    )  # fmt: skip
    (finding,), _, _ = check(out, refs, {"cold": ["bottles"]}, MONTHS, 10, {"M1": measure})
    assert finding.tier == "judgment" and "measured_effect_within_noise" in finding.flags
    assert finding.high_pct == pytest.approx(6.3)  # still no more than 1.5x the history
    assert finding.basis == "measured:bottles:2024-01"  # copies still merge in the bands


def test_draft_never_invents_company_file_paths():
    """An onboarding draft may keep a company file an admin already set, but never adds one:
    the AI answers from text the client writes, and a file path reads from the project folder,
    where every client's data lives."""
    from engine.reason.profile import from_draft, load_catalog

    def driver(driver_id: str, path: str) -> dict:
        return {
            "id": driver_id,
            "template": "indicator",
            "families": [],
            "mechanism": "",
            "params": [{"name": "file", "value": path}, {"name": "column", "value": "x"}],
        }

    draft = ProfileDraftOut.model_validate(
        {
            "company_name": "X",
            "summary": "",
            "regions": [],
            "families": [],
            "drivers": [
                driver("visitors", "config/files/visitors.csv"),
                driver("peek", "data/processed/other/sales.csv"),
            ],
            "scan_topics": [],
            "questions": [],
        }
    )
    profile = from_draft(
        draft, load_catalog(), set(), keep_files=frozenset({"config/files/visitors.csv"})
    )
    files = {d.id: d.params.get("file") for d in profile.drivers}
    assert files == {"visitors": "config/files/visitors.csv", "peek": None}
    assert "peek" in profile.notes and "file" in profile.notes
    fresh = from_draft(draft, load_catalog(), set())
    assert all("file" not in d.params for d in fresh.drivers)
