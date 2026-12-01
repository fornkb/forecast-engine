"""Measured reaction of sales to outside numbers (weather, indicators), no network."""

from __future__ import annotations

import json
import math
import random
from datetime import UTC, date, datetime

import pytest
from reason_kit import PROFILE

from engine.reason.adjust import check
from engine.reason.config import SourcesConfig
from engine.reason.connectors import Context, weather
from engine.reason.connectors.http import HttpResponse
from engine.reason.forecast import add_months
from engine.reason.profile import load_catalog, resolve
from engine.reason.schemas import CompanyProfile, Driver, ReasoningOut, Reference
from engine.reason.sensitivity import Variable, fit_reaction, implied, measure, window
from engine.reason.signals import measured_from_weather

START = date(2023, 1, 1)
WINTER = {11, 12, 1, 2}


def _months(count: int, start: date = START) -> list[date]:
    return [add_months(start, i) for i in range(count)]


def _world(per_degree: float = -0.035, months: int = 48, noise: float = 0.01, seed: int = 3):
    """Sales with season, growth and a winter reaction to temperature surprises."""
    rng = random.Random(seed)
    surprise, sales = {}, {}
    for i, month in enumerate(_months(months)):
        surprise[month] = rng.uniform(-2.5, 2.5)
        season = 1.0 + 0.3 * math.cos(2 * math.pi * (month.month - 1) / 12)
        effect = per_degree * surprise[month] if month.month in WINTER else 0.0
        sales[month] = 1000 * season * (1.01**i) * math.exp(effect + rng.gauss(0, noise))
    return sales, surprise


def test_fit_recovers_a_known_reaction_and_its_direction():
    sales, surprise = _world()
    fit = fit_reaction(sales, surprise, window(1))
    assert fit is not None and fit.verdict() == "clear"
    # Window Nov-Mar includes March (no effect), so the estimate is a little diluted.
    assert -3.8 < fit.pct_per_unit < -2.0
    # A colder month (negative surprise) raises sales; a warmer one lowers them.
    assert implied(fit, -2.0)[0] > 0 > implied(fit, 2.0)[0]
    summer = fit_reaction(sales, surprise, window(7))
    assert summer is not None and summer.verdict() == "none"


def test_too_little_history_gives_no_fit():
    sales, surprise = _world(months=20)
    assert fit_reaction(sales, surprise, window(1)) is None


def test_measure_reports_each_month_with_its_own_sign():
    sales, surprise = _world()
    forecast = [date(2027, 1, 1), date(2027, 2, 1), date(2027, 7, 1)]
    variable = Variable(
        key="temp",
        label="temperature",
        unit="°C",
        place="Test weather",
        history=surprise,
        outlook={forecast[0]: 2.0, forecast[1]: -1.5, forecast[2]: 3.0},
    )
    (signal,) = measure("w", ["fam"], {"fam": sales}, variable, forecast, "archive")
    by_month = signal.data["by_month"]
    assert by_month["2027-01"]["pct"] < 0 < by_month["2027-02"]["pct"]  # warm Jan, cold Feb
    assert "2027-07" not in by_month  # no measurable summer reaction
    assert signal.data["months"] == ["2027-01", "2027-02"] and signal.data["significant"]
    assert "no measurable reaction" in signal.summary and "about" in signal.summary


def _daily(start: date, end: date, temp_of, rain: float = 1.0) -> dict:
    times, temps, rains = [], [], []
    day = start
    while day <= end:
        times.append(day.isoformat())
        temps.append(temp_of(day))
        rains.append(rain)
        day = date.fromordinal(day.toordinal() + 1)
    return {"daily": {"time": times, "temperature_2m_mean": temps, "precipitation_sum": rains}}


def test_weather_connector_returns_past_months_and_reactions_are_measured():
    sales, surprise = _world(months=46)  # 2023-01 .. 2026-10
    normal = {m: 15.0 + 10 * math.sin(2 * math.pi * (m - 4) / 12) for m in range(1, 13)}

    def temp(day: date) -> float:
        month = day.replace(day=1)
        return normal[day.month] + surprise.get(month, 0.0)

    seasonal = _daily(date(2026, 11, 1), date(2027, 2, 28), lambda d: normal[d.month] + 2.0)

    def http(request, timeout):
        if "seasonal" in request.url:
            return HttpResponse(200, json.dumps(seasonal).encode())
        start = date.fromisoformat(request.params["start_date"])
        end = date.fromisoformat(request.params["end_date"])
        return HttpResponse(200, json.dumps(_daily(start, end, temp)).encode())

    profile = CompanyProfile.model_validate(PROFILE)
    driver = resolve(
        profile,
        load_catalog(),
        Driver(
            id="cold", template="seasonal_weather", families=["bottles"], params={"region": "r1"}
        ),
    )
    months = [date(2026, 12, 1), date(2027, 1, 1), date(2027, 2, 1)]
    ctx = Context(
        as_of=datetime.now(UTC),
        timezone="UTC",
        months=months,
        sources=SourcesConfig(),
        http=http,
        history={"bottles": sales},
    )
    (signal,) = weather.fetch(driver, ctx)
    assert signal.data["outlook_kind"] == "seasonal"
    assert len(signal.data["history"]) >= 40
    measured = measured_from_weather(driver, [signal], ctx)
    temp_signal = next(m for m in measured if m.data["variable"] == "temp")
    assert temp_signal.data["family_id"] == "bottles"
    # +2°C everywhere in winter: the learned reaction says sales fall in every month.
    assert all(v["pct"] < 0 for v in temp_signal.data["by_month"].values())


def test_past_review_never_reads_a_live_outlook():
    calls = []

    def http(request, timeout):
        calls.append(request.url)
        start = date.fromisoformat(request.params["start_date"])
        end = date.fromisoformat(request.params["end_date"])
        return HttpResponse(200, json.dumps(_daily(start, end, lambda d: 20.0)).encode())

    profile = CompanyProfile.model_validate(PROFILE)
    driver = resolve(
        profile,
        load_catalog(),
        Driver(id="w", template="seasonal_weather", params={"region": "r1"}),
    )
    months = [date(2025, 12, 1), date(2026, 1, 1)]
    base = dict(
        as_of=datetime(2025, 11, 5, 12, tzinfo=UTC), timezone="UTC", months=months, http=http
    )
    (signal,) = weather.fetch(driver, Context(sources=SourcesConfig(), **base))
    assert all("seasonal" not in url for url in calls)
    assert signal.data["outlook_kind"] == "none" and "past review date" in signal.summary
    # Observed weather never goes later than the review date's last complete month.
    assert max(m["period"] for m in signal.data["history"]) <= "2025-10"

    calls.clear()
    observed = SourcesConfig.model_validate({"weather": {"past_outlook": "observed"}})
    (signal,) = weather.fetch(driver, Context(sources=observed, **base))
    assert signal.data["outlook_kind"] == "observed" and "perfect-outlook test" in signal.summary
    assert all(m["coverage"] == "complete" for m in signal.data["months"])


def test_finding_on_a_measured_reaction_keeps_its_months_and_sign():
    references = {
        "M1": Reference(id="M1", driver_id="cold", kind="measured", title="x", text="x"),
    }
    measured = {
        "M1": {
            "family_id": "bottles",
            "variable": "temp",
            "months": ["2027-01", "2027-02"],
            "by_month": {"2027-01": {"pct": -4.4}, "2027-02": {"pct": 2.0}},
            "signed": True,
        }
    }
    out = ReasoningOut.model_validate(
        {
            "summary": "",
            "findings": [
                {
                    "driver_id": "cold",
                    "family_id": "bottles",
                    "channel": "demand",
                    "direction": "down",
                    "months": ["2027-01", "2027-02"],
                    "low_pct": -15,
                    "high_pct": 1,
                    "evidence_tier": "measured",
                    "quote": "",
                    "citations": ["M1"],
                    "already_in_forecast": False,
                    "confidence": "medium",
                    "reasoning": "Warm January lowers sales.",
                }
            ],
            "new_factors": [],
            "no_change": [],
        }
    )
    months = [date(2027, 1, 1), date(2027, 2, 1)]
    (finding,), _, _ = check(out, references, {"cold": ["bottles"]}, months, 10, measured)
    assert finding.tier == "measured" and finding.months == [date(2027, 1, 1)]
    assert finding.low_pct == pytest.approx(-6.6) and finding.high_pct == 0
    assert finding.basis == "measured:bottles:temp:2027-01"


def test_driver_months_limit_where_a_reaction_is_measured():
    from engine.reason.signals import driver_months

    profile = CompanyProfile.model_validate(PROFILE)

    def with_months(value):
        params = {"region": "r1", "months": value}
        item = Driver(id="w", template="seasonal_weather", params=params)
        return resolve(profile, load_catalog(), item)

    assert driver_months(with_months("11,12,1,2")) == {11, 12, 1, 2}
    assert driver_months(with_months(["Apr", "May", "June"])) == {4, 5, 6}
    assert driver_months(with_months("")) is None


def test_drivers_of_one_region_share_one_weather_download():
    asked = []

    def http(request, timeout):
        asked.append(request.url)
        start = date.fromisoformat(request.params.get("start_date", "2026-11-01"))
        end = date.fromisoformat(request.params.get("end_date", "2027-02-28"))
        return HttpResponse(200, json.dumps(_daily(start, end, lambda d: 20.0)).encode())

    profile = CompanyProfile.model_validate(PROFILE)
    ctx = Context(
        as_of=datetime.now(UTC),
        timezone="UTC",
        months=[date(2027, 1, 1)],
        sources=SourcesConfig(),
        http=http,
    )
    for name in ("a", "b", "c"):
        item = Driver(id=name, template="seasonal_weather", params={"region": "r1"})
        weather.fetch(resolve(profile, load_catalog(), item), ctx)
    assert len(asked) == 2  # one archive and one outlook download for three drivers


def test_the_bar_for_clear_rises_with_the_number_of_reactions_tested():
    from engine.reason.sensitivity import Fit

    fit = Fit(pct_per_unit=-2.4, se=1.0, points=40, dof=60)  # t = 2.4
    assert fit.verdict(1) == "clear"
    assert fit.verdict(10) != "clear"  # one of ten tests looking this strong is no surprise
    assert Fit(pct_per_unit=-6.0, se=1.0, points=40, dof=60).verdict(10) == "clear"
    # The same t with fewer months behind it is weaker evidence.
    assert Fit(pct_per_unit=-2.2, se=1.0, points=40, dof=60).verdict(1) == "clear"
    assert Fit(pct_per_unit=-2.2, se=1.0, points=8, dof=8).verdict(1) != "clear"


def test_noisy_reactions_are_pulled_toward_zero():
    from engine.reason.sensitivity import Fit

    noisy = Fit(pct_per_unit=-4.0, se=2.0, points=20, dof=40)  # t = 2: keeps 75%
    precise = Fit(pct_per_unit=-4.0, se=0.5, points=20, dof=40)  # t = 8: keeps 98%
    assert noisy.kept == pytest.approx(0.75)
    assert implied(noisy, 1.0)[0] == pytest.approx(-3.0)
    assert implied(precise, 1.0)[0] == pytest.approx(-3.9)
    low, high = implied(noisy, 1.0)[1:]
    assert low < -3.0 < high <= 0


def test_one_season_is_one_test_and_copies_in_several_places_are_measured_once():
    from engine.reason.sensitivity import finish, plan

    sales, surprise = _world()
    forecast = [date(2027, 12, 1), date(2028, 1, 1), date(2028, 2, 1)]
    outlook = dict.fromkeys(forecast, 1.5)

    def variable(place, shift=0.0):
        history = {m: v + shift for m, v in surprise.items()}
        return Variable("temp", "temperature", "°C", place, history, outlook, poolable=True)

    reactions = [
        *plan("north", ["fam"], variable("North weather"), forecast, "x", season=WINTER),
        *plan("east", ["fam"], variable("East weather", 0.1), forecast, "x", season=WINTER),
    ]
    first, copy = finish(reactions, {"fam": sales})
    assert first.driver_id == "north" and copy.driver_id == "east"
    assert first.data["tests"] == 1  # one season, two places averaged: one test
    assert "North weather, East weather, averaged" in first.summary
    assert first.data["months"] == ["2027-12", "2028-01", "2028-02"]
    assert copy.data["pooled_with"] == "north" and not copy.data["by_month"]
    assert "Nov–Feb" in first.summary


def test_measure_param_names_the_weather_a_mechanism_is_about():
    from engine.reason.signals import driver_weather

    profile = CompanyProfile.model_validate(PROFILE)

    def with_measure(value):
        params = {"region": "r1"} if value is None else {"region": "r1", "measure": value}
        item = Driver(id="w", template="seasonal_weather", params=params)
        return resolve(profile, load_catalog(), item)

    assert driver_weather(with_measure(None)) == (["temp", "rain"], False)
    assert driver_weather(with_measure("temperature")) == (["temp"], True)
    assert driver_weather(with_measure("rain, temperature")) == (["rain", "temp"], True)
    assert driver_weather(with_measure("none")) == ([], True)
    assert driver_weather(with_measure(False)) == ([], True)  # YAML `measure: no`
    # A legacy template can carry its own default.
    heat = resolve(
        profile, load_catalog(), Driver(id="h", template="heatwave", params={"region": "r1"})
    )
    assert driver_weather(heat) == (["temp"], True)
