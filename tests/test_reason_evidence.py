"""Better evidence: company files (indicator, notices), article text and listing-page filtering."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime

import yaml
from reason_kit import PROFILE, FakeModel, make_client, seed_store, write_pack

from engine.reason.config import SourcesConfig
from engine.reason.connectors import Context, company_files
from engine.reason.connectors.reader import _public, extract_text, read_articles
from engine.reason.forecast import add_months
from engine.reason.profile import load_catalog, resolve
from engine.reason.run import Options, run_review
from engine.reason.schemas import Article, CompanyProfile, Driver
from engine.reason.signals import measured_from_indicator
from engine.reason.triage import skip_listings

MONTHS = [date(2027, 3, 1), date(2027, 4, 1)]


def _ctx(tmp_path, history=None, as_of=datetime(2027, 2, 26, 12, tzinfo=UTC)) -> Context:
    return Context(
        as_of=as_of,
        timezone="UTC",
        months=MONTHS,
        sources=SourcesConfig(),
        history=history or {},
        base_dir=tmp_path,
    )


def _driver(template: str, params: dict, families=("bottles",)):
    profile = CompanyProfile.model_validate(PROFILE)
    return resolve(
        profile,
        load_catalog(),
        Driver(id="d", template=template, families=list(families), params=params),
    )


def test_notices_become_quotable_sources_dated_honestly(tmp_path):
    (tmp_path / "notices.csv").write_text(
        "date,title,text,customer,item\n"
        "2027-02-10,Promotion confirmed,C1 runs a 2-for-1 on 1 L bottles in April,C1,BTL-1\n"
        "2027-03-05,Later notice,Not known on the review date,C2,\n"
        "2026-06-01,Old notice,Too old,C1,\n",
        encoding="utf-8",
    )
    driver = _driver("notices", {"file": "notices.csv"})
    (signal,) = company_files.notices(driver, _ctx(tmp_path))
    assert [a.title for a in signal.articles] == ["Promotion confirmed"]
    article = signal.articles[0]
    assert article.text.startswith("[customer: C1; item: BTL-1]") and "April" in article.text
    assert article.url.startswith("file:notices.csv#")


def test_indicator_reaction_is_measured_and_future_rows_are_ignored(tmp_path):
    start = date(2023, 1, 1)
    months = [add_months(start, i) for i in range(50)]  # to 2027-02
    surprise = {m: math.sin(i * 1.7) * 10 for i, m in enumerate(months)}
    sales = {
        m: 1000 * (1.2 if m.month in (3, 4, 5) else 1.0) * math.exp(0.01 * surprise[m])
        for m in months
    }
    lines = ["month,value,known_at"]
    for m in months:
        lines.append(f"{m:%Y-%m},{100 + 5 * (m.month in (3, 4, 5)) + surprise[m]:.3f},")
    lines.append("2027-03,130,2027-02-01")  # a plan known before the review
    lines.append("2027-04,90,2027-03-15")  # published after the review: ignored
    (tmp_path / "visitors.csv").write_text("\n".join(lines), encoding="utf-8")
    driver = _driver("indicator", {"file": "visitors.csv", "label": "visitors"})
    ctx = _ctx(tmp_path, history={"bottles": sales})
    (signal,) = company_files.indicator(driver, ctx)
    assert "2027-03" in signal.data["series"] and "2027-04" not in signal.data["series"]
    assert "1 rows not yet known" in signal.summary
    (measured,) = measured_from_indicator(driver, [signal], ctx)
    march = measured.data["by_month"]["2027-03"]
    assert march["pct"] > 0 and measured.data["variable"] == "indicator"


def test_listing_pages_are_skipped_before_triage():
    articles = [
        Article(
            url="https://a/1",
            title="India Vegetable Oil Market Statistics & Growth Report, [2034]",
            source="x",
        ),
        Article(
            url="https://a/2",
            title=(
                "Mustard Seed Suppliers, Export Data & Price Trends | Global Market Overview 2026"
            ),
            source="x",
        ),
        Article(
            url="https://a/3", title="Government cuts edible oil import duty to 10%", source="x"
        ),
    ]
    kept, dropped = skip_listings({"d": articles}, SourcesConfig().news.skip_titles)
    assert dropped == 2 and [a.url for a in kept["d"]] == ["https://a/3"]


def test_article_text_extraction_and_safe_reading():
    html = (
        "<html><nav><p>Menu menu menu menu menu menu menu menu menu menu menu menu</p></nav>"
        "<script>var x = 1;</script><p>The government cut the basic import duty on crude "
        "palm oil to 10% from 20%, effective 31 May.</p><p>short</p></html>"
    )
    assert extract_text(html).startswith("The government cut the basic import duty")
    assert "Menu" not in extract_text(html)
    assert not _public("http://127.0.0.1/admin") and not _public("http://10.0.0.5/")
    assert not _public("https://news.google.com/rss/articles/abc")
    assert not _public("file:///etc/passwd")

    asked = []

    def reader(url, timeout):
        asked.append(url)
        return html if url.endswith("/ok") else None

    articles = {
        "d": [
            Article(url="https://pub.example/ok", title="Duty cut", source="pub"),
            Article(url="https://pub.example/fail", title="Other", source="pub"),
            Article(url="https://pub.example/late", title="Third", source="pub"),
        ]
    }
    filled, read = read_articles(articles, reader, limit=2, timeout=5)
    assert read == 1 and len(asked) == 2  # at most `limit` pages are tried
    assert filled["d"][0].text.startswith("The government cut") and filled["d"][2].text == ""


def test_review_packet_shows_excerpts_and_marks_headline_only_items(tmp_path):
    client = make_client(tmp_path, sources={"news": {"provider": "google", "read_articles": True}})
    store, _ = seed_store(tmp_path)
    model = FakeModel()
    pages = {
        "https://news.example/resin": (
            "<p>Resin makers raised list prices by 9% in February, citing feedstock costs.</p>"
        )
    }
    run = run_review(
        client,
        store,
        None,
        Options(scenario=write_pack(tmp_path), client=model, reader=lambda url, t: pages.get(url)),
    )
    prompt = model.prompts[0][1]
    # Scenario packs replace live sources, so no page is read for them.
    assert "text: Resin makers" not in prompt
    assert "(headline only)" in prompt or "Resin prices rose 9%" in prompt
    assert run.status in ("complete", "partial")


def test_profile_notices_driver_runs_offline_in_a_review(tmp_path):
    client = make_client(tmp_path)
    profile_file = tmp_path / "config" / "profiles" / "testwater.yaml"
    data = yaml.safe_load(profile_file.read_text(encoding="utf-8"))
    data["drivers"].append(
        {
            "id": "orders",
            "template": "notices",
            "families": ["bottles"],
            "params": {"file": "notices.csv"},
        }
    )
    profile_file.write_text(yaml.safe_dump(data), encoding="utf-8")
    # Relative company files are read from the folder above config/.
    (tmp_path / "notices.csv").write_text(
        "date,title,text,customer\n2027-02-20,Order raised,C1 adds 300 cases for April,C1\n",
        encoding="utf-8",
    )
    store, _ = seed_store(tmp_path)
    model = FakeModel()
    run_review(client, store, None, Options(scenario=write_pack(tmp_path), client=model))
    prompt = model.prompts[0][1]
    assert "[orders]" in prompt and "text: [customer: C1] C1 adds 300 cases for April" in prompt
