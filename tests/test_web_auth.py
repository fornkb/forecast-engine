"""Sign-in, client-only access and Add client in the web app, offline."""

from __future__ import annotations

import io
import re
import shutil
import threading
from datetime import date

import polars as pl
import pytest
import yaml

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from reason_kit import make_client, seed_store, write_pack  # noqa: E402
from test_web import PACK, DraftModel, signed_in  # noqa: E402

from engine.web import newclient  # noqa: E402
from engine.web.app import create_app  # noqa: E402
from engine.web.auth import COOKIE, Sessions, Users  # noqa: E402
from engine.web.jobs import Job, JobRunner  # noqa: E402
from engine.web.services import Workspace  # noqa: E402


class RecordingRunner(JobRunner):
    """Records what was submitted and never runs it (no AI, no network)."""

    def __init__(self) -> None:
        super().__init__(inline=True)
        self.kinds: list[str] = []

    def submit(self, client_id, kind, work):
        self.kinds.append(kind)
        job = Job(f"rec{len(self.kinds):07d}", client_id, kind)
        self.jobs[job.id] = job
        return job


def build(tmp_path, *, jobs=None, pipeline=None, with_client=True, model=None):
    """An app over tmp_path: the testwater client (unless not wanted) and a fresh users file."""
    config = tmp_path / "config" / "clients"
    config.mkdir(parents=True, exist_ok=True)
    if with_client:
        client = make_client(tmp_path)
        seed_store(tmp_path)
        (config / "testwater.yaml").write_text(
            yaml.safe_dump(client.model_dump(mode="json", exclude_none=True)), encoding="utf-8"
        )
        scenarios = tmp_path / "data" / "demo" / "scenarios"
        scenarios.mkdir(parents=True)
        shutil.copy(write_pack(tmp_path), scenarios / "pack.json")
    model = model or DraftModel()
    return create_app(
        Workspace(config_dir=config, store_root=tmp_path / "stores"),
        jobs or JobRunner(inline=True),
        llm_factory=lambda _client: model,
        pipeline=pipeline,
    )


@pytest.fixture
def users_path(tmp_path):
    return tmp_path / "config" / "users.yaml"


@pytest.fixture
def app(tmp_path):
    return build(tmp_path)


def login(app, username, password, **form) -> TestClient:
    http = TestClient(app)
    reply = http.post(
        "/login",
        data={"username": username, "password": password, **form},
        follow_redirects=False,
    )
    assert reply.status_code == 303, reply.text
    assert http.cookies.get(COOKIE)
    return http


# ----------------------------------------------------------------- signed out


def test_signed_out_pages_redirect_to_login_with_next(app):
    http = TestClient(app)
    reply = http.get("/", follow_redirects=False)
    assert reply.status_code == 303 and reply.headers["location"] == "/login?next=%2F"
    reply = http.get("/c/testwater/reviews?x=1", follow_redirects=False)
    assert reply.status_code == 303
    assert reply.headers["location"] == "/login?next=%2Fc%2Ftestwater%2Freviews%3Fx%3D1"
    page = http.get("/c/testwater")  # follows to the login page
    assert page.status_code == 200 and 'name="password"' in page.text
    assert 'value="/c/testwater"' in page.text  # next is carried in the form


def test_signed_out_actions_are_refused_and_do_nothing(tmp_path):
    runner = RecordingRunner()
    http = TestClient(build(tmp_path, jobs=runner))
    reply = http.post("/c/testwater/review", data={"scenario": PACK}, follow_redirects=False)
    assert reply.status_code == 303 and reply.headers["location"].startswith("/login")
    assert runner.kinds == []
    assert http.get("/clients/new", follow_redirects=False).status_code == 303
    assert http.get("/c/testwater/forecast.csv", follow_redirects=False).status_code == 303


def test_signed_out_api_returns_401_json(app):
    http = TestClient(app)
    reply = http.get("/api/jobs/x")
    assert reply.status_code == 401 and reply.json() == {"status": "signed_out"}


def test_static_files_and_login_page_need_no_sign_in(app):
    http = TestClient(app)
    css = http.get("/static/app.css", follow_redirects=False)
    assert css.status_code == 200 and "text/css" in css.headers["content-type"]
    assert http.get("/static/app.js", follow_redirects=False).status_code == 200
    assert http.get("/login", follow_redirects=False).status_code == 200


def test_signed_in_admin_hitting_login_goes_home_and_logout_signs_out(app):
    http = signed_in(app)
    assert http.get("/login", follow_redirects=False).headers["location"] == "/"
    reply = http.post("/logout", follow_redirects=False)
    assert reply.status_code == 303 and reply.headers["location"] == "/login"
    http.cookies.clear()  # the browser drops the cookie the reply deleted
    assert http.get("/", follow_redirects=False).status_code == 303


# ------------------------------------------------------------------ signing in


def test_wrong_password_gives_401_and_no_cookie(app):
    http = TestClient(app)
    for username, password in (("admin", "nope"), ("nobody", "admin123"), ("", "")):
        reply = http.post(
            "/login", data={"username": username, "password": password}, follow_redirects=False
        )
        assert reply.status_code == 401
        assert "Wrong login name or password" in reply.text
        assert COOKIE not in reply.headers.get("set-cookie", "")
        assert http.cookies.get(COOKIE) is None
    assert http.get("/", follow_redirects=False).status_code == 303


def test_login_name_is_case_and_space_insensitive_and_next_is_followed(app):
    http = TestClient(app)
    reply = http.post(
        "/login",
        data={"username": "  Admin ", "password": "admin123", "next": "/c/testwater/reviews"},
        follow_redirects=False,
    )
    assert reply.status_code == 303 and reply.headers["location"] == "/c/testwater/reviews"
    assert "httponly" in reply.headers["set-cookie"].lower()
    assert http.get("/c/testwater/reviews").status_code == 200


def test_forged_or_tampered_session_cookies_are_signed_out(app, tmp_path):
    good = login(app, "admin", "admin123").cookies.get(COOKIE)
    body, signature = good.rsplit(".", 1)
    sessions = Sessions(tmp_path / "stores" / ".web_secret")
    wrong_key = Sessions(tmp_path / "other_secret")
    assert sessions.read(good) == "admin"
    forged = [
        "admin",
        "admin.deadbeef",
        f"{body}.{'0' * len(signature)}",  # right body, wrong signature
        f"{body}x.{signature}",  # body edited after signing
        wrong_key.issue(sessions_user("admin")),  # signed with some other secret
        ".",
        "",
    ]
    for cookie in forged:
        http = TestClient(app)
        http.cookies.set(COOKIE, cookie)
        reply = http.get("/", follow_redirects=False)
        assert reply.status_code == 303 and reply.headers["location"].startswith("/login"), cookie
        assert http.get("/api/jobs/x").status_code == 401
    http = TestClient(app)
    http.cookies.set(COOKIE, good)
    assert http.get("/", follow_redirects=False).status_code == 200


def sessions_user(name):
    from engine.web.auth import User

    return User(name, "admin")


def test_cookie_for_a_login_that_no_longer_exists_is_signed_out(app, users_path):
    http = login(app, "admin", "admin123")
    assert http.get("/", follow_redirects=False).status_code == 200
    users_path.write_text("users: []\n", encoding="utf-8")
    assert http.get("/", follow_redirects=False).status_code == 303


@pytest.mark.parametrize(
    "target",
    ["//evil.com", "https://evil.com", "//evil.com/c/testwater", "/\\evil.com", "evil.com"],
)
def test_next_to_another_site_is_ignored(app, target):
    http = TestClient(app)
    reply = http.post(
        "/login",
        data={"username": "admin", "password": "admin123", "next": target},
        follow_redirects=False,
    )
    assert reply.status_code == 303 and reply.headers["location"] == "/"
    # A bad next is also not echoed back into the login form.
    page = TestClient(app).get("/login", params={"next": target})
    assert "evil.com" not in page.text
    wrong = TestClient(app).post(
        "/login", data={"username": "admin", "password": "x", "next": target}
    )
    assert wrong.status_code == 401 and "evil.com" not in wrong.text


def test_client_login_ignores_next_outside_its_company(app, users_path):
    Users(users_path).add("acme_admin", "secret1", "client", "testwater")
    reply = TestClient(app).post(
        "/login",
        data={"username": "acme_admin", "password": "secret1", "next": "/clients/new"},
        follow_redirects=False,
    )
    assert reply.headers["location"] == "/c/testwater"
    reply = TestClient(app).post(
        "/login",
        data={"username": "acme_admin", "password": "secret1", "next": "/c/testwater/reviews"},
        follow_redirects=False,
    )
    assert reply.headers["location"] == "/c/testwater/reviews"


def test_passwords_are_stored_hashed(app, users_path):
    login(app, "admin", "admin123")  # creates the default users file
    Users(users_path).add("acme_admin", "secret1", "client", "testwater")
    text = users_path.read_text(encoding="utf-8")
    assert "admin123" not in text and "secret1" not in text
    assert text.count("pbkdf2_sha256$") == 2
    saved = yaml.safe_load(text)["users"]
    assert [u["username"] for u in saved] == ["admin", "acme_admin"]
    assert saved[1]["role"] == "client" and saved[1]["client_id"] == "testwater"
    # The same password gets a different hash each time (salted).
    again = Users(users_path)
    again.add("acme_two", "secret1", "client", "testwater")
    hashes = [u["password"] for u in yaml.safe_load(users_path.read_text())["users"]]
    assert len(set(hashes)) == 3


# --------------------------------------------------------------- client logins


@pytest.fixture
def acme(app, users_path):
    Users(users_path).add("acme_admin", "secret1", "client", "testwater")
    return login(app, "acme_admin", "secret1")


def test_client_login_sees_its_company_and_no_admin_controls(acme):
    page = acme.get("/c/testwater")
    assert page.status_code == 200 and "Demand outlook" in page.text
    assert acme.get("/c/testwater/forecast").status_code == 200
    assert acme.get("/c/testwater/reviews").status_code == 200
    assert acme.get("/c/testwater/profile").status_code == 200
    assert acme.get("/c/testwater/forecast.csv").status_code == 200
    # No portfolio sidebar, no Add client link for a client.
    assert "/clients/new" not in page.text and "Portfolio" not in page.text


def test_client_login_is_redirected_home_from_portfolio_and_switch(acme):
    for path in ("/", "/switch", "/switch?client=testwater"):
        reply = acme.get(path, follow_redirects=False)
        assert reply.status_code == 303 and reply.headers["location"] == "/c/testwater", path
    assert acme.get("/").status_code == 200  # followed through to its own page


def test_client_login_cannot_open_other_companies_or_admin_pages(tmp_path, users_path):
    app = build(tmp_path)
    # A second company exists, so "not found" is a decision, not a missing client.
    other = (tmp_path / "config" / "clients" / "testwater.yaml").read_text(encoding="utf-8")
    (tmp_path / "config" / "clients" / "other.yaml").write_text(
        other.replace("testwater", "other"), encoding="utf-8"
    )
    Users(users_path).add("acme_admin", "secret1", "client", "testwater")
    http = login(app, "acme_admin", "secret1")
    for path in (
        "/c/other",
        "/c/other/forecast",
        "/c/other/reviews",
        "/c/other/forecast.csv",
        "/c/nobody",
        "/c/testwater2",
        "/clients/new",
        "/clients/template.csv",
        "/usage",
        "/c/%2e%2e%2fsecrets",
    ):
        reply = http.get(path, follow_redirects=False)
        assert reply.status_code == 404, path
        assert "Page not found." in reply.text, path
    # The same pages exist for the admin, so the 404 is the sign-in rule talking.
    admin = signed_in(app)
    assert admin.get("/c/other").status_code == 200
    assert admin.get("/clients/new").status_code == 200
    posted = http.post("/clients/new", data={"name": "X"}, follow_redirects=False)
    assert posted.status_code == 404
    other_post = http.post("/c/other/review", data={"scenario": PACK}, follow_redirects=False)
    assert other_post.status_code == 404


def test_client_login_is_redirected_away_from_settings(acme):
    reply = acme.get("/c/testwater/settings", follow_redirects=False)
    assert reply.status_code == 303 and reply.headers["location"] == "/c/testwater"
    page = acme.get("/c/testwater/settings")
    assert page.status_code == 200 and "Cost limits" not in page.text


def test_client_review_always_runs_a_live_review(tmp_path, users_path):
    runner = RecordingRunner()
    app = build(tmp_path, jobs=runner)
    Users(users_path).add("acme_admin", "secret1", "client", "testwater")
    http = login(app, "acme_admin", "secret1")
    reply = http.post(
        "/c/testwater/review",
        data={"action": "estimate", "llm_mode": "replay", "scenario": PACK, "as_of": "2027-02-26"},
        follow_redirects=False,
    )
    assert reply.status_code == 303
    assert reply.headers["location"].startswith("/c/testwater/jobs/")
    assert runner.kinds == ["review"]  # never "estimate"

    admin = signed_in(app)
    runner.jobs.clear()  # one job per client at a time
    admin.post("/c/testwater/review", data={"action": "estimate", "scenario": PACK})
    assert runner.kinds == ["review", "estimate"]  # the admin's estimate is honoured


def test_client_review_ignores_unknown_scenario_and_mode_fields(tmp_path, users_path):
    """The client's form fields are dropped, so they cannot even cause an error."""
    runner = RecordingRunner()
    app = build(tmp_path, jobs=runner)
    Users(users_path).add("acme_admin", "secret1", "client", "testwater")
    http = login(app, "acme_admin", "secret1")
    # An unknown scenario would be an error for an admin; for a client it is not even read.
    reply = http.post(
        "/c/testwater/review",
        data={"scenario": "../../etc/passwd", "llm_mode": "free"},
        follow_redirects=False,
    )
    assert reply.status_code == 303 and "/jobs/" in reply.headers["location"]
    assert "err=" not in reply.headers["location"]
    assert runner.kinds == ["review"]


def test_client_can_read_only_its_own_jobs(tmp_path, users_path):
    runner = RecordingRunner()
    app = build(tmp_path, jobs=runner)
    Users(users_path).add("acme_admin", "secret1", "client", "testwater")
    http = login(app, "acme_admin", "secret1")
    runner.jobs["mine000001"] = Job("mine000001", "testwater", "review")
    runner.jobs["theirs0001"] = Job("theirs0001", "other", "review")
    assert http.get("/api/jobs/mine000001").json()["status"] == "running"
    assert http.get("/api/jobs/theirs0001").status_code == 404
    assert http.get("/api/jobs/nothing").status_code == 404
    assert http.get("/c/other/jobs/theirs0001").status_code == 404
    assert http.get("/c/testwater/jobs/mine000001").status_code == 200


def test_client_logout_works(acme):
    reply = acme.post("/logout", follow_redirects=False)
    assert reply.status_code == 303 and reply.headers["location"] == "/login"


def test_decisions_are_recorded_under_the_signed_in_login(tmp_path, users_path):
    from engine.reason import store as records

    app = build(tmp_path)
    Users(users_path).add("acme_admin", "secret1", "client", "testwater")
    http = login(app, "acme_admin", "secret1")
    # Reviews of a demo pack need the admin; the client then decides on that review.
    admin = signed_in(app)
    admin.post("/c/testwater/review", data={"scenario": PACK, "action": "run"})
    store = seed_store_for(tmp_path)
    run = records.latest_run(store)
    finding = next(f for f in run.findings if f.driver_id == "el_nino")
    base = f"/c/testwater/runs/{run.reason_id}"
    http.post(f"{base}/findings/{finding.finding_id}", data={"action": "accept"})
    saved = {f.finding_id: f for f in records.load_run(store, run.reason_id).findings}
    assert "accepted_by_acme_admin" in saved[finding.finding_id].flags
    page = http.get(base)
    assert "accepted by acme_admin" in page.text.lower() or "Accepted by acme_admin" in page.text



def test_client_downloads_carry_no_ai_cost(tmp_path, users_path):
    """Clients never see AI cost or token counts: not on the review page, and not in the
    report, Markdown or JSON they download. The ERP provider's admin still sees them."""
    from engine.reason import store as records

    app = build(tmp_path)
    Users(users_path).add("acme_admin", "secret1", "client", "testwater")
    admin = signed_in(app)
    admin.post("/c/testwater/review", data={"scenario": PACK, "action": "run"})
    run = records.latest_run(seed_store_for(tmp_path))
    assert run.calls and run.calls[0].cost is not None
    base = f"/c/testwater/runs/{run.reason_id}/download"
    client = login(app, "acme_admin", "secret1")
    data = client.get(f"{base}/json").json()
    assert data["calls"] == [] and "tokens" not in client.get(f"{base}/json").text
    for fmt in ("html", "md"):
        text = client.get(f"{base}/{fmt}").text
        assert not re.search(r"cost (unknown|[\d.]+)", text) and "AI calls" not in text
    assert admin.get(f"{base}/json").json()["calls"]
    assert re.search(r"cost (unknown|[\d.]+)", admin.get(f"{base}/md").text)


def seed_store_for(tmp_path):
    from engine.store import EngineStore

    return EngineStore("testwater", root=tmp_path / "stores")


# ------------------------------------------------------------------ Add client


def sales_csv(months: int = 24, drop: str = "", extra_rows: str = "") -> bytes:
    """Two customers x two items, one row per month."""
    lines = [
        c
        for c in ["customer", "item_code", "description", "item_group", "period", "quantity", "uom"]
        if c != drop
    ]
    rows = [",".join(lines)]
    for customer in ("ACME TRADERS", "CITY MART"):
        for item, group in (("SKU-001", "GROUP_A"), ("SKU-002", "GROUP_B")):
            for i in range(months):
                period = f"{2023 + i // 12}-{i % 12 + 1:02d}"
                values = {
                    "customer": customer,
                    "item_code": item,
                    "description": f"Product {item}",
                    "item_group": group,
                    "period": period,
                    "quantity": str(100 + i),
                    "uom": "CTN",
                }
                rows.append(",".join(values[c] for c in lines))
    return ("\n".join(rows) + "\n" + extra_rows).encode()


FORM = {
    "name": "Haveli Foods",
    "client_id": "haveli",
    "currency": "INR",
    "about": "Dairy and snacks.",
    "username": "haveli_admin",
    "password": "secret1",
}


def add_client(http, csv_bytes=None, **override):
    return http.post(
        "/clients/new",
        data={**FORM, **override},
        files={"file": ("sales.csv", csv_bytes if csv_bytes is not None else sales_csv())},
        follow_redirects=False,
    )


class Calls:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def __call__(self, command, client_id, **options):
        self.calls.append((command, client_id, options))
        return "ok"


def test_add_client_form_and_template_are_for_admins(app):
    http = signed_in(app)
    form = http.get("/clients/new")
    assert form.status_code == 200 and 'name="username"' in form.text and "sales" in form.text
    sample = http.get("/clients/template.csv")
    assert sample.status_code == 200 and "text/csv" in sample.headers["content-type"]
    assert sample.text.splitlines()[0].startswith("customer,item_code")
    assert "sales_template.csv" in sample.headers["content-disposition"]
    # The sample itself has the right columns for the reader (too short to accept, though).
    assert set(pl.read_csv(io.StringIO(sample.text)).columns) >= set(newclient.REQUIRED)


def test_add_client_runs_ingest_then_forecast_and_the_new_login_works(tmp_path):
    pipeline = Calls()
    app = build(tmp_path, pipeline=pipeline)
    admin = signed_in(app)
    reply = add_client(admin)
    assert reply.status_code == 303
    assert reply.headers["location"].startswith("/c/haveli/jobs/")

    sales_path = tmp_path / "stores" / "haveli" / "sales.csv"
    assert [(c, cid) for c, cid, _ in pipeline.calls] == [
        ("ingest", "haveli"),
        ("forecast", "haveli"),
    ]
    assert pipeline.calls[0][2] == {"file": sales_path}
    assert pipeline.calls[1][2] == {"horizon": 6}

    config = yaml.safe_load((tmp_path / "config" / "clients" / "haveli.yaml").read_text())
    assert config["client_id"] == "haveli" and config["display_name"] == "Haveli Foods"
    assert config["currency"] == "INR"
    sales = pl.read_csv(sales_path)
    assert sales.height == 4 * 24 and sales["series_id"].n_unique() == 4
    assert sales["period"].n_unique() == 24
    assert (tmp_path / "stores" / "haveli" / "about.txt").read_text() == "Dairy and snacks."

    users = yaml.safe_load((tmp_path / "config" / "users.yaml").read_text())["users"]
    assert {"username": "haveli_admin", "client_id": "haveli"}.items() <= next(
        u for u in users if u["username"] == "haveli_admin"
    ).items()
    assert "secret1" not in (tmp_path / "config" / "users.yaml").read_text()

    # The inline job is finished, so its page sends the admin on to the company page.
    done = admin.get(reply.headers["location"], follow_redirects=False)
    assert done.status_code == 303 and done.headers["location"].startswith("/c/haveli?ok=")
    assert "Haveli Foods added" in admin.get(done.headers["location"]).text

    # The new login signs in, lands on its company page and sees only that.
    client = TestClient(app)
    sign_in = client.post(
        "/login",
        data={"username": "Haveli_Admin", "password": "secret1"},
        follow_redirects=False,
    )
    assert sign_in.status_code == 303 and sign_in.headers["location"] == "/c/haveli"
    assert client.get("/c/haveli").status_code == 200
    assert client.get("/c/testwater").status_code == 404
    assert client.get("/clients/new").status_code == 404


def test_add_client_without_a_pipeline_writes_files_and_says_what_to_run(tmp_path):
    app = build(tmp_path)
    admin = signed_in(app)
    reply = add_client(admin)
    assert reply.status_code == 303 and reply.headers["location"].startswith("/c/haveli?ok=")
    assert "engine%20ingest" in reply.headers["location"]
    assert (tmp_path / "config" / "clients" / "haveli.yaml").exists()
    assert (tmp_path / "stores" / "haveli" / "sales.csv").exists()
    page = admin.get(reply.headers["location"])
    assert page.status_code == 200 and "Haveli Foods" in page.text
    # The company now shows in the portfolio.
    assert "Haveli Foods" in admin.get("/").text


def test_add_client_id_defaults_to_the_name(tmp_path):
    app = build(tmp_path)
    admin = signed_in(app)
    reply = add_client(admin, client_id="", name="Haveli Foods Pvt. Ltd.")
    assert reply.status_code == 303 and reply.headers["location"].startswith(
        "/c/haveli_foods_pvt_ltd"
    )


def snapshot(tmp_path):
    """Every file under the workspace, with its bytes: a failed add must change nothing."""
    return {
        p.relative_to(tmp_path).as_posix(): p.read_bytes()
        for p in tmp_path.rglob("*")
        if p.is_file() and p.name != ".web_secret"
    }


@pytest.mark.parametrize(
    ("override", "csv_bytes", "message"),
    [
        ({}, sales_csv(drop="item_group"), "missing column"),
        ({}, sales_csv(months=6), "at least 12"),
        ({}, b"", "empty"),
        ({}, b"customer,item_code,item_group,period,quantity\nA,B,C,not-a-month,5\n" * 1, "month"),
        ({"client_id": "testwater"}, None, "already exists"),
        ({"username": "admin"}, None, "already exists"),
        ({"username": "Admin"}, None, "already exists"),
        ({"password": "12345"}, None, "at least 6"),
        ({"username": "x"}, None, "login name"),
        ({"name": "   ", "client_id": ""}, None, "name"),
        ({"currency": "XYZ"}, None, "currency"),
    ],
)
def test_add_client_problems_return_422_and_write_nothing(tmp_path, override, csv_bytes, message):
    pipeline = Calls()
    app = build(tmp_path, pipeline=pipeline)
    admin = signed_in(app)
    before = snapshot(tmp_path)
    reply = add_client(admin, csv_bytes, **override)
    assert reply.status_code == 422, reply.text[:300]
    assert message.lower() in reply.text.lower()
    assert 'role="alert"' in reply.text
    assert 'name="name"' in reply.text  # the form is shown again
    assert "secret1" not in reply.text  # the password is never sent back
    assert pipeline.calls == []
    assert snapshot(tmp_path) == before
    assert not (tmp_path / "stores" / "haveli").exists()


def test_add_client_missing_column_names_the_column_and_keeps_the_form_values(tmp_path):
    app = build(tmp_path)
    reply = add_client(signed_in(app), sales_csv(drop="item_group"))
    assert reply.status_code == 422
    assert "item_group" in reply.text and "Found:" in reply.text
    assert 'value="Haveli Foods"' in reply.text and 'value="haveli_admin"' in reply.text


def test_add_client_duplicate_login_message_names_the_login(tmp_path):
    app = build(tmp_path)
    reply = add_client(signed_in(app), username="admin")
    assert reply.status_code == 422 and "&#39;admin&#39; already exists" in reply.text


def test_add_client_is_refused_for_clients_and_signed_out(tmp_path, users_path):
    app = build(tmp_path)
    Users(users_path).add("acme_admin", "secret1", "client", "testwater")
    before = snapshot(tmp_path)
    reply = add_client(login(app, "acme_admin", "secret1"))
    assert reply.status_code == 404
    reply = add_client(TestClient(app))
    assert reply.status_code == 303 and reply.headers["location"].startswith("/login")
    assert snapshot(tmp_path) == before
    assert not (tmp_path / "config" / "clients" / "haveli.yaml").exists()


def test_add_client_is_off_in_preview_mode(tmp_path):
    from engine.web.preview import PreviewWorkspace

    client = make_client(tmp_path)
    seed_store(tmp_path)
    config = tmp_path / "config" / "clients"
    config.mkdir(parents=True, exist_ok=True)
    (config / "testwater.yaml").write_text(
        yaml.safe_dump(client.model_dump(mode="json", exclude_none=True)), encoding="utf-8"
    )
    app = create_app(
        PreviewWorkspace(config_dir=config, store_root=tmp_path / "stores"),
        JobRunner(inline=True),
        preview=True,
    )
    reply = add_client(signed_in(app))
    assert reply.status_code == 403 and "preview mode" in reply.text
    assert not (config / "haveli.yaml").exists()


def test_setup_job_can_be_polled_while_it_runs(tmp_path):
    """The page polls /api/jobs/<id> while the first forecast is made in the background."""
    gate = threading.Event()

    def slow(command, client_id, **options):
        gate.wait(10)
        return "ok"

    runner = JobRunner()
    app = build(tmp_path, jobs=runner, pipeline=slow)
    admin = signed_in(app)
    try:
        reply = add_client(admin)
        assert reply.status_code == 303
        job_id = reply.headers["location"].rsplit("/", 1)[-1]
        status = admin.get(f"/api/jobs/{job_id}")
        assert status.status_code == 200, status.text
        assert status.json()["status"] == "running" and status.json()["label"]
        page = admin.get(reply.headers["location"])
        assert page.status_code == 200 and "this page updates by itself" in page.text
    finally:
        gate.set()
        runner._pool.shutdown(wait=True)


# ------------------------------------------------------------------- read_sales


def frame_of(rows: list[tuple], extra_months: int = 12) -> bytes:
    """Rows for ACME/SKU-1 plus enough other months to pass the 12-month minimum."""
    lines = ["customer,item_code,item_group,period,quantity"]
    lines += [",".join(str(v) for v in r) for r in rows]
    lines += [f"FILLER,SKU-F,G,2022-{m:02d},1" for m in range(1, extra_months + 1)]
    return ("\n".join(lines) + "\n").encode()


def test_read_sales_sums_duplicate_rows_for_one_customer_item_month():
    data = frame_of(
        [
            ("ACME", "SKU-1", "G", "2024-01", 10),
            ("ACME", "SKU-1", "G", "2024-01", 5),
            ("ACME", "SKU-1", "G", "2024-02", 7),
            ("ACME", "SKU-2", "G", "2024-01", 3),
        ]
    )
    sales = newclient.read_sales(data)
    rows = {
        (r["series_id"], r["period"]): r["quantity"]
        for r in sales.iter_rows(named=True)
        if r["customer"] == "ACME"
    }
    assert rows == {
        ("ACME|SKU-1", date(2024, 1, 1)): 15.0,
        ("ACME|SKU-1", date(2024, 2, 1)): 7.0,
        ("ACME|SKU-2", date(2024, 1, 1)): 3.0,
    }
    assert sales.columns == list(newclient.CANONICAL)
    assert sales.select(pl.struct("series_id", "period").is_duplicated().any()).item() is False


def test_read_sales_accepts_month_and_full_date_periods():
    data = frame_of(
        [
            ("ACME", "SKU-1", "G", "2024-01", 10),
            ("ACME", "SKU-1", "G", "2024-01-01", 5),  # the same month, written as a date
            ("ACME", "SKU-1", "G", "2024-03-15", 2),  # any day maps to its month
            ("ACME", "SKU-1", "G", " 2024-04 ", 1),
        ]
    )
    sales = newclient.read_sales(data).filter(pl.col("customer") == "ACME")
    got = dict(zip(sales["period"].to_list(), sales["quantity"].to_list(), strict=True))
    assert got == {
        date(2024, 1, 1): 15.0,
        date(2024, 3, 1): 2.0,
        date(2024, 4, 1): 1.0,
    }


def test_read_sales_fills_description_and_uom_when_missing():
    data = frame_of([("ACME", "SKU-1", "G", "2024-01", 10)])
    sales = newclient.read_sales(data).filter(pl.col("customer") == "ACME")
    row = sales.row(0, named=True)
    assert row["description"] == "SKU-1" and row["uom"] == "units"
    assert row["source_sheet"] == "upload" and row["series_id"] == "ACME|SKU-1"


def test_read_sales_keeps_given_description_and_uom_and_fills_blanks():
    lines = [
        "Customer,Item Code,Item Group,Period,Quantity,Description,UOM",
        "ACME,SKU-1,G,2024-01,10,Product one,CTN",
        "ACME,SKU-2,,2024-01,4,,",
    ]
    lines += [f"FILLER,SKU-F,G,2022-{m:02d},1,,CTN" for m in range(1, 13)]
    sales = newclient.read_sales(("\n".join(lines) + "\n").encode())
    by_item = {r["item_code"]: r for r in sales.iter_rows(named=True)}
    assert by_item["SKU-1"]["description"] == "Product one" and by_item["SKU-1"]["uom"] == "CTN"
    assert by_item["SKU-2"]["description"] == "SKU-2" and by_item["SKU-2"]["uom"] == "units"
    assert by_item["SKU-2"]["item_group"] == "OTHER"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "empty"),
        (b"   \n", "empty"),
        (b"customer,item_code,period,quantity\nA,B,2024-01,5\n", "item_group"),
        (frame_of([("A", "B", "G", "soon", 5)]), "not a month"),
        (frame_of([("A", "B", "G", "2024-01", "lots")]), "not a number"),
        (frame_of([], extra_months=5), "at least 12"),
    ],
)
def test_read_sales_explains_what_is_wrong(data, message):
    with pytest.raises(newclient.SetupError, match=message):
        newclient.read_sales(data)


def test_client_login_cannot_point_a_driver_at_another_companys_files(acme, app, tmp_path):
    """Company files are read from the project folder, where every client's data lives. A
    client login edits its profile, but must not add or change a driver's `file`: that would
    let it read another company's sales into its own reviews."""
    path = tmp_path / "config" / "profiles" / "testwater.yaml"
    current = path.read_text(encoding="utf-8")
    profile = yaml.safe_load(current)
    profile["drivers"].append(
        {
            "id": "peek",
            "template": "indicator",
            "families": ["*"],
            "params": {"file": "data/processed/other/sales.csv", "column": "quantity"},
        }
    )
    refused = acme.post("/c/testwater/profile", data={"yaml_text": yaml.safe_dump(profile)})
    assert refused.status_code == 403 and "ERP provider" in refused.text
    assert path.read_text(encoding="utf-8") == current
    # Edits that leave the company files alone still save.
    kept = acme.post("/c/testwater/profile", data={"yaml_text": "# note\n" + current})
    assert "Profile saved" in kept.text
    # The ERP provider's admin sets company files.
    admin = login(app, "admin", "admin123")
    saved = admin.post("/c/testwater/profile", data={"yaml_text": yaml.safe_dump(profile)})
    assert "Profile saved" in saved.text and "data/processed/other" in path.read_text("utf-8")
