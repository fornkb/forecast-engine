# Prompt: end-to-end test, find bugs, fix them

Paste everything below the line into a fresh coding agent opened in `C:\dev\forecast-engine`.

---

You are testing Forecast Engine v2 end to end, finding real bugs and fixing them. Work in the
repository at `C:\dev\forecast-engine` (Python 3.11+, virtualenv in `.venv`, Windows). Read
`README.md`, `SETUP.md`, `docs/reasoning.md` and `pyproject.toml` first, then the code under
`src/engine` (CLI in `cli.py`, ingest, forecast, reasoning layer in `reason/`, web app in `web/`).

## What the system does

1. **Ingest.** ERP sales history (CSV, Excel, Parquet or Postgres) goes into a DuckDB store per
   client, `data/processed/<client>/engine.duckdb` (`engine ingest`).
2. **Forecast.** Statistical and ML models forecast every customer × item series, with p10–p90
   ranges and a backtest (`engine forecast`, `engine backtest`).
3. **Reasoning layer.** It looks for outside factors the ML cannot see: weather, news, holidays,
   company files. Python measures how sales reacted to them in the past (`reason/sensitivity.py`,
   `reason/signals.py`), an AI reviews the evidence (`reason/reasoner.py`), and a second AI call
   writes the adjusted forecast (`reason/adjuster.py`). Python checks every number for honesty
   (`reason/adjust.py`, `adjuster.check`). Commands: `engine reason`, `reason-report`,
   `reason-score`, `reason-onboard`. Past-dated "replay" reviews must never use information
   from after the review date.
4. **Web app** (`engine web`, or `launch/web.bat`). Everyone signs in (logins in
   `config/users.yaml`, demo password `admin123`):
   - `admin`: the ERP provider. Sees the portfolio of all clients, **Add client** (upload a
     sales CSV → config, login, ingest and first forecast), AI settings and cost.
   - client logins (`haveli_admin`, `aquapure_admin`, …): see only their own company's pages.
     They can refresh the forecast, run reviews, decide on findings, edit the profile and
     download. They never see other companies, AI settings or cost, or demo/replay controls.

Demo clients: `demo_haveliharvest` (edible oils, real weather and duty data, about 3 years) and
`demo_aquapure` (packaged water). `engine web --preview` runs with sample AI answers on a copy of
the data, so no API key is needed.

## Rules

- **Cost.** Never spend money without asking. Use `--preview`, `llm_mode: replay`, scenario packs
  or fake models in tests. Live AI calls need the user's explicit OK. Free public sources
  (Open-Meteo, Google News RSS) are fine but slow and rate-limited: keep their use small.
- **Data.** Work on copies of client stores, in a scratch folder or `tmp_path`, never on
  `data/processed/<client>` itself. Do not edit the demo data in `data/demo` or the company
  profiles in `config/profiles` unless a bug is in them, and then say so.
- **Secrets.** Never print, log or commit `.env` or keys.
- **Git.** Do not commit or push. The user does git. At the end, give them the commands.
- **Ports.** Start web servers on a free port and stop the ones you start.
- **Scope.** Fix real bugs: wrong results, crashes, security holes, data leaking between
  clients or between past and future, wrong numbers shown, broken pages. Do not restyle, rename
  or refactor working code. Do not weaken tests to make them pass. Every fix gets a test that
  failed before it.
- **Design choices.** Do not reverse deliberate ones without asking. These are deliberate: the
  reasoning prompts stay generic (no hints about which factors to find); the AI adjuster writes
  the numbers and Python only checks honesty; weather reactions need a multiple-testing bar;
  clients do not see AI cost.

## What to do

1. **Baseline.** Run `.venv\Scripts\python -m pytest -q` and `.venv\Scripts\ruff check src tests`.
   Note anything already failing.
2. **CLI pipeline end to end**, on a copied store or a new temporary client:
   ingest → forecast → backtest → `reason --dry-run` → reason with a scenario pack or replay
   → `reason-report` (HTML and Markdown) → `reason-score` on a past cutoff
   (`engine forecast --cutoff YYYY-MM`). Check that the outputs make sense, not just that they
   run: forecasts are non-negative with sensible ranges, totals reconcile with the inputs, and
   adjusted rows equal the model rows × their adjustments.
3. **Reasoning layer correctness.**
   - Honest replay: no article, weather or sales month after `as_of` reaches a past-dated
     review.
   - Honesty checks: a change without a valid citation gets no size; a change against its
     finding's direction is dropped; caps are applied; "measured" labels are relabelled when a
     change goes past the measure; nothing turns negative.
   - Measured reactions: build synthetic sales with a known reaction to a known outside series
     and check it is recovered. Check that copies of one check in several regions are pooled,
     and that the bar rises with the number of tests.
   - Overrides: accept, dismiss and edit recompute bands and adjusted rows without an AI call.
   - Caching and reuse: an unchanged input returns the saved review, and a changed one does not.
4. **Web app.** Use FastAPI's `TestClient` and, where useful, a real server with a browser:
   - Sign-in, sign-out, a forged or expired cookie, and open redirects through `next`.
   - Client isolation on every route: pages, POSTs, downloads, `/api/jobs/<id>`, job pages,
     CSV exports. Try other clients' ids, encoded paths (`%2F`, `..`, case changes) and direct
     POSTs to admin actions. A client must never reach another client's data or admin-only
     actions.
   - Add client: valid uploads, bad files (wrong columns, bad dates, too short, huge, non-UTF-8,
     Excel saved as CSV), duplicate ids and logins, odd names (unicode, quotes, very long). A
     failed add must leave nothing behind. Check that the new client's pages and login work
     right away.
   - Every page renders for admin and client, with no data, half a setup and full data. The
     preview mode works.
   - Background jobs: running, failing and finished states. Only one job per client at a time.
   - Cross-site POSTs are refused.
5. **Edge cases.** Weekly instead of monthly data, a single series, all zeros, gaps, a family
   with no history, a profile with unknown templates or regions, a missing API key, and provider
   errors or timeouts (use fake transports).
6. **Fix.** For each bug: reproduce it, write a failing test, make the smallest correct fix,
   then run the full suite again.

## Report at the end

- The bugs found, ranked most serious first. For each: what failed, the inputs that trigger it,
  where in the code (`file:line`), the fix, and the test that covers it.
- Anything suspicious you did not fix, and why.
- What you could not test (for example live AI or paid news).
- The final `pytest` and `ruff` results.
- Suggested git commands for the user.
