# Reasoning layer: outside factors and an AI-adjusted forecast

The forecasting engine predicts demand from a company's own sales history. It cannot see
anything happening outside the company. The reasoning layer answers one question each month:

> **What changed that could affect this company's forecast, and what evidence do we have?**

It watches the outside factors that matter to the company, runs a broad news search to catch
what no watched factor covers, and writes an **AI-adjusted forecast next to the model's own**:
a family-month moves only where an outside surprise the model cannot see gives a reason, with
plain-language reasoning and sources. The stored forecast is never changed; the adjusted one
sits beside it (report, web page, CSV for the ERP).

The idea in one line: the model already knows what is normal (season, trend). The reasoning
layer adds the surprise:

> **change in sales ≈ how unusual the outside world will be × how strongly this company reacts**

For example, a winter outlook 2 °C warmer than normal, and mustard-oil sales that measurably
fell about 2% per +1 °C in past winters, gives "January: about −4%".

Every review ends in one of three plain answers:
- **Changes found**, each with its evidence and effect.
- **Nothing important changed**, with the sources that were checked. This is a normal result.
- **Incomplete**: a source failed (for example, news was rate-limited). The review names it and
  never claims "nothing changed" for what that source covers.

Everything company-specific is configuration: a short `reasoning:` section in the client
profile and a company profile YAML. The same code serves a water bottler and an electrical
components maker.

## How it works

```
ONCE PER CLIENT: onboarding                                        1–2 AI calls
  ERP product list + sales summary + admin's description
     → AI drafts a company profile: product families, inputs, regions, the DRIVERS to watch
       and 2–4 broad SCAN topics
     → the admin answers the AI's questions in one batch → config/profiles/<client>.yaml

EVERY MONTH, after `engine forecast`                               typically 0–3 AI calls
  1. forecast.py    pin the saved forecast; roll SKUs up into families           no AI
  2. signals.py     each driver's sources, the open news scan, the holiday check   no AI
     sensitivity.py how each family's sales reacted to unusual weather (or a
                    company indicator) in every past month, applied to the outlook no AI
  3.                change filter: drivers with nothing new keep last month's finding
  4. triage.py      screen articles with a small model, only if there are many    0–1 call
  5. reasoner.py    call 1: what changed? changed drivers × families, OTHER NEWS  1 call
  6. adjust.py      Python checks citations, quotes and caps (findings, bands)    no AI
  7. adjuster.py    call 2: the forecast + checked findings → adjusted forecast   1 call
                    Python checks honesty only (below), then per-SKU numbers
  8. report.py      HTML for managers, Markdown/JSON/CSV, planner overrides       no AI
     score.py       for past months: model vs rule band vs AI-adjusted vs actual   no AI
```

**Drivers** are the outside factors a company watches, such as `import_duty`, `copper` or
`winter_weather`. The onboarding AI chooses them from the company's data and description. Its
prompt names no industries or topics; it asks what a model trained only on past sales cannot see,
including indirect chains. Each driver uses a **data source** (template) from
`src/engine/reason/catalog/`. The catalogue lists tools, not topics:

| Template | Evidence it gives |
| --- | --- |
| `topic_news` | news on any topic |
| `commodity_news`, `policy_news`, `market_news`, `geopolitics_news` | news on an input, a rule, a market or a route |
| `seasonal_weather` | monthly temperature and rain vs the 10-year normal for a region, plus how each listed family's sales reacted to unusual weather there in every past month |
| `enso` | NOAA's current El Niño / La Niña status, plus news on its effects |
| `festival` | holiday dates, plus the effect measured in the company's own history |

Two templates read the company's own files (offline, nothing leaves the machine). An admin adds
them; onboarding does not propose them:

| Template | File | What it adds |
| --- | --- | --- |
| `indicator` | CSV `month,value[,known_at]` | Any monthly number that may move sales (visitors, a price index, planned promotions). Python measures the past reaction and applies it to the values ahead. |
| `notices` | CSV `date,title,text[,source,url,customer,item]` | Dated company evidence (a distributor's promotion notice, a confirmed order change). Each row is a quotable source, like an article. |

`monsoon` and `heatwave` still work in existing profiles but are no longer offered to onboarding
(`listed: false`).

**Measured reaction to outside numbers (automatic).** For every driver with a weather source,
and every `indicator` driver, Python fits each listed family's log sales on trend, one dummy
per calendar month and the outside number's surprise (its value minus its normal), using every
past month. Both directions count. The review sees one M line per family, for example:
"2027-01: outlook +2.0 °C vs normal, reaction −2.0% per +1 °C (±0.8, 15 past months in Nov–Feb,
clear) → about −3.4% (−4.9% to −1.9%)".

Two driver params say what the mechanism is about, so it is tested once and not in every
possible way:

- `measure` (weather drivers): the weather the mechanism names, `temperature`, `rain`,
  `temperature,rain`, or `none` for a mechanism that works through supply or cost rather than
  through how much customers buy. Unset means both. `heatwave` defaults to temperature and
  `monsoon` to rain.
- `months` (calendar month numbers, e.g. `11,12,1,2` for winter): the reaction is fitted once
  over those months and applied only there. Without it, each forecast month gets its own fit in
  a five-month window around it (more tests, so a higher bar).

Three guards keep chance from passing as an effect:

1. **Copies are one test.** Drivers that repeat one check in several regions (same family,
   weather and months) are measured once, against the average of their regions' weather. The
   first copy carries the M line; the others say "measured once together with" it.
2. **The bar rises with the number of tests.** Every reaction tested on a family in one review
   counts. A reaction is **clear** when the chance that the strongest of that many tests looks
   this strong with nothing behind it is under 5% (Bonferroni, on the t distribution, so short
   histories need more), **weak** under 15% (direction only, "may be chance"), otherwise none.
   With one test this is about two standard errors; with ten, about three. The M line says how
   many were tested.
3. **Sizes are pulled toward zero by their noise.** The implied change uses the reaction times
   1 − 1/t² (one standard error from zero keeps nothing, two keep 75%, four keep 94%), so a
   borderline reaction cannot set a large change.

Only listed families are fitted: three years of sales can show false effects when another event
(a duty change) happened in the same months, so list only families the mechanism plausibly
reaches.

**The open news scan.** Each review also runs 2–4 broad searches from the profile's `scan` topics
(or one per family when none are set). The results go to the model as OTHER NEWS. If an item
reports a real development that no driver covers, the model may raise it as a **new factor**.
Most months nothing qualifies, and that is the expected answer. New factors are held to stricter
checks (below). The planner can accept one and click **Add to watch list**, which adds it as a
`topic_news` driver so later reviews track it. Turn the scan off with `sources.scan: false`.

**The holiday dates check.** The base forecast learns each calendar month from past years. It
handles holidays that fall in the same month every year, but not ones that move: when a holiday's
buying lands in February one year and March the next, the forecast cannot see it. Every review
therefore tests every public holiday of the company's main country (from the `holidays` package,
offline, no AI) against the company's own sales:
- For each holiday and each possible sales window (on the day, 1–4 weeks before, the week
  after), Python works out how much of the holiday period fell in each month of each year, and
  fits that against each family's monthly uplift versus the same month in other years.
- A holiday counts only when the effect beats chance after allowing for everything tested
  (Bonferroni over all holiday × window pairs) and shows in at least two product families
  (when there are three or more). Months the watch list already explains by another event
  (its analog months) are left out. The strongest holiday is taken out before the next is
  tested, so holidays that move together are not counted twice.
- For each forecast month, the expected shift is the measured effect × the difference between
  this year's share of the holiday period and the average share in past years. Only shifts of
  1% or more are passed on, as measured evidence tied to that month and that direction.

Holidays without a measurable effect are never shown to the model, so a company whose sales
ignore holidays gets nothing. When something is found, the model sees a **Holiday dates**
driver and decides whether to apply it; Python keeps the finding to the measure's month and
direction and within 1.5× its size. Turn the check off with `sources.calendar: false`. A
festival the watch list already tracks (a `festival` driver) is skipped here.

**Connectors** fetch the data:

| Connector | Source | Key needed |
| --- | --- | --- |
| `news` | GDELT (headlines only), Google News RSS (headlines, publisher, date) or Brave (with snippets) | GDELT and Google: none; Brave: paid key |
| `weather` | Open-Meteo, ECMWF SEAS5 ensemble mean plus archive | Free for non-commercial use; companies need the commercial key |
| `enso` | NOAA CPC discussion page | None |
| `calendar` | `holidays` package or dates given in the profile | None, works offline |
| `holidays` | the automatic holiday dates check: `holidays` package + the company's sales | None, works offline |
| `indicator`, `notices` | the company's own CSV files | None, works offline |

Queries contain only public words from the profile, such as material names, regions and topics.
No customer names or ERP numbers go to news or weather sources. Article pages are read only
when `sources.news.read_articles: true` (publisher links only; Google News links cannot be
read; local and private network addresses are refused; a publisher's terms apply). Headlines of
report and price-listing pages (`skip_titles`) are dropped before triage, and an article with no
text is marked "(headline only)" for the model.

## The adjusted forecast (call 2)

The second call sees the forecast itself: each family's last 24 months, the model's numbers
and p10–p90, last year, the largest customers and their share, and the checked demand findings
from call 1 with their evidence. It writes the adjusted forecast as changes per family-month,
for the whole family or for named customers. **The model sizes every change**: from a measured
value (basis `measured`), a size stated in a quoted source (`sourced`), or its own knowledge of
how such developments move sales (`ai_estimate`). No change is a correct answer.

Python decides nothing about size. It checks honesty only, and every correction is visible:

| Check | If it fails |
| --- | --- |
| The change cites a checked demand finding for that family and month | dropped (listed under gaps) |
| It goes in that finding's direction | dropped |
| Within `adjuster.max_change_pct` (default ±50%), never a negative row | capped, flagged |
| Named customers buy that family | unknown names removed; none left = dropped |
| The basis claimed matches the findings (measured needs a measured finding) | relabelled `ai_estimate` |

Changes on the same row add up. A finding the planner dismisses removes the adjustments that
rest only on it (no AI call). When nothing changed since the last review, the previous
adjustment is reused at no cost. Settings: `reasoning.adjuster` (`enabled`, `model`, `effort`,
`max_change_pct`, `history_months`, `max_customers`). The call budget keeps one call free for it.

## How findings stay honest

The first call proposes a percentage low/high per family and month and labels its evidence.
Python enforces each label (these findings feed the adjuster and the rule-based what-if band):

| Evidence tier | Meaning | Python's check |
| --- | --- | --- |
| measured | A number from the company's own sales history (e.g. "flavoured water ran +11.9% in the 2024 spring after the last El Niño") | Must cite that measure for that family, and the measure must exceed normal month-to-month variation (below). The size is capped at 1.5× the measured value. A holiday measure also fixes the month and the direction; a measured reaction keeps only the months where its own sign matches. |
| sourced | A sentence quoted from a stored article | The quote must really appear in the cited source, otherwise it becomes judgment. |
| judgment | The model's own estimate | Capped at `max_judgment_pct` (default ±10%) and labelled as judgment. |
| none / supply_risk / cost | A direction or an alert only | No quantity change. The oil-supply example lands here: cost and supply risk, not demand, unless prices pass through. |

**New factors** from the open scan are stricter, because no watched driver vouches for them:
- The development must be stated in an article the model cites, and its `quote` must appear in
  that article. Otherwise the new factor is dropped and the drop is listed under gaps. The model
  may explain the *mechanism* from its own knowledge; the *fact* has to come from a source.
- They cannot use the measured tier.
- A judgment size is capped at `max_new_factor_pct` (default ±5%).

**Measured means beyond normal variation.** Each family's sales wander from month to month
anyway. Python measures how much (the spread of every single month against the same month in
other years, measured the same way as an analog) and accepts a measured effect only when it
exceeds about two standard errors: `2 × noise / √months`. A one-month analog therefore needs a
large effect; several months in the same direction can show a smaller one. An effect inside the
margin is still shown, labelled "within normal variation", and a finding citing it becomes AI
judgment (still no larger than 1.5× the history). With three years of data, the Haveli sample
measures the four-month duty drop (soybean −8.3%, margin ±5.4%) but not the one-month cold wave
(mustard +4.2%, margin ±10%).

More rules:
- **Double counting:** the model sees "same month last year" for each family and must mark
  effects that normal seasonality already explains. The report warns when 3 or more drivers
  stack on one family-month.
- **Bands:** baseline × (1 + Σ low%) to baseline × (1 + Σ high%) per SKU-month, never below
  zero.
- **Kept separate from model uncertainty:** the band is a what-if range, not a probability. The
  report shows it next to the model's own p10–p90.
- **Bad answers are corrected, never trusted:** unknown citations and months outside the
  forecast are removed, and every correction is listed as a flag on the finding. A finding with
  no valid citation keeps no quantity.
- **Both directions:** a driver's mechanism may describe one direction; the review is told an
  unusual move the other way matters as much (a warmer winter, not only a colder one).
- **Measured effects:** `analog_periods` on any driver (e.g. the months of the last El Niño
  spring) makes Python measure how far those months ran above the same months in other years,
  with growth removed. The `festival` template does this automatically for festival months.

## Cost: why a month costs cents

| Lever | Effect |
| --- | --- |
| Reason per product family × driver, not per SKU × month | 297 Teknic SKUs become 5 families. |
| Change filter | An unchanged driver keeps its finding at zero cost. A month with no news makes 0 calls. |
| No tool loops | Python collects everything first, so one request carries the whole packet. |
| Free article filters first | Dedupe, newest first, a cap per driver. The triage call runs only above `triage_threshold`. |
| Compact packet | Short ids (A1, S2, M3), trimmed snippets, family totals. |
| Fixed instructions first | Provider prompt caching applies (OpenAI automatic, Anthropic `cache_control`, Gemini implicit). |
| Same inputs return the saved run | Re-running costs nothing. |
| Hard caps | `max_calls_per_run` (default 4: triage, review, adjuster) and `max_input_tokens` (default 20k). `--dry-run` estimates before spending. |

Measured on the AquaPure demo: 6 drivers and 3 families fit in **1 call of about 1,700 input
tokens**. Every call is logged with tokens and cost (`engine reason-cost`). Cost is computed
from the rates in the client profile; without rates it shows as unknown.

## Model providers

Set per client in `reasoning.llm`. Each provider uses its official SDK and native JSON-schema
output.

```yaml
reasoning:
  llm:
    provider: openai        # openai | anthropic | gemini
    model: gpt-6.2-sol      # name as the provider spells it
    triage_model: gpt-6-luna
    effort: low             # minimal | low | medium | high | xhigh | max (mapped per provider)
    api_key_env: OPENAI_API_KEY   # default per provider: OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY
    rates: {gpt-6.2-sol: {input_per_m: 2.0, output_per_m: 10.0}}
```

Install only the SDK a client uses: `pip install -e ".[openai]"`, `".[anthropic]"` or
`".[gemini]"`. `--llm record` saves every answer under `recordings_dir`. `--llm replay` serves
them offline at zero cost, which is how a demo is shown without a network or a key.

## Customizing for a company

| Need | Change |
| --- | --- |
| New company | `engine reason-onboard --client C --about about.txt`. Answer the printed questions in a text file, then run `--answers answers.txt --confirm`. Or write `config/profiles/<client>.yaml` by hand, following `config/profiles/demo_aquapure.yaml`. |
| New product family | Add it under `families:` with a match rule (`item_group`, `item_prefix` or `series`). |
| New driver of a known kind | Add it under `drivers:` with a template and params. |
| New kind of driver | Add one YAML file to `config/drivers/` (company-specific) or `src/engine/reason/catalog/`. |
| New data source | One module in `src/engine/reason/connectors/` plus one line in `CONNECTORS`. |
| Different model or provider | `reasoning.llm` in the client profile. |
| Stricter or looser limits | `reasoning.budget`, e.g. `max_judgment_pct`. |

## Runbook

```powershell
# AquaPure demo (synthetic packaged water, El Niño story)
python scripts/make_demo_water.py
engine ingest   --client demo_aquapure --file data/demo/aquapure_sales.csv
engine features --client demo_aquapure
engine backtest --client demo_aquapure
engine forecast --client demo_aquapure --horizon 6

$env:OPENAI_API_KEY = "<your key>"
engine reason --client demo_aquapure --scenario data/demo/scenarios/aquapure_el_nino.json --dry-run
engine reason --client demo_aquapure --scenario data/demo/scenarios/aquapure_el_nino.json --llm record --html reports/aquapure.html

# Later, offline and free: the same answers from the recording
engine reason --client demo_aquapure --scenario data/demo/scenarios/aquapure_el_nino.json --llm replay --full --html reports/aquapure.html

# Live sources instead of the scenario (GDELT, Open-Meteo, NOAA)
engine reason --client demo_aquapure --html reports/aquapure_live.html

# Planner decisions and cost (no AI calls)
engine reason-adjust --client demo_aquapure --reason-id R20261126-xxxxxx --finding F2 --action edit --low 2 --high 6 --by "planner name"
engine reason-report --client demo_aquapure --html reports/aquapure.html
engine reason-cost   --client demo_aquapure
```

**Replay a past month and score it.** A review can be dated in the past to show what the
system would have said then, and how that compared with what sold:

```powershell
engine forecast --client demo_haveliharvest --cutoff 2025-10 --horizon 6 --model auto_ets
engine reason   --client demo_haveliharvest --as-of 2025-11-05 --full --html reports/replay.html
engine reason-score --client demo_haveliharvest
```

A past-dated review sees only what existed then: sales up to the forecast's cutoff, news
published by the review date (date windows for Google, GDELT and Brave; later or undated
articles dropped), weather observed by then, and no live outlook. A past date has no saved
seasonal outlook, so weather drivers get none unless `sources.weather.past_outlook: observed`,
which uses the weather that actually happened: a best-case test of what a perfect outlook
was worth, labelled as such everywhere. `reason-score` (also in the report and on the web page)
compares the model forecast, the middle of the rule-based band and the AI-adjusted forecast
with actual sales (WAPE), overall and on the months the AI changed. `--cutoff` still uses the
latest backtest's model choice; pass `--model` for a fully held-out replay.

Scenario packs (`data/demo/scenarios/*.json`) replace only the network sources, so a demo is
repeatable and does not depend on today's news. The festival calendar and measured effects
still run. Scenario articles are marked `[Scenario]` and the report carries a banner saying the
signals are illustrative.

## Web app: Forecast Engine v2 console

`engine web` starts a local console for the ERP provider's team on `http://127.0.0.1:8000`
and opens the browser. It covers the forecast and the external-factor reviews for every client.
It calls the same functions as the CLI (`engine forecast`, `engine backtest`,
`engine reason*`), so both always agree, and the CLI keeps working unchanged.

```powershell
pip install -e ".[web,openai]"
$env:OPENAI_API_KEY = "<your key>"     # set before starting; Settings shows whether it is set
engine web                             # --port 8080, --no-open
```

Without a terminal: double-click **`web.bat`** in the project folder (or run `python web.py`).

**Sign-in and client pages.** Everyone signs in. Logins live in `config/users.yaml`, with
passwords stored only as salted hashes. Two kinds of login:

- **admin**, the ERP provider's team: the portfolio, every client, **Add client**, AI settings
  and AI cost.
- **client**, one company (for example `haveli_admin` for Haveli Harvest): only that company's
  pages, in the same design. It can refresh its forecast, run AI reviews, accept, dismiss or
  edit findings, edit its company profile and download. It never sees other companies, AI
  settings, AI cost, cost estimates, demo scenarios or replay modes, and the server enforces
  this, not only the menus.

The demo logins are `admin`, `haveli_admin`, `aquapure_admin`, `teknic_admin`,
`teknic_pg_admin` and `m5_admin`, all with the password `admin123`. Change them before anyone
else can reach the app. Without a users file, one `admin` / `admin123` login is created. The
audit trail (who accepted or edited a finding) records the signed-in login.

**Add client** (admin): company name, currency, a sales CSV (`customer`, `item_code`,
`item_group`, `period`, `quantity`, optional `description` and `uom`; at least 12 months), an
optional description for the AI, and the client's login. The file is checked before anything is
written. The app then writes `config/clients/<id>.yaml`, keeps the file as
`data/processed/<id>/sales.csv`, adds the login, and runs `engine ingest` and
`engine forecast` as a background job. The company's AI profile is then drafted from its
Profile tab.

**Preview mode, no API key needed:** double-click **`web_preview.bat`** (or `engine web --preview`).
A script writes sample answers in place of the AI, so every page, check, band, decision and
download can be tried. It works on a fresh copy of each store under
`data/processed/_preview/`, labels every page and run as a preview, keeps profiles read-only
and turns off forecast refresh. Use it to explore the interface, never as a demo of AI quality.

| Page | What it shows and does | CLI equivalent |
| --- | --- | --- |
| **Portfolio** | Every client company: KPIs (active clients, need attention, open decisions, reviewed this cycle, AI spend this month), a "Needs attention" list (stale data, unreviewed forecasts, draft profiles, missing keys, open decisions), and a card per client with its headline, forecast, accuracy and open decisions | – |
| **AI usage** | Spend and calls by client and by month, recent calls across clients | `reason-cost` per client |
| Client · **Summary** | One page for a manager: next months vs last year, accuracy vs a simple baseline, the what-if range from the latest review, open decisions, a demand chart, the latest review's headline and findings, a table by product family | – |
| Client · **Forecast** | Total demand chart with the model's p10–p90, month table, accuracy from the backtest (error vs baseline, by volume segment, range coverage, bias), families, largest SKUs, models used. **Refresh forecast**, **Run backtest**, **Export CSV** | `forecast`, `backtest`, `--export` |
| Client · **External factors** | Start a review (live or scenario, live/record/replay, date, reassess all), **Estimate cost** first, list of reviews with headline, range and decision progress | `reason`, `--dry-run` |
| Review | Impact by family, a chart per family with the what-if band, findings with evidence and Python's checks. **Accept, dismiss or edit** (bands recalculate, no AI call). Report, bands CSV for the ERP, Markdown, JSON | `reason-report`, `reason-adjust` |
| Client · **Company profile** | Families with SKU counts, drivers with setup checks, AI questions with an answer box, YAML editor that validates before saving, **draft a profile with AI**, templates, version history | `reason-onboard` |
| Client · **Settings** | Setup checklist, AI model and rates, cost limits, data sources | config YAML |
| Client · **AI cost** | Every call with tokens, cost and outcome | `reason-cost` |

Accuracy is shown as 100% − WAPE from the backtest's held-out months, next to the same
measure for the seasonal-naive baseline. Totals add units across SKUs, so they are only
meaningful where a client's units are comparable; the per-family tables are the safer read.

Reviews, onboarding, forecast refresh and backtests run in the background and the page
follows their progress. One job per client runs at a time, so a double click never pays
twice. The "Signed in as" box in the sidebar is written to the audit trail for decisions and
profile saves.

The app has no login. It listens on 127.0.0.1 by default and refuses form posts that come
from other sites. Do not expose it on a network without putting authentication in front of
it. For an ERP portal, the same functions (`run_review`, `apply_override`,
`run_onboarding`) can sit behind the portal's own authenticated API.

## Storage

These tables are additive and live in the client's existing DuckDB store. Forecast tables are
never written.

| Table | Holds |
| --- | --- |
| `reason_runs` | The full run document: signals, findings, references, bands, the adjuster's changes and per-SKU adjusted forecast |
| `reason_bands` | Flat per-SKU low/high for the ERP portal |
| `reason_llm_calls` | Tokens, cost and outcome per call |
| `reason_overrides` | Planner accept, edit and dismiss decisions |
| `reason_signal_cache` | Fetched signals, reused within `cache_hours` |
| `reason_profile_versions` | Every saved company profile, with who saved it |

## Limits

- **Monthly forecasts only.**
- **Weather is regional model output,** not bias-corrected, compared with a reanalysis normal.
  Treat it as indicative.
- **GDELT and Google News return headlines only.** A "sourced" quote therefore has to come
  from a headline, and the model is told when an item is headline only. Brave gives snippets,
  and `read_articles` can read publisher pages (not Google News links).
- **Measured reactions need history.** At least 24 months of sales and six past surprises in
  the window. With two or three winters a real effect usually stays "weak" (direction only):
  the Haveli demo's true −3.5% per °C winter effect on mustard measures about −2% per °C at
  t 2.5 over three winters, because the 2024-25 import-duty change moved buying in the same
  months. Five or more years of history make a clear measure likely.
- **GDELT limits each network to about one request every 5 seconds.** The engine spaces
  requests 6 seconds apart, retries twice, and then pauses news for 10 minutes with a clear
  gap on each driver. Some networks are refused even at that pace. Then set
  `sources.news.provider: google` (no key) or `brave` (paid key).
- **Google News RSS is for evaluation and demos.** It needs no key and answers quickly, but it
  is a public feed, not a licensed API. Use a licensed provider such as Brave in production.
- **Failed searches are never cached.** A source that failed is tried again on the next
  review or estimate; only complete answers are kept (for `cache_hours`).
- **The holiday check is national and statistical.** It uses the public holidays of the
  company's first region's country, not regional holidays or company events. It needs at least
  two full years of sales, and with three years a holiday is often measured from one year in
  which it moved, so the size is uncertain (the likely range is shown). It compares with the
  average of past years; a base model that copies last year more closely may need a bigger
  correction than the check suggests.
- **The adjusted forecast is advisory.** Stock policy and ERP publishing keep using the
  original forecast; the CSV download carries both for the ERP to choose.
- **The value is not proven yet.** Use `engine forecast --cutoff` + `engine reason --as-of` +
  `engine reason-score` on past months, and keep live run documents to score once actuals
  arrive. Demo data is generated; a score on it shows the method works, not real-world accuracy.
