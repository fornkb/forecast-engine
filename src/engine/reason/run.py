"""One monthly reasoning run, end to end, with hard limits on model calls.

    profile + saved forecast → signals + open news scan → change filter → (triage)
        → reasoning → checks → bands

The review answers one question: what changed that could affect this company's
forecast, and what evidence do we have? Watched drivers are assessed; the open scan
lets the model raise a development no driver covers (a "new factor"), held to
stricter checks. Typical cost: 0 model calls when nothing changed, 1 when something
did, 2 when there is a lot of news to screen. The same inputs twice return the saved run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from engine.config.schema import ClientProfile
from engine.reason import adjuster
from engine.reason import store as records
from engine.reason.adjust import bands, check, check_new, effective, number
from engine.reason.causes import tag as tag_causes
from engine.reason.config import ReasoningConfig
from engine.reason.connectors import Context, http_get
from engine.reason.connectors.http import HttpTransport
from engine.reason.connectors.reader import PageReader, read_articles, read_page
from engine.reason.connectors.scenario import ScenarioPack
from engine.reason.connectors.window import is_past
from engine.reason.forecast import (
    ForecastView,
    add_months,
    latest_forecast_run,
    limit_months,
    load_forecast,
)
from engine.reason.llm import LLMClient, LLMError, Mode, get_client
from engine.reason.llm.cost import cost, estimate_tokens
from engine.reason.outcome import source_label
from engine.reason.profile import (
    CALENDAR_ID,
    SCAN_ID,
    _config_root,
    apply_answers,
    calendar_driver,
    draft_profile,
    load_catalog,
    load_profile,
    profile_hash,
    resolve_all,
    save_profile,
    scan_driver,
)
from engine.reason.reasoner import (
    PERFECT_OUTLOOK_NOTE,
    PROMPT_VERSION,
    build_packets,
    header,
    system_prompt,
)
from engine.reason.schemas import (
    AdjustOut,
    CompanyProfile,
    Finding,
    LLMCall,
    Override,
    ReasoningError,
    ReasoningOut,
    ReasonRun,
    Reference,
    TriageOut,
    Usage,
    digest,
)
from engine.reason.signals import SETUP_KINDS, collect, new_articles
from engine.reason.triage import (
    SCAN_MECHANISM,
    apply_triage,
    prefilter,
    round_robin,
    skip_listings,
    triage_prompt,
)
from engine.reason.triage import SYSTEM as TRIAGE_SYSTEM
from engine.store.duckdb_store import EngineStore


def require_reasoning(client: ClientProfile) -> ReasoningConfig:
    config = client.reasoning
    if config is None or not config.enabled:
        raise ReasoningError(
            f"Reasoning is not enabled for {client.client_id}. Add `reasoning: {{enabled: true}}` "
            "to its client profile."
        )
    return config


def _resolve_path(client: ClientProfile, path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else _config_root(client).parent / path


def recordings_path(client: ClientProfile) -> Path:
    """Where `--llm record` saves answers and `--llm replay` reads them."""
    configured = _resolve_path(client, require_reasoning(client).llm.recordings_dir)
    return configured or _config_root(client).parent / "data" / "recordings" / client.client_id


@dataclass
class Options:
    llm_mode: Mode = "live"
    scenario: Path | None = None
    dry_run: bool = False
    full: bool = False
    as_of: date | None = None
    # Months of the forecast to review (1 = next month, 3 = next quarter); None = the
    # client's `review_months`, or every month when that is unset.
    months: int | None = None
    http: HttpTransport = http_get
    client: LLMClient | None = None  # injected in tests
    reader: PageReader | None = None  # article page reader; injected in tests


class _Caller:
    """Makes model calls within the run's budget and records every one in the ledger."""

    def __init__(
        self, config: ReasoningConfig, store: EngineStore, llm: LLMClient | None, reason_id: str
    ) -> None:
        self.config, self.store, self.llm, self.reason_id = config, store, llm, reason_id
        self.calls: list[LLMCall] = []

    @property
    def remaining(self) -> int:
        return self.config.budget.max_calls_per_run - len(self.calls)

    def __call__(self, stage: str, model: str, system: str, prompt: str, schema):
        if self.llm is None:
            raise LLMError("no model client")
        started, clock = datetime.now(UTC), time.perf_counter()
        try:
            result = self.llm.generate(
                system=system,
                prompt=prompt,
                schema=schema,
                model=model,
                max_output_tokens=self.config.llm.max_output_tokens,
                effort=(
                    (self.config.llm.triage_effort or self.config.llm.effort)
                    if stage == "triage"
                    else (self.config.adjuster.effort or self.config.llm.effort)
                    if stage == "adjust"
                    else self.config.llm.effort
                ),
                name=stage,
            )
            usage, outcome, key = (
                result.usage,
                ("replayed" if result.replayed else "ok"),
                result.request_hash,
            )
        except LLMError as exc:
            result, usage, outcome, key = None, Usage(), f"error:{exc.reason}"[:200], ""
        call = LLMCall(
            call_id=uuid4().hex[:12],
            stage=stage,
            provider=self.config.llm.provider,
            model=model,
            started_at=started,
            seconds=round(time.perf_counter() - clock, 2),
            usage=usage,
            cost=0.0 if outcome == "replayed" else cost(usage, self.config.llm.rates.get(model)),
            outcome=outcome,
            request_hash=key,
        )
        self.calls.append(call)
        records.save_call(self.store, self.reason_id, call)
        return result, call


def _name(driver_id: str) -> str:
    """A driver id in gap messages; the two automatic checks get plain names."""
    return {SCAN_ID: "open news scan", CALENDAR_ID: "holiday dates check"}.get(driver_id, driver_id)


def _carry(previous: ReasonRun | None, driver_ids: set[str], months: list[date]) -> list[Finding]:
    """Earlier findings for unchanged drivers, kept for months still in the horizon."""
    if previous is None:
        return []
    kept = []
    for finding in previous.findings:
        still = [m for m in finding.months if m in months]
        tracked = finding.driver_id in driver_ids or (finding.new_factor and SCAN_ID in driver_ids)
        if tracked and still and "dismissed" not in finding.flags:
            kept.append(
                finding.model_copy(
                    update={
                        "months": still,
                        "carried_from": finding.carried_from or previous.reason_id,
                    }
                )
            )
    return kept


def _keep_sources(
    carried: list[Finding], previous: ReasonRun | None, references: dict[str, Reference]
) -> list[Finding]:
    """Copy the sources a carried finding cites into this run, under fresh ids.

    Packet ids (A1, S2…) restart in every run, so an old "A3" would otherwise point at
    whatever this run calls A3, or at nothing.
    """
    if previous is None or not carried:
        return carried
    old = {ref.id: ref for ref in previous.references}
    counters: dict[str, int] = {}
    for key in references:
        counters[key[0]] = max(counters.get(key[0], 0), int(key[1:]))
    renamed: dict[str, str] = {}
    kept = []
    for finding in carried:
        citations = []
        for key in finding.citations:
            if key not in renamed:
                ref = old.get(key)
                if ref is None:
                    continue
                counters[key[0]] = counters.get(key[0], 0) + 1
                renamed[key] = f"{key[0]}{counters[key[0]]}"
                references[renamed[key]] = ref.model_copy(update={"id": renamed[key]})
            citations.append(renamed[key])
        kept.append(finding.model_copy(update={"citations": citations}))
    return kept


def _measured_index(packet_refs: dict, states) -> dict[str, dict]:
    by_summary = {
        s.summary: s.data for state in states for s in state.signals if s.kind == "measured"
    }
    return {key: by_summary.get(ref.text, {}) for key, ref in packet_refs.items() if key[0] == "M"}


@dataclass
class _Adjusted:
    adjustments: list
    summary: str = ""
    status: str = "off"
    notes: list[str] = field(default_factory=list)


def _adjust(
    client: ClientProfile,
    config: ReasoningConfig,
    profile: CompanyProfile,
    view: ForecastView,
    findings: list[Finding],
    references: dict[str, Reference],
    previous: ReasonRun | None,
    caller: _Caller,
    options: Options,
    as_of: date,
    note: str = "",
) -> _Adjusted:
    """The second model call: checked findings -> adjusted forecast (see adjuster.py)."""
    if not config.adjuster.enabled or options.dry_run:
        return _Adjusted([], status="off")
    movers = adjuster.candidates(findings)
    if not movers:
        return _Adjusted([], status="no_findings")
    reused = adjuster.reuse(previous, findings, view)
    if reused is not None:
        return _Adjusted(reused, previous.adjuster_summary, "reused")
    if caller.remaining < 1:
        return _Adjusted(
            [],
            status="skipped",
            notes=["adjuster: over the call budget; the forecast is shown unadjusted"],
        )
    if caller.llm is None:
        try:
            caller.llm = get_client(config.llm, options.llm_mode, recordings_path(client))
        except LLMError as exc:
            return _Adjusted([], status="failed", notes=[f"adjuster could not start: {exc}"])
    cap = config.adjuster.max_change_pct
    prompt = adjuster.build_prompt(
        profile,
        view,
        movers,
        references,
        as_of,
        config.adjuster.history_months,
        config.adjuster.max_customers,
        note,
    )
    model = config.adjuster.model or config.llm.model
    result, call = caller("adjust", model, adjuster.system_prompt(cap), prompt, AdjustOut)
    if result is None:
        return _Adjusted(
            [],
            status="failed",
            notes=[f"adjuster call failed ({call.outcome}); forecast unadjusted"],
        )
    kept, notes = adjuster.check(result.data, movers, view, cap)
    return _Adjusted(kept, result.data.summary, "ran", notes)


def run_review(
    client: ClientProfile,
    store: EngineStore,
    forecast_run_id: int | None = None,
    options: Options | None = None,
) -> ReasonRun:
    options = options or Options()
    config = require_reasoning(client)
    profile = load_profile(client)
    catalog = load_catalog(client)
    drivers = resolve_all(profile, catalog)
    # The holiday check runs every review, offline: moving holidays measured in sales.
    holiday_check = calendar_driver(profile) if config.sources.calendar else None
    if holiday_check is not None:
        drivers = [*drivers, holiday_check]
    run_id = forecast_run_id or latest_forecast_run(store)
    view: ForecastView = limit_months(
        load_forecast(client, store, profile, run_id),
        options.months or config.review_months,
    )

    pack_path = _resolve_path(client, options.scenario or config.sources.scenario_pack)
    scenario = ScenarioPack(pack_path) if pack_path else None
    zone = ZoneInfo(config.timezone)
    as_of = (
        options.as_of
        or (scenario.as_of if scenario and scenario.as_of else None)
        or datetime.now(zone).date()
    )
    moment = (
        datetime.now(UTC)
        if as_of == datetime.now(zone).date()
        else datetime(as_of.year, as_of.month, as_of.day, 12, tzinfo=UTC)
    )
    # A past-dated review sees only sales known on its date: the forecast it reviews must have
    # been made from history that had ended by then, or every measure would use later sales.
    if is_past(moment) and add_months(view.cutoff_period, 1) - timedelta(days=1) > as_of:
        raise ReasoningError(
            f"Forecast run {run_id} was made from sales up to {view.cutoff_period:%Y-%m}, after "
            f"the review date {as_of.isoformat()}. For a past review, first make a forecast "
            f"from the sales known then (`engine forecast --cutoff YYYY-MM`), whose cutoff month "
            "ended by the review date."
        )

    # --full ignores the last run: every driver is reassessed with all its articles.
    previous = None if options.full else records.latest_run(store)
    ctx = Context(
        as_of=moment,
        timezone=config.timezone,
        months=view.months,
        sources=config.sources,
        http=options.http,
        history=view.history,
        base_dir=_config_root(client).parent,
    )
    # The open scan: broad searches that let the model notice what no driver covers.
    scan = (
        scan_driver(profile)
        if config.sources.scan
        and config.sources.news.provider != "none"
        and (scenario is None or scenario.has(SCAN_ID))
        else None
    )
    states, stats = collect(
        [*drivers, *([scan] if scan else [])],
        ctx,
        store,
        previous,
        scenario=scenario,
        cache_hours=config.sources.cache_hours,
    )

    by_id = {d.id: d for d in drivers}
    scan_state = next((s for s in states if s.driver_id == SCAN_ID), None)
    usable = [
        s
        for s in states
        if s.status in ("changed", "unchanged")
        and s is not scan_state
        # The holiday check goes to the model only when it measured something to assess.
        and (s.driver_id != CALENDAR_ID or any(x.kind == "measured" and x.ok for x in s.signals))
    ]
    if options.full or previous is None:
        assess = list(usable)
    else:
        assess = [s for s in usable if s.status == "changed"]
    unchanged = [s.driver_id for s in usable if s not in assess]
    scan_assess = scan_state is not None and (
        scan_state.status == "changed"
        or (scan_state.status == "unchanged" and (options.full or previous is None))
    )
    if scan_state is not None and scan_state.status == "unchanged" and not scan_assess:
        unchanged.append(SCAN_ID)
    # A source that failed to answer makes the review incomplete; a measurement the
    # profile's own setup prevents (e.g. mixed analog months) is a setup note instead.
    unavailable = [
        f"{source_label(state.driver_id, signal)}: {signal.error}"
        for state in states
        for signal in state.signals
        if not signal.ok and signal.kind not in SETUP_KINDS
    ]
    setup_notes = [
        f"{state.driver_id}: {signal.error}"
        for state in states
        for signal in state.signals
        if not signal.ok and signal.kind in SETUP_KINDS
    ]
    llm = config.llm
    if not llm.model:
        raise ReasoningError("Set reasoning.llm.model in the client profile.")
    inputs_hash = digest(
        [
            PROMPT_VERSION,
            view.digest,
            profile_hash(profile),
            as_of,
            [(s.driver_id, s.status, s.fingerprint, s.seen_urls[:50]) for s in states],
            llm.provider,
            llm.model,
            llm.triage_model,
            llm.effort,
            llm.triage_effort,
            config.budget.model_dump(),
            config.sources.scan,
            config.sources.calendar,
            config.adjuster.model_dump(),
            adjuster.PROMPT_VERSION,
            options.full,
            scenario.name if scenario else None,
        ]
    )
    if not options.dry_run:
        saved = records.run_by_inputs(store, inputs_hash)
        # A failed adjuster call (a timeout, a provider error) is retried, not reused.
        if saved is not None and saved.adjuster_status != "failed":
            return saved
    reason_id = f"R{as_of:%Y%m%d}-{inputs_hash[:6]}"

    client_llm = options.client
    needs_model = (
        bool(assess or scan_assess) and not options.dry_run and config.budget.max_calls_per_run > 0
    )
    if client_llm is None and needs_model:
        client_llm = get_client(llm, options.llm_mode, recordings_path(client))
    caller = _Caller(config, store, client_llm, reason_id)
    gaps, not_assessed = [], []

    # Articles: only ones no earlier run has seen, after the free filters.
    fresh = {s.driver_id: new_articles(s, previous) for s in assess}
    if scan_assess:
        fresh[SCAN_ID] = new_articles(scan_state, previous)  # last: drivers keep shared stories
    per_driver = config.sources.news.max_articles_per_driver
    fresh, listings = skip_listings(fresh, config.sources.news.skip_titles)
    if listings:
        gaps.append(f"skipped {listings} report or price-listing pages that are not news")
    articles = prefilter(fresh, per_driver, {SCAN_ID: 2 * per_driver})
    total = sum(len(v) for v in articles.values())
    triage_model = llm.triage_model or llm.model
    estimate_calls = 0
    if total > config.budget.triage_threshold:
        prompt, index = triage_prompt(
            profile.company.name,
            {
                d: SCAN_MECHANISM
                if d == SCAN_ID
                else (by_id[d].driver.mechanism or by_id[d].template.description)
                for d in articles
            },
            articles,
        )
        estimate_calls += 1
        if options.dry_run or not needs_model or caller.remaining < 2:
            articles = round_robin(articles, config.budget.max_articles)
        else:
            result, _ = caller("triage", triage_model, TRIAGE_SYSTEM, prompt, TriageOut)
            if result is None:
                gaps.append("article triage failed; kept the newest articles instead")
                articles = round_robin(articles, config.budget.max_articles)
            else:
                articles = apply_triage(result.data, index, config.budget.max_articles)
    else:
        articles = round_robin(articles, config.budget.max_articles)
    news = config.sources.news
    if news.read_articles and scenario is None and not options.dry_run:
        articles, read = read_articles(
            articles, options.reader or read_page, news.max_read_articles, news.timeout_seconds
        )
        stats["articles_read"] = read

    # One packet for all changed drivers (split only if it would exceed the token budget).
    perfect_outlook = any(
        signal.kind == "weather" and signal.ok and signal.data.get("outlook_kind") == "observed"
        for state in states
        for signal in state.signals
    )
    note = PERFECT_OUTLOOK_NOTE if perfect_outlook else ""
    if perfect_outlook:
        gaps.append(
            "perfect-outlook test: the weather outlooks in this review are the weather that "
            "actually happened, standing in for a seasonal outlook. Not available in real use."
        )
    head = header(profile, view, as_of.isoformat(), note)
    blocks = []
    for state in assess:
        driver = by_id[state.driver_id]
        signals = [s for s in state.signals if s.kind != "news" or not s.ok]
        earlier = [
            f
            for f in (previous.findings if previous else [])
            if f.driver_id == state.driver_id and set(f.months) & set(view.months)
        ]
        blocks.append((driver, signals, articles.get(state.driver_id, []), earlier))
    watched = {d.id for d in drivers}
    earlier_new = [
        f
        for f in (previous.findings if previous else [])
        if f.new_factor
        and "dismissed" not in f.flags
        and set(f.months) & set(view.months)
        and f.driver_id.removeprefix("new:") not in watched
    ]
    scan_input = None
    if scan_assess and scan is not None:
        failed_scan = [x for x in scan_state.signals if not x.ok]
        scan_input = (scan, failed_scan, articles.get(SCAN_ID, []), earlier_new)
    cap, new_cap = config.budget.max_judgment_pct, config.budget.max_new_factor_pct
    system = system_prompt(cap, new_cap)
    # Keep one call for the adjuster when the budget allows a review call as well.
    reserve = 1 if config.adjuster.enabled and caller.remaining >= 2 else 0
    packets, skipped = build_packets(
        head,
        blocks,
        [d for d in unchanged if d != SCAN_ID],
        max_tokens=config.budget.max_input_tokens,
        max_packets=max(0, caller.remaining - reserve if not options.dry_run else 10),
        scan=scan_input,
        unavailable=unavailable,
    )
    not_assessed += [f"{_name(d)}: over the call budget" for d in skipped]

    findings, quiet, references, summaries = [], [], {}, []
    families_by_driver = {d.id: d.families for d in drivers}
    if options.dry_run:
        tokens = sum(estimate_tokens(system + p.text) for p in packets)
        rates = llm.rates.get(llm.model)
        guess = Usage(input_tokens=tokens, output_tokens=1500 * len(packets))
        estimate = {
            "calls": len(packets)
            + estimate_calls
            + (1 if config.adjuster.enabled and packets else 0),
            "input_tokens": tokens,
            "output_tokens_guess": guess.output_tokens,
            "cost_guess": cost(guess, rates),
            "drivers_to_assess": [s.driver_id for s in assess],
            "open_scan": scan_assess,
            "unchanged": unchanged,
        }
    else:
        estimate = {}
        for packet in packets:
            result, call = caller("reason", llm.model, system, packet.text, ReasoningOut)
            references.update(packet.references)
            if result is None:
                not_assessed += [
                    f"{_name(d)}: model call failed ({call.outcome})" for d in packet.driver_ids
                ]
                continue
            measured = _measured_index(packet.references, states)
            checked, calm, notes = check(
                result.data,
                packet.references,
                {d: families_by_driver[d] for d in packet.driver_ids if d != SCAN_ID},
                view.months,
                config.budget.max_judgment_pct,
                measured,
            )
            findings += checked
            quiet += calm
            gaps += notes
            if SCAN_ID in packet.driver_ids:
                found, notes = check_new(
                    result.data.new_factors,
                    packet.references,
                    [f.id for f in profile.families],
                    view.months,
                    min(cap, new_cap),
                    watched,
                )
                findings += found
                gaps += notes
            elif result.data.new_factors:
                gaps.append(f"ignored {len(result.data.new_factors)} new factors outside the scan")
            summaries.append(result.data.summary)

    carried = _keep_sources(_carry(previous, set(unchanged), view.months), previous, references)
    findings = tag_causes(number([*findings, *carried]), profile.company.regions)
    band_rows, families, stacked = bands(view, findings, config.budget.max_judgment_pct)
    gaps += stacked
    adjust = _adjust(
        client, config, profile, view, findings, references, previous, caller, options, as_of, note
    )
    gaps += adjust.notes
    adjusted_rows, adjustments = [], []
    if adjust.status in ("ran", "reused", "no_findings"):
        adjusted_rows, adjustments, families = adjuster.apply(view, adjust.adjustments, families)
    gaps += [f"could not check {item}" for item in unavailable]
    gaps += [f"setup: {item}" for item in setup_notes]
    gaps += [f"{_name(s.driver_id)}: no data this month" for s in states if s.status == "no_data"]
    if view.unassigned:
        gaps.append(f"{len(view.unassigned)} SKUs match no family in the profile")
    status = (
        "dry_run" if options.dry_run else ("partial" if not_assessed or unavailable else "complete")
    )
    run = ReasonRun(
        reason_id=reason_id,
        client_id=client.client_id,
        forecast_run_id=run_id,
        created_at=datetime.now(UTC),
        as_of=as_of,
        status=status,
        inputs_hash=inputs_hash,
        profile_hash=profile_hash(profile),
        prompt_version=PROMPT_VERSION,
        provider=llm.provider,
        model=llm.model,
        scenario=f"{scenario.name} ({scenario.note})" if scenario else None,
        months=view.months,
        summary=" ".join(summaries),
        families=families,
        drivers=states,
        findings=findings,
        quiet=quiet,
        not_assessed=not_assessed,
        references=sorted(references.values(), key=lambda r: (r.id[0], int(r.id[1:]))),
        bands=band_rows,
        adjustments=adjustments,
        adjusted=adjusted_rows,
        adjuster_summary=adjust.summary,
        adjuster_status=adjust.status,
        calls=caller.calls,
        gaps=list(dict.fromkeys(gaps)),
        unassigned_series=len(view.unassigned),
        estimate={**estimate, "sources": stats},
    )
    if not options.dry_run:
        records.save_run(store, run)
    return run


def apply_override(client: ClientProfile, store: EngineStore, override: Override) -> ReasonRun:
    """Planner accepts, edits or dismisses a finding: bands are recomputed, no model call."""
    return apply_overrides(client, store, [override])


def apply_overrides(
    client: ClientProfile, store: EngineStore, overrides: list[Override]
) -> ReasonRun:
    """Several decisions on one review (e.g. every family of one cause), recomputed once."""
    if not overrides:
        raise ReasoningError("No finding was chosen.")
    reason_id = overrides[0].reason_id
    if any(override.reason_id != reason_id for override in overrides):
        raise ReasoningError("Decisions must all belong to one review.")
    config = require_reasoning(client)
    run = records.load_run(store, reason_id)
    if run is None:
        raise ReasoningError(f"Reasoning run {reason_id} not found")
    known = {f.finding_id for f in run.findings}
    for override in overrides:  # check every one before saving any
        if override.finding_id not in known:
            raise ReasoningError(f"{override.finding_id} is not a finding in {run.reason_id}")
    for override in overrides:
        records.save_override(store, override)
    profile = load_profile(client)
    # The same months the review covered (a review may check only the next month or quarter).
    view = limit_months(
        load_forecast(client, store, profile, run.forecast_run_id), len(run.months)
    )
    original = [
        f.model_copy(
            update={
                "flags": [
                    x
                    for x in f.flags
                    if not x.startswith(("dismissed", "edited_by_", "accepted_by_"))
                ]
            }
        )
        for f in run.findings
    ]
    findings = effective(original, records.overrides(store, run.reason_id))
    band_rows, families, _ = bands(view, findings, config.budget.max_judgment_pct)
    adjusted_rows, adjustments = run.adjusted, run.adjustments
    if run.adjuster_status in ("ran", "reused"):
        # An adjustment whose findings were all dismissed no longer applies; it stays listed
        # with a flag so the planner's decision is visible.
        base = [
            a.model_copy(update={"flags": [x for x in a.flags if x != "finding_dismissed"]})
            for a in run.adjustments
        ]
        standing = {a.adjustment_id for a in adjuster.live(base, findings)}
        adjusted_rows, sized, families = adjuster.apply(
            view, [a for a in base if a.adjustment_id in standing], families
        )
        by_id = {a.adjustment_id: a for a in sized}
        adjustments = [
            by_id.get(a.adjustment_id)
            or a.model_copy(update={"flags": [*a.flags, "finding_dismissed"]})
            for a in base
        ]
    updated = run.model_copy(
        update={
            "findings": findings,
            "bands": band_rows,
            "families": families,
            "adjusted": adjusted_rows,
            "adjustments": adjustments,
        }
    )
    records.save_run(store, updated)
    return updated


def run_onboarding(
    client: ClientProfile,
    store: EngineStore,
    *,
    about: str = "",
    answers: str | None = None,
    llm_mode: Mode = "live",
    actor: str = "admin",
    confirm: bool = False,
    llm: LLMClient | None = None,
) -> tuple[CompanyProfile, Path]:
    """Draft the company profile from ERP data (or apply the admin's answers): 1 model call.

    The call is logged in the ledger and the profile is saved with a version row.
    """
    config = require_reasoning(client)
    if not config.llm.model:
        raise ReasoningError("Set reasoning.llm.model in the client profile.")
    model = llm or get_client(config.llm, llm_mode, recordings_path(client))
    started = datetime.now(UTC)
    limit = config.llm.max_output_tokens
    if answers is not None:
        current = load_profile(client)
        draft, result = apply_answers(
            client, store, model, config.llm.model, limit, current, answers, config.llm.effort
        )
        stage = "onboard_answers"
    else:
        draft, result = draft_profile(
            client, store, model, config.llm.model, limit, about, config.llm.effort
        )
        stage = "onboard"
    records.save_call(
        store,
        None,
        LLMCall(
            call_id=result.request_hash[:12] or "onboard",
            stage=stage,
            provider=result.provider,
            model=result.model,
            started_at=started,
            seconds=round((datetime.now(UTC) - started).total_seconds(), 2),
            usage=result.usage,
            cost=0.0 if result.replayed else cost(result.usage, config.llm.rates.get(result.model)),
            outcome="replayed" if result.replayed else "ok",
            request_hash=result.request_hash,
        ),
    )
    if confirm:
        draft = draft.model_copy(update={"status": "confirmed"})
    return draft, save_profile(client, store, draft, actor)


__all__ = [
    "Options",
    "apply_override",
    "recordings_path",
    "require_reasoning",
    "run_onboarding",
    "run_review",
]
