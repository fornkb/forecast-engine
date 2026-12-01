"""Render a saved reasoning run: one self-contained HTML page for managers, plus Markdown/JSON.

Reads only the stored run document, so a report reopens offline at zero cost.
All text from sources is escaped (article titles are untrusted).
"""

from __future__ import annotations

from collections import Counter
from html import escape

from engine.reason.adjust import active
from engine.reason.causes import holiday_names
from engine.reason.outcome import outcome
from engine.reason.profile import CALENDAR_ID
from engine.reason.schemas import Adjustment, FamilySummary, Finding, ReasonRun
from engine.reason.score import Score

TIER_LABEL = {
    "measured": "Measured in your sales history",
    "sourced": "Quoted from a source",
    "judgment": "AI judgment (capped)",
    "none": "Direction only",
}
CHANNEL_LABEL = {"demand": "Demand", "supply_risk": "Supply risk", "cost": "Cost"}
BASIS_LABEL = {
    "measured": "Measured in your sales",
    "sourced": "Quoted source",
    "ai_estimate": "AI estimate",
}


def adjusted_run(run: ReasonRun) -> bool:
    """The adjuster looked at this run (it may have changed nothing)."""
    return run.adjuster_status in ("ran", "reused", "no_findings")


def standing(run: ReasonRun) -> list[Adjustment]:
    return [a for a in run.adjustments if "finding_dismissed" not in a.flags]


def _n(value: float | None) -> str:
    return "–" if value is None else f"{value:,.0f}"


def _pct(low: float, high: float) -> str:
    if low == high == 0:
        return "no quantity change"
    return f"{low:+g}% to {high:+g}%"


def totals(run: ReasonRun) -> dict:
    calls = run.calls
    known = [c.cost for c in calls if c.cost is not None]
    return {
        "calls": len(calls),
        "input_tokens": sum(c.usage.input_tokens for c in calls),
        "output_tokens": sum(c.usage.output_tokens for c in calls),
        "cost": round(sum(known), 4) if len(known) == len(calls) else None,
        "currency": calls[0].currency if calls else "USD",
    }


def _sparkline(family: FamilySummary, width: int = 420, height: int = 120) -> str:
    """Last 12 months actuals, then the forecast with its ± band, as inline SVG."""
    history = [value for _, value in family.history]
    base = [m.baseline for m in family.months]
    adjusted = [m.adjusted for m in family.months]
    if all(value is not None for value in adjusted) and family.months:
        lows = [m.adjusted_low for m in family.months]
        highs = [m.adjusted_high for m in family.months]
    else:
        adjusted = []
        lows = [m.low if m.low is not None else m.baseline for m in family.months]
        highs = [m.high if m.high is not None else m.baseline for m in family.months]
    values = [*history, *base, *lows, *highs, *adjusted]
    top = max(values) if values and max(values) > 0 else 1.0
    count = len(history) + len(base)
    step = width / max(1, count - 1)

    def point(index: int, value: float) -> str:
        return f"{index * step:.1f},{height - 8 - (value / top) * (height - 16):.1f}"

    actual = " ".join(point(i, v) for i, v in enumerate(history))
    offset = len(history)
    forecast = " ".join(point(offset + i, v) for i, v in enumerate(base))
    band = (
        " ".join(point(offset + i, v) for i, v in enumerate(highs))
        + " "
        + " ".join(point(offset + i, v) for i, v in reversed(list(enumerate(lows))))
    )
    joint = (
        point(offset - 1, history[-1]) + " " + point(offset, base[0]) if history and base else ""
    )
    moved = " ".join(point(offset + i, v) for i, v in enumerate(adjusted))
    return (
        f'<svg viewBox="0 0 {width} {height}" class="spark" role="img" '
        f'aria-label="Last 12 months and forecast with band">'
        f'<polygon points="{band}" class="band"/>'
        f'<polyline points="{actual}" class="actual"/>'
        f'<polyline points="{joint}" class="joint"/>'
        f'<polyline points="{forecast}" class="forecast"/>'
        + (f'<polyline points="{moved}" class="adjusted"/>' if moved else "")
        + "</svg>"
    )


def _change(baseline: float | None, adjusted: float | None) -> str:
    if not baseline or adjusted is None or abs(adjusted - baseline) < 0.5:
        return "–"
    return f"{100 * (adjusted / baseline - 1):+.1f}%"


def finding_title(finding: Finding) -> str:
    """The cause a finding is about: a watched driver, or a new factor from the open scan."""
    if finding.new_factor:
        return f"New factor: {finding.new_factor}"
    if finding.driver_id == CALENDAR_ID:
        names = holiday_names(finding)
        return "Holiday dates" + (f": {', '.join(names)}" if names else "")
    return finding.driver_id.replace("_", " ").title()


def _finding_card(finding: Finding, refs: dict) -> str:
    links = []
    for key in finding.citations:
        ref = refs.get(key)
        if ref is None:
            continue
        label = escape(f"{key}: {ref.title[:110]}")
        if ref.url.startswith(("http://", "https://")):
            links.append(
                f'<li><a href="{escape(ref.url)}" rel="noopener noreferrer">{label}</a>'
                f"{' · ' + escape(ref.source) if ref.source else ''}"
                f"{' · ' + escape(ref.published) if ref.published else ''}</li>"
            )
        else:
            links.append(f"<li>{label}</li>")
    months = ", ".join(m.strftime("%b %Y") for m in finding.months)
    flags = [f for f in finding.flags if f]
    state = "dismissed" if "dismissed" in finding.flags else ""
    quote = f"<blockquote>“{escape(finding.quote)}”</blockquote>" if finding.quote else ""
    carried = (
        f'<span class="tag muted">unchanged since {escape(finding.carried_from)}</span>'
        if finding.carried_from
        else ""
    )
    return f"""
    <div class="finding {finding.channel} {state}">
      <div class="row"><b>{escape(finding.finding_id)} · {escape(finding_title(finding))}</b>
        <span class="tag {finding.channel}">{CHANNEL_LABEL[finding.channel]}</span>
        <span class="tag">{TIER_LABEL[finding.tier]}</span>
        <span class="tag">confidence {finding.confidence}</span>{carried}</div>
      <div class="effect">{_pct(finding.low_pct, finding.high_pct)} · {months}</div>
      <p>{escape(finding.reasoning)}</p>{quote}
      <ul class="cites">{"".join(links)}</ul>
      {f'<div class="flags">checks: {escape(", ".join(flags))}</div>' if flags else ""}
    </div>"""


def _adjustment_card(adjustment: Adjustment, findings: dict[str, Finding]) -> str:
    off = "finding_dismissed" in adjustment.flags
    who = ", ".join(adjustment.customers) if adjustment.customers else "whole family"
    based = ", ".join(
        f"{escape(fid)} {escape(finding_title(findings[fid]))}" if fid in findings else escape(fid)
        for fid in adjustment.finding_ids
    )
    flags = [f for f in adjustment.flags if f != "finding_dismissed"]
    return f"""
    <div class="adjustment {"dismissed" if off else ""}">
      <div class="row"><b>{escape(adjustment.adjustment_id)} · AI-adjusted · {adjustment.period:%b %Y}</b>
        <span class="tag">{escape(who)}</span>
        <span class="tag basis {adjustment.basis}">{BASIS_LABEL[adjustment.basis]}</span>
        {'<span class="tag muted">finding dismissed</span>' if off else ""}</div>
      <div class="effect">{_n(adjustment.baseline)} → {_n(adjustment.adjusted)} units ·
        {adjustment.change_pct:+g}% (range {adjustment.low_pct:+g}% to {adjustment.high_pct:+g}%)</div>
      <p>{escape(adjustment.reasoning)}</p>
      <div class="flags">based on {based}{(" · checks: " + escape(", ".join(flags))) if flags else ""}</div>
    </div>"""


CSS = """
:root{--ink:#1f2933;--muted:#6b7785;--line:#e3e7ec;--bg:#f7f8fa;--accent:#2563eb;
--up:#15803d;--down:#b91c1c;--risk:#b45309}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
color:var(--ink);background:var(--bg)}main{max-width:1060px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:19px;margin:28px 0 10px}h3{font-size:16px;margin:0}
.sub{color:var(--muted)}.banner{background:#fff7e6;border:1px solid #f5d38f;padding:10px 14px;
border-radius:8px;margin:14px 0}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
gap:10px;margin:16px 0}.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px}
.card b{display:block;font-size:22px}.summary{background:#fff;border-left:4px solid var(--accent);
padding:12px 16px;border-radius:6px}.family{background:#fff;border:1px solid var(--line);border-radius:12px;
padding:16px;margin:14px 0}.family-head{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0}th,td{text-align:right;
padding:5px 8px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
.spark{width:100%;max-width:420px;height:120px}.spark .band{fill:#2563eb22}.spark polyline{fill:none;
stroke-width:2}.spark .actual{stroke:#475569}.spark .forecast,.spark .joint{stroke:var(--accent);
stroke-dasharray:5 4}.finding{border:1px solid var(--line);border-left:4px solid var(--up);border-radius:8px;
padding:10px 12px;margin:10px 0}.finding.supply_risk,.finding.cost{border-left-color:var(--risk)}
.finding.dismissed{opacity:.5}.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.tag{font-size:12px;background:#eef2f7;border-radius:999px;padding:2px 8px}.tag.muted{color:var(--muted)}
.effect{font-weight:600;margin:6px 0}.cites{margin:6px 0 0;padding-left:18px;font-size:13px;color:var(--muted)}
.flags{font-size:12px;color:var(--muted)}.adjustment{border:1px solid var(--line);
border-left:4px solid #0e8a66;border-radius:8px;padding:10px 12px;margin:10px 0;background:#f4fbf8}
.adjustment.dismissed{opacity:.5}.spark .adjusted{stroke:#0e8a66;stroke-width:2.4}
.basis.measured{background:#dcf3ea}.basis.sourced{background:#e3e9ff}.basis.ai_estimate{background:#fff1d6}blockquote{margin:6px 0;padding-left:10px;border-left:3px solid var(--line);
color:var(--muted)}.quiet li,.gaps li{margin:3px 0}footer{margin-top:30px;color:var(--muted);font-size:13px}
"""


def _sources(run: ReasonRun) -> str:
    items = []
    for ref in run.references:
        if ref.kind == "previous":
            continue
        label = escape(f"{ref.id} [{ref.driver_id}] {ref.title[:140]}")
        meta = " · ".join(escape(part) for part in (ref.source, ref.published) if part)
        if ref.url.startswith(("http://", "https://")):
            label = f'<a href="{escape(ref.url)}" rel="noopener noreferrer">{label}</a>'
        items.append(f"<li>{label}{' · ' + meta if meta else ''}</li>")
    return "".join(items)


def _adjuster_banner(run: ReasonRun) -> str:
    if not adjusted_run(run):
        return ""
    base = sum(r.baseline for r in run.adjusted)
    after = sum(r.adjusted for r in run.adjusted)
    change = f"{100 * (after / base - 1):+.1f}%" if base else "–"
    text = (
        escape(run.adjuster_summary)
        if run.adjuster_summary
        else ("No finding gives a reason to change the demand forecast.")
    )
    return (
        f'<div class="summary" style="border-left-color:#0e8a66;margin-top:10px">'
        f"<b>AI-adjusted forecast: {_n(base)} → {_n(after)} units ({change}) over "
        f"{len(run.months)} months.</b> {text}</div>"
    )


def _pct_text(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}%"


def score_html(score: Score | None, names: dict[str, str]) -> str:
    """Model vs rule band vs AI-adjusted, against actual sales (only when actuals exist)."""
    if score is None or not score.rows:
        return ""
    better, worse, level = score.closer()
    rows = "".join(
        f"<tr><td>{escape(names.get(r.family_id, r.family_id))} · {r.period:%b %Y}</td>"
        f"<td>{_n(r.actual)}</td><td>{_n(r.model)}</td><td>{_n(r.rules)}</td>"
        f"<td><b>{_n(r.ai)}</b></td>"
        f"<td>{'AI closer' if r.changed and r.error('ai') < r.error('model') - 0.5 else ('model closer' if r.changed and r.error('ai') > r.error('model') + 0.5 else '–')}</td></tr>"
        for r in score.rows
    )
    notes = "".join(f"<li>{escape(w)}</li>" for w in score.warnings)
    missing = (
        f"<li>No actual sales yet for {', '.join(f'{m:%b %Y}' for m in score.missing_months)}.</li>"
        if score.missing_months
        else ""
    )
    return f"""
  <h2>Scored against actual sales</h2>
  <div class="cards">
    <div class="card"><b>{_pct_text(score.wape("model"))}</b>model error (WAPE)</div>
    <div class="card"><b>{_pct_text(score.wape("ai"))}</b>AI-adjusted error</div>
    <div class="card"><b>{_pct_text(score.wape("rules"))}</b>rule band (middle) error</div>
    <div class="card"><b>{better} / {worse}</b>changed months AI closer / further</div>
  </div>
  <p class="sub">On the family-months the AI changed: model {_pct_text(score.wape("model", True))},
   AI-adjusted {_pct_text(score.wape("ai", True))} ({level} level). Lower is better.</p>
  <table><tr><th>Family · month</th><th>Actual</th><th>Model</th><th>Rule band middle</th>
   <th>AI-adjusted</th><th></th></tr>{rows}</table>
  {f'<ul class="gaps">{notes}{missing}</ul>' if notes or missing else ""}"""


def render_html(run: ReasonRun, score: Score | None = None, show_cost: bool = True) -> str:
    refs = {ref.id: ref for ref in run.references}
    used = totals(run)
    findings_by_family: dict[str, list[Finding]] = {}
    for finding in run.findings:
        findings_by_family.setdefault(finding.family_id, []).append(finding)
    counts = Counter(f.channel for f in run.findings if "dismissed" not in f.flags)
    result = outcome(run)
    cost_text = (
        "unknown (set reasoning.llm.rates)"
        if used["cost"] is None
        else f"{used['cost']:.4f} {used['currency']}"
    )
    sections = []
    with_adjuster = adjusted_run(run)
    by_id = {f.finding_id: f for f in run.findings}
    for family in run.families:
        items = findings_by_family.get(family.family_id, [])
        changes = [a for a in run.adjustments if a.family_id == family.family_id]
        if with_adjuster:
            rows = "".join(
                f"<tr><td>{m.period:%b %Y}</td><td>{_n(m.last_year)}</td><td>{_n(m.baseline)}</td>"
                f"<td><b>{_n(m.adjusted)}</b></td>"
                f"<td>{_change(m.baseline, m.adjusted)}</td>"
                f"<td>{_n(m.adjusted_low)} – {_n(m.adjusted_high)}</td>"
                f"<td>{_n(m.p10)} – {_n(m.p90)}</td></tr>"
                for m in family.months
            )
            head = (
                "<tr><th>Month</th><th>Same month last year</th><th>Model forecast</th>"
                "<th>AI-adjusted</th><th>Change</th><th>AI range</th>"
                "<th>Model range (p10–p90)</th></tr>"
            )
            moved = any("finding_dismissed" not in a.flags for a in changes)
            state = "AI-adjusted" if moved else "forecast unchanged"
        else:
            rows = "".join(
                f"<tr><td>{m.period:%b %Y}</td><td>{_n(m.last_year)}</td><td>{_n(m.baseline)}</td>"
                f"<td>{_n(m.p10)} – {_n(m.p90)}</td><td><b>{_n(m.low)} – {_n(m.high)}</b></td></tr>"
                for m in family.months
            )
            head = (
                "<tr><th>Month</th><th>Same month last year</th><th>Forecast</th>"
                "<th>Model range (p10–p90)</th><th>What-if band</th></tr>"
            )
            state = "band applied" if any(active(f) for f in items) else "forecast unchanged"
        adjustment_cards = "".join(_adjustment_card(a, by_id) for a in changes)
        cards = "".join(_finding_card(f, refs) for f in items) or (
            '<p class="sub">No external driver changes this family\'s forecast this month.</p>'
        )
        sections.append(f"""
  <section class="family">
    <div class="family-head"><div><h3>{escape(family.name)}</h3>
      <div class="sub">{family.series_count} SKUs · {state}</div></div>
      {_sparkline(family)}</div>
    <table>{head}{rows}</table>
    {adjustment_cards}
    {cards}
  </section>""")
    quiet = "".join(f"<li><b>{escape(q.driver_id)}</b>: {escape(q.reason)}</li>" for q in run.quiet)
    unchanged = [d.driver_id for d in run.drivers if d.status == "unchanged"]
    if unchanged:
        quiet += (
            f"<li><b>{escape(', '.join(unchanged))}</b>: no new information since the last "
            "run; earlier findings carried forward at no cost.</li>"
        )
    gaps = "".join(f"<li>{escape(g)}</li>" for g in [*run.not_assessed, *run.gaps])
    failed = "".join(
        f"<li><b>{escape(c.label)}</b>: {escape(c.detail)}</li>" for c in result.failed
    ) + "".join(f"<li>{escape(item)}</li>" for item in run.not_assessed)
    banner = (
        f'<div class="banner"><b>Scenario data.</b> {escape(run.scenario)}. Signals in this '
        "report are illustrative, prepared for a demonstration, not live news.</div>"
        if run.scenario
        else ""
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Forecast reasoning · {escape(run.client_id)} · {run.as_of:%b %Y}</title><style>{CSS}</style></head>
<body><main>
  <h1>What changed that could affect the forecast</h1>
  <div class="sub">{escape(run.client_id)} · forecast run {run.forecast_run_id} · reviewed {run.as_of:%d %b %Y}
   · months {run.months[0]:%b %Y} – {run.months[-1]:%b %Y}</div>
  {banner}
  <div class="summary"><b>{escape(result.headline)}.</b>
   {escape(run.summary) if run.summary else ""}</div>
  {_adjuster_banner(run)}
  {f'<div class="banner"><b>Could not be checked</b><ul>{failed}</ul></div>' if failed else ""}
  <div class="cards">
    <div class="card"><b>{len(standing(run)) if adjusted_run(run) else "–"}</b>AI forecast changes</div>
    <div class="card"><b>{result.checked}</b>sources checked</div>
    <div class="card"><b>{counts.get("demand", 0)}</b>demand findings</div>
    <div class="card"><b>{result.new_factors}</b>new factors</div>
    <div class="card"><b>{counts.get("supply_risk", 0) + counts.get("cost", 0)}</b>supply / cost alerts</div>
  </div>
  <h2>By product family</h2>
  <p class="sub">{"The AI-adjusted forecast changes the model's numbers only where a checked outside finding gives a reason; the AI range is its plausible span. " if adjusted_run(run) else "The what-if band shows the forecast under the stated conditions. It is not a probability range. "}The model range (p10–p90) is the forecasting model's own uncertainty.</p>
  {"".join(sections)}
  {score_html(score, {f.family_id: f.name for f in run.families})}
  <h2>Checked, no change</h2><ul class="quiet">{quiet or "<li>–</li>"}</ul>
  <h2>Gaps and limits</h2><ul class="gaps">{gaps or "<li>None</li>"}</ul>
  <h2>Sources checked</h2><ul class="cites">{_sources(run) or "<li>–</li>"}</ul>
  <footer>Run {escape(run.reason_id)} · {escape(run.provider)} {escape(run.model or "")} ·
   prompt {escape(run.prompt_version)}{f" · cost {escape(cost_text)}" if show_cost else ""} · one AI call finds what changed,
   one sizes the adjusted forecast; Python checks every change against its checked findings.</footer>
</main></body></html>"""


def score_markdown(score: Score | None, names: dict[str, str]) -> list[str]:
    if score is None or not score.rows:
        return []
    better, worse, level = score.closer()
    lines = [
        "",
        "## Scored against actual sales",
        "",
        f"WAPE (lower is better): model {_pct_text(score.wape('model'))}, AI-adjusted "
        f"{_pct_text(score.wape('ai'))}, rule band middle {_pct_text(score.wape('rules'))}. "
        f"On the {len([r for r in score.rows if r.changed])} family-months the AI changed: "
        f"model {_pct_text(score.wape('model', True))}, AI {_pct_text(score.wape('ai', True))}; "
        f"AI closer in {better}, further in {worse}, level in {level}.",
        "",
        "| Family · month | Actual | Model | Rule band middle | AI-adjusted |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {names.get(r.family_id, r.family_id)} · {r.period:%b %Y} | {_n(r.actual)} | "
        f"{_n(r.model)} | {_n(r.rules)} | {_n(r.ai)} |"
        for r in score.rows
    ]
    lines += [f"- {w}" for w in score.warnings]
    return lines


def render_markdown(run: ReasonRun, score: Score | None = None, show_cost: bool = True) -> str:
    used = totals(run)
    result = outcome(run)
    lines = [
        f"# External factors · {run.client_id} · {run.as_of:%d %b %Y}",
        "",
        f"Forecast run {run.forecast_run_id} · run `{run.reason_id}`"
        + (
            f" · {used['calls']} AI calls · cost {'unknown' if used['cost'] is None else used['cost']}"
            if show_cost
            else ""
        ),
        "",
        f"**{result.headline}.**",
    ]
    if result.failed:
        lines += ["", "Could not be checked:"] + [f"- {c.label}: {c.detail}" for c in result.failed]
    if run.scenario:
        lines += ["", f"> Scenario data: {run.scenario}. Illustrative, not live news."]
    if run.summary:
        lines += ["", run.summary]
    with_adjuster = adjusted_run(run)
    if with_adjuster:
        base = sum(r.baseline for r in run.adjusted)
        after = sum(r.adjusted for r in run.adjusted)
        lines += [
            "",
            f"**AI-adjusted forecast: {_n(base)} → {_n(after)} units.** "
            + (run.adjuster_summary or "No finding gives a reason to change the forecast."),
        ]
    by_id = {f.finding_id: f for f in run.findings}
    for family in run.families:
        if with_adjuster:
            lines += [
                "",
                f"## {family.name} ({family.series_count} SKUs)",
                "",
                "| Month | Last year | Model forecast | AI-adjusted | Change | AI range |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            lines += [
                f"| {m.period:%b %Y} | {_n(m.last_year)} | {_n(m.baseline)} | "
                f"{_n(m.adjusted)} | {_change(m.baseline, m.adjusted)} | "
                f"{_n(m.adjusted_low)} – {_n(m.adjusted_high)} |"
                for m in family.months
            ]
        else:
            lines += [
                "",
                f"## {family.name} ({family.series_count} SKUs)",
                "",
                "| Month | Last year | Forecast | What-if band |",
                "|---|---:|---:|---:|",
            ]
            lines += [
                f"| {m.period:%b %Y} | {_n(m.last_year)} | {_n(m.baseline)} | "
                f"{_n(m.low)} – {_n(m.high)} |"
                for m in family.months
            ]
        for a in [a for a in run.adjustments if a.family_id == family.family_id]:
            who = ", ".join(a.customers) if a.customers else "whole family"
            based = ", ".join(
                f"{fid} {finding_title(by_id[fid])}" if fid in by_id else fid
                for fid in a.finding_ids
            )
            off = " (finding dismissed)" if "finding_dismissed" in a.flags else ""
            lines += [
                "",
                f"- **{a.adjustment_id} AI-adjusted {a.period:%b %Y}** · {who} · "
                f"{_n(a.baseline)} → {_n(a.adjusted)} ({a.change_pct:+g}%, range "
                f"{a.low_pct:+g}% to {a.high_pct:+g}%) · {BASIS_LABEL[a.basis]} · "
                f"{a.reasoning} (based on {based}){off}",
            ]
        for finding in [f for f in run.findings if f.family_id == family.family_id]:
            lines += [
                "",
                f"- **{finding.finding_id} {finding_title(finding)}** · "
                f"{CHANNEL_LABEL[finding.channel]} · {_pct(finding.low_pct, finding.high_pct)}"
                f" · {TIER_LABEL[finding.tier]} · {finding.reasoning} "
                f"(cites {', '.join(finding.citations) or 'none'})",
            ]
    lines += score_markdown(score, {f.family_id: f.name for f in run.families})
    lines += ["", "## Checked, no change", ""]
    lines += [f"- {q.driver_id}: {q.reason}" for q in run.quiet] or ["- none"]
    if run.not_assessed or run.gaps:
        lines += ["", "## Gaps", ""] + [f"- {g}" for g in [*run.not_assessed, *run.gaps]]
    lines += ["", "## Sources", ""]
    lines += [f"- {r.id}: {r.title} {r.url}".rstrip() for r in run.references]
    return "\n".join(lines) + "\n"
