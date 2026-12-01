"""What a review found, in the terms of its one question:

    What changed that could affect this company's forecast, and what evidence do we have?

Three answers that are never confused with each other:
  * changes found (each with its evidence);
  * nothing important changed, and every source was checked;
  * incomplete: a source failed, so "nothing changed" cannot be claimed for what it covers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from engine.reason.adjust import active
from engine.reason.causes import cause_key, region_words
from engine.reason.profile import CALENDAR_ID, SCAN_ID
from engine.reason.schemas import Finding, ReasonRun, Region, Signal
from engine.reason.signals import SETUP_KINDS

KIND_LABEL = {
    "news": "news",
    "weather": "weather outlook",
    "enso": "NOAA ENSO status",
    "calendar": "holiday calendar",
    "measured": "sales history",
    "indicator": "company indicator file",
}


def source_label(driver_id: str, signal: Signal) -> str:
    if driver_id == SCAN_ID:
        query = signal.data.get("query", "")
        return f"open news search '{query}'" if query else "open news search"
    if driver_id == CALENDAR_ID:
        holiday = signal.data.get("holiday")
        if signal.kind == "measured" and holiday:
            month = (signal.data.get("months") or [""])[0]
            return f"holiday dates: {holiday} ({signal.data.get('family_id')}, {month})"
        return "holiday dates check"
    name = driver_id.replace("_", " ")
    return f"{name}: {KIND_LABEL.get(signal.kind, signal.kind)}"


@dataclass(frozen=True)
class SourceCheck:
    driver_id: str
    label: str
    ok: bool
    detail: str
    kind: str = ""


def checks(run: ReasonRun) -> list[SourceCheck]:
    """One line per source queried in this review, failed or not."""
    return [
        SourceCheck(
            state.driver_id,
            source_label(state.driver_id, signal),
            signal.ok,
            (signal.error or "failed") if not signal.ok else signal.summary,
            signal.kind,
        )
        for state in run.drivers
        for signal in state.signals
    ]


def is_change(finding: Finding) -> bool:
    """A live signal: not dismissed, not already in the forecast, with a direction."""
    return (
        "dismissed" not in finding.flags
        and not finding.already_in_forecast
        and finding.direction != "none"
    )


def moves_forecast(finding: Finding) -> bool:
    """A signal that actually changes the demand range (a non-zero demand effect)."""
    return is_change(finding) and active(finding)


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


@dataclass
class Outcome:
    kind: str  # changes | signals | nothing | estimate
    complete: bool
    changes: int  # findings that move the demand range
    new_factors: int
    checked: int
    failed: list[SourceCheck] = field(default_factory=list)
    not_assessed: list[str] = field(default_factory=list)
    signals: int = 0  # cost, supply and direction-only findings: flagged, range unchanged

    @property
    def missing(self) -> int:
        return len(self.failed) + len(self.not_assessed)

    @property
    def failed_groups(self) -> list[tuple[str, list[str]]]:
        """Failures that share one reason (a rate-limited news provider) listed once."""
        groups: dict[str, list[str]] = {}
        for check in self.failed:
            label = check.label[:1].upper() + check.label[1:]
            groups.setdefault(check.detail, []).append(label)
        return list(groups.items())

    @property
    def headline(self) -> str:
        if self.kind == "estimate":
            return "Estimate only: nothing was assessed"
        incomplete = (
            ""
            if self.complete
            else f". Incomplete: {_n(self.missing, 'source')} could not be checked"
        )
        new = (
            f", including {_n(self.new_factors, 'new factor')} not on the watch list"
            if self.new_factors
            else ""
        )
        if self.kind == "changes":
            text = f"{_n(self.changes, 'change')} to the demand forecast"
            if self.signals:
                text += f", plus {_n(self.signals, 'signal')} to watch"
            return text + new + incomplete
        if self.kind == "signals":
            return (
                f"No change to the demand forecast; {_n(self.signals, 'signal')} to watch "
                "(cost, supply or direction only)" + new + incomplete
            )
        if self.complete:
            return f"Nothing important changed. {self.checked} sources checked"
        return (
            "No important change in the sources that worked, but "
            f"{_n(self.missing, 'source')} could not be checked"
        )


def outcome(run: ReasonRun, regions: list[Region] | None = None) -> Outcome:
    """What the review found, counted in causes (the rupee in four families is one).

    `regions` only matters for reviews saved before causes were recorded on findings.
    """
    found = checks(run)
    # Measurements blocked by the profile's own setup are listed under gaps, not as failures.
    failed = [c for c in found if not c.ok and c.kind not in SETUP_KINDS]
    known = region_words(regions or [])
    live = [f for f in run.findings if is_change(f)]
    changes = {cause_key(f, known) for f in live if moves_forecast(f)}
    signals = {cause_key(f, known) for f in live} - changes
    kind = "changes" if changes else ("signals" if live else "nothing")
    if run.status == "dry_run":
        kind = "estimate"
    return Outcome(
        kind=kind,
        complete=not failed and not run.not_assessed,
        changes=len(changes),
        new_factors=len({cause_key(f, known) for f in live if f.new_factor}),
        signals=len(signals),
        checked=sum(1 for c in found if c.ok),
        failed=failed,
        not_assessed=list(run.not_assessed),
    )


__all__ = ["Outcome", "SourceCheck", "checks", "is_change", "outcome", "source_label"]
