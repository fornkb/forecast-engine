"""Which cause a finding belongs to: one driver, one holiday or one new factor.

The model writes one finding per cause x family. People count and read causes: the
weaker rupee is one signal even when it touches four families, and regional copies of
one driver (the same crop weather in three states) are one cause. Python decides this
from the driver ids and the profile's regions; the model is never asked.
"""

from __future__ import annotations

import re

from engine.reason.profile import CALENDAR_ID
from engine.reason.schemas import Finding, Region


def words(text: str) -> list[str]:
    return [word for word in re.split(r"[^a-z0-9]+", text.lower()) if word]


def region_words(regions: list[Region]) -> dict[str, set[str]]:
    """Region name -> the words its id and name use ("Delhi NCR" -> delhi, ncr)."""
    return {region.name: set(words(region.id)) | set(words(region.name)) for region in regions}


def holiday_names(finding: Finding) -> list[str]:
    """Holidays a holiday-dates finding measured (its basis "measured:palm:Holi:2027-03|...")."""
    return sorted(
        {
            part.split(":")[1]
            for part in finding.basis.removeprefix("measured:").split("|")
            if part.count(":") >= 2
        }
    )


def cause_of(finding: Finding, regions: dict[str, set[str]] | None = None) -> tuple[str, str]:
    """(cause key, region of this copy) for one finding."""
    if finding.new_factor:
        return "new-" + "-".join(words(finding.new_factor)), ""
    if finding.driver_id == CALENDAR_ID:
        names = holiday_names(finding)
        return "-".join(["holiday-dates", *words(" ".join(names))]), ""
    own = words(finding.driver_id)
    regions = regions or {}
    known = set().union(*regions.values()) if regions else set()
    stem = [word for word in own if word not in known]
    removed = set(own) - set(stem)
    if not stem or not removed:
        return "-".join(own), ""
    # The region this copy covers: the one whose name it uses most fully.
    best = max(regions, key=lambda name: len(regions[name] & removed) / len(regions[name]))
    return "-".join(stem), (best if regions[best] & removed else "")


def cause_key(finding: Finding, regions: dict[str, set[str]] | None = None) -> str:
    """The stored cause, or one worked out now (older reviews were saved without it)."""
    return finding.cause or cause_of(finding, regions)[0]


def tag(findings: list[Finding], regions: list[Region]) -> list[Finding]:
    """Record each finding's cause and region, so every page counts causes the same way."""
    known = region_words(regions)
    tagged = []
    for finding in findings:
        key, region = cause_of(finding, known)
        tagged.append(finding.model_copy(update={"cause": key, "cause_region": region}))
    return tagged
