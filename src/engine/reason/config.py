"""The optional `reasoning:` section of a client profile.

Everything a company customizes lives here or in its company profile
(config/profiles/<client_id>.yaml): which model provider and model to use, how
many calls a run may make, and which public sources to read. No code changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, StringConstraints, field_validator

from engine.config.base import StrictModel

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]

Provider = Literal["openai", "anthropic", "gemini", "replay"]
# One shared scale; each adapter maps it to what its provider accepts.
Effort = Literal["minimal", "low", "medium", "high", "xhigh", "max"]

DEFAULT_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


class ModelRates(StrictModel):
    """Price per million tokens, used only to report cost. Unknown rates mean unknown cost."""

    input_per_m: float = Field(ge=0)
    output_per_m: float = Field(ge=0)
    cached_input_per_m: float | None = Field(default=None, ge=0)
    currency: str = "USD"


class LLMConfig(StrictModel):
    """Which model answers. `model` and `triage_model` are whatever the provider calls them."""

    provider: Provider = "openai"
    model: Text | None = None
    # A smaller, cheaper model for article triage. Defaults to `model`.
    triage_model: Text | None = None
    api_key_env: EnvName | None = None
    effort: Effort | None = None
    # Effort for the triage model. Defaults to `effort`.
    triage_effort: Effort | None = None
    max_output_tokens: int = Field(default=8000, ge=256, le=64000)
    timeout_seconds: float = Field(default=180, gt=0, le=900)
    max_retries: int = Field(default=2, ge=0, le=5)
    # Price table keyed by model id, e.g. {"gpt-6.2-sol": {input_per_m: 2, output_per_m: 10}}.
    rates: dict[str, ModelRates] = Field(default_factory=dict)
    # Recorded responses for `--llm record|replay` (relative to the client profile folder).
    recordings_dir: Path | None = None

    @property
    def key_env(self) -> str | None:
        return self.api_key_env or DEFAULT_KEY_ENV.get(self.provider)


class BudgetConfig(StrictModel):
    """Hard limits that keep a monthly run cheap and predictable."""

    # Typical run: triage (only with many headlines) + review + adjuster.
    max_calls_per_run: int = Field(default=4, ge=0, le=10)
    # Estimated input tokens per call; bigger packets are trimmed or split.
    max_input_tokens: int = Field(default=20000, ge=2000, le=200000)
    # An AI "judgment" estimate can never move the forecast more than this (percent).
    max_judgment_pct: float = Field(default=10.0, gt=0, le=50)
    # Same, for a new factor found in the open news scan (no watched driver vouches for it).
    max_new_factor_pct: float = Field(default=5.0, ge=0, le=50)
    # Triage runs only when more articles than this survive the free filters.
    triage_threshold: int = Field(default=12, ge=0, le=200)
    # Articles sent to the reasoning call after triage.
    max_articles: int = Field(default=24, ge=1, le=100)


class AdjusterConfig(StrictModel):
    """The second model call: turns the checked findings into an adjusted demand forecast.

    The model sizes every change itself (from measured reactions, quoted sources or its own
    knowledge, labelled as such); Python only checks honesty: each change rests on a checked
    finding for that family and month, goes in that finding's direction, stays within
    `max_change_pct`, names real customers, and never makes a row negative.
    """

    enabled: bool = True
    model: Text | None = None  # defaults to reasoning.llm.model
    effort: Effort | None = None  # defaults to reasoning.llm.effort
    max_change_pct: float = Field(default=50.0, gt=0, le=200)
    history_months: int = Field(default=24, ge=6, le=60)
    max_customers: int = Field(default=8, ge=0, le=30)  # largest customers listed per family


class NewsSource(StrictModel):
    # gdelt: free, no key, but often refuses busy networks (HTTP 429).
    # google: Google News RSS search, no key, headlines + publisher + date. Meant for
    #   evaluation and demos; use a licensed provider (e.g. brave) in production.
    # brave: Brave Search API, paid key, with snippets.
    provider: Literal["gdelt", "google", "brave", "none"] = "gdelt"
    lookback_days: int = Field(default=30, ge=1, le=90)
    max_articles_per_driver: int = Field(default=8, ge=1, le=25)
    # GDELT `sourcecountry:` filter (e.g. "india") and language; Brave ignores these.
    source_country: str | None = None
    # Google News edition, e.g. "IN:en". Empty = the driver's country, in English.
    edition: str | None = None
    language: str | None = "english"
    api_key_env: EnvName = "BRAVE_SEARCH_API_KEY"
    timeout_seconds: float = Field(default=20, gt=0, le=60)
    # Read the body of the articles kept for the review (publisher links only; Google News
    # links cannot be read). Off by default: a publisher's terms apply to its pages.
    read_articles: bool = False
    max_read_articles: int = Field(default=12, ge=1, le=40)
    # Headlines that describe a listing or report page, not news (market-size reports,
    # price-data portals). Dropped before triage. Case-insensitive regular expressions.
    skip_titles: list[str] = Field(
        default_factory=lambda: [
            r"\bmarket (size|share|outlook|overview|report|analysis|forecast|statistics|trends?)\b",
            r"\b(industry|market|growth) report\b",
            r"\[20\d\d\]",
            r"\bprice trends?\b.*\|",
            r"\bexport data\b",
            r"\bcagr\b",
        ]
    )


class WeatherSource(StrictModel):
    enabled: bool = True
    # Open-Meteo is free for non-commercial use; company deployments need the commercial key.
    access: Literal["commercial", "noncommercial"] = "noncommercial"
    api_key_env: EnvName = "OPEN_METEO_API_KEY"
    normal_years: int = Field(default=10, ge=3, le=30)
    timeout_seconds: float = Field(default=30, gt=0, le=120)
    # A review dated in the past has no saved seasonal outlook. "none" leaves it out;
    # "observed" uses the weather that actually happened instead: a best-case test that
    # shows what a perfect outlook would have been worth, always labelled as such.
    past_outlook: Literal["none", "observed"] = "none"


class SourcesConfig(StrictModel):
    news: NewsSource = Field(default_factory=NewsSource)
    weather: WeatherSource = Field(default_factory=WeatherSource)
    enso: bool = True
    # Broad news searches each review (the profile's scan topics) to catch what no driver covers.
    scan: bool = True
    # Test every public holiday of the company's country against its own sales each review
    # (offline, no AI); report holidays with a measurable effect that move between months.
    calendar: bool = True
    # A JSON file of prepared signals. When set, it replaces live sources (demos and tests).
    scenario_pack: Path | None = None
    cache_hours: int = Field(default=12, ge=0, le=720)


class ReasoningConfig(StrictModel):
    enabled: bool = Field(default=False, strict=True)
    timezone: Text = "UTC"
    # Defaults to config/profiles/<client_id>.yaml.
    profile: Path | None = None
    llm: LLMConfig = Field(default_factory=LLMConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    adjuster: AdjusterConfig = Field(default_factory=AdjusterConfig)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    # How many months of the saved forecast each review checks, from the first: 1 = next
    # month, 3 = next quarter. Empty = every month the forecast covers.
    review_months: int | None = Field(default=None, ge=1, le=24)

    @field_validator("timezone")
    @classmethod
    def iana_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("timezone must be an IANA zone such as Asia/Kolkata") from exc
        return value
