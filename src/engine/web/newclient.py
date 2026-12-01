"""Add a client company from the web app: its config, its sales file and its login.

The sales file is checked and put into the engine's standard columns before anything is
written, so a bad file never leaves a half-made client behind. Loading it and making the
first forecast run afterwards as a background job (the same `engine ingest` and
`engine forecast` commands as in a terminal).
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import yaml

from engine.config.schema import ClientProfile

REQUIRED = ("customer", "item_code", "item_group", "period", "quantity")
OPTIONAL = ("description", "uom")
COLUMNS_HELP = [
    "customer",
    "item_code",
    "item_group",
    "period (month, e.g. 2024-01)",
    "quantity",
    "description (optional)",
    "uom (optional)",
]
CURRENCIES = ["INR", "USD", "EUR", "GBP", "AED", "SGD", "JPY"]
MIN_MONTHS = 12
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
CANONICAL = (
    "series_id",
    "customer",
    "item_code",
    "description",
    "item_group",
    "period",
    "quantity",
    "uom",
    "source_sheet",
)
SAMPLE_CSV = (
    "customer,item_code,description,item_group,period,quantity,uom\n"
    "ACME TRADERS,SKU-001,Product one 1 L,GROUP_A,2024-01,120,CTN\n"
    "ACME TRADERS,SKU-001,Product one 1 L,GROUP_A,2024-02,135,CTN\n"
    "CITY MART,SKU-002,Product two 5 L,GROUP_B,2024-01,40,CTN\n"
)


class SetupError(ValueError):
    """Something the person adding the client can fix; the message says what."""


@dataclass
class NewClient:
    client_id: str
    name: str
    config_path: Path
    sales_path: Path
    rows: int
    months: int
    series: int


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def read_sales(data: bytes) -> pl.DataFrame:
    """The upload in the engine's standard columns, or a SetupError saying what is wrong."""
    if not data.strip():
        raise SetupError("The sales file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise SetupError("The sales file is larger than 50 MB.")
    try:
        raw = pl.read_csv(io.BytesIO(data), infer_schema_length=10000)
    except Exception as exc:  # polars raises several kinds for a broken file
        raise SetupError(f"Could not read the sales file as CSV: {exc}") from exc
    raw = raw.rename({c: c.strip().lower().replace(" ", "_") for c in raw.columns})
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise SetupError(
            f"The sales file is missing column(s): {', '.join(missing)}. "
            f"Found: {', '.join(raw.columns)}."
        )
    text = pl.col("period").cast(pl.Utf8).str.strip_chars().str.slice(0, 7)
    frame = raw.with_columns(
        *(pl.col(c).cast(pl.Utf8).str.strip_chars() for c in ("customer", "item_code")),
        pl.col("item_group").cast(pl.Utf8).str.strip_chars(),
        (text + "-01").str.to_date("%Y-%m-%d", strict=False).alias("period"),
        pl.col("quantity").cast(pl.Float64, strict=False),
    )
    bad_period = frame.filter(pl.col("period").is_null()).height
    if bad_period:
        raise SetupError(
            f"{bad_period} row(s) have a period that is not a month (use 2024-01 or 2024-01-01)."
        )
    bad_quantity = frame.filter(pl.col("quantity").is_null()).height
    if bad_quantity:
        raise SetupError(f"{bad_quantity} row(s) have a quantity that is not a number.")
    if frame.filter(pl.col("customer").is_null() | pl.col("item_code").is_null()).height:
        raise SetupError("Every row needs a customer and an item_code.")
    months = frame["period"].n_unique()
    if months < MIN_MONTHS:
        raise SetupError(
            f"The sales file covers {months} month(s); at least {MIN_MONTHS} are needed for a "
            "forecast (three years or more give much better results)."
        )
    for column, default in (("description", pl.col("item_code")), ("uom", pl.lit("units"))):
        if column not in frame.columns:
            frame = frame.with_columns(default.alias(column))
        frame = frame.with_columns(pl.col(column).cast(pl.Utf8).fill_null(default))
    frame = frame.with_columns(
        (pl.col("customer") + "|" + pl.col("item_code")).alias("series_id"),
        pl.col("item_group").fill_null("OTHER"),
        pl.lit("upload").alias("source_sheet"),
    )
    # One row per series and month: an export with several lines per month is summed.
    keys = ["series_id", "period"]
    first = [c for c in CANONICAL if c not in (*keys, "quantity")]
    return (
        frame.group_by(keys)
        .agg(pl.col("quantity").sum(), *(pl.col(c).first() for c in first))
        .select(CANONICAL)
        .sort(keys)
    )


def client_config(client_id: str, name: str, currency: str) -> dict:
    """A new client's settings: standard sales columns, monthly forecasts, AI review on."""
    return {
        "client_id": client_id,
        "display_name": name,
        "currency": currency,
        "source": {
            "reader": "csv_panel",
            "sheet": None,
            "column_map": {**{c: c for c in CANONICAL}, "ground_truth_pattern": None},
        },
        "calendar": {"granularity": "monthly", "fiscal_year_start_month": 4},
        "hierarchy": {"series_key": ["customer", "item_code"], "grouping_keys": ["item_group"]},
        "evaluation": {"horizon": 6, "origins": 3, "origin_step": 1, "min_train_periods": 24},
        "models": {
            "enabled": ["seasonal_naive", "naive", "auto_ets", "lightgbm_global"],
            "baseline": "seasonal_naive",
            "static_features": ["customer", "item_group"],
        },
        "probabilistic": {"enabled": True, "levels": [0.1, 0.5, 0.9]},
        "reasoning": {
            "enabled": True,
            "timezone": "Asia/Kolkata",
            "llm": {
                "provider": "openai",
                "model": "gpt-6.1-terra",
                "effort": "high",
                "triage_model": "gpt-6-luna",
                "triage_effort": "low",
                "max_output_tokens": 16000,
                "timeout_seconds": 300,
                "rates": {
                    "gpt-6.1-terra": {
                        "input_per_m": 1.0,
                        "output_per_m": 5.0,
                        "cached_input_per_m": 0.05,
                    },
                    "gpt-6-luna": {"input_per_m": 0.1, "output_per_m": 0.5},
                },
            },
            "budget": {"max_calls_per_run": 4, "max_input_tokens": 20000},
            "sources": {
                "news": {
                    "provider": "google",
                    "edition": "IN:en",
                    "lookback_days": 30,
                    "max_articles_per_driver": 6,
                },
                "weather": {"access": "noncommercial"},
                "enso": True,
            },
        },
    }


def create(
    config_dir: Path,
    store_dir: Path,
    existing: list[str],
    *,
    name: str,
    client_id: str,
    currency: str,
    data: bytes,
    about: str = "",
) -> NewClient:
    """Check everything, then write the client's config and its sales file.

    `store_dir` is the client's own data folder (where its store lives). Nothing is written
    when a check fails.
    """
    name = " ".join(name.split())[:120]
    if not name:
        raise SetupError("Give the company a name.")
    client_id = slug(client_id or name)
    if len(client_id) < 2:
        raise SetupError("The client id needs at least two letters or digits.")
    if client_id in existing:
        raise SetupError(f"A client with the id {client_id!r} already exists.")
    if currency not in CURRENCIES:
        raise SetupError(f"Unknown currency {currency!r}.")
    sales = read_sales(data)
    config = client_config(client_id, name, currency)
    ClientProfile.model_validate(config)  # fail here, not after writing

    store_dir.mkdir(parents=True, exist_ok=True)
    sales_path = store_dir / "sales.csv"
    sales.write_csv(sales_path)
    if about.strip():
        (store_dir / "about.txt").write_text(about.strip()[:4000], encoding="utf-8")
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / f"{client_id}.yaml"
    header = f"# {name}: added from the web app. Sales file: {sales_path.as_posix()}\n"
    config_path.write_text(
        header + yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return NewClient(
        client_id=client_id,
        name=name,
        config_path=config_path,
        sales_path=sales_path,
        rows=sales.height,
        months=sales["period"].n_unique(),
        series=sales["series_id"].n_unique(),
    )


def about_text(store_dir: Path) -> str:
    path = store_dir / "about.txt"
    return path.read_text(encoding="utf-8") if path.exists() else ""


__all__ = [
    "COLUMNS_HELP",
    "CURRENCIES",
    "SAMPLE_CSV",
    "NewClient",
    "SetupError",
    "about_text",
    "client_config",
    "create",
    "read_sales",
    "slug",
]
