"""DataTales dataset loading and pair-generation helpers."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from .schemas import Example, RunConfig
from .utils import (
    dedupe_preserve_order,
    get_logger,
    normalize_date,
    parse_date,
    safe_number,
    slugify,
)


LOGGER = get_logger("dataset")
TABLE_COLUMNS = ["Date", "Product Name", "Symbol", "Open", "High", "Low", "Close", "Volume"]
SPAN_TO_DAYS = {"1day": 1, "1week": 7, "1month": 30, "1year": 365, "2year": 730}
REPORTS_DIR = Path("data/reports")
SPLIT_REF_FILE = Path("data/references/split_ref.csv")
REFERENCE_FILE = Path("data/references/financial_instrument_reference.json")
FUTURES_FILE = Path("data/references/futures_symbol.csv")
SOURCE_FILE = Path("data/source_data_long.csv")

MANUAL_SYMBOL_ALIASES: dict[str, list[str]] = {
    "^GSPC": ["SPX"],
    "^GSPE": ["SP500.10"],
    "^XAU": ["XAUUSD"],
    "^990100-USD-STRD": ["XWD"],
    "DX-Y.NYB": ["DXY00"],
    "SI-F": ["XAGUSD"],
    "CL=F": ["CL:NMX"],
    "BZ=F": ["BZ:NMX"],
    "NG=F": ["NG:NMX"],
    "EUR=X": ["EURUSD"],
    "GBP=X": ["GBPUSD"],
    "AUD=X": ["AUDUSD"],
    "JPY=X": ["USDJPY"],
}
FUTURES_RANKS = {1: "front month", 2: "second month", 3: "third month"}


@dataclass
class _ReconstructionContext:
    reference_by_market: dict[str, list[dict[str, Any]]]
    futures_by_base_symbol: dict[str, list[dict[str, Any]]]
    source_by_symbol: dict[str, list[dict[str, Any]]]
    normalized_source_symbols: dict[str, list[str]]


def load_examples(config: RunConfig) -> list[Example]:
    """Load canonical examples for a run from prepared pair files."""

    if config.dataset_root.lower() in {"toy", "__toy__"} or config.split == "toy":
        return load_toy_examples()

    prepared_examples = _load_prepared_examples(config)
    if prepared_examples is not None:
        LOGGER.info("Loaded %s prepared examples from %s.", len(prepared_examples), config.prepared_dataset_path)
        return prepared_examples

    raise ValueError(
        "prepared_dataset_path is required for normal runs. "
        "Generate pairs first with scripts/generate_datatales_pairs.py."
    )


def build_examples_from_datatales(config: RunConfig) -> list[Example]:
    """Build canonical examples directly from the cloned DataTales repo."""

    dataset_root = Path(config.dataset_root)
    _validate_dataset_root(dataset_root, config.report_filename)

    if config.historical_span not in SPAN_TO_DAYS:
        raise ValueError(
            f"Unsupported historical span: {config.historical_span}. "
            f"Expected one of {sorted(SPAN_TO_DAYS)}."
        )

    reports = _load_reports_for_split(dataset_root, config.split, config.report_filename)
    if not reports:
        raise ValueError(
            f"No base reports found for split '{config.split}' in {dataset_root / REPORTS_DIR / config.report_filename}."
        )

    processed_dataset_index = _load_processed_dataset_index(dataset_root, config.historical_span, config.split)
    reconstruction_context: _ReconstructionContext | None = None

    examples: list[Example] = []
    for report_row in reports:
        key = _report_key(report_row)
        table_rows: list[dict[str, Any]] = []
        source_path: str | None = None
        warnings: list[str] = []
        table_origin = "missing"

        if reconstruction_context is None:
            reconstruction_context = _build_reconstruction_context(dataset_root)
        table_rows, warnings = _reconstruct_table_rows(
            report_row=report_row,
            historical_span=config.historical_span,
            context=reconstruction_context,
        )
        if table_rows:
            source_path = str(dataset_root / SOURCE_FILE)
            table_origin = "reconstructed"

        if not table_rows:
            LOGGER.warning(
                "Skipping %s (%s | %s | %s): no usable table rows found.",
                report_row["source"],
                report_row["market"],
                report_row["date"],
                config.split,
            )
            continue

        metadata = {
            "market": report_row["market"],
            "source": report_row["source"],
            "date": normalize_date(report_row["date"]),
            "historical_span": config.historical_span,
            "table_origin": table_origin,
        }
        if warnings:
            metadata["table_warnings"] = warnings

        processed_entry = processed_dataset_index.get(key)
        if processed_entry is not None:
            raw_table_text = processed_entry.get("table_data")
            if raw_table_text:
                metadata["raw_table_text"] = raw_table_text
            prompt_bundle = processed_entry.get("prompts")
            if isinstance(prompt_bundle, dict) and prompt_bundle.get("formatted_prompt"):
                metadata["upstream_prompt"] = prompt_bundle["formatted_prompt"]

        examples.append(
            Example(
                example_id=_build_example_id(report_row["source"], report_row["market"], report_row["date"], config.split),
                split=config.split,
                metadata=metadata,
                table=table_rows,
                reference_report=report_row["passage"],
                source_path=source_path,
            )
        )
        if config.max_examples is not None and len(examples) >= config.max_examples:
            break

    if not examples:
        raise ValueError(
            "No usable examples were loaded. "
            "The loader reconstructs tables from the DataTales source files shipped in the clone."
        )

    LOGGER.info("Built %s examples for split '%s' from DataTales source files.", len(examples), config.split)
    return examples


def load_toy_examples() -> list[Example]:
    """Return a tiny built-in dataset for smoke tests."""

    return [
        Example(
            example_id="toy-equity-2023-04-13",
            split="toy",
            metadata={
                "market": "equity market",
                "source": "toy",
                "date": "2023-04-13",
                "historical_span": "1day",
                "table_origin": "toy",
            },
            table=[
                {
                    "Date": "2023-04-12",
                    "Product Name": "Amazon",
                    "Symbol": "AMZN",
                    "Open": 100.4,
                    "High": 100.51,
                    "Low": 97.71,
                    "Close": 97.83,
                    "Volume": 56735000,
                },
                {
                    "Date": "2023-04-13",
                    "Product Name": "Amazon",
                    "Symbol": "AMZN",
                    "Open": 98.95,
                    "High": 102.57,
                    "Low": 98.71,
                    "Close": 102.4,
                    "Volume": 67925100,
                },
                {
                    "Date": "2023-04-13",
                    "Product Name": "S&P 500",
                    "Symbol": "SPX",
                    "Open": 4130.62,
                    "High": 4168.47,
                    "Low": 4123.69,
                    "Close": 4146.22,
                    "Volume": 3200000000,
                },
            ],
            reference_report=(
                "U.S. equities pushed higher as Amazon rallied sharply and the S&P 500 "
                "closed in positive territory."
            ),
            source_path="toy://equity-market",
        ),
        Example(
            example_id="toy-gold-2023-04-13",
            split="toy",
            metadata={
                "market": "gold",
                "source": "toy",
                "date": "2023-04-13",
                "historical_span": "1day",
                "table_origin": "toy",
            },
            table=[
                {
                    "Date": "2023-04-12",
                    "Product Name": "Gold",
                    "Symbol": "XAUUSD",
                    "Open": 2004.8,
                    "High": 2018.6,
                    "Low": 1994.2,
                    "Close": 2006.5,
                    "Volume": None,
                },
                {
                    "Date": "2023-04-13",
                    "Product Name": "Gold",
                    "Symbol": "XAUUSD",
                    "Open": 2008.2,
                    "High": 2048.7,
                    "Low": 2002.4,
                    "Close": 2041.1,
                    "Volume": None,
                },
            ],
            reference_report="Gold prices climbed strongly, ending the session above $2,040 an ounce.",
            source_path="toy://gold",
        ),
    ]


def _validate_dataset_root(dataset_root: Path, report_filename: str) -> None:
    required_paths = [dataset_root / REPORTS_DIR / report_filename, dataset_root / SPLIT_REF_FILE]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"DataTales root is missing required files: {missing}. "
            f"Expected a clone under {dataset_root}."
        )


def _load_reports_for_split(dataset_root: Path, split: str, report_filename: str) -> list[dict[str, Any]]:
    reports = _read_rows(dataset_root / REPORTS_DIR / report_filename, delimiter="\t", encoding="utf-16")
    split_rows = _read_rows(dataset_root / SPLIT_REF_FILE, delimiter=",", encoding="utf-8")
    split_lookup = {_report_key(row): row["split"] for row in split_rows}

    filtered = [row for row in reports if split_lookup.get(_report_key(row)) == split]
    filtered.sort(key=lambda row: (normalize_date(row["date"]), row["source"], row["market"]))
    return filtered


def _load_prepared_examples(
    config: RunConfig,
) -> list[Example] | None:
    if not config.prepared_dataset_path:
        return None

    path = Path(config.prepared_dataset_path)
    if path.is_dir():
        report_stem = Path(config.report_filename).stem
        path = path / report_stem / config.historical_span / f"{config.split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {path}")

    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Prepared dataset JSON must contain a list: {path}")
        rows = payload
    else:
        raise ValueError(f"Unsupported prepared dataset format: {path}")

    examples = [Example(**row) for row in rows]
    if config.max_examples is not None:
        return examples[: config.max_examples]
    return examples


def _load_processed_dataset_index(
    dataset_root: Path, historical_span: str, split: str
) -> dict[tuple[str, str, str], dict[str, Any]]:
    candidates = [
        dataset_root / "data" / "processed_dataset" / historical_span / f"{split}.json",
        dataset_root / "data" / "processed_dataset" / f"{split}.json",
    ]
    for path in candidates:
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            LOGGER.warning("Skipping unexpected processed dataset payload at %s.", path)
            return {}
        index: dict[tuple[str, str, str], dict[str, Any]] = {}
        for row in payload:
            if not isinstance(row, dict):
                continue
            if {"source", "market", "date"} <= row.keys():
                index[(row["source"], row["market"], normalize_date(row["date"]))] = row
        LOGGER.info("Found optional processed dataset file: %s", path)
        return index
    return {}


def _build_reconstruction_context(dataset_root: Path) -> _ReconstructionContext:
    references = json.loads((dataset_root / REFERENCE_FILE).read_text(encoding="utf-8"))
    reference_by_market: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in references:
        reference_by_market[item["market"]].append(item)

    futures_rows = _read_rows(dataset_root / FUTURES_FILE, delimiter=",", encoding="utf-8")
    futures_by_base_symbol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    futures_rows_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in futures_rows:
        row["expiration_date"] = normalize_date(row["expiration_date"])
        futures_rows_by_name[row["name"]].append(row)
    for item in references:
        if item.get("data_source") == "cme" and item.get("symbol"):
            matched = futures_rows_by_name.get(item["name"], [])
            futures_by_base_symbol[item["symbol"]] = sorted(
                matched,
                key=lambda row: parse_date(row["expiration_date"]),
            )

    source_by_symbol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    normalized_source_symbols: dict[str, list[str]] = defaultdict(list)
    for row in _read_rows(dataset_root / SOURCE_FILE, delimiter=",", encoding="utf-8-sig"):
        symbol = (row.get("Symbol") or "").strip()
        if not symbol:
            continue
        normalized = _normalize_source_row(row)
        source_by_symbol[symbol].append(normalized)
        normalized_source_symbols[_normalize_symbol(symbol)].append(symbol)

    for symbol_rows in source_by_symbol.values():
        symbol_rows.sort(key=lambda row: row["Date"])

    return _ReconstructionContext(
        reference_by_market=dict(reference_by_market),
        futures_by_base_symbol=dict(futures_by_base_symbol),
        source_by_symbol=dict(source_by_symbol),
        normalized_source_symbols={key: dedupe_preserve_order(value) for key, value in normalized_source_symbols.items()},
    )


def _reconstruct_table_rows(
    report_row: dict[str, Any],
    historical_span: str,
    context: _ReconstructionContext,
) -> tuple[list[dict[str, Any]], list[str]]:
    report_date = parse_date(report_row["date"])
    start_date = report_date - timedelta(days=SPAN_TO_DAYS[historical_span])
    warnings: list[str] = []
    table_rows: list[dict[str, Any]] = []

    for item in context.reference_by_market.get(report_row["market"], []):
        item_rows: list[dict[str, Any]] = []
        item_warnings: list[str] = []
        if item.get("data_source") == "cme" and item.get("symbol"):
            item_rows, item_warnings = _extract_futures_rows(item, start_date, report_date, context)
        elif item.get("symbol"):
            item_rows, item_warnings = _extract_symbol_rows(item, start_date, report_date, context)
        else:
            item_warnings = [f"No fallback rows for {item['name']} because the source clone has no product-name index."]

        table_rows.extend(item_rows)
        warnings.extend(item_warnings)

    deduped_rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for row in sorted(table_rows, key=lambda item: (item["Product Name"], item["Date"], item["Symbol"])):
        key = (row["Date"], row["Product Name"], row["Symbol"])
        if key not in seen:
            seen.add(key)
            deduped_rows.append(row)
    return deduped_rows, dedupe_preserve_order(warnings)


def _extract_symbol_rows(
    item: dict[str, Any],
    start_date,
    end_date,
    context: _ReconstructionContext,
) -> tuple[list[dict[str, Any]], list[str]]:
    candidates = _resolve_symbol_candidates(item["symbol"], context)
    warnings: list[str] = []
    for candidate in candidates:
        source_rows = context.source_by_symbol.get(candidate, [])
        selected_rows = _filter_rows_by_date(source_rows, start_date, end_date)
        if selected_rows:
            return [
                {
                    **row,
                    "Product Name": item["name"],
                    "Symbol": candidate,
                }
                for row in selected_rows
            ], warnings
    if not candidates:
        warnings.append(f"Could not map source symbol for {item['name']} ({item['symbol']}).")
    else:
        warnings.append(
            f"No rows found for {item['name']} ({item['symbol']}) between {start_date.isoformat()} and {end_date.isoformat()}."
        )
    return [], warnings


def _extract_futures_rows(
    item: dict[str, Any],
    start_date,
    end_date,
    context: _ReconstructionContext,
) -> tuple[list[dict[str, Any]], list[str]]:
    contracts = context.futures_by_base_symbol.get(item["symbol"], [])
    active_contracts = [row for row in contracts if parse_date(row["expiration_date"]) > end_date][:3]
    warnings: list[str] = []
    rows: list[dict[str, Any]] = []
    if not active_contracts:
        return [], [f"No active futures contracts found for {item['name']} on {end_date.isoformat()}."]

    for rank, contract in enumerate(active_contracts, start=1):
        source_symbol = _resolve_contract_symbol(contract["symbol"], contract["expiration_date"], context)
        if source_symbol is None:
            warnings.append(f"Could not map futures contract {contract['symbol']} for {item['name']}.")
            continue

        selected_rows = _filter_rows_by_date(context.source_by_symbol[source_symbol], start_date, end_date)
        if not selected_rows:
            warnings.append(f"No rows found for futures contract {source_symbol} in the requested window.")
            continue

        product_name = (
            f"{item['name']} ({FUTURES_RANKS.get(rank, f'month {rank}')}) "
            f"({parse_date(contract['expiration_date']).strftime('%B')})"
        )
        rows.extend(
            [
                {
                    **row,
                    "Product Name": product_name,
                    "Symbol": source_symbol,
                }
                for row in selected_rows
            ]
        )

    return rows, warnings


def _resolve_symbol_candidates(item_symbol: str, context: _ReconstructionContext) -> list[str]:
    candidates = list(MANUAL_SYMBOL_ALIASES.get(item_symbol, []))
    if item_symbol in context.source_by_symbol:
        candidates.append(item_symbol)
    candidates.extend(context.normalized_source_symbols.get(_normalize_symbol(item_symbol), []))
    return [candidate for candidate in dedupe_preserve_order(candidates) if candidate in context.source_by_symbol]


def _resolve_contract_symbol(
    contract_symbol: str,
    expiration_date: str,
    context: _ReconstructionContext,
) -> str | None:
    expiration_year = parse_date(expiration_date).year % 100
    suffix = f"{expiration_year:02d}"
    candidates = [contract_symbol, f"{contract_symbol[:-1]}{suffix}"]
    if contract_symbol.startswith("GDK"):
        candidates.append(f"{contract_symbol[1:-1]}{suffix}")
    for candidate in dedupe_preserve_order(candidates):
        if candidate in context.source_by_symbol:
            return candidate
    return None


def _filter_rows_by_date(
    rows: list[dict[str, Any]],
    start_date,
    end_date,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for row in rows:
        row_date = parse_date(row["Date"])
        if start_date <= row_date <= end_date:
            selected.append(dict(row))
    return selected


def _normalize_source_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "Date": normalize_date(row.get("Date")),
        "Product Name": "",
        "Symbol": (row.get("Symbol") or "").strip(),
        "Open": safe_number(row.get("Open")),
        "High": safe_number(row.get("High")),
        "Low": safe_number(row.get("Low")),
        "Close": safe_number(row.get("Close")),
        "Volume": safe_number(row.get("Volume")),
    }


def _read_rows(path: Path, delimiter: str, encoding: str) -> list[dict[str, Any]]:
    with path.open("r", encoding=encoding, newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def _normalize_symbol(symbol: str) -> str:
    return "".join(character for character in symbol.upper() if character.isalnum())


def _build_example_id(source: str, market: str, report_date: str, split: str) -> str:
    return f"{split}:{slugify(source)}:{slugify(market)}:{normalize_date(report_date)}"


def _report_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return row["source"], row["market"], normalize_date(row["date"])
