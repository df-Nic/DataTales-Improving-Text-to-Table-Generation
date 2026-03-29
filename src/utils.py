"""Shared helpers for file IO, dates, logging, and serialization."""

from __future__ import annotations

import json
import logging
import random
import re
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import yaml


LOGGER_NAME = "cs4248_baseline"


def setup_logging(level: str = "INFO") -> None:
    """Initialize process-wide logging."""

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a namespaced logger."""

    full_name = LOGGER_NAME if not name else f"{LOGGER_NAME}.{name}"
    return logging.getLogger(full_name)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""

    output = Path(path)
    output.mkdir(parents=True, exist_ok=True)
    return output


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""

    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in YAML config: {path}")
    return data


def read_json(path: str | Path) -> Any:
    """Read JSON from disk."""

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> None:
    """Write JSON to disk with stable formatting."""

    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    """Append one JSON record to a JSONL file."""

    target = Path(path)
    ensure_dir(target.parent)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read JSON records from a JSONL file."""

    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def parse_date(value: Any) -> date:
    """Parse several date formats used in DataTales assets."""

    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if value is None:
        raise ValueError("Cannot parse empty date value.")

    text = str(value).strip()
    formats = (
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
        "%m/%d/%Y",
        "%m/%d/%Y %H:%M",
        "%m/%d/%y",
    )
    for date_format in formats:
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            continue
    raise ValueError(f"Unsupported date format: {value!r}")


def normalize_date(value: Any) -> str:
    """Convert a date-like value to ISO format."""

    return parse_date(value).isoformat()


def safe_float(value: Any) -> float | None:
    """Parse a possibly-empty numeric value into a float."""

    if value in (None, ""):
        return None
    text = str(value).strip().replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def safe_number(value: Any) -> int | float | None:
    """Parse a numeric value while preserving integers when possible."""

    parsed = safe_float(value)
    if parsed is None:
        return None
    if float(parsed).is_integer():
        return int(parsed)
    return parsed


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace."""

    return re.sub(r"\s+", " ", text).strip()


def slugify(text: str) -> str:
    """Convert text to a filesystem-safe ASCII slug."""

    slug = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return slug or "item"


def seed_everything(seed: int) -> None:
    """Seed Python's standard random module."""

    random.seed(seed)


def current_timestamp() -> str:
    """Return an ISO timestamp in the local timezone."""

    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def get_git_commit_hash(cwd: str | Path) -> str | None:
    """Return the current git commit hash if available."""

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(cwd),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def average(values: list[float | None]) -> float | None:
    """Average a list while ignoring missing values."""

    filtered = [value for value in values if value is not None]
    if not filtered:
        return None
    return sum(filtered) / len(filtered)


def word_count(text: str) -> int:
    """Return a simple whitespace word count."""

    return len(normalize_whitespace(text).split()) if text.strip() else 0


def approx_token_count(text: str) -> int:
    """Return a rough token estimate using regex segmentation."""

    return len(re.findall(r"\w+|[^\w\s]", text))


def dedupe_preserve_order(items: list[str]) -> list[str]:
    """Remove duplicates while preserving order."""

    seen: set[str] = set()
    deduped: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped


def to_datetime_str(date_str: str) -> str:
    """
    Convert 'YYYY-MM-DD' to 'YYYY-MM-DDTHH:MM:SS'.
    """
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S")