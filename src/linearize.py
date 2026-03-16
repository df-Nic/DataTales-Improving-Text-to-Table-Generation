"""Table linearization helpers."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

from .schemas import Example


def raw_linearize(example: Example) -> str:
    """Render every raw table row with explicit fields."""

    header = [
        f"Market: {example.metadata.get('market', 'unknown')}",
        f"Source: {example.metadata.get('source', 'unknown')}",
        f"Report date: {example.metadata.get('date', 'unknown')}",
        f"Historical span: {example.metadata.get('historical_span', 'unknown')}",
        "Columns: Date | Product Name | Symbol | Open | High | Low | Close | Volume",
        "Rows:",
    ]
    row_lines = []
    for index, row in enumerate(example.table, start=1):
        row_lines.append(
            f"{index}. Date={row.get('Date')}; "
            f"Product Name={row.get('Product Name')}; "
            f"Symbol={row.get('Symbol')}; "
            f"Open={_format_value(row.get('Open'))}; "
            f"High={_format_value(row.get('High'))}; "
            f"Low={_format_value(row.get('Low'))}; "
            f"Close={_format_value(row.get('Close'))}; "
            f"Volume={_format_value(row.get('Volume'))}"
        )
    return "\n".join(header + row_lines)


def template_linearize(example: Example) -> str:
    """Render the table grouped by product name with a lighter template."""

    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in example.table:
        key = row.get("Product Name") or row.get("Symbol") or "Unknown"
        grouped_rows[key].append(row)

    lines = [
        f"Market: {example.metadata.get('market', 'unknown')}",
        f"Report date: {example.metadata.get('date', 'unknown')}",
        "Instruments:",
    ]
    for product_name in sorted(grouped_rows):
        rows = sorted(grouped_rows[product_name], key=lambda item: (item.get("Date"), item.get("Symbol")))
        first_row = rows[0]
        last_row = rows[-1]
        change = _compute_close_change(first_row, last_row)
        lines.append(
            f"- {product_name} ({last_row.get('Symbol') or 'n/a'}): "
            f"{len(rows)} rows from {first_row.get('Date')} to {last_row.get('Date')}; "
            f"latest close={_format_value(last_row.get('Close'))}; "
            f"change={change}"
        )
        for row in rows:
            lines.append(
                "  "
                + f"{row.get('Date')}: open={_format_value(row.get('Open'))}, "
                + f"high={_format_value(row.get('High'))}, "
                + f"low={_format_value(row.get('Low'))}, "
                + f"close={_format_value(row.get('Close'))}, "
                + f"volume={_format_value(row.get('Volume'))}"
            )
    return "\n".join(lines)


LINEARIZERS: dict[str, Callable[[Example], str]] = {
    "raw": raw_linearize,
    "template": template_linearize,
}


def get_linearizer(name: str) -> Callable[[Example], str]:
    """Return a named linearizer."""

    if name not in LINEARIZERS:
        raise KeyError(f"Unknown linearizer '{name}'. Available: {sorted(LINEARIZERS)}")
    return LINEARIZERS[name]


def _compute_close_change(first_row: dict[str, Any], last_row: dict[str, Any]) -> str:
    start = _to_float(first_row.get("Close"))
    end = _to_float(last_row.get("Close"))
    if start is None or end is None:
        return "n/a"
    delta = end - start
    if start == 0:
        return f"{delta:.2f}"
    pct = (delta / start) * 100
    return f"{delta:.2f} ({pct:.2f}%)"


def _format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
