from __future__ import annotations

import csv
import json
from pathlib import Path


def create_sample_datatales_root(root: Path) -> Path:
    data_dir = root / "data"
    reports_dir = data_dir / "reports"
    references_dir = data_dir / "references"
    reports_dir.mkdir(parents=True, exist_ok=True)
    references_dir.mkdir(parents=True, exist_ok=True)

    reports_path = reports_dir / "reports.tsv"
    reports_rows = [
        {
            "source": "ExampleSource",
            "market": "gold",
            "date": "2021-06-24",
            "passage": "Gold slipped while the dollar index was little changed.",
        },
        {
            "source": "ExampleSource",
            "market": "gold",
            "date": "2021-06-25",
            "passage": "Gold rebounded the next day.",
        },
    ]
    with reports_path.open("w", encoding="utf-16", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "market", "date", "passage"], delimiter="\t")
        writer.writeheader()
        writer.writerows(reports_rows)

    split_ref_path = references_dir / "split_ref.csv"
    with split_ref_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "market", "date", "split"])
        writer.writeheader()
        writer.writerows(
            [
                {"source": "ExampleSource", "market": "gold", "date": "2021-06-24", "split": "validate"},
                {"source": "ExampleSource", "market": "gold", "date": "2021-06-25", "split": "train"},
            ]
        )

    reference_payload = [
        {"market": "gold", "name": "Gold", "symbol": "^XAU", "data_source": "yahoo"},
        {"market": "gold", "name": "Dollar Index", "symbol": "DX-Y.NYB", "data_source": "yahoo"},
    ]
    (references_dir / "financial_instrument_reference.json").write_text(
        json.dumps(reference_payload),
        encoding="utf-8",
    )

    with (references_dir / "futures_symbol.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["name", "symbol", "expiration_date"])
        writer.writeheader()

    source_rows = [
        {
            "Date": "2021-06-23",
            "Symbol": "XAUUSD",
            "Open": "1779.20",
            "High": "1780.30",
            "Low": "1770.10",
            "Close": "1778.16",
            "Volume": "6165",
        },
        {
            "Date": "2021-06-24",
            "Symbol": "XAUUSD",
            "Open": "1778.18",
            "High": "1787.30",
            "Low": "1773.39",
            "Close": "1774.63",
            "Volume": "6062",
        },
        {
            "Date": "2021-06-23",
            "Symbol": "DXY00",
            "Open": "91.700",
            "High": "91.900",
            "Low": "91.620",
            "Close": "91.802",
            "Volume": "0",
        },
        {
            "Date": "2021-06-24",
            "Symbol": "DXY00",
            "Open": "91.750",
            "High": "91.900",
            "Low": "91.700",
            "Close": "91.814",
            "Volume": "0",
        },
    ]
    with (data_dir / "source_data_long.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"])
        writer.writeheader()
        writer.writerows(source_rows)

    bogus_table_dir = data_dir / "table_data" / "report_table_data" / "1day" / "validate" / "gold-ExampleSource"
    bogus_table_dir.mkdir(parents=True, exist_ok=True)
    with (bogus_table_dir / "2021-06-24.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Date", "Product Name", "Symbol", "Open", "High", "Low", "Close", "Volume"])
        writer.writeheader()
        writer.writerow(
            {
                "Date": "2021-06-24",
                "Product Name": "Bogus",
                "Symbol": "BAD",
                "Open": "1",
                "High": "1",
                "Low": "1",
                "Close": "1",
                "Volume": "1",
            }
        )

    return root

