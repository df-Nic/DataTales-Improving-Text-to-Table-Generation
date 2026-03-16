from __future__ import annotations

import unittest

from src.linearize import raw_linearize, template_linearize
from src.schemas import Example


class LinearizeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.example = Example(
            example_id="ex-1",
            split="validate",
            metadata={"market": "gold", "source": "example", "date": "2021-06-24", "historical_span": "1day"},
            table=[
                {
                    "Date": "2021-06-23",
                    "Product Name": "Gold",
                    "Symbol": "XAUUSD",
                    "Open": 1779.2,
                    "High": 1780.3,
                    "Low": 1770.1,
                    "Close": 1778.16,
                    "Volume": 6165,
                },
                {
                    "Date": "2021-06-24",
                    "Product Name": "Gold",
                    "Symbol": "XAUUSD",
                    "Open": 1778.18,
                    "High": 1787.3,
                    "Low": 1773.39,
                    "Close": 1774.63,
                    "Volume": 6062,
                },
            ],
            reference_report="Gold slipped.",
        )

    def test_raw_linearize_contains_all_fields(self) -> None:
        text = raw_linearize(self.example)
        self.assertIn("Columns: Date | Product Name | Symbol | Open | High | Low | Close | Volume", text)
        self.assertIn("Product Name=Gold", text)
        self.assertIn("Close=1774.63", text)

    def test_template_linearize_groups_rows(self) -> None:
        text = template_linearize(self.example)
        self.assertIn("Instruments:", text)
        self.assertIn("Gold (XAUUSD)", text)
        self.assertIn("change=", text)


if __name__ == "__main__":
    unittest.main()

