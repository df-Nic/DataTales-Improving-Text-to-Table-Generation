from __future__ import annotations

import unittest

from src.metrics import entity_metrics, identify_salient_entities, numeric_metrics, salient_entity_coverage


class MetricsTests(unittest.TestCase):
    def test_numeric_metrics_normalize_commas_and_percentages(self) -> None:
        metrics = numeric_metrics(
            "The S&P 500 rose 1,200 points and 2.5%.",
            "The index gained 1200 points and 2.5%.",
        )
        self.assertGreater(metrics["numeric_f1"], 0.5)

    def test_entity_metrics_capture_tickers_and_names(self) -> None:
        metrics = entity_metrics(
            "Nasdaq Composite gained while AAPL rose.",
            "AAPL lifted the Nasdaq Composite higher.",
        )
        self.assertGreater(metrics["entity_f1"], 0.5)

    def test_salient_entity_coverage(self) -> None:
        table_rows = [
            {"Date": "2023-04-12", "Product Name": "Amazon", "Symbol": "AMZN", "Open": 100, "Close": 98},
            {"Date": "2023-04-13", "Product Name": "Amazon", "Symbol": "AMZN", "Open": 99, "Close": 110},
            {"Date": "2023-04-12", "Product Name": "S&P 500", "Symbol": "SPX", "Open": 4100, "Close": 4110},
            {"Date": "2023-04-13", "Product Name": "S&P 500", "Symbol": "SPX", "Open": 4110, "Close": 4112},
        ]
        salient_entities = identify_salient_entities(table_rows, top_k=2)
        coverage = salient_entity_coverage("Amazon surged while the S&P 500 was little changed.", table_rows, top_k=2)

        self.assertIn("Amazon", salient_entities)
        self.assertGreaterEqual(coverage["salient_entity_coverage"], 0.5)


if __name__ == "__main__":
    unittest.main()

