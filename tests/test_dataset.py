from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.dataset import build_examples_from_datatales, load_examples, load_toy_examples
from src.schemas import RunConfig
from src.utils import append_jsonl

from test_support import create_sample_datatales_root


class DatasetTests(unittest.TestCase):
    def test_build_examples_from_datatales_reconstructs_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_root = create_sample_datatales_root(Path(tmp_dir))
            config = RunConfig(dataset_root=str(dataset_root), split="validate", historical_span="1day", max_examples=1)

            examples = build_examples_from_datatales(config)

            self.assertEqual(len(examples), 1)
            self.assertEqual(examples[0].metadata["table_origin"], "reconstructed")
            self.assertGreaterEqual(len(examples[0].table), 2)
            self.assertEqual(examples[0].table[0]["Product Name"], "Dollar Index")

    def test_build_examples_ignores_report_table_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_root = create_sample_datatales_root(Path(tmp_dir))
            config = RunConfig(dataset_root=str(dataset_root), split="validate", historical_span="1day", max_examples=1)

            example = build_examples_from_datatales(config)[0]
            symbols = {row["Symbol"] for row in example.table}

            self.assertNotIn("BAD", symbols)
            self.assertIn("XAUUSD", symbols)

    def test_load_examples_from_prepared_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            prepared_root = Path(tmp_dir) / "prepared"
            append_jsonl(
                prepared_root / "reports" / "1day" / "validate.jsonl",
                {
                    "example_id": "prepared-1",
                    "split": "validate",
                    "metadata": {"market": "gold", "date": "2021-06-24", "historical_span": "1day"},
                    "table": [{"Date": "2021-06-24", "Product Name": "Gold", "Symbol": "XAUUSD"}],
                    "reference_report": "Gold slipped.",
                    "prompt_text": None,
                    "extra_context": {},
                    "source_path": "prepared://validate",
                },
            )
            config = RunConfig(
                dataset_root="external/DataTales",
                split="validate",
                historical_span="1day",
                max_examples=1,
                prepared_dataset_path=str(prepared_root),
            )

            examples = load_examples(config)

            self.assertEqual(len(examples), 1)
            self.assertEqual(examples[0].example_id, "prepared-1")

    def test_load_examples_requires_prepared_dataset(self) -> None:
        config = RunConfig(dataset_root="external/DataTales", split="validate", historical_span="1day")
        with self.assertRaises(ValueError):
            load_examples(config)

    def test_load_toy_examples(self) -> None:
        examples = load_toy_examples()
        self.assertGreaterEqual(len(examples), 2)
        self.assertEqual(examples[0].split, "toy")


if __name__ == "__main__":
    unittest.main()

