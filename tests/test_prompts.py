from __future__ import annotations

import unittest

from src.prompts import build_baseline_prompt
from src.schemas import Example, RunConfig


class PromptTests(unittest.TestCase):
    def test_baseline_prompt_structure(self) -> None:
        example = Example(
            example_id="ex-1",
            split="validate",
            metadata={"market": "gold", "source": "example", "date": "2021-06-24", "historical_span": "1day"},
            table=[],
            reference_report="Gold slipped.",
        )
        config = RunConfig(dataset_root="external/DataTales")

        messages = build_baseline_prompt(example, "Row 1: Gold close=1774.63", config)

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Do not invent facts", messages[0]["content"])
        self.assertIn("Row 1: Gold close=1774.63", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
