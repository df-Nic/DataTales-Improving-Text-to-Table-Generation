from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.backend import BaseBackend
from src.evaluate import evaluate_saved_predictions
from src.pipeline import run_generation
from src.schemas import ModelOutput, RunConfig
from src.utils import append_jsonl, read_json, read_jsonl

from test_support import create_sample_datatales_root


class StubBackend(BaseBackend):
    backend_name = "stub"

    def generate(self, messages, config):  # type: ignore[override]
        return ModelOutput(
            text="The S&P 500 and Nasdaq both moved higher, while the 10-year Treasury yield was steady.",
            model_name="stub-model",
            backend_name=self.backend_name,
            latency_sec=0.01,
            usage={"prompt_tokens": 10, "completion_tokens": 12},
        )


class PipelineTests(unittest.TestCase):
    def test_end_to_end_generation_and_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dataset_root = create_sample_datatales_root(Path(tmp_dir))
            output_root = Path(tmp_dir) / "runs"
            prepared_root = Path(tmp_dir) / "prepared"
            append_jsonl(
                prepared_root / "reports" / "1day" / "validate.jsonl",
                {
                    "example_id": "prepared-1",
                    "split": "validate",
                    "metadata": {"market": "equity market", "date": "2020-08-31", "historical_span": "1day"},
                    "table": [
                        {
                            "Date": "2020-08-31",
                            "Product Name": "S&P 500",
                            "Symbol": "SPX",
                            "Open": 3506,
                            "High": 3530,
                            "Low": 3500,
                            "Close": 3525,
                            "Volume": 120,
                        }
                    ],
                    "reference_report": "The S&P 500 and Nasdaq both advanced, with Treasury yields steady.",
                    "prompt_text": None,
                    "extra_context": {},
                    "source_path": "prepared://validate",
                },
            )
            config = RunConfig(
                dataset_root=str(dataset_root),
                split="validate",
                historical_span="1day",
                max_examples=1,
                prepared_dataset_path=str(prepared_root),
                output_root=str(output_root),
                evaluate_after_run=False,
                backend="openrouter",
            )

            run_dir = run_generation(config, backend=StubBackend())
            predictions = read_jsonl(run_dir / "predictions.jsonl")
            self.assertEqual(len(predictions), 1)
            self.assertIn("report_text", predictions[0]["parsed_output"])

            metrics = evaluate_saved_predictions(
                run_dir / "predictions.jsonl",
                config=config,
                output_dir=run_dir,
                backend=StubBackend(),
                run_insightfulness=False,
            )
            metadata = read_json(run_dir / "run_metadata.json")

            self.assertIn("style", metrics)
            self.assertIn("factuality", metrics)
            self.assertTrue((run_dir / "paper_factuality_details.jsonl").exists())
            self.assertEqual(metadata["num_examples"], 1)


if __name__ == "__main__":
    unittest.main()
