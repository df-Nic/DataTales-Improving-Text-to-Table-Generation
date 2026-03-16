#!/usr/bin/env python3
"""CLI entry point for evaluation-only runs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import evaluate_saved_predictions
from src.schemas import RunConfig
from src.utils import load_yaml, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved predictions.")
    parser.add_argument("--predictions", required=True, help="Path to predictions.jsonl.")
    parser.add_argument(
        "--config",
        default=None,
        help="Optional config override. If omitted, the script tries sibling run_metadata.json.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory for metrics and paper evaluation artifacts.",
    )
    parser.add_argument(
        "--skip-factuality",
        action="store_true",
        help="Skip paper-style factuality evaluation.",
    )
    parser.add_argument(
        "--skip-insightfulness",
        action="store_true",
        help="Skip LLM-judge insightfulness evaluation.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    setup_logging()

    config = RunConfig.from_dict(load_yaml(args.config)) if args.config else None
    evaluate_saved_predictions(
        args.predictions,
        config=config,
        output_dir=args.output_dir,
        run_factuality=not args.skip_factuality,
        run_insightfulness=not args.skip_insightfulness,
    )


if __name__ == "__main__":
    main()
