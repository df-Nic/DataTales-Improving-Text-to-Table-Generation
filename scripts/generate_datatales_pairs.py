#!/usr/bin/env python3
"""Materialize DataTales table-to-report pairs once for reuse."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import build_examples_from_datatales
from src.schemas import RunConfig
from src.utils import append_jsonl, ensure_dir, load_yaml, setup_logging, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reusable DataTales table-to-report pairs.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Splits to prepare. Defaults to the config split only. Use train validate test for all.",
    )
    parser.add_argument(
        "--output-root",
        default="outputs/prepared_datasets/datatales",
        help="Root directory for generated pair files.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional cap for pair generation. Defaults to the full split.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    setup_logging()

    base_config = RunConfig.from_dict(load_yaml(args.config))
    splits = args.splits or [base_config.split]
    output_root = Path(args.output_root)
    report_stem = Path(base_config.report_filename).stem

    for split in splits:
        config = replace(
            base_config,
            split=split,
            max_examples=args.max_examples,
            prepared_dataset_path=None,
        )
        examples = build_examples_from_datatales(config)
        output_dir = ensure_dir(output_root / report_stem / config.historical_span)
        output_path = output_dir / f"{split}.jsonl"
        if output_path.exists():
            output_path.unlink()

        for example in examples:
            append_jsonl(output_path, example.to_dict())

        metadata = {
            "dataset_root": config.dataset_root,
            "report_filename": config.report_filename,
            "historical_span": config.historical_span,
            "split": split,
            "num_examples": len(examples),
            "output_path": str(output_path),
        }
        write_json(output_dir / f"{split}.metadata.json", metadata)
        print(f"Wrote {len(examples)} examples to {output_path}")


if __name__ == "__main__":
    main()
