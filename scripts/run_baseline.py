#!/usr/bin/env python3
"""CLI entry point for the baseline generation pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import run_generation
from src.schemas import RunConfig
from src.utils import load_yaml, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DataTales baseline pipeline.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    setup_logging()

    config = RunConfig.from_dict(load_yaml(args.config))
    run_generation(config)


if __name__ == "__main__":
    main()
