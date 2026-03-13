"""Evaluation entry points for paper-faithful DataTales metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .backend import BaseBackend
from .dataset import load_examples
from .paper_eval import (
    evaluate_factuality,
    evaluate_insightfulness,
    evaluate_style,
    write_jsonl_records,
)
from .schemas import Example, Prediction, RunConfig
from .utils import get_logger, read_json, read_jsonl, write_json


LOGGER = get_logger("evaluate")


def evaluate_predictions(
    predictions: list[Prediction],
    examples_by_id: dict[str, Example],
    config: RunConfig | None = None,
    backend: BaseBackend | None = None,
    run_factuality: bool = True,
    run_insightfulness: bool = True,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Compute style, paper factuality, and LLM-judge insightfulness artifacts."""

    style_metrics = evaluate_style(predictions)
    detail_records: dict[str, list[dict[str, Any]]] = {}

    metrics: dict[str, Any] = {
        "style": style_metrics,
    }

    if run_factuality and config is not None:
        factuality_metrics, factuality_records = evaluate_factuality(
            predictions,
            examples_by_id,
            config=config,
            backend=backend,
        )
        metrics["factuality"] = factuality_metrics
        detail_records["factuality"] = factuality_records
    else:
        metrics["factuality"] = {
            "status": "skipped",
            "reason": "No config provided or factuality disabled.",
        }
        detail_records["factuality"] = []

    if run_insightfulness and config is not None:
        insightfulness_metrics, insightfulness_records = evaluate_insightfulness(
            predictions,
            examples_by_id,
            config=config,
            backend=backend,
        )
        metrics["insightfulness"] = insightfulness_metrics
        detail_records["insightfulness"] = insightfulness_records
    else:
        metrics["insightfulness"] = {
            "status": "skipped",
            "reason": "No config provided or insightfulness disabled.",
        }
        detail_records["insightfulness"] = []

    return metrics, detail_records


def evaluate_saved_predictions(
    predictions_path: str | Path,
    config: RunConfig | None = None,
    output_dir: str | Path | None = None,
    backend: BaseBackend | None = None,
    run_factuality: bool = True,
    run_insightfulness: bool = True,
) -> dict[str, Any]:
    """Load predictions from disk, compute paper metrics, and save artifacts."""

    predictions_file = Path(predictions_path)
    if not predictions_file.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_file}")

    predictions = [Prediction(**row) for row in read_jsonl(predictions_file)]
    if config is None:
        config = _load_config_from_metadata(predictions_file)

    examples_by_id: dict[str, Example] = {}
    if config is not None:
        examples_by_id = {example.example_id: example for example in load_examples(config)}

    metrics, detail_records = evaluate_predictions(
        predictions,
        examples_by_id,
        config=config,
        backend=backend,
        run_factuality=run_factuality,
        run_insightfulness=run_insightfulness,
    )

    target_dir = Path(output_dir) if output_dir else predictions_file.parent
    write_json(target_dir / "metrics.json", metrics)
    write_jsonl_records(target_dir / "paper_factuality_details.jsonl", detail_records.get("factuality", []))
    write_jsonl_records(target_dir / "insightfulness_judgments.jsonl", detail_records.get("insightfulness", []))
    LOGGER.info("Saved paper evaluation artifacts to %s", target_dir)
    return metrics


def _load_config_from_metadata(predictions_file: Path) -> RunConfig | None:
    metadata_path = predictions_file.parent / "run_metadata.json"
    if not metadata_path.exists():
        return None
    payload = read_json(metadata_path)
    config_payload = payload.get("config")
    if not isinstance(config_payload, dict):
        return None
    return RunConfig.from_dict(config_payload)
