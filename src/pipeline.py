"""Generation pipeline for the lean DataTales baseline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any
from datetime import datetime, timedelta

from .backend import BaseBackend, get_backend
from .dataset import load_examples
from .evaluate import evaluate_saved_predictions
from .linearize import linearize_news
from .news_retriver import build_query, fetch_news, retrieve_news_content
from .linearize import get_linearizer
from .prompts import get_prompt_builder
from .schemas import Prediction, RunConfig
from .utils import (
    append_jsonl,
    current_timestamp,
    ensure_dir,
    get_git_commit_hash,
    get_logger,
    seed_everything,
    slugify,
    write_json,
)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback only if tqdm is absent.
    def tqdm(iterable, **_: Any):  # type: ignore[misc]
        return iterable


LOGGER = get_logger("pipeline")

SPAN_TO_DAYS = {"1day": 1, "1week": 7, "1month": 30, "1year": 365, "2year": 730}

def run_generation(
    config: RunConfig,
    backend: BaseBackend | None = None,
) -> Path:
    """Run end-to-end generation and optionally evaluate saved predictions."""

    if config.few_shot_k:
        LOGGER.warning("few_shot_k=%s is configured but not implemented in this baseline.", config.few_shot_k)

    seed_everything(config.seed)
    examples = load_examples(config)

    # Prep the news content for each loaded example
    if (config.use_rag):
        for example in examples:
            asset_names = set()
            for item in example.table:
                asset_names.add(item["Product Name"])
            asset_names = list(asset_names)

            date_str = example.metadata["date"]
            date_obj = datetime.strptime(date_str, "%Y-%m-%d")
            span_str = example.metadata["historical_span"]
            start_date = (date_obj - timedelta(days=SPAN_TO_DAYS[span_str])).strftime("%Y-%m-%d")
            end_date = date_obj.strftime("%Y-%m-%d")

            # Build our query for the web search
            query = build_query(asset_names, start_date, end_date)

            # Fetch the news content
            news_contents = fetch_news(query)
            if (len(news_contents) == 0):
                example.extra_context["events"] = "No news context available."
            else:
                news_summarised = retrieve_news_content(news_contents, config)
                linearized_news = linearize_news(news_summarised)
                example.extra_context["events"] = linearized_news

    backend = backend or get_backend(config)
    linearizer = get_linearizer(config.linearizer_name)
    prompt_builder = get_prompt_builder(config.prompt_name)

    run_dir = _build_run_dir(config)
    predictions_path = run_dir / "predictions.jsonl"
    if predictions_path.exists():
        predictions_path.unlink()

    started_at = time.perf_counter()
    success_count = 0
    failure_count = 0
    total_latency = 0.0

    for example in tqdm(examples, desc="Generating reports", unit="example"):
        rendered_input = linearizer(example)
        messages = prompt_builder(example, rendered_input, config)
        model_output = backend.generate(messages, config)
        total_latency += model_output.latency_sec

        parsed_output = parse_output(model_output.text)
        prediction = Prediction(
            example_id=example.example_id,
            split=example.split,
            model_name=model_output.model_name,
            backend_name=model_output.backend_name,
            prompt_name=config.prompt_name,
            linearizer_name=config.linearizer_name,
            rendered_input=rendered_input,
            messages=messages,
            raw_output=model_output.text,
            parsed_output=parsed_output,
            reference_report=example.reference_report,
            latency_sec=model_output.latency_sec,
            usage=model_output.usage,
            error=model_output.error,
            source_path=example.source_path,
        )
        if model_output.error:
            failure_count += 1
        else:
            append_jsonl(predictions_path, prediction.to_dict())
            success_count += 1

    wall_time = time.perf_counter() - started_at
    metadata = {
        "timestamp": current_timestamp(),
        "git_hash": get_git_commit_hash(Path.cwd()),
        "config": config.to_dict(),
        "dataset_root": config.dataset_root,
        "dataset_split": config.split,
        "num_examples": len(examples),
        "model": config.model,
        "backend": config.backend,
        "prompt_name": config.prompt_name,
        "linearizer_name": config.linearizer_name,
        "runtime": {
            "wall_time_sec": wall_time,
            "average_model_latency_sec": (total_latency / len(examples)) if examples else 0.0,
            "successful_examples": success_count,
            "failed_examples": failure_count,
        },
    }
    write_json(run_dir / "run_metadata.json", metadata)

    if config.evaluate_after_run:
        evaluate_saved_predictions(predictions_path, config=config, output_dir=run_dir, backend=backend)

    LOGGER.info("Run artifacts saved to %s", run_dir)
    return run_dir


def parse_output(raw_output: str) -> dict[str, Any]:
    """Minimal output parsing for direct generation."""

    report_text = raw_output.strip()
    return {
        "report_text": report_text,
        "parse_failed": not bool(report_text),
    }


def _build_run_dir(config: RunConfig) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_slug = slugify(config.model)
    run_dir = Path(config.output_root) / f"{timestamp}_{config.split}_{model_slug}"
    ensure_dir(run_dir)
    return run_dir
