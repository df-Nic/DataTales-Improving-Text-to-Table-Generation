"""Generation pipeline for the lean DataTales baseline."""

from __future__ import annotations

import random
import time
from dataclasses import replace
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

# Agents for RAG
from src.RAG.question_agent.question_agent import QuestionAgent
from src.RAG.retrieval_agent.retrieval_agent import RetrievalAgent
from src.RAG.evaluator_agent.evaluator_agent import EvaluatorAgent

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback only if tqdm is absent.
    def tqdm(iterable, _: Any):  # type: ignore[misc]
        return iterable


LOGGER = get_logger("pipeline")

SPAN_TO_DAYS = {"1day": 1, "1week": 7, "1month": 30, "1year": 365, "2year": 730}

def run_generation(
    config: RunConfig,
    backend: BaseBackend | None = None,
) -> Path:
    """Run end-to-end generation and optionally evaluate saved predictions."""


    seed_everything(config.seed)
    examples = load_examples(config)

    question_agent = QuestionAgent()
    retrieval_agent = RetrievalAgent()
    evaluator_agent = EvaluatorAgent()

    if config.use_rag:
        for example in examples:
            metadata = example.metadata
            market = metadata["market"]
            date  = metadata["date"]
            span = metadata["historical_span"]
            table = example.table
            example.extra_context["feedback"] = []
            try:
                LOGGER.info(f"\n\nGenerating queries for {market} {date} {span}\n\n")
                queries = question_agent.query(market, date, span, table)
                example.extra_context["queries"] = queries
                LOGGER.info(f"\n\nQueries for {market} {date} {span}\n\n")
                LOGGER.info(queries)
                
                if not queries or len(queries) == 0:
                    example.extra_context["context"] = "No context available."
                    continue
                
                LOGGER.info(f"\n\nRetrieving information for {market} {date} {span}\n\n")
                linearise_response = retrieval_agent.get_information(queries)
                LOGGER.info(f"\n\nLinearised response for {market} {date} {span}\n\n")
                LOGGER.info(linearise_response)
                
                example.extra_context["context"] = linearise_response

            except Exception as e:
                print(f"Error processing this example: {str(e)}")
                example.extra_context["context"] = "No context available."
    
    LOGGER.info("Information extracted for all examples")

    if config.few_shot_k:
        _assign_few_shot_examples(examples, config, linearizer=get_linearizer(config.linearizer_name))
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
        tries = 1
        if (config.reinforcement): # Only if we enable reinforcement learning using AI then we increase the number of runs
            tries += config.min_reinforcement
        
        for i in range(tries):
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
                generated_queries=example.extra_context["queries"],
                generated_context=example.extra_context["context"],
                feedback=example.extra_context["feedback"],
                raw_output=model_output.text,
                parsed_output=parsed_output,
                reference_report=example.reference_report,
                latency_sec=model_output.latency_sec,
                usage=model_output.usage,
                error=model_output.error,
                source_path=example.source_path,
            )

            # Iterative Refinement Logic
            if (i != tries - 1) and config.use_rag:
                LOGGER.info(f"Iteration {i+1} complete. Getting AI feedback for {example.example_id}...")
                
                # Evaluate the current report
                feedback = evaluator_agent.evaluate(example.table, parsed_output["report_text"])
                example.extra_context["feedback"].append(feedback)

                LOGGER.info("Feedback received")
                
                if "NO FEEDBACK" not in feedback.upper():
                    # Get past queries to avoid duplicates
                    past_queries = example.extra_context.get("queries", [])
                    
                    # 3. Generate new queries based on feedback
                    try:
                        new_queries = question_agent.refine_queries(
                            market_type=example.metadata["market"], 
                            date=example.metadata["date"], 
                            historical_span=example.metadata["historical_span"], 
                            data_table=example.table,
                            feedback=feedback,
                            past_queries=past_queries
                        )
                        
                        if new_queries:
                            LOGGER.info(f"Generated new refinement queries.")
                            LOGGER.info(new_queries)
                            # Append the new queries to our tracking list
                            example.extra_context["queries"].extend(new_queries)
                            
                            # Retrieve new context
                            new_context = retrieval_agent.get_information(new_queries)
                            
                            # Append the new context to the existing context for the next loop
                            existing_context = example.extra_context.get("context", "")
                            example.extra_context["context"] = f"{existing_context}\n{new_context}"
                            
                            LOGGER.info(f"Context successfully updated for iteration {i+2}")
                        else:
                            LOGGER.info("No new queries generated. Proceeding to next iteration with existing context.")
                    
                    except Exception as e:
                        LOGGER.error(f"Error during refinement: {str(e)}")
                else:
                    LOGGER.info("Report evaluated as optimal, ending reinforcement")
                    break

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


def _assign_few_shot_examples(
    examples: list,
    config: RunConfig,
    linearizer,
) -> None:
    """Load train examples and attach k few-shot examples to each example's extra_context.

    Selection strategy: prefer same-market examples from train, fall back to
    random train examples if there are not enough same-market ones.
    The current example is never selected as its own shot.
    """

    train_config = replace(config, split="train", max_examples=None)
    try:
        train_examples = load_examples(train_config)
    except Exception as exc:
        LOGGER.warning("Could not load train examples for few-shot selection: %s", exc)
        return

    rng = random.Random(config.seed)

    by_market: dict[str, list] = {}
    for ex in train_examples:
        market = ex.metadata.get("market", "")
        by_market.setdefault(market, []).append(ex)

    example_ids = {ex.example_id for ex in examples}

    for example in examples:
        market = example.metadata.get("market", "")
        same_market = [
            ex for ex in by_market.get(market, [])
            if ex.example_id != example.example_id and ex.example_id not in example_ids
        ]
        other = [
            ex for ex in train_examples
            if ex.example_id != example.example_id
            and ex.example_id not in example_ids
            and ex.metadata.get("market", "") != market
        ]

        pool = same_market + other
        k = min(config.few_shot_k, len(pool))
        selected = rng.sample(pool[:len(same_market)] if len(same_market) >= k else pool, k)

        example.extra_context["few_shot_examples"] = [
            {
                "linearized_table": linearizer(shot),
                "reference_report": shot.reference_report,
                "market": shot.metadata.get("market", ""),
            }
            for shot in selected
        ]
        LOGGER.debug(
            "Assigned %d few-shot examples to %s (same-market: %d)",
            len(selected),
            example.example_id,
            sum(1 for s in selected if s.metadata.get("market") == market),
        )