"""Evaluation helpers for the project's paper-aligned metrics."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from sacrebleu.metrics import BLEU

from .backend import BaseBackend, get_backend
from .linearize import raw_linearize
from .schemas import Example, Prediction, RunConfig
from .utils import append_jsonl, normalize_whitespace


BLEU4 = BLEU(effective_order=True)
NUMERIC_TOKEN_RE = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
STANZA_NUMERIC_ENTITY_TYPES = {"CARDINAL", "MONEY", "PERCENT", "QUANTITY", "ORDINAL"}
_STANZA_PIPELINE = None


def evaluate_style(predictions: list[Prediction]) -> dict[str, Any]:
    """Compute BLEU-4 against the human reports."""

    prediction_texts = [_prediction_text(prediction) for prediction in predictions]
    reference_texts = [prediction.reference_report for prediction in predictions]
    score = BLEU4.corpus_score(prediction_texts, [reference_texts]).score if prediction_texts else 0.0
    return {
        "metric": "BLEU-4",
        "score": score,
        "num_predictions": len(predictions),
        "implementation_note": "Matches the paper's style category.",
    }


def evaluate_factuality(
    predictions: list[Prediction],
    examples_by_id: dict[str, Example],
    config: RunConfig,
    backend: BaseBackend | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the paper's model-based numeric next-token evaluation."""

    backend = backend or get_backend(config)
    details: list[dict[str, Any]] = []
    total_numeric_mentions = 0
    correct_numeric_mentions = 0
    skipped_predictions = 0

    for prediction in predictions:
        example = examples_by_id.get(prediction.example_id)
        prediction_text = _prediction_text(prediction)
        if prediction.error or not prediction_text:
            skipped_predictions += 1
            details.append(
                {
                    "example_id": prediction.example_id,
                    "market": example.metadata.get("market") if example else None,
                    "date": example.metadata.get("date") if example else None,
                    "skipped": True,
                    "reason": "Prediction is empty or generation failed.",
                    "error": prediction.error,
                }
            )
            continue
        table_text = raw_linearize(example) if example else ""
        numeric_mentions = extract_numeric_mentions(prediction_text)
        if not numeric_mentions:
            details.append(
                {
                    "example_id": prediction.example_id,
                    "market": example.metadata.get("market") if example else None,
                    "date": example.metadata.get("date") if example else None,
                    "skipped": True,
                    "reason": "No numeric mentions found in prediction text.",
                    "error": None,
                }
            )
            continue
        factuality_config = replace(
            config,
            model=prediction.model_name or config.model,
            temperature=0.0,
            max_tokens=8,
        )

        for mention in numeric_mentions:
            total_numeric_mentions += 1
            prefix = prediction_text[: mention["start_char"]].rstrip()
            gold_token = mention["text"]
            prompt = build_factuality_prompt(table_text, prefix)
            output = backend.generate(prompt, factuality_config)
            predicted_token = extract_first_numeric_token(output.text)
            gold_normalized = normalize_numeric_token(gold_token)
            predicted_normalized = normalize_numeric_token(predicted_token)
            is_correct = (
                gold_normalized is not None
                and predicted_normalized is not None
                and gold_normalized == predicted_normalized
            )
            if is_correct:
                correct_numeric_mentions += 1
            details.append(
                {
                    "example_id": prediction.example_id,
                    "market": example.metadata.get("market") if example else None,
                    "date": example.metadata.get("date") if example else None,
                    "model_name": factuality_config.model,
                    "gold_numeric_token": gold_token,
                    "gold_numeric_token_normalized": gold_normalized,
                    "predicted_numeric_token": predicted_token,
                    "predicted_numeric_token_normalized": predicted_normalized,
                    "is_correct": is_correct,
                    "sentence_prefix": prefix,
                    "raw_evaluator_output": output.text,
                    "error": output.error,
                }
            )

    accuracy = (correct_numeric_mentions / total_numeric_mentions) if total_numeric_mentions else 0.0
    metrics = {
        "metric": "paper_numeric_next_token_accuracy",
        "score": accuracy,
        "correct_numeric_mentions": correct_numeric_mentions,
        "total_numeric_mentions": total_numeric_mentions,
        "skipped_predictions": skipped_predictions,
        "implementation_note": (
            "Implements the paper's factuality procedure: use Stanza NER to identify numeric entities "
            "in the generated report, truncate before each numeric mention, and ask the evaluator model "
            "to predict the next numeric token from table context plus sentence prefix."
        ),
    }
    return metrics, details


def evaluate_insightfulness(
    predictions: list[Prediction],
    examples_by_id: dict[str, Example],
    config: RunConfig,
    backend: BaseBackend | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run LLM-as-a-judge insightfulness scoring."""

    backend = backend or get_backend(config)
    judge_config = replace(
        config,
        model=config.judge_model or config.model,
        temperature=0.0,
        max_tokens=220,
    )

    judgments: list[dict[str, Any]] = []
    impact_scores: list[float] = []
    significance_scores: list[float] = []
    skipped_predictions = 0

    for prediction in predictions:
        example = examples_by_id.get(prediction.example_id)
        table_text = raw_linearize(example) if example else ""
        report_text = _prediction_text(prediction)
        if prediction.error or not report_text:
            skipped_predictions += 1
            judgments.append(
                {
                    "example_id": prediction.example_id,
                    "market": example.metadata.get("market") if example else None,
                    "date": example.metadata.get("date") if example else None,
                    "judge_model": judge_config.model,
                    "report_text": report_text,
                    "raw_judge_output": "",
                    "parsed_judge_output": {},
                    "impact": None,
                    "significance": None,
                    "justification": None,
                    "error": prediction.error or "Prediction is empty.",
                    "skipped": True,
                }
            )
            continue
        messages = build_insightfulness_judge_messages(table_text, report_text)
        output = backend.generate(messages, judge_config)
        parsed = parse_judge_response(output.text)

        impact = _coerce_score(parsed.get("impact"))
        significance = _coerce_score(parsed.get("significance"))
        if impact is not None:
            impact_scores.append(impact)
        if significance is not None:
            significance_scores.append(significance)

        judgments.append(
            {
                "example_id": prediction.example_id,
                "market": example.metadata.get("market") if example else None,
                "date": example.metadata.get("date") if example else None,
                "judge_model": judge_config.model,
                "report_text": report_text,
                "raw_judge_output": output.text,
                "parsed_judge_output": parsed,
                "impact": impact,
                "significance": significance,
                "justification": parsed.get("justification"),
                "error": output.error,
            }
        )

    metrics = {
        "metric": "llm_judge_insightfulness",
        "judge_model": judge_config.model,
        "average_impact": _average(impact_scores),
        "average_significance": _average(significance_scores),
        "num_predictions": len(predictions),
        "skipped_predictions": skipped_predictions,
        "implementation_note": (
            "The paper uses human evaluation for insightfulness. "
            "This repository replaces that step with LLM-as-a-judge scoring."
        ),
    }
    return metrics, judgments


def write_jsonl_records(output_path: str | Path, records: list[dict[str, Any]]) -> None:
    """Write JSONL records to disk."""

    path = Path(output_path)
    if path.exists():
        path.unlink()
    for record in records:
        append_jsonl(path, record)


def extract_numeric_mentions(text: str) -> list[dict[str, Any]]:
    """Extract numeric entities from generated text using Stanza NER."""

    pipeline = _get_stanza_pipeline()
    doc = pipeline(text)
    mentions: list[dict[str, Any]] = []
    for entity in getattr(doc, "entities", []):
        entity_text = getattr(entity, "text", "")
        entity_type = getattr(entity, "type", "")
        if entity_type not in STANZA_NUMERIC_ENTITY_TYPES:
            continue
        if normalize_numeric_token(entity_text) is None:
            continue
        mentions.append(
            {
                "text": entity_text,
                "type": entity_type,
                "start_char": int(getattr(entity, "start_char", 0)),
                "end_char": int(getattr(entity, "end_char", 0)),
            }
        )
    mentions.sort(key=lambda item: item["start_char"])
    return mentions


def build_factuality_prompt(table_text: str, sentence_prefix: str) -> list[dict[str, str]]:
    """Construct the paper's factuality prompt."""

    prompt = (
        "Based on the given context, predict the next token which should be a numeric value or percentage value.\n\n"
        f"Context: {table_text}\n\n"
        f"Sentence: {sentence_prefix}"
    )
    return [{"role": "user", "content": prompt}]


def extract_first_numeric_token(text: str) -> str | None:
    """Extract the first numeric token from the evaluator output."""

    match = NUMERIC_TOKEN_RE.search(text)
    if not match:
        return None
    return match.group(0)


def build_insightfulness_judge_messages(table_text: str, report_text: str) -> list[dict[str, str]]:
    """Construct judge prompts for impact/significance scoring."""

    system = (
        "You are grading a generated financial market report. "
        "Evaluate only from the provided table and generated report. "
        "Insightfulness has two parts. "
        "impact: whether the report highlights consequential market movements. "
        "significance: whether the report focuses on the most important takeaways instead of trivial details. "
        "You must return exactly one JSON object with exactly these keys and no others: "
        '\"impact\", \"significance\", \"justification\". '
        "Both impact and significance must be integers from 1 to 5. "
        "justification must be a short string under 40 words. "
        "Do not restate or copy the table. "
        "Do not restate or rewrite the report. "
        "Do not explain the schema. "
        "Do not add any field besides impact, significance, justification. "
        "Do not wrap the JSON in markdown fences. "
        "Do not add prose before or after the JSON. "
        "If you cannot comply, still output the same JSON schema with your best scores and brief justification. "
        'Valid example: {"impact": 4, "significance": 3, "justification": "Captures the main market move but misses secondary context."}'
    )
    user = (
        f"Table:\n{table_text}\n\n"
        f"Generated report:\n{report_text}\n\n"
        "Return exactly this schema and nothing else:\n"
        '{"impact": <1-5 integer>, "significance": <1-5 integer>, "justification": "<short reason>"}'
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_judge_response(text: str) -> dict[str, Any]:
    """Parse strict JSON judge output."""

    match = JSON_BLOCK_RE.search(text)
    if match:
        try:
            payload = json.loads(match.group(0))
            if isinstance(payload, dict):
                impact = _coerce_judge_scale(payload.get("impact"))
                significance = _coerce_judge_scale(payload.get("significance"))
                justification = payload.get("justification")
                if impact is not None and significance is not None and isinstance(justification, str):
                    return {
                        "impact": impact,
                        "significance": significance,
                        "justification": normalize_whitespace(justification),
                    }
        except json.JSONDecodeError:
            pass

    return {
        "impact": None,
        "significance": None,
        "justification": normalize_whitespace(text),
        "parse_error": "Judge output did not match the required JSON schema.",
    }


def normalize_numeric_token(text: str | None) -> str | None:
    """Normalize numeric tokens for matching."""

    if not text:
        return None
    token = str(text).strip().rstrip(".,;:")
    is_percent = token.endswith("%")
    token = token.replace("$", "").replace(",", "").replace("%", "")
    try:
        value = float(token)
    except ValueError:
        return None
    normalized = _normalize_float(value)
    return f"{normalized}%" if is_percent else normalized


def _prediction_text(prediction: Prediction) -> str:
    parsed_text = prediction.parsed_output.get("report_text")
    if isinstance(parsed_text, str) and parsed_text.strip():
        return parsed_text.strip()
    return prediction.raw_output.strip()


def _normalize_float(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _coerce_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _coerce_score(value: Any) -> float | None:
    try:
        if value is None:
            return None
        numeric = float(value)
        if 1 <= numeric <= 5:
            return numeric
        return None
    except (TypeError, ValueError):
        return None


def _average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _coerce_judge_scale(value: Any) -> int | None:
    try:
        if value is None:
            return None
        numeric = float(value)
    except (TypeError, ValueError):
        return None

    if 1 <= numeric <= 5:
        return int(round(numeric))
    if 1 <= numeric <= 10:
        return max(1, min(5, int(round(numeric / 2))))
    if 1 <= numeric <= 100:
        return max(1, min(5, int(round(numeric / 20))))
    return None


def _get_stanza_pipeline():
    global _STANZA_PIPELINE
    if _STANZA_PIPELINE is not None:
        return _STANZA_PIPELINE

    import stanza

    try:
        _STANZA_PIPELINE = stanza.Pipeline(
            lang="en",
            processors="tokenize,ner",
            tokenize_pretokenized=False,
            verbose=False,
        )
    except Exception:
        stanza.download("en")
        _STANZA_PIPELINE = stanza.Pipeline(
            lang="en",
            processors="tokenize,ner",
            tokenize_pretokenized=False,
            verbose=False,
        )
    return _STANZA_PIPELINE
