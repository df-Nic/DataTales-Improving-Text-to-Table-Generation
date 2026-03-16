"""Evaluation metrics for generated market reports."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU

from .schemas import Example, Prediction
from .utils import approx_token_count, average, normalize_whitespace, word_count


BLEU_METRIC = BLEU(effective_order=True)
ROUGE_SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
ENTITY_RE = re.compile(r"\b(?:[A-Z][A-Za-z0-9&./-]*)(?:\s+[A-Z][A-Za-z0-9&./-]*){0,3}\b")
TICKER_RE = re.compile(r"\b[A-Z]{2,6}\b")
ENTITY_STOPWORDS = {
    "A",
    "An",
    "And",
    "At",
    "But",
    "For",
    "From",
    "In",
    "Into",
    "Of",
    "On",
    "The",
    "To",
    "With",
}


def score_prediction(prediction: Prediction, example: Example | None = None) -> dict[str, Any]:
    """Compute per-example metrics."""

    prediction_text = _prediction_text(prediction)
    reference_text = prediction.reference_report
    rouge_scores = _rouge_pair(prediction_text, reference_text)
    sentence_bleu = BLEU_METRIC.sentence_score(prediction_text, [reference_text]).score

    numeric = numeric_metrics(prediction_text, reference_text)
    entity = entity_metrics(prediction_text, reference_text)
    salient = salient_entity_coverage(prediction_text, example.table if example else [])
    parse_failed = bool(prediction.parsed_output.get("parse_failed")) or not prediction_text.strip()

    return {
        "sentence_bleu": sentence_bleu,
        "rouge1_f1": rouge_scores["rouge1_f1"],
        "rouge2_f1": rouge_scores["rouge2_f1"],
        "rougeL_f1": rouge_scores["rougeL_f1"],
        "output_length_words": word_count(prediction_text),
        "output_length_tokens_approx": approx_token_count(prediction_text),
        "empty_output": int(not prediction_text.strip()),
        "parse_failed": int(parse_failed),
        **numeric,
        **entity,
        **salient,
    }


def aggregate_metrics(
    predictions: list[Prediction], scored_records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Aggregate run-level metrics across predictions."""

    prediction_texts = [_prediction_text(prediction) for prediction in predictions]
    reference_texts = [prediction.reference_report for prediction in predictions]

    corpus_bleu = 0.0
    if prediction_texts and reference_texts:
        corpus_bleu = BLEU_METRIC.corpus_score(prediction_texts, [reference_texts]).score

    rouge1_values = [record["scores"]["rouge1_f1"] for record in scored_records]
    rouge2_values = [record["scores"]["rouge2_f1"] for record in scored_records]
    rougeL_values = [record["scores"]["rougeL_f1"] for record in scored_records]
    word_lengths = [record["scores"]["output_length_words"] for record in scored_records]
    token_lengths = [record["scores"]["output_length_tokens_approx"] for record in scored_records]
    parse_failures = [record["scores"]["parse_failed"] for record in scored_records]
    empty_outputs = [record["scores"]["empty_output"] for record in scored_records]

    numeric_precision = average([record["scores"]["numeric_precision"] for record in scored_records])
    numeric_recall = average([record["scores"]["numeric_recall"] for record in scored_records])
    numeric_f1 = average([record["scores"]["numeric_f1"] for record in scored_records])
    unsupported_numeric_mentions = average(
        [record["scores"]["unsupported_numeric_mentions"] for record in scored_records]
    )
    entity_precision = average([record["scores"]["entity_precision"] for record in scored_records])
    entity_recall = average([record["scores"]["entity_recall"] for record in scored_records])
    entity_f1 = average([record["scores"]["entity_f1"] for record in scored_records])
    salient_coverage = average([record["scores"]["salient_entity_coverage"] for record in scored_records])

    return {
        "num_predictions": len(predictions),
        "bleu": corpus_bleu,
        "rouge1_f1": average(rouge1_values) or 0.0,
        "rouge2_f1": average(rouge2_values) or 0.0,
        "rougeL_f1": average(rougeL_values) or 0.0,
        "average_output_length_words": average(word_lengths) or 0.0,
        "average_output_length_tokens_approx": average(token_lengths) or 0.0,
        "empty_output_rate": (sum(empty_outputs) / len(empty_outputs)) if empty_outputs else 0.0,
        "parse_failure_rate": (sum(parse_failures) / len(parse_failures)) if parse_failures else 0.0,
        "numeric_precision": numeric_precision or 0.0,
        "numeric_recall": numeric_recall or 0.0,
        "numeric_f1": numeric_f1 or 0.0,
        "unsupported_numeric_mentions_avg": unsupported_numeric_mentions or 0.0,
        "entity_precision": entity_precision or 0.0,
        "entity_recall": entity_recall or 0.0,
        "entity_f1": entity_f1 or 0.0,
        "salient_entity_coverage": salient_coverage or 0.0,
    }


def numeric_metrics(prediction_text: str, reference_text: str) -> dict[str, Any]:
    """Compute numeric overlap metrics."""

    prediction_numbers = _extract_numbers(prediction_text)
    reference_numbers = _extract_numbers(reference_text)

    prediction_counter = Counter(prediction_numbers)
    reference_counter = Counter(reference_numbers)
    overlap = sum((prediction_counter & reference_counter).values())

    precision = overlap / len(prediction_numbers) if prediction_numbers else 0.0
    recall = overlap / len(reference_numbers) if reference_numbers else 0.0
    f1 = _f1(precision, recall)
    unsupported = max(len(prediction_numbers) - overlap, 0)

    return {
        "numeric_precision": precision,
        "numeric_recall": recall,
        "numeric_f1": f1,
        "unsupported_numeric_mentions": unsupported,
        "prediction_numbers": prediction_numbers,
        "reference_numbers": reference_numbers,
    }


def entity_metrics(prediction_text: str, reference_text: str) -> dict[str, Any]:
    """Compute simple entity overlap metrics."""

    prediction_entities = extract_entities(prediction_text)
    reference_entities = extract_entities(reference_text)

    overlap = prediction_entities & reference_entities
    precision = len(overlap) / len(prediction_entities) if prediction_entities else 0.0
    recall = len(overlap) / len(reference_entities) if reference_entities else 0.0
    f1 = _f1(precision, recall)

    return {
        "entity_precision": precision,
        "entity_recall": recall,
        "entity_f1": f1,
        "prediction_entities": sorted(prediction_entities),
        "reference_entities": sorted(reference_entities),
    }


def salient_entity_coverage(prediction_text: str, table_rows: list[dict[str, Any]], top_k: int = 3) -> dict[str, Any]:
    """Measure whether the report mentions the most salient table entities."""

    salient_entities = identify_salient_entities(table_rows, top_k=top_k)
    if not salient_entities:
        return {
            "salient_entity_coverage": 0.0,
            "salient_entities": [],
            "mentioned_salient_entities": [],
        }

    normalized_prediction = prediction_text.lower()
    mentioned = [
        entity
        for entity in salient_entities
        if entity.lower() in normalized_prediction or _abbreviation(entity).lower() in normalized_prediction
    ]
    coverage = len(mentioned) / len(salient_entities)
    return {
        "salient_entity_coverage": coverage,
        "salient_entities": salient_entities,
        "mentioned_salient_entities": mentioned,
    }


def identify_salient_entities(table_rows: list[dict[str, Any]], top_k: int = 3) -> list[str]:
    """Identify top-moving entities using simple close-price change heuristics."""

    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in table_rows:
        key = row.get("Product Name") or row.get("Symbol")
        if key:
            grouped_rows[str(key)].append(row)

    scored_entities: list[tuple[float, float, str]] = []
    for entity, rows in grouped_rows.items():
        ordered_rows = sorted(rows, key=lambda row: row.get("Date") or "")
        first_row = ordered_rows[0]
        last_row = ordered_rows[-1]
        start = _coerce_float(first_row.get("Close")) or _coerce_float(first_row.get("Open"))
        end = _coerce_float(last_row.get("Close")) or _coerce_float(last_row.get("Open"))
        if start is None or end is None:
            continue
        absolute_change = abs(end - start)
        pct_change = abs((end - start) / start) if start else 0.0
        scored_entities.append((pct_change, absolute_change, entity))

    scored_entities.sort(reverse=True)
    return [entity for _, _, entity in scored_entities[:top_k]]


def extract_entities(text: str) -> set[str]:
    """Extract domain-relevant entities using lightweight heuristics."""

    entities: set[str] = set()
    for match in ENTITY_RE.findall(text):
        cleaned = normalize_whitespace(match).strip(".,;:()[]{}\"'")
        if cleaned and cleaned not in ENTITY_STOPWORDS:
            entities.add(cleaned)
    for match in TICKER_RE.findall(text):
        if match not in ENTITY_STOPWORDS:
            entities.add(match)
    return entities


def _prediction_text(prediction: Prediction) -> str:
    parsed_text = prediction.parsed_output.get("report_text")
    if isinstance(parsed_text, str) and parsed_text.strip():
        return parsed_text.strip()
    return prediction.raw_output.strip()


def _rouge_pair(prediction_text: str, reference_text: str) -> dict[str, float]:
    score = ROUGE_SCORER.score(reference_text, prediction_text)
    return {
        "rouge1_f1": score["rouge1"].fmeasure,
        "rouge2_f1": score["rouge2"].fmeasure,
        "rougeL_f1": score["rougeL"].fmeasure,
    }


def _extract_numbers(text: str) -> list[str]:
    normalized_numbers: list[str] = []
    for match in NUMBER_RE.findall(text):
        token = match.strip().rstrip(".,;:")
        is_percent = token.endswith("%")
        token = token.replace("$", "").replace(",", "").replace("%", "")
        if not token:
            continue
        try:
            value = float(token)
        except ValueError:
            continue
        normalized = f"{value:.6f}".rstrip("0").rstrip(".")
        if is_percent:
            normalized = f"{normalized}%"
        normalized_numbers.append(normalized)
    return normalized_numbers


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _coerce_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _abbreviation(entity: str) -> str:
    tokens = [token for token in re.split(r"\s+", entity) if token]
    return "".join(token[0] for token in tokens if token and token[0].isalnum())
