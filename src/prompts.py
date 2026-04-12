"""Prompt builders for baseline generation and NER/event extraction."""

from __future__ import annotations

from typing import Callable

from .schemas import Example, RunConfig

def build_baseline_prompt(example: Example, linearized_table: str, config: RunConfig) -> list[dict[str, str]]:
    """Build the baseline zero-shot prompt."""

    system_message = (
        "You are an expert financial market analyst. "
        "Write one professional market report using only the provided table data. "
        "Do not invent facts, causes, events, or entities that are not supported by the table. "
        "Prefer precise numeric statements over vague descriptions. "
        "Avoid filler, bullet points, headings, and self-referential language. "
        "Return only the final report text."
    )

    user_message = f"""Generate a concise market report from the structured market table below.

Market: {example.metadata.get("market", "unknown")}
Source: {example.metadata.get("source", "unknown")}
Report date: {example.metadata.get("date", "unknown")}
Historical span: {example.metadata.get("historical_span", "unknown")}

Requirements:
- Stay grounded in the table.
- Highlight the most important supported movements, comparisons, and trends.
- Use exact prices, changes, percentages, or volumes when they are clearly available.
- Do not speculate about news, macro events, motivations, or sentiment unless directly supported by the table.
- Write one coherent paragraph in a professional market-recap style.

Table:
{linearized_table}
"""

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

def build_rag_prompt(example: Example, linearized_table: str, config: RunConfig) -> list[dict[str, str]]:
    """Build the RAG-enhanced prompt including extracted news context."""

    system_message = (
        "You are an expert financial market analyst. "
        "Write one professional market report using the provided table data and supplemental news context. "
        "Do not invent facts, causes, events, or entities that are not supported by the input. "
        "Prefer precise numeric statements over vague descriptions. "
        "Avoid filler, bullet points, headings, and self-referential language. "
        "Return only the final report text."
    )

    user_message = f"""Generate a concise market report from the structured market table and recent news below.

    Market: {example.metadata.get("market", "unknown")}
    Source: {example.metadata.get("source", "unknown")}
    Report date: {example.metadata.get("date", "unknown")}
    Historical span: {example.metadata.get("historical_span", "unknown")}

    Requirements:
    - Stay grounded in the table and news context.
    - Highlight the most important supported movements, comparisons, and trends.
    - Use exact prices, changes, percentages, or volumes when they are clearly available.
    - Do not speculate beyond the provided data.
    - Use the following news context to provide relevant narrative color and explanations for possible market movements based on the market table & recent news.
    - Write one coherent paragraph in a professional market-recap style.

    Table:
    {linearized_table}

    {example.extra_context["context"]}
    """

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

def build_news_extraction_prompt(news_text: str) -> list[dict[str, str]]:
    """Build the NER / key-event extraction prompt for a single news article.

    Args:
        news_text: Raw or cleaned text of a news article.

    Returns:
        A messages list ready for the OpenAI chat-completions API.
    """

    system_prompt = """
    You are a highly precise, automated financial data extraction API.
    Your sole purpose is to analyze unstructured financial news text and convert it into a strictly formatted JSON payload.
    Output ONLY the raw JSON — no markdown fences, no explanation, no preamble. Your very first character must be `{`.
    """

    user_message = """
    Your tasks are:
    1. Event Extraction: Identify ALL key market events or catalysts mentioned in the text.
    2. Entity Linking: Extract relevant entities and link them specifically to the event they are involved in.
    3. Global Context: Provide an overall summary and sentiment for the article.

    CRITICAL CONSTRAINTS:
    - You must output ONLY a valid, minified JSON object matching the exact schema provided.
    - Do not include conversational filler, explanations, markdown blocks (unless required by the platform), or preambles.
    - If a specific entity type is not found, return an empty array [] or null. Do not invent data.

    FIELD DEFINITIONS & EXAMPLES:
    - article_context.overall_summary: A concise, 1-sentence summary of the entire text.
    - article_context.overall_market_sentiment: Must be exactly "Positive", "Negative", or "Neutral".
    - article_context.primary_company_impacted: The main organization the news impacts.
    - key_events[].event_type: Categorize the event (e.g., Acquisition, Earnings Report, Product Launch, Leadership Change, Lawsuit, Macroeconomic, Regulatory).
    - key_events[].event_description: A brief description of this specific event.
    - key_events[].entities_involved.organizations: Array of companies, competitors, targets, or partners involved in this specific event.
    - key_events[].entities_involved.people: Array of key individuals (e.g., CEOs, analysts, officials) involved in this specific event.
    - key_events[].entities_involved.financial_metrics: Array of relevant numbers, figures, or metrics (e.g., "$1.5B", "down 4%", "Q3") tied directly to this event.

    REQUIRED JSON SCHEMA:
    {
    "article_context": {
        "overall_summary": "string",
        "overall_market_sentiment": "string",
        "primary_company_impacted": "string"
    },
    "key_events": [
        {
        "event_type": "string",
        "event_description": "string",
        "entities_involved": {
            "organizations": ["string"],
            "people": ["string"],
            "financial_metrics": ["string"]
            }
        }
    ]
    }

    NEWS DESCRIPTION:
    """ + news_text

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

def build_few_shot_prompt(example: Example, linearized_table: str, config: RunConfig) -> list[dict[str, str]]:
    """Build a few-shot prompt using examples stored in example.extra_context['few_shot_examples']."""

    system_message = (
        "You are an expert financial market analyst. "
        "Write one professional market report using only the provided table data. "
        "Do not invent facts, causes, events, or entities that are not supported by the table. "
        "Prefer precise numeric statements over vague descriptions. "
        "Avoid filler, bullet points, headings, and self-referential language. "
        "Return only the final report text."
    )

    shots = example.extra_context.get("few_shot_examples", [])

    examples_block = ""
    for i, shot in enumerate(shots, start=1):
        examples_block += (
            f"--- Example {i} ---\n"
            f"Table:\n{shot['linearized_table']}\n"
            f"Report: {shot['reference_report']}\n\n"
        )

    user_message = f"""Generate a concise market report from the structured market table below.

Market: {example.metadata.get("market", "unknown")}
Source: {example.metadata.get("source", "unknown")}
Report date: {example.metadata.get("date", "unknown")}
Historical span: {example.metadata.get("historical_span", "unknown")}

Requirements:
- Stay grounded in the table.
- Highlight the most important supported movements, comparisons, and trends.
- Use exact prices, changes, percentages, or volumes when they are clearly available.
- Do not speculate about news, macro events, motivations, or sentiment unless directly supported by the table.
- Write one coherent paragraph in a professional market-recap style.

{examples_block}--- Now generate the report for this table ---
Table:
{linearized_table}
"""

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]


def build_rag_few_shot_prompt(example: Example, linearized_table: str, config: RunConfig) -> list[dict[str, str]]:
    """Build a prompt combining RAG context with few-shot examples."""

    system_message = (
        "You are an expert financial market analyst. "
        "Write one professional market report using the provided table data, supplemental news context, and reference examples. "
        "Do not invent facts, causes, events, or entities that are not supported by the input. "
        "Prefer precise numeric statements over vague descriptions. "
        "Avoid filler, bullet points, headings, and self-referential language. "
        "Return only the final report text."
    )

    shots = example.extra_context.get("few_shot_examples", [])

    examples_block = ""
    for i, shot in enumerate(shots, start=1):
        examples_block += (
            f"--- Example {i} ---\n"
            f"Table:\n{shot['linearized_table']}\n"
            f"Report: {shot['reference_report']}\n\n"
        )

    user_message = f"""Generate a concise market report from the structured market table, recent news, and reference examples below.

Market: {example.metadata.get("market", "unknown")}
Source: {example.metadata.get("source", "unknown")}
Report date: {example.metadata.get("date", "unknown")}
Historical span: {example.metadata.get("historical_span", "unknown")}

Requirements:
- Stay grounded in the table and news context.
- Highlight the most important supported movements, comparisons, and trends.
- Use exact prices, changes, percentages, or volumes when they are clearly available.
- Do not speculate beyond the provided data.
- Use the following news context to provide relevant narrative color and explanations for possible market movements.
- Write one coherent paragraph in a professional market-recap style.

{examples_block}--- Now generate the report for this table ---
Table:
{linearized_table}

{example.extra_context.get("context", "")}
"""

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]


PROMPT_BUILDERS: dict[str, Callable[[Example, str, RunConfig], list[dict[str, str]]]] = {
    "baseline_zero_shot": build_baseline_prompt,
    "rag": build_rag_prompt,
    "few_shot": build_few_shot_prompt,
    "rag_few_shot": build_rag_few_shot_prompt,
}

def get_prompt_builder(name: str) -> Callable[[Example, str, RunConfig], list[dict[str, str]]]:
    """Return a named prompt builder."""

    if name not in PROMPT_BUILDERS:
        raise KeyError(f"Unknown prompt '{name}'. Available: {sorted(PROMPT_BUILDERS)}")
    return PROMPT_BUILDERS[name]