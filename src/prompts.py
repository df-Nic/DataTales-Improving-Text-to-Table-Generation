"""Prompt builders for baseline generation."""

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


PROMPT_BUILDERS: dict[str, Callable[[Example, str, RunConfig], list[dict[str, str]]]] = {
    "baseline_zero_shot": build_baseline_prompt,
}


def get_prompt_builder(name: str) -> Callable[[Example, str, RunConfig], list[dict[str, str]]]:
    """Return a named prompt builder."""

    if name not in PROMPT_BUILDERS:
        raise KeyError(f"Unknown prompt '{name}'. Available: {sorted(PROMPT_BUILDERS)}")
    return PROMPT_BUILDERS[name]
