"""Core schemas for DataTales baseline runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Example:
    """Canonical example consumed by the generation pipeline."""

    example_id: str
    split: str
    metadata: dict[str, Any]
    table: list[dict[str, Any]]
    reference_report: str
    prompt_text: str | None = None
    extra_context: dict[str, Any] = field(default_factory=dict)
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)


@dataclass
class ModelOutput:
    """Structured response from a model backend."""

    text: str
    model_name: str
    backend_name: str
    latency_sec: float
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)


@dataclass
class Prediction:
    """Saved prediction artifact for one example."""

    example_id: str
    split: str
    model_name: str
    backend_name: str
    prompt_name: str
    linearizer_name: str
    rendered_input: str | None
    messages: list[dict[str, Any]] = field(default_factory=list)
    generated_queries: list[dict[str, Any]] = field(default_factory=list)
    generated_context: list[dict[str, Any]] = field(default_factory=list)
    feedback: list[dict[str, Any]] = field(default_factory=list)
    raw_output: str = ""
    parsed_output: dict[str, Any] = field(default_factory=dict)
    reference_report: str = ""
    latency_sec: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)


@dataclass
class RunConfig:
    """Run configuration loaded from YAML."""

    dataset_root: str
    report_filename: str = "reports.tsv"
    historical_span: str = "1day"
    split: str = "validate"
    max_examples: int | None = None
    prepared_dataset_path: str | None = None

    backend: str = "openrouter"
    model: str = "google/gemma-3-27b-it:free"
    prompt_name: str = "baseline_zero_shot"
    linearizer_name: str = "raw"

    temperature: float = 0.1
    max_tokens: int = 220
    timeout: float = 60.0
    seed: int = 42

    output_root: str = "outputs/runs"
    evaluate_after_run: bool = True

    judge_model: str | None = None
    news_model: str | None = None
    few_shot_k: int = 0
    use_rag: bool = False
    reinforcement: bool = False
    min_reinforcement: int = 0
    notes: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RunConfig":
        """Instantiate config from a plain mapping, ignoring unknown keys."""
        import inspect
        sig = inspect.signature(cls)
        valid_keys = set(sig.parameters.keys())
        filtered_payload = {k: v for k, v in payload.items() if k in valid_keys}
        return cls(**filtered_payload)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""

        return asdict(self)
