"""Model backend implementations."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from .schemas import ModelOutput, RunConfig
from .utils import get_logger


LOGGER = get_logger("backend")


class BaseBackend:
    """Minimal backend interface for text generation."""

    backend_name = "base"

    def generate(self, messages: list[dict[str, Any]], config: RunConfig) -> ModelOutput:
        """Generate a completion from chat messages."""

        raise NotImplementedError


class OpenRouterBackend(BaseBackend):
    """OpenRouter chat-completions backend."""

    backend_name = "openrouter"
    api_url = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.timeout = timeout
        self.max_retries = max_retries
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")

    def generate(self, messages: list[dict[str, Any]], config: RunConfig) -> ModelOutput:
        """Send a non-streaming chat completion request to OpenRouter."""

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": config.model,
            "messages": messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }

        last_error = "Unknown error"
        start_time = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(1, self.max_retries + 1):
                try:
                    response = client.post(self.api_url, headers=headers, json=payload)
                    response.raise_for_status()
                    data = response.json()
                    latency = time.perf_counter() - start_time
                    text = _extract_content(data)
                    usage = data.get("usage") or {}
                    return ModelOutput(
                        text=text,
                        model_name=str(data.get("model") or config.model),
                        backend_name=self.backend_name,
                        latency_sec=latency,
                        usage=usage,
                    )
                except (httpx.HTTPError, ValueError) as exc:
                    response = getattr(exc, "response", None)
                    response_text = None
                    if response is not None:
                        try:
                            response_text = response.text
                        except Exception:
                            response_text = None
                    last_error = str(exc) if not response_text else f"{exc}\nResponse body: {response_text}"
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                    should_retry = status_code in {408, 429, 500, 502, 503, 504} or isinstance(
                        exc, httpx.TimeoutException
                    )
                    LOGGER.warning(
                        "OpenRouter request failed on attempt %s/%s: %s",
                        attempt,
                        self.max_retries,
                        exc,
                    )
                    if attempt == self.max_retries or not should_retry:
                        break
                    time.sleep(2 ** (attempt - 1))

        latency = time.perf_counter() - start_time
        return ModelOutput(
            text="",
            model_name=config.model,
            backend_name=self.backend_name,
            latency_sec=latency,
            usage={},
            error=last_error,
        )


def get_backend(config: RunConfig) -> BaseBackend:
    """Instantiate a backend from config."""

    if config.backend == "openrouter":
        return OpenRouterBackend(timeout=config.timeout)
    raise KeyError(f"Unsupported backend '{config.backend}'.")


def _extract_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError(f"OpenRouter response is missing choices: {payload}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(str(part.get("text", "")))
        return "".join(text_parts)
    raise ValueError(f"OpenRouter response content has unexpected shape: {content!r}")
