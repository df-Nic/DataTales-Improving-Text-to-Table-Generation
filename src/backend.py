"""Model backend implementations."""

from __future__ import annotations

import os
import random
import time
from dotenv import load_dotenv
from typing import Any

import httpx

from .schemas import ModelOutput, RunConfig
from .utils import get_logger

load_dotenv()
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
        backoff_enabled: bool = True,
        backoff_base_delay: float = 1.0,
        backoff_max_delay: float = 60.0,
        backoff_jitter: float = 1.0,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_enabled = backoff_enabled
        self.backoff_base_delay = backoff_base_delay
        self.backoff_max_delay = backoff_max_delay
        self.backoff_jitter = backoff_jitter
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")

    def _request_with_backoff(
        self,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> httpx.Response:
        """Send a POST request to OpenRouter, retrying with configurable backoff."""

        _RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
        last_exc: Exception | None = None

        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(1, self.max_retries + 1):
                try:
                    response = client.post(self.api_url, headers=headers, json=payload)
                    response.raise_for_status()
                    return response
                except (httpx.HTTPError, ValueError) as exc:
                    last_exc = exc
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                    should_retry = status_code in _RETRYABLE_STATUS_CODES or isinstance(
                        exc, httpx.TimeoutException
                    )

                    if status_code != 429:
                        LOGGER.warning(
                            "OpenRouter request failed on attempt %s/%s: %s",
                            attempt,
                            self.max_retries,
                            exc,
                        )

                    if attempt == self.max_retries or not should_retry:
                        break

                    sleep_duration = self._compute_retry_delay(attempt, exc)
                    LOGGER.info(
                        "Rate-limited (429), retrying in %.1fs ..." if status_code == 429
                        else "Retrying in %.1fs ...",
                        sleep_duration,
                    )
                    time.sleep(sleep_duration)

        raise last_exc  # type: ignore[misc]

    def _compute_retry_delay(self, attempt: int, exc: Exception) -> float:
        """Return the number of seconds to sleep before the next retry."""

        if not self.backoff_enabled:
            return 1.0

        # Honour Retry-After header on 429 responses when available.
        response = getattr(exc, "response", None)
        if response is not None:
            retry_after = response.headers.get("retry-after")
            if retry_after is not None:
                try:
                    return max(float(retry_after), 0.0)
                except (TypeError, ValueError):
                    pass

        delay = min(
            self.backoff_base_delay * (2 ** (attempt - 1)),
            self.backoff_max_delay,
        )
        return delay + random.uniform(0, self.backoff_jitter)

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

        start_time = time.perf_counter()
        try:
            response = self._request_with_backoff(headers, payload)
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
            resp = getattr(exc, "response", None)
            resp_text = None
            if resp is not None:
                try:
                    resp_text = resp.text
                except Exception:
                    resp_text = None
            error_msg = str(exc) if not resp_text else f"{exc}\nResponse body: {resp_text}"
            latency = time.perf_counter() - start_time
            return ModelOutput(
                text="",
                model_name=config.model,
                backend_name=self.backend_name,
                latency_sec=latency,
                usage={},
                error=error_msg,
            )

class NewsExtractionBackend(BaseBackend):
    """News Extraction backend."""

    backend_name = "news_extraction"
    api_url = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        backoff_enabled: bool = True,
        backoff_base_delay: float = 1.0,
        backoff_max_delay: float = 60.0,
        backoff_jitter: float = 1.0,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_enabled = backoff_enabled
        self.backoff_base_delay = backoff_base_delay
        self.backoff_max_delay = backoff_max_delay
        self.backoff_jitter = backoff_jitter
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")

    def _request_with_backoff(
        self,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> httpx.Response:
        """Send a POST request to OpenRouter, retrying with configurable backoff."""

        _RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
        last_exc: Exception | None = None

        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(1, self.max_retries + 1):
                try:
                    response = client.post(self.api_url, headers=headers, json=payload)
                    response.raise_for_status()
                    return response
                except (httpx.HTTPError, ValueError) as exc:
                    last_exc = exc
                    status_code = getattr(getattr(exc, "response", None), "status_code", None)
                    should_retry = status_code in _RETRYABLE_STATUS_CODES or isinstance(
                        exc, httpx.TimeoutException
                    )

                    if status_code != 429:
                        LOGGER.warning(
                            "OpenRouter request failed on attempt %s/%s: %s",
                            attempt,
                            self.max_retries,
                            exc,
                        )

                    if attempt == self.max_retries or not should_retry:
                        break

                    sleep_duration = self._compute_retry_delay(attempt, exc)
                    LOGGER.info(
                        "Rate-limited (429), retrying in %.1fs ..." if status_code == 429
                        else "Retrying in %.1fs ...",
                        sleep_duration,
                    )
                    time.sleep(sleep_duration)

        raise last_exc  # type: ignore[misc]

    def _compute_retry_delay(self, attempt: int, exc: Exception) -> float:
        """Return the number of seconds to sleep before the next retry."""

        if not self.backoff_enabled:
            return 1.0

        # Honour Retry-After header on 429 responses when available.
        response = getattr(exc, "response", None)
        if response is not None:
            retry_after = response.headers.get("retry-after")
            if retry_after is not None:
                try:
                    return max(float(retry_after), 0.0)
                except (TypeError, ValueError):
                    pass

        delay = min(
            self.backoff_base_delay * (2 ** (attempt - 1)),
            self.backoff_max_delay,
        )
        return delay + random.uniform(0, self.backoff_jitter)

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

        start_time = time.perf_counter()
        try:
            response = self._request_with_backoff(headers, payload)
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
            resp = getattr(exc, "response", None)
            resp_text = None
            if resp is not None:
                try:
                    resp_text = resp.text
                except Exception:
                    resp_text = None
            error_msg = str(exc) if not resp_text else f"{exc}\nResponse body: {resp_text}"
            latency = time.perf_counter() - start_time
            return ModelOutput(
                text="",
                model_name=config.model,
                backend_name=self.backend_name,
                latency_sec=latency,
                usage={},
                error=error_msg,
            )


def get_backend(config: RunConfig) -> BaseBackend:
    """Instantiate a backend from config."""

    if config.backend == "openrouter":
        return OpenRouterBackend(timeout=config.timeout)
    raise KeyError(f"Unsupported backend '{config.backend}'.")

def get_news_backend(config: RunConfig) -> BaseBackend:
    return NewsExtractionBackend(timeout=config.timeout)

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
