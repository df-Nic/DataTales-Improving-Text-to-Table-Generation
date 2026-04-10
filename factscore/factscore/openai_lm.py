"""OpenRouter-backed language model for FActScore."""

from __future__ import annotations

import logging
import os
import random
import time

import httpx
from dotenv import load_dotenv

from .lm import LM

load_dotenv()

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_API_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterModel(LM):
    """LM subclass that calls the OpenRouter chat-completions API via httpx."""

    def __init__(
        self,
        model_name: str,
        cache_file: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.7,
        max_retries: int = 5,
        backoff_base_delay: float = 1.0,
        backoff_max_delay: float = 60.0,
        backoff_jitter: float = 1.0,
        timeout: float = 120.0,
    ):
        self.model_name = model_name
        self.temp = temperature
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.max_retries = max_retries
        self.backoff_base_delay = backoff_base_delay
        self.backoff_max_delay = backoff_max_delay
        self.backoff_jitter = backoff_jitter
        self.timeout = timeout

        if not self.api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. "
                "Pass api_key= or set the environment variable."
            )
        super().__init__(cache_file)

    def load_model(self):
        self.model = self.model_name

    def _generate(self, prompt, max_sequence_length=2048, max_output_length=512):
        """Call OpenRouter and return (generated_text, raw_response_dict, prompt)."""

        messages = [{"role": "user", "content": prompt}]
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temp,
            "max_tokens": max_output_length,
        }

        response_data = self._request_with_backoff(headers, payload)
        output = _extract_content(response_data)
        return output, response_data, prompt

    def _request_with_backoff(
        self,
        headers: dict[str, str],
        payload: dict,
    ) -> dict:
        """POST to OpenRouter with exponential-backoff retries.

        If the model returns empty content due to ``finish_reason=length``,
        ``max_tokens`` is doubled on each retry so the request has a chance of
        succeeding instead of repeating the same doomed call.
        """

        last_exc: Exception | None = None

        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(1, self.max_retries + 1):
                try:
                    response = client.post(_API_URL, headers=headers, json=payload)
                    response.raise_for_status()
                    data = response.json()
                    content = _extract_content(data)
                    if not content:
                        finish = (data.get("choices") or [{}])[0].get("finish_reason")
                        if finish == "length":
                            old_max = payload.get("max_tokens", 512)
                            payload["max_tokens"] = old_max * 2
                            logger.warning(
                                "Empty content with finish_reason=length; "
                                "bumping max_tokens %d -> %d",
                                old_max,
                                payload["max_tokens"],
                            )
                        raise ValueError("OpenRouter returned empty content")
                    return data
                except (httpx.HTTPError, ValueError) as exc:
                    last_exc = exc
                    status_code = getattr(
                        getattr(exc, "response", None), "status_code", None
                    )
                    should_retry = (
                        status_code in _RETRYABLE_STATUS_CODES
                        or isinstance(exc, httpx.TimeoutException)
                        or (isinstance(exc, ValueError) and status_code is None)
                    )

                    if status_code == 429:
                        logger.info(
                            "Rate-limited (429) on attempt %d/%d",
                            attempt,
                            self.max_retries,
                        )
                    else:
                        logger.warning(
                            "OpenRouter request failed on attempt %d/%d: %s",
                            attempt,
                            self.max_retries,
                            exc,
                        )

                    if attempt == self.max_retries or not should_retry:
                        break

                    sleep_sec = self._compute_retry_delay(attempt, exc)
                    logger.info("Retrying in %.1fs ...", sleep_sec)
                    time.sleep(sleep_sec)

        raise last_exc  # type: ignore[misc]

    def _compute_retry_delay(self, attempt: int, exc: Exception) -> float:
        resp = getattr(exc, "response", None)
        if resp is not None:
            retry_after = resp.headers.get("retry-after")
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


def _extract_content(payload: dict) -> str:
    """Pull the assistant message text out of an OpenRouter response dict.

    Returns an empty string when the response has no usable content (e.g.
    content is ``None``), allowing the caller to decide whether to retry.
    """
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError(f"OpenRouter response is missing choices: {payload}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if content is None:
        finish = choices[0].get("finish_reason", "unknown")
        logger.warning(
            "OpenRouter returned content=None (finish_reason=%s)", finish
        )
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    raise ValueError(f"OpenRouter response content has unexpected shape: {content!r}")


# Backward-compatible alias so `from factscore.openai_lm import OpenAIModel` still works.
OpenAIModel = OpenRouterModel
