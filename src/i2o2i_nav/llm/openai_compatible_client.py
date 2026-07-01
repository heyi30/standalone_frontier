"""OpenAI-compatible chat client base.

This module provides the common implementation for any provider that speaks
OpenAI's chat-completions protocol (Kimi, DeepSeek, Qwen, OpenAI, vLLM, etc.).
Provider-specific clients only need to set their default env prefix / base URL.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.llm.base import BaseLLMClient


logger = get_logger("llm.openai_compatible")


class OpenAICompatibleClient(BaseLLMClient):
    """Generic OpenAI-compatible chat client.

    Subclasses can override ``DEFAULT_ENV_PREFIX`` and ``DEFAULT_BASE_URL``.
    """

    DEFAULT_ENV_PREFIX: str = "OPENAI"
    DEFAULT_BASE_URL: str | None = None

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        env_prefix = str(config.get("env_prefix", self.DEFAULT_ENV_PREFIX)).upper()
        self.api_key = _resolve_env_value(
            config.get("api_key"),
            config.get("api_key_env", f"{env_prefix}_API_KEY"),
        )
        base_url_default = config.get("base_url_default") or self.DEFAULT_BASE_URL
        self.base_url = _resolve_env_value(
            config.get("base_url"),
            config.get("base_url_env", f"{env_prefix}_BASE_URL"),
            fallback_default=base_url_default,
        )
        self.model = _resolve_env_value(
            config.get("model"),
            config.get("model_env", f"{env_prefix}_MODEL"),
        )
        self.timeout = float(config.get("timeout_sec", config.get("timeout_s", 60.0)))
        self.client: Any | None = None

        if self.api_key and self.model:
            from openai import OpenAI

            kwargs: Dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self.client = OpenAI(**kwargs)

    def is_available(self) -> bool:
        return self.client is not None

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> str:
        if self.client is None:
            raise RuntimeError(
                f"{self.__class__.__name__} not configured. "
                "Set api_key/api_key_env and model."
            )

        max_retries = int(self.config.get("max_retries", 3))
        retry_delay = float(self.config.get("retry_delay_sec", 2.0))
        last_exc: Exception | None = None

        for attempt in range(max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,  # type: ignore
                    temperature=temperature,
                    response_format={"type": "json_object"} if json_mode else None,
                )
                return response.choices[0].message.content or ""
            except Exception as exc:
                last_exc = exc
                is_retryable = _is_retryable_error(exc)
                if is_retryable and attempt < max_retries:
                    wait = retry_delay * (2 ** attempt)
                    logger.warning(
                        f"{self.__class__.__name__} retryable error (attempt {attempt + 1}), "
                        f"waiting {wait:.1f}s"
                    )
                    time.sleep(wait)
                    continue
                logger.error(f"{self.__class__.__name__} chat failed: {exc}")
                raise
        raise last_exc or RuntimeError(f"{self.__class__.__name__} chat failed after retries")


def _resolve_env_value(value: Any, env_name: str, fallback_default: str | None = None) -> str:
    if value is None:
        env_value = os.environ.get(env_name, "")
        if not env_value and fallback_default is not None:
            return fallback_default
        return env_value
    text = str(value)
    if text.startswith("${") and text.endswith("}"):
        env_value = os.environ.get(text[2:-1], "")
        if not env_value and fallback_default is not None:
            return fallback_default
        return env_value
    return text


def _is_retryable_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "429" in text or "rate_limit" in text or "timeout" in text or "temporarily" in text
