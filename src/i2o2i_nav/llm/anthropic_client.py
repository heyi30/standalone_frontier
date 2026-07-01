"""Anthropic Claude API client.

Claude's native API is not OpenAI-compatible, so this client implements the
BaseLLMClient interface directly using the ``anthropic`` SDK.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.llm.base import BaseLLMClient


logger = get_logger("llm.anthropic")


class AnthropicClient(BaseLLMClient):
    """Native Anthropic Claude chat client."""

    DEFAULT_ENV_PREFIX = "ANTHROPIC"
    DEFAULT_BASE_URL = None

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        env_prefix = str(config.get("env_prefix", self.DEFAULT_ENV_PREFIX)).upper()
        self.api_key = _resolve_env_value(
            config.get("api_key"),
            config.get("api_key_env", f"{env_prefix}_API_KEY"),
        )
        self.base_url = _resolve_env_value(
            config.get("base_url"),
            config.get("base_url_env", f"{env_prefix}_BASE_URL"),
            fallback_default=self.DEFAULT_BASE_URL,
        )
        self.model = _resolve_env_value(
            config.get("model"),
            config.get("model_env", f"{env_prefix}_MODEL"),
        )
        self.timeout = float(config.get("timeout_sec", config.get("timeout_s", 60.0)))
        self.client: Any | None = None

        if self.api_key and self.model:
            import anthropic

            kwargs: Dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            self.client = anthropic.Anthropic(**kwargs)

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
                "Anthropic client not configured. Set ANTHROPIC_API_KEY and ANTHROPIC_MODEL."
            )

        max_retries = int(self.config.get("max_retries", 3))
        retry_delay = float(self.config.get("retry_delay_sec", 2.0))
        last_exc: Exception | None = None

        system_message = ""
        chat_messages = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_message = content
            else:
                chat_messages.append({"role": role, "content": content})

        if json_mode and system_message:
            system_message += "\nRespond with a valid JSON object only."
        elif json_mode:
            system_message = "Respond with a valid JSON object only."

        for attempt in range(max_retries + 1):
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": chat_messages,
                    "temperature": temperature,
                    "max_tokens": int(self.config.get("max_tokens", 4096)),
                }
                if system_message:
                    kwargs["system"] = system_message

                response = self.client.messages.create(**kwargs)
                text = response.content[0].text if response.content else ""
                return text or ""
            except Exception as exc:
                last_exc = exc
                is_retryable = _is_retryable_error(exc)
                if is_retryable and attempt < max_retries:
                    wait = retry_delay * (2 ** attempt)
                    logger.warning(
                        f"Anthropic retryable error (attempt {attempt + 1}), waiting {wait:.1f}s"
                    )
                    time.sleep(wait)
                    continue
                logger.error(f"Anthropic chat failed: {exc}")
                raise
        raise last_exc or RuntimeError("Anthropic chat failed after retries")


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
