"""DeepSeek API client via OpenAI-compatible interface."""

from __future__ import annotations

from i2o2i_nav.llm.openai_compatible_client import OpenAICompatibleClient


class DeepSeekClient(OpenAICompatibleClient):
    """OpenAI-compatible client for DeepSeek API."""

    DEFAULT_ENV_PREFIX = "DEEPSEEK"
    DEFAULT_BASE_URL = "https://api.deepseek.com"
