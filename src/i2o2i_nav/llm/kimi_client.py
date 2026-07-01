"""Kimi API client via OpenAI-compatible interface."""

from __future__ import annotations

from i2o2i_nav.llm.openai_compatible_client import OpenAICompatibleClient


class KimiClient(OpenAICompatibleClient):
    """OpenAI-compatible client for Kimi API."""

    DEFAULT_ENV_PREFIX = "KIMI"
    DEFAULT_BASE_URL = None
