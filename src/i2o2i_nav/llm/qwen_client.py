"""Qwen API client via OpenAI-compatible interface."""

from __future__ import annotations

from i2o2i_nav.llm.openai_compatible_client import OpenAICompatibleClient


class QwenClient(OpenAICompatibleClient):
    """OpenAI-compatible client for Alibaba Qwen / DashScope API."""

    DEFAULT_ENV_PREFIX = "QWEN"
    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
