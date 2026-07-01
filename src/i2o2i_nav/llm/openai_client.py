"""OpenAI chat client."""

from __future__ import annotations

from i2o2i_nav.llm.openai_compatible_client import OpenAICompatibleClient


class OpenAIClient(OpenAICompatibleClient):
    """Official OpenAI chat client."""

    DEFAULT_ENV_PREFIX = "OPENAI"
    DEFAULT_BASE_URL = None
