"""Factory for LLM clients used by executive agents."""

from __future__ import annotations

from typing import Any, Dict

from i2o2i_nav.llm.anthropic_client import AnthropicClient
from i2o2i_nav.llm.base import BaseLLMClient
from i2o2i_nav.llm.deepseek_client import DeepSeekClient
from i2o2i_nav.llm.kimi_client import KimiClient
from i2o2i_nav.llm.openai_client import OpenAIClient
from i2o2i_nav.llm.qwen_client import QwenClient


# Provider name -> client class.  Add new OpenAI-compatible providers here.
_OPENAI_COMPATIBLE_PROVIDERS: Dict[str, type[OpenAIClient]] = {
    "kimi": KimiClient,
    "deepseek": DeepSeekClient,
    "qwen": QwenClient,
    "openai": OpenAIClient,
}


def create_llm_client(config: Dict[str, Any]) -> BaseLLMClient:
    """Create an LLM client from an agent or llm config block.

    Supports both the older flat agent config:
        {"type": "kimi_workflow_agent", "model": "..."}

    and the newer nested form:
        {"type": "brain_agent", "llm": {"provider": "openai", ...}}
    """
    llm_config = dict(config.get("llm", {}) or {})
    client_config = {k: v for k, v in config.items() if k != "llm"}
    client_config.update(llm_config)

    provider = str(
        llm_config.get("provider")
        or llm_config.get("type")
        or config.get("provider")
        or config.get("type")
        or "kimi"
    ).lower()

    # If the top-level "type" is an agent name, look for an explicit provider.
    if provider in {"brain_agent", "executive_agent", "llm_agent", "kimi_executive_agent", "kimi_workflow_agent"}:
        provider = str(client_config.get("provider", "kimi")).lower()

    if provider in {"claude", "anthropic"}:
        return AnthropicClient(client_config)

    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        return _OPENAI_COMPATIBLE_PROVIDERS[provider](client_config)

    # Fallback: try to treat any unknown provider as OpenAI-compatible if
    # base_url/api_key are provided.
    if client_config.get("base_url") or client_config.get("api_key"):
        return OpenAIClient(client_config)

    raise ValueError(
        f"Unknown LLM provider: {provider}. "
        f"Supported: {list(_OPENAI_COMPATIBLE_PROVIDERS.keys()) + ['anthropic']}."
    )
