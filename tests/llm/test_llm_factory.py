"""Tests for LLM client factory and provider selection."""

from __future__ import annotations

import os

import pytest

from i2o2i_nav.llm.anthropic_client import AnthropicClient
from i2o2i_nav.llm.base import BaseLLMClient
from i2o2i_nav.llm.deepseek_client import DeepSeekClient
from i2o2i_nav.llm.factory import create_llm_client
from i2o2i_nav.llm.kimi_client import KimiClient
from i2o2i_nav.llm.openai_client import OpenAIClient
from i2o2i_nav.llm.qwen_client import QwenClient


def test_factory_defaults_to_kimi() -> None:
    client = create_llm_client({})
    assert isinstance(client, KimiClient)


def test_factory_selects_provider() -> None:
    assert isinstance(create_llm_client({"provider": "openai"}), OpenAIClient)
    assert isinstance(create_llm_client({"provider": "deepseek"}), DeepSeekClient)
    assert isinstance(create_llm_client({"provider": "qwen"}), QwenClient)
    assert isinstance(create_llm_client({"provider": "anthropic"}), AnthropicClient)


def test_factory_nested_llm_config() -> None:
    client = create_llm_client({
        "type": "brain_agent",
        "llm": {"provider": "deepseek", "model": "deepseek-chat"},
    })
    assert isinstance(client, DeepSeekClient)
    assert client.model == "deepseek-chat"


def test_factory_provider_case_insensitive() -> None:
    assert isinstance(create_llm_client({"provider": "OpenAI"}), OpenAIClient)
    assert isinstance(create_llm_client({"provider": "KIMI"}), KimiClient)


def test_openai_compatible_default_base_urls() -> None:
    assert DeepSeekClient.DEFAULT_BASE_URL == "https://api.deepseek.com"
    assert QwenClient.DEFAULT_BASE_URL == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert OpenAIClient.DEFAULT_BASE_URL is None
    assert KimiClient.DEFAULT_BASE_URL is None


def test_unknown_provider_raises() -> None:
    with pytest.raises(ValueError):
        create_llm_client({"provider": "not_a_provider"})


def test_client_not_available_without_key() -> None:
    client = create_llm_client({
        "provider": "openai",
        "api_key_env": "UNSET_OPENAI_KEY_TEST",
        "model": "gpt-4",
    })
    assert not client.is_available()
