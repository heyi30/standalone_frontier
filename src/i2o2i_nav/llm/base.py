"""Base LLM client interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseLLMClient(ABC):
    """Abstract LLM chat client."""

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        json_mode: bool = False,
    ) -> str:
        """Send a chat request and return the text response.

        ``messages`` may contain multimodal content lists under the ``content``
        key, so callers can send images together with text.
        """
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError
