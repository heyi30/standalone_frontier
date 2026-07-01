"""Factory for task decomposers."""

from __future__ import annotations

from typing import Any, Dict

from .base import TaskDecomposerProtocol
from .hybrid import HybridTaskDecomposer
from .llm import LLMTaskDecomposer
from .rule import RuleTaskDecomposer


_BACKENDS = {
    "rule": RuleTaskDecomposer,
    "llm": LLMTaskDecomposer,
    "hybrid": HybridTaskDecomposer,
}


def create_task_decomposer(config: Dict[str, Any]) -> TaskDecomposerProtocol:
    """Create a task decomposer from config.

    Supported backends: ``rule`` (default), ``llm``, ``hybrid``.
    """
    cfg = dict(config or {})
    backend = str(cfg.get("backend", "rule")).lower()
    if backend not in _BACKENDS:
        raise ValueError(
            f"unknown task_decomposer backend: {backend}. "
            f"Supported: {list(_BACKENDS.keys())}"
        )
    return _BACKENDS[backend](cfg)
