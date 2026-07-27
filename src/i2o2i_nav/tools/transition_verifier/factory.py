"""Factory for transition verifier backends."""

from __future__ import annotations

from typing import Any, Dict

from .base import TransitionVerifierProtocol
from .hybrid import HybridTransitionVerifier
from .llm import LLMTransitionVerifier
from .rule import RuleTransitionVerifier


_BACKENDS = {
    "rule": RuleTransitionVerifier,
    "llm": LLMTransitionVerifier,
    "hybrid": HybridTransitionVerifier,
}


def create_transition_verifier(
    config: Dict[str, Any] | None = None,
) -> TransitionVerifierProtocol:
    """Create a transition verifier from config.

    Supported backends: ``rule`` (default), ``llm``, ``hybrid``.
    """
    cfg = dict(config or {})
    backend = str(cfg.get("backend", "rule")).lower()
    if backend not in _BACKENDS:
        raise ValueError(
            f"unknown transition_verifier backend: {backend}. "
            f"Supported: {list(_BACKENDS.keys())}"
        )
    return _BACKENDS[backend](cfg)
