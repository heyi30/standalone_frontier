"""Transition verifier package."""

from __future__ import annotations

from .base import TransitionVerifierProtocol
from .factory import create_transition_verifier
from .rule import RuleTransitionVerifier

# Compatibility alias used throughout the codebase.
TransitionVerifier = RuleTransitionVerifier

__all__ = [
    "TransitionVerifier",
    "TransitionVerifierProtocol",
    "RuleTransitionVerifier",
    "create_transition_verifier",
]
