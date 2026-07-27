"""Compatibility shim for transition verifier.

The implementation has moved to ``i2o2i_nav.tools.transition_verifier``.
This module re-exports the old names to avoid breaking existing imports.
"""

from __future__ import annotations

from i2o2i_nav.tools.transition_verifier import (
    RuleTransitionVerifier,
    TransitionVerifier,
    TransitionVerifierProtocol,
    create_transition_verifier,
)

__all__ = [
    "TransitionVerifier",
    "TransitionVerifierProtocol",
    "RuleTransitionVerifier",
    "create_transition_verifier",
]
