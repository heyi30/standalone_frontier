"""Base protocol for transition verifiers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from i2o2i_nav.common.types import (
    LocationState,
    Observation,
    PolicyResponse,
    TransitionVerdict,
    WorkflowPhase,
)
from i2o2i_nav.tools.long_horizon_memory import LongHorizonMemoryProtocol


class TransitionVerifierProtocol(ABC):
    """Verify whether a workflow handoff is justified."""

    @abstractmethod
    def can_switch(
        self,
        current_workflow: WorkflowPhase,
        next_workflow: WorkflowPhase,
        location_state: LocationState,
        memory: LongHorizonMemoryProtocol,
        spatial_memory: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> TransitionVerdict:
        """Authorize or reject workflow transition."""
        raise NotImplementedError

    @abstractmethod
    def is_subgoal_completed(
        self,
        workflow: WorkflowPhase,
        observation: Observation,
        location_state: LocationState,
        policy_response: PolicyResponse,
        spatial_memory: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> TransitionVerdict:
        """Verify whether current subgoal is complete."""
        raise NotImplementedError

    @abstractmethod
    def is_belief_consistent(
        self,
        location_state: LocationState,
        map_evidence: Optional[Dict[str, Any]],
        visual_evidence: Optional[Dict[str, Any]],
        memory: LongHorizonMemoryProtocol,
        spatial_memory: Optional[Any] = None,
    ) -> TransitionVerdict:
        """Check consistency between current belief and evidence."""
        raise NotImplementedError
