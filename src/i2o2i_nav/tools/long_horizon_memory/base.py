"""Base protocol for long-horizon memory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.types import FailureType, LocationState, Pose


class LongHorizonMemoryProtocol(ABC):
    """Abstract protocol for structured facts across an episode."""

    @abstractmethod
    def reset(self) -> None:
        """Clear all episode state."""
        raise NotImplementedError

    @abstractmethod
    def write_event(self, key: str, value: Any) -> None:
        """Append a timestamped event under ``key``."""
        raise NotImplementedError

    @abstractmethod
    def mark_verified(
        self,
        portal: Optional[str] = None,
        entrance: Optional[str] = None,
    ) -> None:
        """Mark a portal or entrance as verified."""
        raise NotImplementedError

    @abstractmethod
    def mark_failure(
        self,
        failure_type: FailureType,
        details: Dict[str, Any],
        location_state: Optional[LocationState] = None,
    ) -> None:
        """Record a failure event and update rejected candidates."""
        raise NotImplementedError

    @abstractmethod
    def mark_workflow_completed(self, workflow_name: str) -> None:
        """Record that a workflow has completed."""
        raise NotImplementedError

    @abstractmethod
    def update_route_progress(self, progress: float) -> None:
        """Update the maximum route progress achieved."""
        raise NotImplementedError

    @abstractmethod
    def update_last_reliable_pose(self, pose: Pose) -> None:
        """Store the most recent reliable pose."""
        raise NotImplementedError

    @abstractmethod
    def query_candidates(self, candidate_type: str) -> List[str]:
        """Return verified candidates that are not rejected."""
        raise NotImplementedError

    @abstractmethod
    def get_recovery_anchor(self) -> Optional[Pose]:
        """Return the last reliable pose for recovery."""
        raise NotImplementedError

    @abstractmethod
    def summarize_for_skill(self) -> str:
        """Return a short text summary for skill prompts."""
        raise NotImplementedError

    @abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Serialize memory to a dict."""
        raise NotImplementedError
