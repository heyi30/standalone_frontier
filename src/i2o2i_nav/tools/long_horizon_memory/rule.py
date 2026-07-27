"""Rule-based long-horizon memory implementation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.types import FailureType, LocationState, Pose

from .base import LongHorizonMemoryProtocol


@dataclass
class RuleLongHorizonMemory(LongHorizonMemoryProtocol):
    """Structured facts across an episode."""

    verified_portals: List[str] = field(default_factory=list)
    rejected_portals: List[str] = field(default_factory=list)
    visited_entrances: List[str] = field(default_factory=list)
    rejected_entrances: List[str] = field(default_factory=list)
    route_progress: float = 0.0
    completed_workflows: List[str] = field(default_factory=list)
    failure_events: List[Dict[str, Any]] = field(default_factory=list)
    last_reliable_pose: Optional[Pose] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def reset(self) -> None:
        self.verified_portals.clear()
        self.rejected_portals.clear()
        self.visited_entrances.clear()
        self.rejected_entrances.clear()
        self.route_progress = 0.0
        self.completed_workflows.clear()
        self.failure_events.clear()
        self.last_reliable_pose = None
        self.extra.clear()

    def write_event(self, key: str, value: Any) -> None:
        self.extra.setdefault(key, []).append({"timestamp": time.time(), "value": value})

    def mark_verified(
        self,
        portal: Optional[str] = None,
        entrance: Optional[str] = None,
    ) -> None:
        if portal and portal not in self.verified_portals:
            self.verified_portals.append(portal)
        if entrance and entrance not in self.visited_entrances:
            self.visited_entrances.append(entrance)

    def mark_failure(
        self,
        failure_type: FailureType,
        details: Dict[str, Any],
        location_state: Optional[LocationState] = None,
    ) -> None:
        event = {
            "timestamp": time.time(),
            "failure_type": failure_type.value,
            "details": details,
        }
        if location_state is not None:
            event["location_state"] = location_state.to_dict()
        self.failure_events.append(event)

        if failure_type == FailureType.FALSE_EXIT and details.get("portal"):
            portal = details["portal"]
            if portal not in self.rejected_portals:
                self.rejected_portals.append(portal)
        if failure_type == FailureType.WRONG_ENTRANCE and details.get("entrance"):
            entrance = details["entrance"]
            if entrance not in self.rejected_entrances:
                self.rejected_entrances.append(entrance)

    def mark_workflow_completed(self, workflow_name: str) -> None:
        if workflow_name not in self.completed_workflows:
            self.completed_workflows.append(workflow_name)

    def update_route_progress(self, progress: float) -> None:
        self.route_progress = max(self.route_progress, progress)

    def update_last_reliable_pose(self, pose: Pose) -> None:
        self.last_reliable_pose = Pose(pose.x, pose.y, pose.yaw)

    def query_candidates(self, candidate_type: str) -> List[str]:
        if candidate_type == "portal":
            return [p for p in self.verified_portals if p not in self.rejected_portals]
        if candidate_type == "entrance":
            return [e for e in self.visited_entrances if e not in self.rejected_entrances]
        return []

    def get_recovery_anchor(self) -> Optional[Pose]:
        return self.last_reliable_pose

    def summarize_for_skill(self) -> str:
        lines = [
            f"completed_workflows={self.completed_workflows}",
            f"route_progress={self.route_progress:.2f}",
            f"verified_portals={self.verified_portals}",
            f"rejected_portals={self.rejected_portals}",
            f"rejected_entrances={self.rejected_entrances}",
            f"failure_events={[e['failure_type'] for e in self.failure_events[-3:]]}",
        ]
        return "; ".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verified_portals": self.verified_portals,
            "rejected_portals": self.rejected_portals,
            "visited_entrances": self.visited_entrances,
            "rejected_entrances": self.rejected_entrances,
            "route_progress": self.route_progress,
            "completed_workflows": self.completed_workflows,
            "failure_events": self.failure_events,
            "last_reliable_pose": self.last_reliable_pose.to_dict() if self.last_reliable_pose else None,
            "extra": self.extra,
        }
