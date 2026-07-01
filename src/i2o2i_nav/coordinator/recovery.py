"""Recovery manager."""

from __future__ import annotations

from typing import Any, Dict, Optional

from i2o2i_nav.common.types import ControlCommand, FailureType, LocationState, Pose
from i2o2i_nav.coordinator.memory import LongHorizonMemory


class RecoveryManager:
    """Select recovery action based on failure type."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def recover(
        self,
        failure_type: FailureType,
        location_state: LocationState,
        memory: LongHorizonMemory,
    ) -> tuple[ControlCommand, str]:
        """Return recovery command and hint."""
        if failure_type == FailureType.FALSE_EXIT:
            hint = "Return to ExitNav, exclude current portal evidence"
            cmd = ControlCommand.velocity_cmd(-0.3, 0.0)
        elif failure_type == FailureType.WRONG_ENTRANCE:
            hint = "Backtrack to outdoor and mark entrance rejected"
            cmd = ControlCommand.velocity_cmd(-0.3, 0.0)
        elif failure_type == FailureType.SKILL_STUCK:
            anchor = memory.get_recovery_anchor()
            if anchor is not None:
                hint = f"Recover to last reliable pose {anchor.to_dict()}"
                cmd = ControlCommand.waypoint_cmd(anchor)
            else:
                hint = "No reliable anchor; rotate in place to relocalize"
                cmd = ControlCommand.velocity_cmd(0.0, 0.5)
        elif failure_type == FailureType.BLOCKED_PATH:
            hint = "Request reroute or select alternative subgoal"
            cmd = ControlCommand.velocity_cmd(0.0, 0.5)
        elif failure_type == FailureType.MAP_VISUAL_CONFLICT:
            hint = "Trigger relocalization, reduce map confidence"
            cmd = ControlCommand.velocity_cmd(0.0, 0.3)
        elif failure_type == FailureType.OFF_NAVMESH:
            hint = "Return to last navigable pose"
            anchor = memory.get_recovery_anchor()
            if anchor is not None:
                cmd = ControlCommand.waypoint_cmd(anchor)
            else:
                cmd = ControlCommand.velocity_cmd(-0.3, 0.0)
        else:
            hint = "Generic recovery: stop and reassess"
            cmd = ControlCommand.stop_cmd()

        memory.mark_failure(failure_type, {"hint": hint, "pose": location_state.to_dict()})
        return cmd, hint
