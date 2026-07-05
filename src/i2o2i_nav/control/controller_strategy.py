"""Controller strategy interface and implementations.

Each strategy converts one kind of :class:`PolicyResponse` into a
:class:`ControlCommand`.  The :class:`LocalController` selects the first
strategy that supports the response.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from i2o2i_nav.common.types import ControlCommand, PolicyResponse


class ControllerStrategy(ABC):
    """Convert one kind of PolicyResponse into a ControlCommand."""

    @abstractmethod
    def supports(self, response: PolicyResponse) -> bool:
        """Return True if this strategy can handle the response."""
        raise NotImplementedError

    @abstractmethod
    def update(self, response: PolicyResponse) -> ControlCommand:
        """Convert the response into a control command."""
        raise NotImplementedError

    def reset(self) -> None:
        """Reset any internal state."""
        pass


class WaypointControllerStrategy(ControllerStrategy):
    """Handle waypoint_plan outputs."""

    def __init__(self, config: Dict[str, Any]):
        self.waypoint_lookahead_index = int(config.get("waypoint_lookahead_index", 0))

    def supports(self, response: PolicyResponse) -> bool:
        return bool(response.waypoint_plan)

    def update(self, response: PolicyResponse) -> ControlCommand:
        idx = min(self.waypoint_lookahead_index, len(response.waypoint_plan) - 1)
        return ControlCommand.waypoint_cmd(response.waypoint_plan[idx])


class DiscreteActionControllerStrategy(ControllerStrategy):
    """Handle action_commands outputs with optional physical magnitudes."""

    def __init__(self, config: Dict[str, Any]):
        self.linear_speed = float(config.get("linear_speed", 0.5))
        self.angular_speed = float(config.get("angular_speed", 0.5))
        self.max_linear_speed = float(config.get("max_linear_speed", self.linear_speed))
        self.max_angular_speed = float(config.get("max_angular_speed", self.angular_speed))
        self.turn_sign = float(config.get("turn_sign", 1.0))
        self.control_dt_sec = float(config.get("control_dt_sec", config.get("dt", 1.0)))

    def supports(self, response: PolicyResponse) -> bool:
        return bool(response.action_commands)

    def update(self, response: PolicyResponse) -> ControlCommand:
        cmd = response.action_commands[0].lower().strip()
        if cmd == "stop":
            return ControlCommand.stop_cmd()

        if self._has_valid_magnitude(response):
            return self._physical_magnitude_to_command(cmd, response.action_magnitudes[0])

        return self._legacy_action_to_command(cmd)

    def _has_valid_magnitude(self, response: PolicyResponse) -> bool:
        return (
            len(response.action_magnitudes) == len(response.action_commands)
            and len(response.action_magnitudes) > 0
        )

    def _physical_magnitude_to_command(self, cmd: str, magnitude: float) -> ControlCommand:
        dt = max(self.control_dt_sec, 1e-6)

        if cmd == "forward":
            v = min(abs(magnitude) / dt, self.max_linear_speed)
            return ControlCommand.velocity_cmd(v, 0.0)
        if cmd == "backward":
            v = -min(abs(magnitude) / dt, self.max_linear_speed)
            return ControlCommand.velocity_cmd(v, 0.0)
        if cmd == "left":
            w = min(abs(magnitude) / dt, self.max_angular_speed) * self.turn_sign
            return ControlCommand.velocity_cmd(0.0, w)
        if cmd == "right":
            w = -min(abs(magnitude) / dt, self.max_angular_speed) * self.turn_sign
            return ControlCommand.velocity_cmd(0.0, w)
        return ControlCommand.stop_cmd()

    def _legacy_action_to_command(self, action: str) -> ControlCommand:
        action = action.lower().strip()
        if action == "stop":
            return ControlCommand.stop_cmd()
        if action == "forward":
            return ControlCommand.velocity_cmd(self.linear_speed, 0.0)
        if action == "left":
            return ControlCommand.velocity_cmd(0.0, self.angular_speed * self.turn_sign)
        if action == "right":
            return ControlCommand.velocity_cmd(0.0, -self.angular_speed * self.turn_sign)
        if action == "backward":
            return ControlCommand.velocity_cmd(-self.linear_speed, 0.0)
        return ControlCommand.stop_cmd()
