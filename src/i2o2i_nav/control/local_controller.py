"""Local controller: convert skill output to low-level control commands."""

from __future__ import annotations

from typing import Any, Dict, Optional

from i2o2i_nav.common.types import ControlCommand, PolicyResponse
from i2o2i_nav.control.controller_strategy import (
    ControllerStrategy,
    DiscreteActionControllerStrategy,
    WaypointControllerStrategy,
)


class LocalController:
    """Convert normalized skill output into simulator control commands.

    Internally delegates to strategy objects so that waypoint tracking and
    discrete action execution remain separate.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.strategies: list[ControllerStrategy] = [
            WaypointControllerStrategy(config),
            DiscreteActionControllerStrategy(config),
        ]
        self.active_strategy: Optional[ControllerStrategy] = None

    def reset(self) -> None:
        self.active_strategy = None
        for strategy in self.strategies:
            strategy.reset()

    def has_pending(self) -> bool:
        return False

    def update(self, response: PolicyResponse) -> ControlCommand:
        if response.service_error:
            return ControlCommand.stop_cmd()
        if response.stop:
            return ControlCommand.stop_cmd()

        for strategy in self.strategies:
            if strategy.supports(response):
                self.active_strategy = strategy
                return strategy.update(response)

        return ControlCommand.stop_cmd()
