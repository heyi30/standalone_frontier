"""Base skill interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import PolicyRequest, PolicyResponse


class BasePolicy(ABC):
    """Abstract navigation skill."""

    name: str = "base"

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = get_logger(f"skill.{self.name}")

    @abstractmethod
    def reset(self) -> None:
        """Reset any per-episode state (and optionally server-side state)."""
        raise NotImplementedError

    @abstractmethod
    def act(self, request: PolicyRequest) -> PolicyResponse:
        """Produce one skill response from a request."""
        raise NotImplementedError

    def close(self) -> None:
        """Release resources."""
        pass

    @property
    def precondition(self) -> Optional[str]:
        """Human-readable precondition description."""
        return None

    @property
    def failure_modes(self) -> List[str]:
        """Known failure modes."""
        return []
