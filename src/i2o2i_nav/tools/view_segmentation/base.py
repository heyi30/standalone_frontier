"""Base protocol and data types for view segmentation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class SegmentationMask:
    """A single segmentation mask for a detected object."""

    label: str
    mask: np.ndarray  # H x W bool array
    bbox_xyxy: List[float]  # [x1, y1, x2, y2] in pixel coordinates
    confidence: float
    source: str = "unknown"
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SegmentationResult:
    """Result of a view segmentation query."""

    query: str
    masks: List[SegmentationMask]
    selected_index: Optional[int] = None
    confidence: float = 0.0
    backend: str = "unknown"
    error: Optional[str] = None


class ViewSegmentationProtocol(ABC):
    """Segment semantic targets from an RGB image given a text query."""

    @abstractmethod
    def segment(
        self,
        query: str,
        rgb: np.ndarray,
        *,
        top_k: int = 3,
        threshold: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> SegmentationResult:
        """Segment objects matching ``query`` in ``rgb``.

        Args:
            query: Natural language target, e.g. ``door`` or ``电梯``.
            rgb: H x W x 3 uint8 RGB image.
            top_k: Maximum number of masks to return.
            threshold: Optional confidence threshold override.
            context: Optional caller context (e.g. episode_id, camera name).

        Returns:
            SegmentationResult with masks, bbox, confidence and metadata.
        """
        raise NotImplementedError
