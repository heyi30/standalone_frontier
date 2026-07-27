"""View segmentation package."""

from __future__ import annotations

from .base import SegmentationMask, SegmentationResult, ViewSegmentationProtocol
from .factory import create_view_segmentation
from .mock import MockViewSegmentation
from .sam3_backend import SAM3ViewSegmentation

__all__ = [
    "SegmentationMask",
    "SegmentationResult",
    "ViewSegmentationProtocol",
    "MockViewSegmentation",
    "SAM3ViewSegmentation",
    "create_view_segmentation",
]
