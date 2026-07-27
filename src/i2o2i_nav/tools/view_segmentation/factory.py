"""Factory for view segmentation backends."""

from __future__ import annotations

from typing import Any, Dict

from .base import ViewSegmentationProtocol
from .mock import MockViewSegmentation
from .sam3_backend import SAM3ViewSegmentation


_BACKENDS: Dict[str, Any] = {
    "mock": MockViewSegmentation,
    "sam3": SAM3ViewSegmentation,
}


def create_view_segmentation(
    config: Dict[str, Any] | None = None,
) -> ViewSegmentationProtocol:
    """Create a view segmentation instance from config.

    Supported backends: ``mock`` (default), ``sam3``.
    """
    cfg = dict(config or {})
    backend = str(cfg.get("backend", "mock")).lower()
    if backend not in _BACKENDS:
        raise ValueError(
            f"unknown view_segmentation backend: {backend}. "
            f"Supported: {list(_BACKENDS.keys())}"
        )
    return _BACKENDS[backend](cfg)
