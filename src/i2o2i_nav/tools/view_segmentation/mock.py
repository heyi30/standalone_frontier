"""Mock backend for view segmentation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .base import SegmentationMask, SegmentationResult, ViewSegmentationProtocol


class MockViewSegmentation(ViewSegmentationProtocol):
    """Mock segmentation backend for testing and CPU-only environments.

    Returns masks configured at construction time. Useful for testing factory,
    schema validation, threshold filtering and error paths without loading models.
    """

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})
        self.backend_name = "mock"
        self.default_threshold = float(self.config.get("threshold", 0.0))
        self.default_top_k = int(self.config.get("top_k", 3))
        self.aliases: Dict[str, str] = dict(self.config.get("aliases", {}))
        self._mock_masks: List[Dict[str, Any]] = list(
            self.config.get("mock_masks", [])
        )

    def _normalize_query(self, query: str) -> str:
        return self.aliases.get(query, query)

    def segment(
        self,
        query: str,
        rgb: np.ndarray,
        *,
        top_k: int = 3,
        threshold: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> SegmentationResult:
        if not query or not query.strip():
            return SegmentationResult(
                query=query,
                masks=[],
                backend=self.backend_name,
                error="empty query",
            )

        normalized = self._normalize_query(query)
        h, w = rgb.shape[:2]
        threshold = threshold if threshold is not None else self.default_threshold
        effective_top_k = min(top_k, self.default_top_k)

        masks: List[SegmentationMask] = []
        for item in self._mock_masks[:effective_top_k]:
            conf = float(item.get("confidence", 0.0))
            if conf < threshold:
                continue
            bbox = list(item.get("bbox_xyxy", [0.0, 0.0, float(w), float(h)]))
            mask_array = np.zeros((h, w), dtype=bool)
            x1, y1, x2, y2 = [int(round(c)) for c in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                mask_array[y1:y2, x1:x2] = True
            masks.append(
                SegmentationMask(
                    label=normalized,
                    mask=mask_array,
                    bbox_xyxy=bbox,
                    confidence=conf,
                    source="view_segmentation",
                    evidence={
                        "backend": self.backend_name,
                        "original_query": query,
                        "context": context or {},
                    },
                )
            )

        selected_index = 0 if masks else None
        confidence = masks[0].confidence if masks else 0.0
        return SegmentationResult(
            query=query,
            masks=masks,
            selected_index=selected_index,
            confidence=confidence,
            backend=self.backend_name,
        )
