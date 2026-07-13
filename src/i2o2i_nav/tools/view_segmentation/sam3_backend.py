"""SAM3 backend for view segmentation."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from .base import SegmentationMask, SegmentationResult, ViewSegmentationProtocol

logger = logging.getLogger(__name__)


class SAM3ViewSegmentation(ViewSegmentationProtocol):
    """Text-prompted segmentation backed by SAM3.

    SAM3 dependencies are imported lazily so that environments without the model
    can still import this module for type checking and factory registration.
    """

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})
        self.backend_name = "sam3"
        self.model_path: Optional[str] = self.config.get("model_path")
        self.device: str = str(self.config.get("device", "cuda:0"))
        self.dtype: str = str(self.config.get("dtype", "bfloat16"))
        self.default_threshold = float(self.config.get("threshold", 0.45))
        self.default_top_k = int(self.config.get("top_k", 3))
        self.aliases: Dict[str, str] = dict(self.config.get("aliases", {}))

        self._model: Optional[Any] = None
        self._processor: Optional[Any] = None

    def _normalize_query(self, query: str) -> str:
        return self.aliases.get(query, query)

    def _load_model(self) -> None:
        """Lazily load SAM3 model and processor."""
        if self._model is not None:
            return
        try:
            # SAM3 is expected to expose a model class and processor.
            # The exact import path may change with the upstream package layout.
            from sam3 import SAM3Model, SAM3Processor  # type: ignore[import]
        except ImportError as exc:
            raise RuntimeError(
                "SAM3 backend requires the 'sam3' package. "
                "Install it or switch to backend='mock'."
            ) from exc

        if not self.model_path:
            raise RuntimeError("SAM3 backend requires config['model_path'].")

        logger.info("Loading SAM3 model from %s on %s", self.model_path, self.device)
        self._processor = SAM3Processor.from_pretrained(self.model_path)
        self._model = SAM3Model.from_pretrained(self.model_path).to(self.device)
        self._model.eval()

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

        try:
            self._load_model()
        except RuntimeError as exc:
            return SegmentationResult(
                query=query,
                masks=[],
                backend=self.backend_name,
                error=str(exc),
            )

        normalized = self._normalize_query(query)
        threshold = threshold if threshold is not None else self.default_threshold
        effective_top_k = min(top_k, self.default_top_k)

        # The call below is intentionally abstract: SAM3 APIs vary across versions.
        # Replace with the real forward signature once SAM3 is available.
        import torch

        inputs = self._processor(
            images=[rgb],
            text=[normalized],
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        masks: List[SegmentationMask] = []
        h, w = rgb.shape[:2]
        for idx in range(min(effective_top_k, len(outputs.masks))):
            score = float(outputs.scores[idx])
            if score < threshold:
                continue
            mask_tensor = outputs.masks[idx]
            mask_array = (
                mask_tensor.squeeze().cpu().numpy() > 0.5
            ).astype(bool)
            ys, xs = np.where(mask_array)
            if len(xs) == 0:
                continue
            bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            masks.append(
                SegmentationMask(
                    label=normalized,
                    mask=mask_array,
                    bbox_xyxy=bbox,
                    confidence=score,
                    source="view_segmentation",
                    evidence={
                        "backend": self.backend_name,
                        "device": self.device,
                        "dtype": self.dtype,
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
