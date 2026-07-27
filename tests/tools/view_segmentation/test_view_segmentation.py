"""Tests for view segmentation tool."""

from __future__ import annotations

import numpy as np
import pytest

from i2o2i_nav.tools.view_segmentation import (
    MockViewSegmentation,
    SAM3ViewSegmentation,
    SegmentationResult,
    create_view_segmentation,
)


def _rgb(h: int = 480, w: int = 640) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_factory_default_backend_is_mock():
    seg = create_view_segmentation({})
    assert isinstance(seg, MockViewSegmentation)


def test_factory_mock_backend():
    seg = create_view_segmentation({"backend": "mock"})
    assert isinstance(seg, MockViewSegmentation)


def test_factory_invalid_backend_raises():
    with pytest.raises(ValueError, match="unknown view_segmentation backend"):
        create_view_segmentation({"backend": "invalid"})


def test_segment_returns_configured_mask():
    seg = MockViewSegmentation(
        {
            "mock_masks": [
                {"bbox_xyxy": [10.0, 10.0, 110.0, 110.0], "confidence": 0.9},
            ]
        }
    )
    result = seg.segment("door", _rgb())
    assert isinstance(result, SegmentationResult)
    assert result.error is None
    assert len(result.masks) == 1
    assert result.selected_index == 0
    assert result.masks[0].label == "door"
    assert result.masks[0].confidence == pytest.approx(0.9)
    assert result.masks[0].bbox_xyxy == [10.0, 10.0, 110.0, 110.0]
    assert result.masks[0].mask.shape == (480, 640)
    assert result.masks[0].mask[50, 50]


def test_segment_filters_low_confidence():
    seg = MockViewSegmentation(
        {
            "threshold": 0.5,
            "mock_masks": [
                {"bbox_xyxy": [0.0, 0.0, 10.0, 10.0], "confidence": 0.9},
                {"bbox_xyxy": [0.0, 0.0, 10.0, 10.0], "confidence": 0.3},
            ],
        }
    )
    result = seg.segment("door", _rgb())
    assert len(result.masks) == 1
    assert result.masks[0].confidence == pytest.approx(0.9)


def test_segment_respects_top_k():
    seg = MockViewSegmentation(
        {
            "top_k": 1,
            "mock_masks": [
                {"bbox_xyxy": [0.0, 0.0, 10.0, 10.0], "confidence": 0.9},
                {"bbox_xyxy": [0.0, 0.0, 10.0, 10.0], "confidence": 0.8},
            ],
        }
    )
    result = seg.segment("door", _rgb(), top_k=10)
    assert len(result.masks) == 1


def test_segment_empty_query_returns_error():
    seg = MockViewSegmentation({})
    result = seg.segment("", _rgb())
    assert result.error == "empty query"
    assert len(result.masks) == 0
    assert result.selected_index is None


def test_model_backend_lazy_import(monkeypatch):
    """SAM3 backend should not import heavy dependencies at import time."""
    seg = SAM3ViewSegmentation({"model_path": "/fake/model"})
    assert seg._model is None
    assert seg._processor is None

    # Stub the sam3 module so the lazy load succeeds without a real install.
    class FakeInputs(dict):
        def to(self, _device: str):
            return self

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, path: str):
            return cls()

        def __call__(self, **kwargs):
            return FakeInputs(pixel_values=[], input_ids=[])

    class FakeModel:
        @classmethod
        def from_pretrained(cls, path: str):
            return cls()

        def to(self, _device: str):
            return self

        def eval(self):
            return self

        def __call__(self, **_kwargs):
            class _Outputs:
                masks = []
                scores = []
            return _Outputs()

    fake_sam3 = type("sam3", (), {"SAM3Processor": FakeProcessor, "SAM3Model": FakeModel})
    monkeypatch.setitem(__import__("sys").modules, "sam3", fake_sam3)

    result = seg.segment("door", _rgb())
    assert result.error is None
    assert result.backend == "sam3"


def test_alias_map_normalizes_chinese_query():
    seg = MockViewSegmentation(
        {
            "aliases": {"门": "door"},
            "mock_masks": [
                {"bbox_xyxy": [0.0, 0.0, 10.0, 10.0], "confidence": 0.9},
            ],
        }
    )
    result = seg.segment("门", _rgb())
    assert result.masks[0].label == "door"
    assert result.masks[0].evidence["original_query"] == "门"


def test_bbox_clipped_to_image_bounds():
    seg = MockViewSegmentation(
        {
            "mock_masks": [
                {"bbox_xyxy": [-10.0, -10.0, 1000.0, 1000.0], "confidence": 0.9},
            ]
        }
    )
    result = seg.segment("door", _rgb(h=100, w=200))
    mask = result.masks[0].mask
    assert mask.shape == (100, 200)
    assert mask.sum() == 100 * 200
