"""Frame recording helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


class FrameRecorder:
    """Save RGB frames to disk."""

    def __init__(self, out_dir: Path, save_images: bool = True):
        self.save_images = save_images
        self.out_dir = Path(out_dir) / "frames"
        if self.save_images:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self._count = 0

    def record(self, rgb: np.ndarray, step: int, prefix: str = "frame") -> Path:
        self._count += 1
        path = self.out_dir / f"{prefix}_{step:06d}.jpg"
        if self.save_images:
            Image.fromarray(rgb).convert("RGB").save(path)
        return path

    @property
    def frame_count(self) -> int:
        return self._count
