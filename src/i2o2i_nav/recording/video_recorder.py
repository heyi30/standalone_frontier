"""Simple video recording from saved frames."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from PIL import Image

FrameLike = Union[Path, np.ndarray]


class VideoRecorder:
    """Create a video from a list of frame paths or arrays using imageio."""

    def __init__(self, out_dir: Path, fps: int = 10):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps

    def write_video(self, frames: List[FrameLike], output_name: str = "video.mp4") -> Optional[Path]:
        if not frames:
            return None
        try:
            import imageio
        except ImportError:
            return self._fallback_no_imageio(frames, output_name)

        out_path = self.out_dir / output_name
        try:
            writer = imageio.get_writer(str(out_path), fps=self.fps)
            for item in frames:
                if isinstance(item, np.ndarray):
                    img = item
                else:
                    img = np.array(Image.open(item).convert("RGB"))
                writer.append_data(img)
            writer.close()
            return out_path
        except Exception as exc:
            # No usable ffmpeg backend in this environment; keep frames and continue.
            print(f"[VideoRecorder] failed to write video: {exc}")
            return self._fallback_no_imageio(frames, output_name)

    def _fallback_no_imageio(self, frames: List[FrameLike], output_name: str) -> Optional[Path]:
        # If no video backend is available, keep the last frame as a PNG placeholder.
        out_path = self.out_dir / f"{Path(output_name).stem}_fallback.png"
        if frames:
            import shutil
            last = frames[-1]
            if isinstance(last, np.ndarray):
                Image.fromarray(last).convert("RGB").save(out_path)
            else:
                shutil.copyfile(last, out_path)
        return out_path
