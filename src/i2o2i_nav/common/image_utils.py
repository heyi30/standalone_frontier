"""Image encoding helpers for skill adapters.

These helpers centralize RGB/BGR handling and JPEG resize so that every HTTP
skill adapter behaves consistently.
"""

from __future__ import annotations

import base64
import io
from typing import Optional

import numpy as np
from PIL import Image


def image_to_base64(
    image: np.ndarray,
    format: str = "JPEG",
    quality: int = 85,
    max_size: Optional[int] = None,
) -> str:
    """Encode a numpy image array as a base64 JPEG string.

    Parameters
    ----------
    image:
        ``(H, W, 3)`` uint8 array.  The array is assumed to be RGB; if the
        caller stores BGR it should flip channels before calling this helper.
    format:
        PIL image format (default ``JPEG``).
    quality:
        JPEG quality (default ``85``).
    max_size:
        If given, resize so that the longer edge is at most ``max_size``
        pixels while preserving aspect ratio.

    Returns
    -------
    Base64-encoded image string.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot encode empty image")

    img = Image.fromarray(image)
    if img.mode != "RGB":
        img = img.convert("RGB")

    if max_size:
        w, h = img.size
        if max(w, h) > max_size:
            scale = max_size / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)

    buffer = io.BytesIO()
    img.save(buffer, format=format, quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def ensure_rgb(image: np.ndarray) -> np.ndarray:
    """Return an RGB view of the input.

    If the input has 3 channels, it is returned as-is (assumed RGB).  Grayscale
    is expanded to RGB.  RGBA has the alpha channel dropped.
    """
    if image.ndim == 2:
        return np.stack([image] * 3, axis=-1)
    if image.shape[-1] == 4:
        return image[..., :3]
    return image
