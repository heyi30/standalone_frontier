"""Utilities for preparing images for multimodal LLM prompts."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image


def encode_image_base64(
    image: np.ndarray | Image.Image | Path | str,
    max_size: int = 640,
    format: str = "JPEG",
    quality: int = 85,
) -> str:
    """Encode an image to a base64 data URI suitable for OpenAI-style APIs.

    Args:
        image: RGB numpy array, PIL Image, or file path.
        max_size: Longer side is resized to at most this many pixels.
        format: Output image format (JPEG or PNG).
        quality: JPEG quality (1-100).

    Returns:
        A data URI string like ``data:image/jpeg;base64,/9j/4AAQ...``.
    """
    if isinstance(image, (Path, str)):
        pil = Image.open(str(image)).convert("RGB")
    elif isinstance(image, np.ndarray):
        pil = Image.fromarray(image).convert("RGB")
    elif isinstance(image, Image.Image):
        pil = image.convert("RGB")
    else:
        raise TypeError(f"unsupported image type: {type(image)}")

    pil = resize_max_side(pil, max_size)

    buffer = io.BytesIO()
    if format.upper() == "JPEG":
        pil.save(buffer, format="JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        pil.save(buffer, format="PNG")
        mime = "image/png"

    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def resize_max_side(image: Image.Image, max_size: int) -> Image.Image:
    """Resize so the longer side is at most ``max_size`` pixels."""
    width, height = image.size
    if max(width, height) <= max_size:
        return image
    scale = max_size / max(width, height)
    new_size = (int(round(width * scale)), int(round(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def make_image_message_part(
    image: np.ndarray | Image.Image | Path | str,
    max_size: int = 640,
    detail: str = "auto",
) -> dict:
    """Return an OpenAI-style image content part for inclusion in a message."""
    return {
        "type": "image_url",
        "image_url": {
            "url": encode_image_base64(image, max_size=max_size),
            "detail": detail,
        },
    }


def redact_image_base64(text: str, replacement: str = "<image-redacted>") -> str:
    """Remove base64 image payloads from strings before logging or tracing."""
    import re

    return re.sub(r"data:image/(?:jpeg|png);base64,[A-Za-z0-9+/=]+", replacement, text)
