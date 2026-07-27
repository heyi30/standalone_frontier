"""Optional info overlay for recorded episode frames."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


try:
    from PIL import Image, ImageDraw, ImageFont

    _PIL_AVAILABLE = True
except Exception:  # pragma: no cover
    _PIL_AVAILABLE = False
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore
    ImageFont = None  # type: ignore


@dataclass
class FrameAnnotationContext:
    """Context information displayed next to a frame."""

    episode_id: str = ""
    step: int = 0
    max_steps: int = 0
    instruction: str = ""
    pose_x: float = 0.0
    pose_y: float = 0.0
    pose_z: float = 0.0
    yaw_deg: float = 0.0
    distance_to_goal: Optional[float] = None
    goal_name: str = ""
    skill_name: str = ""
    skill_latency_ms: Optional[float] = None
    command_mode: str = ""
    command_v: float = 0.0
    command_w: float = 0.0
    response_stop: bool = False
    response_reason: str = ""
    waypoint_count: int = 0
    raw_output_keys: List[str] = field(default_factory=list)

    # UniNaVid-specific fields
    phase: str = ""
    history_size: Optional[int] = None
    actions: List[str] = field(default_factory=list)
    raw_text: str = ""
    arrive_prob: Optional[float] = None


def _load_font(size: int, cjk: bool = False) -> Optional[Any]:
    """Load a font.  When ``cjk`` is True, prefer a CJK-capable font."""
    if not _PIL_AVAILABLE:
        return None
    if cjk:
        cjk_candidates = [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc",
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
            "/usr/share/fonts/truetype/arphic/ukai.ttc",
            "/usr/share/fonts/truetype/arphic/uming.ttc",
        ]
        for candidate in cjk_candidates:
            try:
                path = Path(candidate)
                if path.is_file():
                    # TTC collections: try index 0 first, then common indices.
                    for index in (0, 1, 2, 3):
                        try:
                            return ImageFont.truetype(str(path), size, index=index)
                        except Exception:
                            continue
            except Exception:
                continue
    candidates = [
        "DejaVuSansMono.ttf",
        "LiberationMono-Regular.ttf",
        "Courier New.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ]
    for candidate in candidates:
        try:
            path = Path(candidate)
            if path.is_file():
                return ImageFont.truetype(str(path), size)
        except Exception:
            continue
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _has_cjk(text: str) -> bool:
    """Return True if text contains CJK characters."""
    for ch in text:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0xAC00 <= code <= 0xD7AF
            or 0x3040 <= code <= 0x30FF
            or 0x3100 <= code <= 0x312F
        ):
            return True
    return False


def _wrap_text(text: str, max_chars: int) -> List[str]:
    """Simple word-wrap for long strings."""
    if not text:
        return [""]
    words = text.split()
    lines: List[str] = []
    current = ""
    for word in words:
        if len(current) + len(word) + 1 > max_chars and current:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines or [""]


def _draw_section_header(
    draw: Any,
    x: int,
    y: int,
    title: str,
    color: tuple[int, int, int],
    font: Any,
    line_height: int,
) -> int:
    draw.text((x, y), title, fill=color, font=font)
    return y + line_height


def annotate_frame_uninavid(
    rgb: np.ndarray,
    ctx: FrameAnnotationContext,
    panel_width: int = 520,
    bg_color: tuple[int, int, int] = (245, 245, 245),
    text_color: tuple[int, int, int] = (40, 40, 40),
    header_status_color: tuple[int, int, int] = (200, 60, 60),
    header_input_color: tuple[int, int, int] = (200, 60, 60),
    header_output_color: tuple[int, int, int] = (50, 150, 50),
    header_result_color: tuple[int, int, int] = (150, 60, 180),
    font_size: int = 15,
    line_height: int = 22,
    padding: int = 10,
) -> np.ndarray:
    """UniNaVid-style overlay matching the reference indoor_exit video format."""
    if not _PIL_AVAILABLE or Image is None:
        return rgb

    h, w = rgb.shape[:2]
    full_width = w + panel_width
    canvas = np.full((h, full_width, 3), bg_color, dtype=np.uint8)
    canvas[:, :w, :] = rgb

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    use_cjk = _has_cjk(ctx.instruction)
    font = _load_font(font_size, cjk=use_cjk)
    mono = _load_font(font_size, cjk=use_cjk) or font

    x = w + padding
    y = padding

    # Top line: skill  step  phase
    phase = ctx.phase or "unknown"
    draw.text((x, y), f"uninavid  step {ctx.step}  {phase}", fill=text_color, font=mono)
    y += line_height

    # Second line: v  omega  goal distance
    v = ctx.command_v if ctx.command_v is not None else 0.0
    omega = ctx.command_w if ctx.command_w is not None else 0.0
    dist_str = f"{ctx.distance_to_goal:.1f}m" if ctx.distance_to_goal is not None else "N/A"
    draw.text((x, y), f"v={v:.2f} m/s  omega={omega:.2f} rad/s  goal@{dist_str}", fill=text_color, font=mono)
    y += line_height + 6

    # STATUS
    y = _draw_section_header(draw, x, y, "STATUS", header_status_color, font, line_height)
    draw.text(
        (x + 8, y),
        f"pose: ({ctx.pose_x:.1f}, {ctx.pose_y:.1f}, {ctx.pose_z:.1f})  yaw={math.radians(ctx.yaw_deg):.2f} rad",
        fill=text_color,
        font=mono,
    )
    y += line_height
    history = ctx.history_size if ctx.history_size is not None else 0
    draw.text((x + 8, y), f"server history: {history} frames", fill=text_color, font=mono)
    y += line_height + 6

    # INPUT
    y = _draw_section_header(draw, x, y, "INPUT", header_input_color, font, line_height)
    for line in _wrap_text(ctx.instruction, max_chars=max(20, (panel_width - 2 * padding - 8) // (font_size // 2))):
        draw.text((x + 8, y), line, fill=text_color, font=mono)
        y += line_height
    y += 4

    # OUTPUT
    y = _draw_section_header(draw, x, y, "OUTPUT", header_output_color, font, line_height)
    actions_str = " ".join(ctx.actions) if ctx.actions else ""
    draw.text((x + 8, y), f"actions: [{actions_str}]", fill=text_color, font=mono)
    y += line_height

    raw = ctx.raw_text.strip() if ctx.raw_text else ""
    # Only show raw_text/raw if they carry extra information beyond the parsed actions.
    if raw and raw != actions_str:
        for line in _wrap_text(raw, max_chars=max(20, (panel_width - 2 * padding - 8) // (font_size // 2))):
            draw.text((x + 8, y), line, fill=text_color, font=mono)
            y += line_height
        draw.text((x + 8, y), f"raw: {actions_str}", fill=text_color, font=mono)
        y += line_height
    y += 6

    # RESULT
    y = _draw_section_header(draw, x, y, "RESULT", header_result_color, font, line_height)
    arrive = ctx.arrive_prob if ctx.arrive_prob is not None else 0.0
    decision = "stop" if ctx.response_stop or arrive > 0.5 else "go"
    draw.text((x + 8, y), f"arrive_prob: {arrive:.3f}  ({decision})", fill=text_color, font=mono)
    y += line_height

    return np.array(img)


def annotate_frame(
    rgb: np.ndarray,
    ctx: FrameAnnotationContext,
    panel_width: int = 360,
    bg_color: tuple[int, int, int] = (30, 30, 30),
    text_color: tuple[int, int, int] = (255, 255, 255),
    accent_color: tuple[int, int, int] = (100, 200, 100),
    warn_color: tuple[int, int, int] = (255, 200, 100),
    font_size: int = 14,
    line_height: int = 20,
    padding: int = 12,
) -> np.ndarray:
    """Return a new RGB array with an info panel appended on the right.

    If PIL is unavailable the original frame is returned unchanged.
    """
    if ctx.skill_name == "uninavid":
        return annotate_frame_uninavid(
            rgb,
            ctx,
            panel_width=panel_width,
        )

    if not _PIL_AVAILABLE or Image is None:
        return rgb

    h, w = rgb.shape[:2]
    full_width = w + panel_width
    canvas = np.full((h, full_width, 3), bg_color, dtype=np.uint8)
    canvas[:, :w, :] = rgb

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)
    mono = _load_font(font_size) or font

    x = w + padding
    y = padding

    def _draw(label: str, value: str, color: tuple[int, int, int] = text_color) -> None:
        nonlocal y
        draw.text((x, y), f"{label}: {value}", fill=color, font=mono)
        y += line_height

    draw.text((x, y), "POLICY RUN INFO", fill=accent_color, font=font)
    y += line_height + 4

    _draw("Episode", ctx.episode_id)
    _draw("Step", f"{ctx.step} / {ctx.max_steps}")
    y += 4

    draw.text((x, y), "Instruction:", fill=accent_color, font=font)
    y += line_height
    for line in _wrap_text(ctx.instruction, max_chars=max(20, (panel_width - 2 * padding) // (font_size // 2))):
        draw.text((x + 8, y), line, fill=text_color, font=font)
        y += line_height
    y += 4

    _draw("Pose x", f"{ctx.pose_x:.3f} m")
    _draw("Pose y", f"{ctx.pose_y:.3f} m")
    _draw("Pose z", f"{ctx.pose_z:.3f} m")
    _draw("Yaw", f"{ctx.yaw_deg:.2f} deg")
    y += 4

    if ctx.distance_to_goal is not None:
        dist_color = accent_color if ctx.distance_to_goal <= 2.5 else text_color
        _draw(f"Dist to {ctx.goal_name}", f"{ctx.distance_to_goal:.3f} m", color=dist_color)
    else:
        _draw(f"Dist to {ctx.goal_name}", "N/A")
    y += 4

    _draw("Skill", ctx.skill_name)
    if ctx.skill_latency_ms is not None:
        _draw("Latency", f"{ctx.skill_latency_ms:.1f} ms")
    y += 4

    _draw("Command", ctx.command_mode)
    _draw("v", f"{ctx.command_v:.3f} m/s")
    _draw("omega", f"{ctx.command_w:.3f} rad/s")
    y += 4

    stop_color = warn_color if ctx.response_stop else text_color
    _draw("Stop", str(ctx.response_stop), color=stop_color)
    _draw("Waypoints", str(ctx.waypoint_count))
    if ctx.raw_output_keys:
        _draw("Raw keys", ", ".join(ctx.raw_output_keys[:6]))
    if ctx.response_reason:
        draw.text((x, y), "Reason:", fill=accent_color, font=font)
        y += line_height
        for line in _wrap_text(ctx.response_reason, max_chars=max(20, (panel_width - 2 * padding) // (font_size // 2))):
            draw.text((x + 8, y), line, fill=text_color, font=font)
            y += line_height

    return np.array(img)
