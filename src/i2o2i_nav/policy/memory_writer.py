"""Memory writer tool for VLM agents.

Provides file-based persistent memory storage under
``/home/ps/workspace/lwy/I2O2I/out/memory``. Each run writes into a timestamped
folder named ``YYYY-MM-DD_HHMM``.

By default each memory type has its own text file. When unified mode is enabled
via :func:`set_unified_memory_type`, all memory types are appended to a single
file and each entry is tagged with its actual memory type so the file stays
chronological while keeping content chunked by type.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

_MEMORY_ROOT = Path("/home/ps/workspace/lwy/I2O2I/out/memory")
_RUN_DIRS: dict[str, Path] = {}
_UNIFIED_TYPE: Optional[str] = None


def set_unified_memory_type(memory_type: Optional[str]) -> None:
    """Enable or disable unified memory storage.

    When ``memory_type`` is not ``None``, all writes go to
    ``<memory_type>_memory.txt`` regardless of the per-entry ``memory_type``.
    Each line is still prefixed with the actual entry type.

    Set to ``None`` to restore the default per-type file behavior.
    """
    global _UNIFIED_TYPE
    _UNIFIED_TYPE = memory_type.strip() if memory_type else None


def _ensure_root() -> Tuple[bool, str | None]:
    """Ensure the memory root directory exists."""
    try:
        _MEMORY_ROOT.mkdir(parents=True, exist_ok=True)
        return True, None
    except OSError as exc:
        return False, f"Failed to create memory root directory '{_MEMORY_ROOT}': {exc}"


def _effective_memory_type(memory_type: str) -> str:
    """Return the file-level memory type, respecting unified mode."""
    return _UNIFIED_TYPE if _UNIFIED_TYPE is not None else memory_type


def _memory_file_path(memory_type: str) -> Path:
    """Return the persistent file path for ``memory_type``."""
    file_type = _effective_memory_type(memory_type)
    run_dir = _RUN_DIRS.get(file_type)
    if run_dir is None:
        now = datetime.now().astimezone()
        run_dir = _MEMORY_ROOT / now.strftime("%Y-%m-%d_%H%M")
        _RUN_DIRS[file_type] = run_dir
    return run_dir / f"{file_type}_memory.txt"


def create_memory_file(memory_type: str) -> Tuple[bool, str | None]:
    """Create the persistent memory file for ``memory_type`` if it does not exist.

    Returns:
        A tuple ``(success, error_message)``. ``error_message`` is ``None`` on
        success and contains a detailed reason on failure.
    """
    ok, err = _ensure_root()
    if not ok:
        return False, err

    path = _memory_file_path(memory_type)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)
        return True, None
    except OSError as exc:
        return False, f"Failed to create memory file '{path}': {exc}"


def write_memory(
    content: str,
    memory_type: str = "observation",
) -> Tuple[bool, str | None]:
    """Append a memory entry to the persistent file for ``memory_type``.

    If no memory file has been created for this ``memory_type`` yet, the file
    is created first, and then the content is written.

    Args:
        content: The memory content to persist.
        memory_type: Category of the memory (e.g. ``observation``, ``plan``,
            ``reflection``). In unified mode this becomes a tag inside the
            shared file; otherwise each type is stored in its own file.

    Returns:
        A tuple ``(success, error_message)``. ``error_message`` is ``None`` on
        success and contains a detailed reason on failure.
    """
    if not content:
        return False, "Memory content must be non-empty."

    ok, err = create_memory_file(memory_type)
    if not ok:
        return False, err

    path = _memory_file_path(memory_type)
    now = datetime.now().astimezone()
    if _UNIFIED_TYPE is not None:
        line = f"[{now.isoformat()}] [{memory_type}] {content}\n"
    else:
        line = f"[{now.isoformat()}] {content}\n"

    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
        return True, None
    except OSError as exc:
        return False, f"Failed to write memory to '{path}': {exc}"
