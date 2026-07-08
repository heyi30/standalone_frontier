"""Memory writer tool for VLM agents.

Provides file-based persistent memory storage under
``/home/ps/workspace/lwy/I2O2I/out/memory``. Each run writes into a timestamped
folder named ``YYYY-MM-DD_HHMM``. Each memory type has its own text file; new
entries are appended to that file. If the file has not been created yet, it is
created automatically before writing.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Tuple

_MEMORY_ROOT = Path("/home/ps/workspace/lwy/I2O2I/out/memory")
_RUN_DIRS: dict[str, Path] = {}


def _ensure_root() -> Tuple[bool, str | None]:
    """Ensure the memory root directory exists."""
    try:
        _MEMORY_ROOT.mkdir(parents=True, exist_ok=True)
        return True, None
    except OSError as exc:
        return False, f"Failed to create memory root directory '{_MEMORY_ROOT}': {exc}"


def _memory_file_path(memory_type: str) -> Path:
    """Return the persistent file path for ``memory_type``."""
    run_dir = _RUN_DIRS.get(memory_type)
    if run_dir is None:
        now = datetime.now().astimezone()
        run_dir = _MEMORY_ROOT / now.strftime("%Y-%m-%d_%H%M")
        _RUN_DIRS[memory_type] = run_dir
    return run_dir / f"{memory_type}_memory.txt"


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
            ``reflection``). Each type is stored in its own file.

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
    line = f"[{now.isoformat()}] {content}\n"

    try:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
        return True, None
    except OSError as exc:
        return False, f"Failed to write memory to '{path}': {exc}"
