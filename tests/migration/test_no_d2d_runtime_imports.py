"""Ensure runtime code paths do not import d2d_navagent.

This test is a migration progress guardrail.  As migration proceeds, the
allowlist should shrink until it is empty and the test can be deleted or
simplified.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "i2o2i_nav"
SCRIPTS_ROOT = REPO_ROOT / "scripts" / "run"
TESTS_ROOT = REPO_ROOT / "tests"

# Modules that are still being migrated and are allowed to import d2d_navagent.
# The goal is to drive this list to empty.
ALLOWLIST: dict[Path, list[str]] = {}


def _python_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return [p for p in root.rglob("*.py") if not p.name.startswith("test_")]


def _imports_d2d(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "d2d_navagent" or alias.name.startswith("d2d_navagent."):
                    hits.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and (node.module == "d2d_navagent" or node.module.startswith("d2d_navagent.")):
                hits.append(f"from {node.module} import ...")
    return hits


@pytest.mark.parametrize(
    "root",
    [
        pytest.param(SRC_ROOT, id="src/i2o2i_nav"),
        pytest.param(SCRIPTS_ROOT, id="scripts/run"),
    ],
)
def test_no_d2d_imports_except_allowlist(root: Path) -> None:
    violations: list[str] = []
    for path in _python_files(root):
        hits = _imports_d2d(path)
        if not hits:
            continue
        if path in ALLOWLIST:
            continue
        rel = path.relative_to(REPO_ROOT)
        for hit in hits:
            violations.append(f"{rel}: {hit}")

    if violations:
        raise AssertionError(
            "Unexpected d2d_navagent imports found:\n" + "\n".join(violations)
        )


def test_allowlist_shrinks_over_time() -> None:
    """Ensure we don't add new allowlist entries without justification."""
    # This assertion documents the current expected count; it should remain 0.
    assert len(ALLOWLIST) == 0, (
        "ALLOWLIST should be empty after migration. Remove obsolete entries."
    )
