"""Skill registry."""

from __future__ import annotations

from typing import Any, Dict, Type

from i2o2i_nav.skills.base import BaseSkill

# Adapters are registered lazily to avoid importing heavy dependencies at import time.
_SKILL_CLASSES: Dict[str, Type[BaseSkill]] = {}


def register_skill(name: str, cls: Type[BaseSkill]) -> None:
    _SKILL_CLASSES[name] = cls


def get_skill_class(name: str) -> Type[BaseSkill]:
    if name not in _SKILL_CLASSES:
        _import_builtin_skills()
    if name not in _SKILL_CLASSES:
        raise ValueError(f"Unknown skill: {name}. Registered: {list(_SKILL_CLASSES.keys())}")
    return _SKILL_CLASSES[name]


def create_skill(name: str, config: Dict[str, Any]) -> BaseSkill:
    cls = get_skill_class(name)
    return cls(config)


def _import_builtin_skills() -> None:
    """Import built-in skills to trigger registration."""
    try:
        from i2o2i_nav.skills.adapters.mock import MockSkill
        register_skill("mock", MockSkill)
    except Exception:
        pass
    try:
        from i2o2i_nav.skills.adapters.uninavid import UniNaVidSkill
        register_skill("uninavid", UniNaVidSkill)
    except Exception:
        pass
    try:
        from i2o2i_nav.skills.adapters.socialnav import SocialNavSkill
        register_skill("socialnav", SocialNavSkill)
    except Exception:
        pass
    try:
        from i2o2i_nav.skills.adapters.omninav import OmniNavSkill
        register_skill("omninav", OmniNavSkill)
    except Exception:
        pass
    try:
        from i2o2i_nav.skills.adapters.omninav_slowfast import OmniNavSlowFastSkill
        register_skill("omninav_slowfast", OmniNavSlowFastSkill)
    except Exception:
        pass


def list_skills() -> list[str]:
    _import_builtin_skills()
    return list(_SKILL_CLASSES.keys())
