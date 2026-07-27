"""Skill registry."""

from __future__ import annotations

from typing import Any, Dict, Type

from i2o2i_nav.policy.base import BasePolicy

# Adapters are registered lazily to avoid importing heavy dependencies at import time.
_SKILL_CLASSES: Dict[str, Type[BasePolicy]] = {}


def register_skill(name: str, cls: Type[BasePolicy]) -> None:
    _SKILL_CLASSES[name] = cls


def get_skill_class(name: str) -> Type[BasePolicy]:
    if name not in _SKILL_CLASSES:
        _import_builtin_skills()
    if name not in _SKILL_CLASSES:
        raise ValueError(f"Unknown skill: {name}. Registered: {list(_SKILL_CLASSES.keys())}")
    return _SKILL_CLASSES[name]


def create_policy(name: str, config: Dict[str, Any]) -> BasePolicy:
    cls = get_skill_class(name)
    return cls(config)


def _import_builtin_skills() -> None:
    """Import built-in skills to trigger registration."""
    try:
        from i2o2i_nav.policy.adapters.mock import MockPolicy
        register_skill("mock", MockPolicy)
    except Exception:
        pass
    try:
        from i2o2i_nav.policy.adapters.uninavid import UniNaVidPolicy
        register_skill("uninavid", UniNaVidPolicy)
    except Exception:
        pass
    try:
        from i2o2i_nav.policy.adapters.socialnav import SocialNavPolicy
        register_skill("socialnav", SocialNavPolicy)
    except Exception:
        pass
    try:
        from i2o2i_nav.policy.adapters.omninav import OmniNavPolicy
        register_skill("omninav", OmniNavPolicy)
    except Exception:
        pass
    try:
        from i2o2i_nav.policy.adapters.omninav_slowfast import OmniNavSlowFastPolicy
        register_skill("omninav_slowfast", OmniNavSlowFastPolicy)
    except Exception:
        pass
    try:
        from i2o2i_nav.skills.adapters.trajectory import TrajectorySkill
        register_skill("trajectory", TrajectorySkill)
    except Exception:
        pass


def list_skills() -> list[str]:
    _import_builtin_skills()
    return list(_SKILL_CLASSES.keys())
