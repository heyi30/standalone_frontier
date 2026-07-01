"""Common utilities for I2O2I-Nav."""

from __future__ import annotations

import copy
from typing import Any, Dict, Set


SENSITIVE_KEYS: Set[str] = {
    "api_key",
    "token",
    "secret",
    "authorization",
    "base_url",
    "password",
    "passwd",
    "access_key",
}


def redact_sensitive(obj: Any) -> Any:
    """Recursively redact fields whose names contain sensitive keywords."""
    if isinstance(obj, dict):
        return {
            k: "***REDACTED***" if any(s in k.lower() for s in SENSITIVE_KEYS) else redact_sensitive(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [redact_sensitive(v) for v in obj]
    return copy.deepcopy(obj)
