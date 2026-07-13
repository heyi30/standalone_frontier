"""JSON extraction and validation helpers for LLM outputs."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple


def extract_json(text: str) -> Any:
    """Extract the first JSON object or array from a string.

    Handles plain JSON, markdown code fences, and JSON following explanatory
    text. Raises ``ValueError`` if no valid JSON is found.
    """
    if not text:
        raise ValueError("empty response")

    # Try the whole string first.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Look for markdown fenced JSON.
    fence_pattern = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
    for match in fence_pattern.findall(text):
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue

    # Look for the first {...} or [...] block.
    for pattern in (r"\{[\s\S]*?\}", r"\[[\s\S]*?\]"):
        for match in re.finditer(pattern, text):
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                continue

    raise ValueError(f"no valid JSON found in response: {text[:200]}")


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


# -----------------------------------------------------------------------------
# Location state validation
# -----------------------------------------------------------------------------

VALID_DOMAINS = {"indoor", "outdoor", "transition", "semi_outdoor", "unknown"}
VALID_BUILDING_TYPES = {"source_building", "target_building", "other_building", "unknown", ""}
BUILDING_ALIASES = {
    "source": "source_building",
    "target": "target_building",
    "other": "other_building",
}
VALID_FLOORS = {"1F", "2F", "3F", "4F", "B1", "OUTDOOR", "UNKNOWN", ""}


def validate_location_state_json(data: Any) -> Dict[str, Any]:
    """Validate and normalize a location-state JSON object from an LLM.

    Returns a normalized dict with all required keys. Raises ``ValueError``
    for missing or invalid required fields.
    """
    if not isinstance(data, dict):
        raise ValueError(f"location state must be a JSON object, got {type(data).__name__}")

    domain = str(data.get("domain", "unknown")).lower()
    if domain not in VALID_DOMAINS:
        domain = "unknown"

    building = str(data.get("building", "unknown")).lower()
    building = BUILDING_ALIASES.get(building, building)
    if building not in VALID_BUILDING_TYPES:
        building = "unknown"

    floor = str(data.get("floor", "unknown")).upper()
    if floor not in VALID_FLOORS:
        floor = "unknown"
    if floor == "UNKNOWN":
        floor = "unknown"
    if floor == "OUTDOOR":
        floor = "outdoor"

    place = str(data.get("place", "")).strip()
    near_entrance = bool(data.get("near_entrance", False))
    near_exit = bool(data.get("near_exit", False))
    confidence = _clamp(float(data.get("confidence", 0.0)))

    evidence = data.get("evidence", "")
    if not isinstance(evidence, str):
        evidence = json.dumps(evidence, ensure_ascii=False)

    return {
        "domain": domain,
        "building": building,
        "floor": floor,
        "place": place,
        "near_entrance": near_entrance,
        "near_exit": near_exit,
        "confidence": confidence,
        "evidence": evidence,
    }


# -----------------------------------------------------------------------------
# Task decomposition validation
# -----------------------------------------------------------------------------

VALID_WORKFLOW_PHASES = {
    "exit_nav",
    "outdoor_route",
    "entrance_grounding",
    "post_entry_nav",
    "floor_transition",
    "done",
    "unknown",
}

VALID_TARGET_TYPES = {"building", "floor", "poi", "coords", "unknown", ""}
VALID_PREFERRED_SKILLS = {"uninavid", "socialnav", "omninav", "unknown", ""}


def validate_task_plan_json(data: Any) -> Dict[str, Any]:
    """Validate and normalize a task-plan JSON object from an LLM.

    The LLM returns a list of subtasks. We validate the first non-done
    subtask as the active one and keep the rest for future phases.
    """
    if not isinstance(data, dict):
        raise ValueError(f"task plan must be a JSON object, got {type(data).__name__}")

    subtasks_raw = data.get("subtasks", data.get("plan"))
    if not isinstance(subtasks_raw, list) or not subtasks_raw:
        raise ValueError("task plan must contain a non-empty 'subtasks' list")

    normalized_subtasks: List[Dict[str, Any]] = []
    for idx, raw in enumerate(subtasks_raw):
        if not isinstance(raw, dict):
            raise ValueError(f"subtask {idx} must be an object")

        phase = str(raw.get("workflow_phase", "unknown")).lower()
        if phase not in VALID_WORKFLOW_PHASES:
            phase = "unknown"

        target_type = str(raw.get("target_type", "")).lower()
        if target_type not in VALID_TARGET_TYPES:
            target_type = ""

        target = raw.get("target", "")
        target_xy = raw.get("target_xy")
        if isinstance(target_xy, (list, tuple)) and len(target_xy) >= 2:
            target_xy = [float(target_xy[0]), float(target_xy[1])]
        else:
            target_xy = None

        preferred_policy = str(raw.get("preferred_policy", "")).lower()
        if preferred_policy not in VALID_PREFERRED_SKILLS:
            preferred_policy = ""

        instruction = str(raw.get("instruction", "")).strip()
        confidence = _clamp(float(raw.get("confidence", 0.0)))
        rationale = str(raw.get("rationale", "")).strip()

        normalized_subtasks.append({
            "workflow_phase": phase,
            "target_type": target_type,
            "target": target,
            "target_xy": target_xy,
            "preferred_policy": preferred_policy,
            "instruction": instruction,
            "confidence": confidence,
            "rationale": rationale,
        })

    return {"subtasks": normalized_subtasks}


def validate_grounded_goal_json(data: Any) -> Dict[str, Any]:
    """Validate and normalize a grounded-goal JSON object from an LLM."""
    if not isinstance(data, dict):
        raise ValueError(f"grounded goal must be a JSON object, got {type(data).__name__}")

    target_type = str(data.get("target_type", "")).lower()
    if target_type not in VALID_TARGET_TYPES:
        target_type = ""

    target = str(data.get("target", "")).strip()
    target_xy = data.get("target_xy")
    if isinstance(target_xy, (list, tuple)) and len(target_xy) >= 2:
        target_xy = [float(target_xy[0]), float(target_xy[1])]
    else:
        target_xy = None

    confidence = _clamp(float(data.get("confidence", 0.0)))
    rationale = str(data.get("rationale", "")).strip()

    return {
        "target_type": target_type,
        "target": target,
        "target_xy": target_xy,
        "confidence": confidence,
        "rationale": rationale,
    }


def format_validation_error(errors: List[str]) -> str:
    return "; ".join(errors) if errors else "valid"
