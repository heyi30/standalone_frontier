#!/usr/bin/env python3
"""Standalone test for the LLM task decomposer (goal grounding + decomposition).

Usage:
  # Default: uses test_cases/test_001/input.json
  PYTHONPATH=src python3 tests/tools/task_decomposer/test_task_decomposer_standalone.py \
    --api-key sk-...

  # Custom input file:
  PYTHONPATH=src python3 tests/tools/task_decomposer/test_task_decomposer_standalone.py \
    --api-key sk-... --input tests/tools/task_decomposer/test_cases/test_002/input.json

  # Inline params (no input file):
  PYTHONPATH=src python3 tests/tools/task_decomposer/test_task_decomposer_standalone.py \
    --api-key sk-... \
    --instruction "去星巴克" --domain indoor --building source --floor 2F --place corridor
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

# ── repo root (script is at tests/tools/task_decomposer/, 3 levels deep) ────
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO = _SCRIPT_DIR.parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

_DEFAULT_INPUT = _SCRIPT_DIR / "test_cases" / "test_001" / "input.json"

from i2o2i_nav.common.types import DomainState, BuildingState, LocationState
from i2o2i_nav.tools.task_decomposer.llm import LLMTaskDecomposer

# ── Kimi defaults ─────────────────────────────────────────────────────────
_KIMI_BASE_URL = "https://api.moonshot.cn/v1"
_KIMI_MODEL = "moonshot-v1-8k"


def build_config(api_key: str, provider: str = "kimi", model: Optional[str] = None) -> Dict[str, Any]:
    """Build config dict for LLMTaskDecomposer."""
    return {
        "backend": "llm",
        "llm": {
            "provider": provider,
            "api_key": api_key,
            "base_url": _KIMI_BASE_URL,
            "model": model or _KIMI_MODEL,
            "temperature": 0.1,
            "max_tokens": 2048,
        },
        "validation": {
            "fallback_to_rule_on_error": True,
            "allow_blocked_unknown_goal": True,
            "min_goal_confidence": 0.35,
            "min_plan_confidence": 0.35,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Test LLM task decomposer")
    parser.add_argument(
        "--input", type=Path, default=None,
        help=f"JSON input file (default: {_DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--api-key", default=None,
        help="Kimi API key (or set KIMI_API_KEY env var)",
    )
    parser.add_argument(
        "--instruction", default=None,
        help="Task instruction (overrides input file)",
    )
    parser.add_argument(
        "--domain", default=None,
        choices=[e.value for e in DomainState],
        help="Location domain (overrides input file)",
    )
    parser.add_argument(
        "--building", default=None,
        choices=[e.value for e in BuildingState],
        help="Location building (overrides input file)",
    )
    parser.add_argument(
        "--floor", default=None,
        help="Location floor, e.g. 1F (overrides input file)",
    )
    parser.add_argument(
        "--place", default=None,
        help="Location place, e.g. corridor (overrides input file)",
    )
    args = parser.parse_args()

    # ── resolve API key ───────────────────────────────────────────────────
    api_key = args.api_key or os.environ.get("KIMI_API_KEY", "")
    if not api_key or api_key.startswith("${"):
        print("[ERROR] No API key provided. Use --api-key or set KIMI_API_KEY.")
        return 1

    # ── resolve input ─────────────────────────────────────────────────────
    input_path: Optional[Path] = args.input
    if input_path is None:
        input_path = _DEFAULT_INPUT

    if input_path.exists():
        input_data = json.loads(input_path.read_text(encoding="utf-8"))
        print(f"[1] Loading input: {input_path}")
    else:
        if not args.instruction:
            print(f"[ERROR] Input file not found ({input_path}) and no --instruction provided.")
            return 1
        input_data = {}

    instruction = args.instruction or input_data.get("instruction", "")
    loc = input_data.get("location_state", {})
    map_context = input_data.get("map_context", {})

    domain = args.domain or loc.get("domain", "indoor")
    building = args.building or loc.get("building", "unknown")
    floor = args.floor or loc.get("floor", "unknown")
    place = args.place or loc.get("place", "unknown")

    location_state = LocationState(
        domain_state=DomainState(domain) if domain in [e.value for e in DomainState] else DomainState.UNKNOWN,
        building_state=BuildingState(building) if building in [e.value for e in BuildingState] else BuildingState.UNKNOWN,
        floor_state=floor,
        place_state=place,
    )

    print(f"    instruction: {instruction}")
    print(f"    location:    domain={domain} building={building} floor={floor} place={place}")

    # ── create decomposer ─────────────────────────────────────────────────
    config = build_config(api_key)
    decomposer = LLMTaskDecomposer(config)

    # ── monkey-patch to capture token usage ───────────────────────────────
    _usage: Dict[str, Any] = {}
    _openai_client = decomposer.client.client
    _orig_chat = decomposer.client.chat

    def _chat_with_usage(messages, temperature=0.0, json_mode=False):
        resp = _openai_client.chat.completions.create(
            model=decomposer.client.model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"} if json_mode else None,
        )
        usage = resp.usage
        if usage:
            _usage["prompt_tokens"] = _usage.get("prompt_tokens", 0) + usage.prompt_tokens
            _usage["completion_tokens"] = _usage.get("completion_tokens", 0) + usage.completion_tokens
            _usage["total_tokens"] = _usage.get("total_tokens", 0) + usage.total_tokens
        return resp.choices[0].message.content or ""

    decomposer.client.chat = _chat_with_usage

    # ── step 1: combined LLM call (goal + plan in one request) ───────────
    print(f"\n[2] Combined call (goal + plan in one request) ...")
    t0 = time.perf_counter()
    goal = decomposer.resolve_goal(instruction, location_state, map_context)
    llm_ms = goal.evidence.get("latency_ms", 0)

    print(f"    target:      {goal.target_name}")
    print(f"    target_type: {goal.target_type}")
    print(f"    confidence:  {goal.confidence:.3f}")
    print(f"    llm_call_ms: {llm_ms:.1f}" if isinstance(llm_ms, (int, float)) else f"    llm_call_ms: {llm_ms}")

    # ── step 2: decompose (returns cached plan, zero extra API call) ──────
    print(f"\n[3] Decompose (cached, no API call) ...")
    plan = decomposer.decompose(instruction, location_state, goal)

    print(f"    source:      {plan.evidence.get('source', '?')}")
    print(f"    subtasks:    {len(plan.subtasks)}")
    for i, st in enumerate(plan.subtasks):
        print(f"    [{i}] {st.workflow_phase.value} → {st.target.target_name} "
              f"(policy={st.preferred_policy}, conf={st.target.confidence:.2f})")
    print(f"    rationale:   {plan.rationale}")

    # ── restore client ────────────────────────────────────────────────────
    decomposer.client.chat = _orig_chat

    # ── write output ──────────────────────────────────────────────────────
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = input_path.parent if input_path.exists() else Path.cwd()
    out_path = out_dir / f"result_{ts}.json"

    output: Dict[str, Any] = {
        "instruction": instruction,
        "location_state": {
            "domain": domain,
            "building": building,
            "floor": floor,
            "place": place,
        },
        "map_context": map_context,
        "goal": {
            "target_name": goal.target_name,
            "target_type": goal.target_type,
            "target_xy": list(goal.target_xy) if goal.target_xy else None,
            "confidence": goal.confidence,
            "evidence": goal.evidence,
        },
        "plan": {
            "rationale": plan.rationale,
            "subtasks": [
                {
                    "phase": st.workflow_phase.value,
                    "instruction": st.instruction,
                    "target": st.target.target_name,
                    "target_type": st.target.target_type,
                    "policy": st.preferred_policy,
                    "confidence": st.target.confidence,
                }
                for st in plan.subtasks
            ],
            "evidence": plan.evidence,
        },
        "timing": {
            "llm_call_ms": round(llm_ms, 1) if isinstance(llm_ms, (int, float)) else llm_ms,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        },
        "tokens": _usage,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n[4] Result written to: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
