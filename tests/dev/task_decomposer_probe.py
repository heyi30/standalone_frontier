#!/usr/bin/env python3
"""Probe task decomposition with a rule, LLM, or hybrid backend."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

from i2o2i_nav.common.types import LocationState
from i2o2i_nav.coordinator.task_decomposer import create_task_decomposer


def _load_mapping(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        if file_path.suffix.lower() == ".json":
            data = json.load(f)
        else:
            data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{file_path} must contain a mapping/object")
    return data


def _build_location_state(args: argparse.Namespace) -> LocationState:
    data = _load_mapping(args.location_state)
    overrides = {
        "domain_state": args.domain,
        "building_state": args.building,
        "floor_state": args.floor,
        "place_state": args.place,
        "workflow_phase": args.workflow_phase,
        "confidence": args.confidence,
    }
    for key, value in overrides.items():
        if value is not None:
            data[key] = value
    return LocationState.from_dict(data)


def _merge_cli_config(args: argparse.Namespace) -> Dict[str, Any]:
    config = _load_mapping(args.config)
    if args.backend:
        config["backend"] = args.backend

    scene_metadata = _load_mapping(args.scene_metadata)
    if scene_metadata:
        config["scene_metadata"] = scene_metadata

    llm_config = dict(config.get("llm", {}) or {})
    for key in ("provider", "model", "base_url", "api_key", "api_key_env", "env_prefix"):
        value = getattr(args, key)
        if value is not None:
            llm_config[key] = value
    if args.timeout_sec is not None:
        llm_config["timeout_sec"] = args.timeout_sec
    if args.temperature is not None:
        llm_config["temperature"] = args.temperature
    if args.max_tokens is not None:
        llm_config["max_tokens"] = args.max_tokens
    if llm_config:
        config["llm"] = llm_config

    return config


def _client_available(decomposer: Any) -> bool | None:
    client = getattr(decomposer, "client", None)
    if client is None and hasattr(decomposer, "llm"):
        client = getattr(decomposer.llm, "client", None)
    if client is None:
        return None
    return bool(client.is_available())


def _source_of(data: Dict[str, Any] | None) -> str:
    if not data:
        return ""
    return str(data.get("source", ""))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Call the task decomposer and print grounded goal plus task plan as JSON."
    )
    parser.add_argument("--instruction", required=True, help="Natural-language navigation instruction.")
    parser.add_argument("--backend", choices=["rule", "llm", "hybrid"], default="llm")
    parser.add_argument("--config", help="Optional JSON/YAML decomposer config.")
    parser.add_argument("--scene-metadata", help="Optional JSON/YAML scene metadata.")
    parser.add_argument("--location-state", help="Optional JSON/YAML LocationState input.")

    parser.add_argument("--domain", choices=["indoor", "outdoor", "transition", "semi_outdoor", "unknown"])
    parser.add_argument("--building", choices=["source_building", "target_building", "other_building", "unknown"])
    parser.add_argument("--floor")
    parser.add_argument("--place")
    parser.add_argument(
        "--workflow-phase",
        choices=["exit_nav", "outdoor_route", "entrance_grounding", "post_entry_nav", "floor_transition", "recovery", "done"],
    )
    parser.add_argument("--confidence", type=float)

    parser.add_argument("--provider", help="LLM provider: openai, kimi, qwen, deepseek, anthropic, etc.")
    parser.add_argument("--model", help="LLM model name.")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL.")
    parser.add_argument("--api-key", help="API key value. Prefer --api-key-env for shared shells.")
    parser.add_argument("--api-key-env", help="Environment variable containing the API key.")
    parser.add_argument("--env-prefix", help="Env prefix, e.g. OPENAI, KIMI, QWEN.")
    parser.add_argument("--timeout-sec", type=float)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--strict-api", action="store_true", help="Fail if the LLM client is not configured.")
    parser.add_argument("--output", help="Optional JSON output file.")

    args = parser.parse_args()

    config = _merge_cli_config(args)
    location_state = _build_location_state(args)
    scene_metadata = dict(config.get("scene_metadata", {}) or {})
    decomposer = create_task_decomposer(config)

    client_available = _client_available(decomposer)
    if args.strict_api and args.backend in {"llm", "hybrid"} and not client_available:
        raise RuntimeError(
            "LLM client is not configured. Set provider/model and an API key, "
            "or pass --api-key-env / --env-prefix."
        )

    goal = decomposer.resolve_goal(args.instruction, location_state, scene_metadata)
    plan = decomposer.decompose(args.instruction, location_state, goal)

    goal_source = _source_of(goal.evidence)
    plan_source = _source_of(plan.evidence)
    if args.strict_api and args.backend in {"llm", "hybrid"}:
        if goal_source != "llm" or plan_source != "llm":
            raise RuntimeError(
                "Strict API requested, but task decomposition did not fully use the LLM "
                f"(goal_source={goal_source or '<empty>'}, plan_source={plan_source or '<empty>'})."
            )

    result = {
        "backend": config.get("backend", args.backend),
        "diagnostics": {
            "client_available": client_available,
            "goal_source": goal_source,
            "plan_source": plan_source,
        },
        "location_state": location_state.to_dict(),
        "scene_metadata": scene_metadata,
        "grounded_goal": goal.to_dict(),
        "task_plan": plan.to_dict(),
    }

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"task_decomposer_probe failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
