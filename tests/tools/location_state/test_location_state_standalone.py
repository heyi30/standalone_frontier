#!/usr/bin/env python3
"""Standalone test for the LLM location-state estimator.

Usage:
  # Pass API key on command line (recommended):
  PYTHONPATH=src python3 tests/tools/location_state/test_location_state_standalone.py \
    --api-key sk-...

  # Or set env var:
  export KIMI_API_KEY=sk-...
  PYTHONPATH=src python3 tests/tools/location_state/test_location_state_standalone.py

  # With custom phase and sim hints:
  PYTHONPATH=src python3 tests/tools/location_state/test_location_state_standalone.py \
    --api-key sk-... --phase outdoor_route --domain outdoor
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

# ── repo root (script is at tests/tools/location_state/, 3 levels deep) ────
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO = _SCRIPT_DIR.parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

_DEFAULT_IMAGE = _SCRIPT_DIR / "test_pictures" / "test_001" / "test.png"

from i2o2i_nav.common.types import Observation, Pose, WorkflowPhase
from i2o2i_nav.tools.location_state.llm import LLMLocationStateEstimator


# ── Kimi defaults (api_key is always passed by user) ──────────────────────
_KIMI_BASE_URL = "https://api.moonshot.cn/v1"
_KIMI_MODEL = "moonshot-v1-8k-vision-preview"


def load_image(path: Path, max_size: int = 640) -> np.ndarray:
    """Load an image as an RGB numpy array, resizing so the longer side <= max_size."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return np.array(img, dtype=np.uint8)


def build_config(api_key: str, provider: str = "kimi", model: Optional[str] = None) -> Dict[str, Any]:
    """Build an LLM config dict for the estimator."""
    return {
        "backend": "llm",
        "llm": {
            "provider": provider,
            "api_key": api_key,
            "base_url": _KIMI_BASE_URL,
            "model": model or _KIMI_MODEL,
            "temperature": 0.0,
            "max_tokens": 1024,
        },
        "send_front_image": True,
        "send_metadata_region": True,
        "image_max_size": 640,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Test LLM location-state estimator")
    parser.add_argument(
        "--image", type=Path, default=_DEFAULT_IMAGE,
        help=f"Path to an image file (default: {_DEFAULT_IMAGE})",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Output JSON path (default: <image_dir>/result_<timestamp>.json)",
    )
    parser.add_argument(
        "--api-key", default=None,
        help="Kimi API key (or set KIMI_API_KEY env var)",
    )
    parser.add_argument(
        "--provider", default="kimi",
        help="LLM provider (default: kimi)",
    )
    parser.add_argument(
        "--model", default=None,
        help=f"Model name override (default: {_KIMI_MODEL})",
    )
    parser.add_argument(
        "--phase", default="exit_nav",
        choices=[e.value for e in WorkflowPhase],
        help="Current workflow phase (default: exit_nav)",
    )
    parser.add_argument(
        "--domain", default=None,
        help="Sim region domain hint, e.g. indoor/outdoor (optional)",
    )
    parser.add_argument(
        "--building", default=None,
        help="Sim region building hint, e.g. source/target (optional)",
    )
    parser.add_argument(
        "--floor", default=None,
        help="Sim region floor hint, e.g. 1F (optional)",
    )
    parser.add_argument(
        "--place", default=None,
        help="Sim region place hint, e.g. corridor (optional)",
    )
    args = parser.parse_args()

    # ── resolve API key ───────────────────────────────────────────────────
    api_key = args.api_key or os.environ.get("KIMI_API_KEY", "")
    if not api_key or api_key.startswith("${"):
        print("[ERROR] No API key provided. Use --api-key or set KIMI_API_KEY.")
        return 1

    # ── load image ───────────────────────────────────────────────────────
    image_path: Path = args.image
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        return 1
    print(f"[1] Loading image: {image_path}")
    rgb = load_image(image_path)
    print(f"    shape={rgb.shape} dtype={rgb.dtype}")

    # ── build sim region (optional hint) ──────────────────────────────────
    sim_region: Optional[Dict[str, Any]] = None
    if any([args.domain, args.building, args.floor, args.place]):
        sim_region = {
            "domain": args.domain or "unknown",
            "building": args.building or "unknown",
            "floor": args.floor or "unknown",
            "place": args.place or "unknown",
        }

    obs = Observation(
        rgb_front=rgb,
        pose=Pose(x=0.0, y=0.0, yaw=0.0),
        step=0,
        metadata={"region": sim_region} if sim_region else {},
    )

    # ── create estimator ──────────────────────────────────────────────────
    config = build_config(api_key, args.provider, args.model)
    phase = WorkflowPhase(args.phase)

    print(f"[2] Provider: {args.provider}")
    print(f"    Model:   {config['llm']['model']}")
    print(f"    Phase:   {phase.value}")

    estimator = LLMLocationStateEstimator(config)

    # ── monkey-patch chat() to capture token usage ─────────────────────────
    _usage: Dict[str, int] = {}
    _openai_client = estimator.client.client  # the underlying openai.OpenAI instance
    _orig_chat = estimator.client.chat

    def _chat_with_usage(messages, temperature=0.0, json_mode=False):
        resp = _openai_client.chat.completions.create(
            model=estimator.client.model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"} if json_mode else None,
        )
        usage = resp.usage
        if usage:
            _usage["prompt_tokens"] = usage.prompt_tokens
            _usage["completion_tokens"] = usage.completion_tokens
            _usage["total_tokens"] = usage.total_tokens
        return resp.choices[0].message.content or ""

    estimator.client.chat = _chat_with_usage

    # ── call estimator ────────────────────────────────────────────────────
    print(f"[3] Estimating location state ...")
    t0 = time.perf_counter()
    result = estimator.estimate(obs, sim_region=sim_region, current_phase=phase)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    # restore
    estimator.client.chat = _orig_chat

    # ── build output ──────────────────────────────────────────────────────
    output: Dict[str, Any] = {
        "image": str(image_path),
        "provider": args.provider,
        "model": config["llm"]["model"],
        "phase": phase.value,
        "timing": {
            "wall_ms": round(wall_ms, 1),
            "llm_latency_ms": result.evidence.get("latency_ms", 0),
        },
        "tokens": _usage,
        "result": {
            "domain": result.domain_state.value,
            "building": result.building_state.value,
            "floor": result.floor_state,
            "place": result.place_state,
            "confidence": result.confidence,
            "source": result.evidence.get("source", "?"),
            "near_entrance": result.evidence.get("near_entrance", False),
            "near_exit": result.evidence.get("near_exit", False),
            "latency_ms": result.evidence.get("latency_ms", 0),
            "llm_evidence": result.evidence.get("llm_evidence", ""),
        },
        "evidence": {k: v for k, v in result.evidence.items() if k != "raw_response_preview"},
    }

    # ── write output ──────────────────────────────────────────────────────
    if args.out:
        out_path = args.out
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = image_path.parent / f"result_{ts}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[4] Result written to: {out_path}")

    # ── print summary ─────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  LOCATION STATE ESTIMATE")
    print("=" * 60)
    print(f"  domain:         {result.domain_state.value}")
    print(f"  building:       {result.building_state.value}")
    print(f"  floor:          {result.floor_state}")
    print(f"  place:          {result.place_state}")
    print(f"  confidence:     {result.confidence:.3f}")
    print(f"  source:         {result.evidence.get('source', '?')}")
    print(f"  near_entrance:  {result.evidence.get('near_entrance', '?')}")
    print(f"  near_exit:      {result.evidence.get('near_exit', '?')}")
    print(f"  llm_evidence:   {result.evidence.get('llm_evidence', '?')}")
    print("-" * 60)
    print(f"  wall_ms:        {wall_ms:.1f}")
    _llm_lat = result.evidence.get('latency_ms', 0)
    print(f"  llm_latency_ms: {_llm_lat:.1f}" if isinstance(_llm_lat, (int, float)) else f"  llm_latency_ms: {_llm_lat}")
    if _usage:
        print(f"  prompt_tokens:  {_usage.get('prompt_tokens', '?')}")
        print(f"  completion:     {_usage.get('completion_tokens', '?')}")
        print(f"  total_tokens:   {_usage.get('total_tokens', '?')}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
