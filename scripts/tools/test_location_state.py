#!/usr/bin/env python3
"""Standalone test for the LLM location-state estimator.

Usage:
  # 1) Set credentials (one of these):
  export KIMI_API_KEY=sk-...
  export KIMI_BASE_URL=https://api.moonshot.cn/v1
  export KIMI_MODEL=moonshot-v1-8k

  # Or for other providers:
  export OPENAI_API_KEY=sk-...  OPENAI_BASE_URL=...  OPENAI_MODEL=gpt-4o

  # 2) Run:
  PYTHONPATH=src python3 scripts/tools/test_location_state.py <image_path> [--provider kimi] [--phase exit_nav]

Examples:
  PYTHONPATH=src python3 scripts/tools/test_location_state.py /tmp/indoor_corridor.jpg
  PYTHONPATH=src python3 scripts/tools/test_location_state.py /tmp/outdoor_street.png --provider openai
  PYTHONPATH=src python3 scripts/tools/test_location_state.py /tmp/doorway.jpg --phase entrance_grounding
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

# ── add src to path so imports work ──────────────────────────────────────
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from i2o2i_nav.common.types import Observation, Pose, WorkflowPhase
from i2o2i_nav.tools.location_state.llm import LLMLocationStateEstimator


def load_image(path: str, max_size: int = 640) -> np.ndarray:
    """Load an image as an RGB numpy array, resizing so the longer side <= max_size."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return np.array(img, dtype=np.uint8)


def build_config(provider: str, model: Optional[str]) -> Dict[str, Any]:
    """Build an LLM config dict matching the KimiClient / OpenAIClient expectation.

    Credentials are read from env vars: {PREFIX}_API_KEY, {PREFIX}_BASE_URL, {PREFIX}_MODEL.
    """
    prefix = provider.upper()
    api_key = None
    base_url = None
    model_name = model

    # Walk through common env-var patterns
    for pfx in (prefix, "KIMI", "OPENAI", "DEEPSEEK", "QWEN"):
        if not api_key:
            api_key = (
                _env(f"{pfx}_API_KEY")
                or _env(f"{pfx}_API_KEY")
            )
        if not base_url:
            base_url = _env(f"{pfx}_BASE_URL")
        if not model_name:
            model_name = _env(f"{pfx}_MODEL")

    # Build the config the estimator expects:
    #   config["llm"] → passed to create_llm_client() → passed to KimiClient/OpenAIClient
    llm_cfg: Dict[str, Any] = {
        "provider": provider,
        "api_key": api_key,
        "base_url": base_url,
        "model": model_name or "moonshot-v1-8k",
        "temperature": 0.0,
        "max_tokens": 1024,
    }

    # Validate
    missing = []
    resolved_api_key = api_key
    if isinstance(resolved_api_key, str) and resolved_api_key.startswith("${"):
        resolved_api_key = None
    if not resolved_api_key:
        missing.append(f"{prefix}_API_KEY")
    if not model_name:
        missing.append(f"{prefix}_MODEL")

    if missing:
        print(f"[ERROR] Missing env vars: {', '.join(missing)}")
        print("Set them or choose a different --provider (kimi / openai / deepseek / qwen).")
        sys.exit(1)

    return {
        "backend": "llm",
        "llm": llm_cfg,
        "send_front_image": True,
        "send_metadata_region": True,
        "image_max_size": 640,
    }


def _env(name: str) -> Optional[str]:
    import os
    val = os.environ.get(name)
    if val and not val.startswith("${"):
        return val
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Test LLM location-state estimator")
    parser.add_argument("image", help="Path to an image file (jpg/png)")
    parser.add_argument(
        "--provider", default="kimi",
        help="LLM provider: kimi, openai, deepseek, qwen (default: kimi)",
    )
    parser.add_argument(
        "--model", default=None,
        help="Model name override (default: read from {PROVIDER}_MODEL env)",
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

    # ── load image ───────────────────────────────────────────────────────
    print(f"[1] Loading image: {args.image}")
    rgb = load_image(args.image)
    print(f"    shape={rgb.shape} dtype={rgb.dtype}")

    # ── build fake observation ────────────────────────────────────────────
    # Build optional sim region metadata (like the simulator would provide)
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
        pose=Pose(x=0.0, y=0.0, z=0.0, yaw=0.0),
        step=0,
        metadata={"region": sim_region} if sim_region else {},
    )

    # ── create estimator ──────────────────────────────────────────────────
    config = build_config(args.provider, args.model)
    phase = WorkflowPhase(args.phase)

    print(f"[2] Provider: {args.provider}")
    print(f"    Model:   {config['llm']['model']}")
    print(f"    Phase:   {phase.value}")

    estimator = LLMLocationStateEstimator(config)

    # ── call estimator ────────────────────────────────────────────────────
    print(f"[3] Estimating location state ...")
    result = estimator.estimate(obs, sim_region=sim_region, current_phase=phase)

    # ── print results ─────────────────────────────────────────────────────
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
    print(f"  latency_ms:     {result.evidence.get('latency_ms', '?'):.1f}")
    print(f"  llm_evidence:   {result.evidence.get('llm_evidence', '?')}")
    print("=" * 60)
    print()

    # Full evidence dict for debugging
    print("[DEBUG] Full evidence dict:")
    evidence_safe = {k: v for k, v in result.evidence.items() if k != "raw_response_preview"}
    print(json.dumps(evidence_safe, indent=2, ensure_ascii=False, default=str))

    return 0


if __name__ == "__main__":
    sys.exit(main())
