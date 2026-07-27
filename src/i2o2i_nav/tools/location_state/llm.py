"""LLM-based location state estimator."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import BuildingState, DomainState, LocationState, Observation, WorkflowPhase
from .base import LocationStateEstimatorProtocol
from i2o2i_nav.llm.factory import create_llm_client
from i2o2i_nav.llm.image_utils import encode_image_base64, redact_image_base64
from i2o2i_nav.llm.json_utils import extract_json, validate_location_state_json


_logger = get_logger("coordinator.location_state.llm")


SYSTEM_PROMPT = """You are a conservative location-state estimator for an indoor-to-outdoor-to-indoor vision-language navigation agent.
Given the current front-facing camera image and optional simulator metadata, estimate the agent's location state.

Respond with a single JSON object matching this schema:
{
  "domain": "indoor" | "outdoor" | "transition" | "semi_outdoor" | "unknown",
  "building": "source_building" | "target_building" | "other_building" | "unknown",
  "floor": "1F" | "2F" | "3F" | "4F" | "B1" | "outdoor" | "unknown",
  "place": "<short semantic place name, e.g. corridor, lobby, street, plaza, entrance>",
  "near_entrance": true | false,
  "near_exit": true | false,
  "confidence": 0.0 - 1.0,
  "evidence": "<one-sentence visual or metadata rationale>"
}

Field definitions:
- domain: "indoor" if you see walls, ceiling, floor, artificial lighting, furniture,
  corridors, rooms, or staircases. "outdoor" if you see sky, natural light, vegetation,
  roads, sidewalks, open spaces, or building exteriors. "transition" if the agent is
  at a doorway/threshold connecting indoor and outdoor areas. "semi_outdoor" if the
  scene is covered but open to outside (arcade, covered walkway, atrium-like exterior).
  Use "unknown" only when the image and metadata are both ambiguous.
- building: use simulator metadata only as a hint. Return "source_building" or
  "target_building" when metadata or visible signs strongly support it. Return
  "other_building" for a clearly different building. Return "unknown" if unsure.
- floor: infer from visual cues ONLY if explicit — look carefully for floor number
  markers on walls, doors, or elevator/stairwell signage (e.g. "2F", "1F", "B1",
  "Level 2"). These are often small text or stickers. If no explicit floor marker
  is visible, use simulator metadata if present and plausible; otherwise return
  "unknown". For outdoor scenes, return "outdoor".
- near_exit: true ONLY when you see clear evidence of a building exit — an EXIT sign,
  daylight streaming through a doorway, a glass door revealing outdoor scenery, or an
  open door leading directly outside. A generic interior door or a door at the end of
  a hallway is NOT an exit.
- near_entrance: true ONLY when you are near a building entrance from the outside
  (street/plaza side), looking toward the building doorway. If you are already inside,
  near_entrance should typically be false.
- Treat simulator metadata as a hint, not ground truth. If image evidence conflicts
  with metadata, prefer the image and lower confidence.
- Confidence should reflect actionable certainty for workflow switching. Use >=0.8
  only for clear visual/metadata agreement; 0.4-0.7 for plausible but incomplete
  evidence; <0.4 for weak or conflicting evidence.
- If a field cannot be reliably determined, prefer "unknown" or false over guessing.

Only output the JSON object."""


class LLMLocationStateEstimator(LocationStateEstimatorProtocol):
    """Estimate location state using an LLM over front image and metadata."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.llm_config = dict(config.get("llm", {}))
        self.client = create_llm_client(self.llm_config)
        self.send_front_image = bool(config.get("send_front_image", True))
        self.send_metadata_region = bool(config.get("send_metadata_region", True))
        self.image_max_size = int(config.get("image_max_size", 640))
        self.temperature = float(self.llm_config.get("temperature", 0.0))
        self.max_tokens = int(self.llm_config.get("max_tokens", 1024))

    def estimate(
        self,
        observation: Observation,
        sim_region: Optional[Dict[str, Any]] = None,
        current_phase: Optional[WorkflowPhase] = None,
    ) -> LocationState:
        region = sim_region or observation.metadata.get("region", {})
        messages = self._build_messages(observation, region, current_phase)

        start = time.time()
        try:
            raw_response = self.client.chat(
                messages,
                temperature=self.temperature,
                json_mode=True,
            )
            latency_ms = (time.time() - start) * 1000.0
            parsed = extract_json(raw_response)
            validated = validate_location_state_json(parsed)
        except Exception as exc:
            _logger.warning(f"LLM location state failed: {exc}")
            return self._fallback_state(observation, region, current_phase, error=str(exc))

        return self._to_location_state(
            validated,
            observation,
            region,
            current_phase,
            latency_ms=latency_ms,
            raw_response=raw_response,
        )

    def _build_messages(
        self,
        observation: Observation,
        region: Dict[str, Any],
        current_phase: Optional[WorkflowPhase],
    ) -> List[Dict[str, Any]]:
        content: List[Dict[str, Any]] = [
            {"type": "text", "text": self._build_prompt_text(region, current_phase)}
        ]
        if self.send_front_image and observation.rgb_front is not None:
            image_uri = encode_image_base64(
                observation.rgb_front,
                max_size=self.image_max_size,
            )
            content.append({"type": "image_url", "image_url": {"url": image_uri}})

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

    def _build_prompt_text(
        self,
        region: Dict[str, Any],
        current_phase: Optional[WorkflowPhase],
    ) -> str:
        lines = [
            "Estimate the agent location state.",
            f"Current workflow phase: {current_phase.value if current_phase else 'unknown'}",
            "Return only valid JSON. Do not include markdown or explanatory text.",
        ]
        if self.send_metadata_region and region:
            lines.append(f"Simulator region metadata: {region}")
        return "\n".join(lines)

    def _to_location_state(
        self,
        validated: Dict[str, Any],
        observation: Observation,
        region: Dict[str, Any],
        current_phase: Optional[WorkflowPhase],
        latency_ms: float,
        raw_response: str,
    ) -> LocationState:
        domain = validated["domain"]
        building = validated["building"]
        floor = validated["floor"]
        place = validated["place"]

        domain_state = DomainState(domain) if domain in [e.value for e in DomainState] else DomainState.UNKNOWN
        building_state = BuildingState(building) if building in [e.value for e in BuildingState] else BuildingState.UNKNOWN

        evidence = {
            "pose": observation.pose.to_dict(),
            "sim_region": region,
            "source": "llm",
            "llm_confidence": validated["confidence"],
            "llm_evidence": validated["evidence"],
            "latency_ms": latency_ms,
            "model": self.llm_config.get("model", "unknown"),
            "near_entrance": validated["near_entrance"],
            "near_exit": validated["near_exit"],
            "raw_response_preview": redact_image_base64(raw_response)[:500],
        }

        return LocationState(
            domain_state=domain_state,
            building_state=building_state,
            floor_state=floor,
            place_state=place,
            workflow_phase=current_phase or WorkflowPhase.EXIT_NAV,
            confidence=validated["confidence"],
            evidence=evidence,
        )

    def _fallback_state(
        self,
        observation: Observation,
        region: Dict[str, Any],
        current_phase: Optional[WorkflowPhase],
        error: str,
    ) -> LocationState:
        from .rule import RuleLocationStateEstimator

        rule = RuleLocationStateEstimator({})
        state = rule.estimate(observation, region, current_phase)
        state.evidence["source"] = "llm_fallback_rule"
        state.evidence["llm_error"] = error
        state.confidence = max(0.1, state.confidence - 0.2)
        return state
