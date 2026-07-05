"""Rule-based task decomposition and goal grounding for I2O2I-Nav."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.planning_types import GroundedGoal, SubTask, TaskPlan
from i2o2i_nav.common.types import BuildingState, DomainState, LocationState, WorkflowPhase
from i2o2i_nav.tools.memory import LongHorizonMemory
from .base import TaskDecomposerProtocol


logger = get_logger("coordinator.task_decomposer.rule")


class RuleTaskDecomposer(TaskDecomposerProtocol):
    """Decompose a natural-language instruction into a TaskPlan.

    First implementation is rule-based; it uses scene metadata (POIs, buildings,
    floors) when available and falls back to conservative blocking when a target
    cannot be grounded.
    """

    DEFAULT_EXIT_FLOOR = "1F"

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.scene_metadata = config.get("scene_metadata", {})
        self.policy_preferences = config.get("policy_preferences", {
            "floor_transition": "uninavid",
            "exit_nav": "uninavid",
            "outdoor_route": "socialnav",
            "entrance_grounding": "uninavid",
            "post_entry_nav": "uninavid",
        })
        self.exit_floor = str(self.scene_metadata.get("exit_floor", self.DEFAULT_EXIT_FLOOR))

    def resolve_goal(
        self,
        instruction: str,
        location_state: LocationState,
        map_context: Optional[Dict[str, Any]] = None,
        memory: Optional[LongHorizonMemory] = None,
    ) -> GroundedGoal:
        """Ground a natural-language instruction to a semantic target."""
        context = map_context or self.scene_metadata
        pois = context.get("pois", [])

        # 1. Try direct POI name / type match.
        best_poi = self._match_poi(instruction, pois)
        if best_poi:
            return GroundedGoal(
                raw_instruction=instruction,
                target_name=best_poi.get("name", ""),
                target_type=best_poi.get("type", "poi"),
                target_building=best_poi.get("building", ""),
                target_floor=str(best_poi.get("floor", "")),
                target_place=best_poi.get("place", ""),
                target_xy=tuple(best_poi["xy"]) if "xy" in best_poi else None,
                confidence=0.9,
                evidence={"match": "poi", "poi": best_poi},
            )

        # 2. Try to infer a target building from the instruction.
        target_building = self._extract_building(instruction, context)
        if target_building:
            return GroundedGoal(
                raw_instruction=instruction,
                target_name=target_building,
                target_type="building",
                target_building=target_building,
                target_floor="",
                target_place="",
                target_xy=None,
                confidence=0.6,
                evidence={"match": "building_name"},
            )

        # 3. If the task context contains a known target building, ground to it
        #    even when the instruction does not name it explicitly.
        context_target_building = context.get("target_building", "")
        if context_target_building:
            return GroundedGoal(
                raw_instruction=instruction,
                target_name=context_target_building,
                target_type="building",
                target_building=context_target_building,
                target_floor="",
                target_place="",
                target_xy=None,
                confidence=0.7,
                evidence={"match": "context_target_building"},
            )

        # 4. Fall back to the raw instruction as an ungrounded outdoor goal.
        #    The agent should ask for clarification rather than fabricate a POI.
        return GroundedGoal(
            raw_instruction=instruction,
            target_name=instruction,
            target_type="unknown",
            target_building="",
            target_floor="",
            target_place="",
            target_xy=None,
            confidence=0.0,
            evidence={"match": "ungrounded", "status": "needs_clarification"},
        )

    def decompose(
        self,
        instruction: str,
        location_state: LocationState,
        grounded_goal: GroundedGoal,
        memory: Optional[LongHorizonMemory] = None,
    ) -> TaskPlan:
        """Create a TaskPlan from the current state and grounded goal."""
        subtasks: List[SubTask] = []
        current_domain = location_state.domain_state
        current_floor = str(location_state.floor_state)
        current_building = location_state.building_state

        # Determine target floor: the floor we need to be on to leave the source
        # building, or the floor of an indoor target.
        target_floor = grounded_goal.target_floor or self.exit_floor

        # 1. Floor transition: needed when we are indoors but not on the exit floor.
        #    Do not use the final POI xy; the skill / workflow config provides the
        #    stairwell/elevator target for this building.
        if current_domain == DomainState.INDOOR and current_floor != target_floor and current_floor != "unknown":
            subtasks.append(self._make_subtask(
                index=len(subtasks),
                phase=WorkflowPhase.FLOOR_TRANSITION,
                instruction=f"Go from floor {current_floor} to floor {target_floor} so that we can leave the building.",
                target=GroundedGoal(
                    raw_instruction=instruction,
                    target_name=f"floor_{target_floor}",
                    target_type="floor",
                    target_building=current_building.value if current_building else "",
                    target_floor=target_floor,
                    target_place="stairwell_or_elevator",
                    target_xy=None,
                    confidence=0.8,
                ),
            ))

        # 2. Exit navigation: needed when we are still inside (or in transition).
        #    The building exit xy comes from workflow config, not the final POI.
        if current_domain in (DomainState.INDOOR, DomainState.TRANSITION, DomainState.UNKNOWN):
            subtasks.append(self._make_subtask(
                index=len(subtasks),
                phase=WorkflowPhase.EXIT_NAV,
                instruction="Find the exit and leave the source building.",
                target=GroundedGoal(
                    raw_instruction=instruction,
                    target_name="source_building_exit",
                    target_type="entrance",
                    target_building=current_building.value if current_building else "",
                    target_floor=target_floor,
                    target_place="exit",
                    target_xy=None,
                    confidence=0.8,
                ),
            ))

        # 3. Outdoor route: needed whenever the target is not the current building
        #    and we are (or will be) outdoors.
        need_outdoor = (
            grounded_goal.target_building
            and current_building != BuildingState.TARGET_BUILDING
        ) or grounded_goal.target_type in ("poi", "building", "outdoor_goal", "unknown")

        if need_outdoor:
            subtasks.append(self._make_subtask(
                index=len(subtasks),
                phase=WorkflowPhase.OUTDOOR_ROUTE,
                instruction=f"Follow the outdoor route toward {grounded_goal.target_name or 'the target'}.",
                target=GroundedGoal(
                    raw_instruction=instruction,
                    target_name=grounded_goal.target_name,
                    target_type="outdoor_goal",
                    target_building=grounded_goal.target_building,
                    target_floor="outdoor",
                    target_place=grounded_goal.target_place,
                    target_xy=grounded_goal.target_xy,
                    confidence=grounded_goal.confidence,
                ),
            ))

        # 4. Entrance grounding / post-entry nav: needed for indoor targets in a
        #    target building. Skip if the goal is purely outdoor, ungrounded, or
        #    if the POI metadata does not explicitly require entry.
        requires_entry = (
            grounded_goal.target_type == "place"
            or grounded_goal.evidence.get("requires_entry", False)
        )
        if grounded_goal.target_building and requires_entry:
            subtasks.append(self._make_subtask(
                index=len(subtasks),
                phase=WorkflowPhase.ENTRANCE_GROUNDING,
                instruction=f"Locate the entrance of {grounded_goal.target_building} and confirm it is the correct building.",
                target=GroundedGoal(
                    raw_instruction=instruction,
                    target_name=grounded_goal.target_building,
                    target_type="entrance",
                    target_building=grounded_goal.target_building,
                    target_floor=grounded_goal.target_floor,
                    target_place="entrance",
                    target_xy=grounded_goal.target_xy,
                    confidence=grounded_goal.confidence,
                ),
            ))
            subtasks.append(self._make_subtask(
                index=len(subtasks),
                phase=WorkflowPhase.POST_ENTRY_NAV,
                instruction=f"Enter {grounded_goal.target_building} and reach {grounded_goal.target_name}.",
                target=GroundedGoal(
                    raw_instruction=instruction,
                    target_name=grounded_goal.target_name,
                    target_type="poi",
                    target_building=grounded_goal.target_building,
                    target_floor=grounded_goal.target_floor,
                    target_place=grounded_goal.target_place,
                    target_xy=grounded_goal.target_xy,
                    confidence=grounded_goal.confidence,
                ),
            ))

        # If we cannot ground the goal at all, mark the first actionable subtask blocked.
        if grounded_goal.target_type == "unknown" and subtasks:
            subtasks[0].status = "blocked"
            subtasks[0].preconditions.append("goal_must_be_grounded")

        rationale = (
            f"Current domain={current_domain.value}, floor={current_floor}, "
            f"building={current_building.value}; goal type={grounded_goal.target_type}, "
            f"confidence={grounded_goal.confidence:.2f}."
        )

        return TaskPlan(
            task_id=self._task_id(instruction),
            raw_instruction=instruction,
            subtasks=subtasks,
            current_index=0,
            version=1,
            rationale=rationale,
        )

    def _make_subtask(
        self,
        index: int,
        phase: WorkflowPhase,
        instruction: str,
        target: GroundedGoal,
    ) -> SubTask:
        phase_name = phase.value
        preferred_policy = self.policy_preferences.get(phase_name, "uninavid")
        return SubTask(
            subtask_id=f"subtask_{index:03d}_{phase_name}",
            workflow_phase=phase,
            instruction=instruction,
            target=target,
            preferred_policy=preferred_policy,
            preconditions=[f"can_enter_{phase_name}"],
            completion_criteria=[f"verifier_confirms_{phase_name}"],
            required_evidence=["location_state"],
            status="pending",
        )

    def _match_poi(self, instruction: str, pois: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not pois:
            return None
        text = instruction.lower()
        for poi in pois:
            name = str(poi.get("name", "")).lower()
            place = str(poi.get("place", "")).lower()
            if name and (name in text or text in name):
                return poi
            if place and (place in text or text in place):
                return poi
        # Fuzzy: any token overlap for non-trivial words.
        tokens = {t for t in re.split(r"[^\w]+", text) if len(t) > 1}
        best: Optional[Dict[str, Any]] = None
        best_score = 0
        for poi in pois:
            name = str(poi.get("name", "")).lower()
            poi_tokens = {t for t in re.split(r"[^\w]+", name) if len(t) > 1}
            score = len(tokens & poi_tokens)
            if score > best_score:
                best_score = score
                best = poi
        return best if best_score > 0 else None

    def _extract_building(self, instruction: str, context: Dict[str, Any]) -> str:
        buildings = context.get("buildings", [])
        text = instruction.lower()
        for b in buildings:
            name = str(b).lower()
            if name in text:
                return str(b)
        # Also check source/target building hints from context.
        for key in ("target_building", "source_building"):
            val = context.get(key, "")
            if val and str(val).lower() in text:
                return str(val)
        return ""

    def _task_id(self, instruction: str) -> str:
        return f"task_{hashlib.md5(instruction.encode('utf-8')).hexdigest()[:8]}"
