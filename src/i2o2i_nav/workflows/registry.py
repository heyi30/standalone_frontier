"""Workflow registry: create workflows from SubTasks."""

from __future__ import annotations

from typing import Any, Dict, Tuple, Type

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.planning_types import SubTask
from i2o2i_nav.common.types import WorkflowPhase
from i2o2i_nav.policy.base import BasePolicy
from i2o2i_nav.policy.registry import create_policy
from i2o2i_nav.workflows.base import Workflow
from i2o2i_nav.workflows.exit_nav import ExitNavWorkflow
from i2o2i_nav.workflows.floor_transition import FloorTransitionWorkflow
from i2o2i_nav.workflows.outdoor_route import OutdoorRouteWorkflow


logger = get_logger("workflows.registry")


class WorkflowRegistry:
    """Maps workflow phases to workflow classes and default skills."""

    DEFAULT_SKILL_MAP = {
        # OmniNav supports both indoor navigation and outdoor route following.
        "floor_transition": "uninavid",
        "exit_nav": "uninavid",
        "outdoor_route": "socialnav",
        "entrance_grounding": "uninavid",
        "post_entry_nav": "uninavid",
    }

    WORKFLOW_MAP: Dict[str, Type[Workflow]] = {
        "floor_transition": FloorTransitionWorkflow,
        "exit_nav": ExitNavWorkflow,
        "outdoor_route": OutdoorRouteWorkflow,
        "entrance_grounding": ExitNavWorkflow,  # placeholder: uses same indoor navigation pattern
        "post_entry_nav": ExitNavWorkflow,  # placeholder
    }

    def __init__(self, task_config: Dict[str, Any], policy_config: Dict[str, Any]):
        self.task_config = task_config
        self.policy_config = policy_config
        self.workflow_cfg = task_config.get("workflows", {})
        self.policy_preferences = task_config.get("coordinator", {}).get("policy_router", {})
        self._cache: Dict[str, Workflow] = {}

    def get_default_skill(self, phase_name: str) -> str:
        return self.policy_preferences.get(f"{phase_name}_skill") or self.DEFAULT_SKILL_MAP.get(phase_name, "mock")

    def create_workflow(self, subtask: SubTask) -> Workflow:
        phase_name = subtask.workflow_phase.value
        if phase_name not in self.WORKFLOW_MAP:
            raise ValueError(f"No workflow registered for phase: {phase_name}")

        skill_name = subtask.preferred_policy or self.get_default_skill(phase_name)
        skill_config = self.policy_config.get(skill_name, {"name": skill_name})
        skill = create_policy(skill_name, skill_config)

        wf_cls = self.WORKFLOW_MAP[phase_name]
        cfg = self._build_workflow_config(subtask)
        workflow = wf_cls(cfg, skill)
        self._cache[phase_name] = workflow
        return workflow

    def get_or_create(self, subtask: SubTask) -> Workflow:
        phase_name = subtask.workflow_phase.value
        if phase_name in self._cache:
            workflow = self._cache[phase_name]
            # Refresh config in case the subtask target changed.
            cfg = self._build_workflow_config(subtask)
            workflow.config.update(cfg)
            if phase_name == "floor_transition":
                workflow.target_floor = str(cfg.get("target_floor", "1F"))
                target = cfg.get("target_xy")
                workflow.target_xy = (float(target[0]), float(target[1])) if target else None
            elif phase_name == "exit_nav":
                target = cfg.get("target_xy")
                workflow.target_xy = (float(target[0]), float(target[1])) if target else None
                workflow.instruction = cfg.get("instruction", workflow.instruction)
            elif phase_name == "outdoor_route":
                workflow.instruction = cfg.get("instruction", workflow.instruction)
                workflow.config["target_building"] = cfg.get("target_building", "")
            return workflow
        return self.create_workflow(subtask)

    def _build_workflow_config(self, subtask: SubTask) -> Dict[str, Any]:
        phase_name = subtask.workflow_phase.value
        base_cfg = dict(self.workflow_cfg.get(phase_name, {}))
        base_cfg["instruction"] = subtask.instruction
        target = subtask.target
        if target.target_xy:
            base_cfg["target_xy"] = list(target.target_xy)
        if target.target_floor:
            base_cfg["target_floor"] = target.target_floor
        if target.target_building:
            base_cfg["target_building"] = target.target_building
        # Outdoor route needs the global route and target building.
        if phase_name == "outdoor_route":
            base_cfg["route"] = self.task_config.get("route", [])
            base_cfg.setdefault("target_building", target.target_building or self.task_config.get("target_building", ""))
        return base_cfg

    def close(self) -> None:
        for workflow in self._cache.values():
            try:
                workflow.skill.close()
            except Exception:
                logger.exception(f"Failed to close skill for {workflow.name}")
        self._cache.clear()
