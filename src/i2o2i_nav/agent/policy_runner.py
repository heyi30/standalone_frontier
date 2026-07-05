"""Skill runner for single-skill tasks.

This is the "fast system": it runs a VLN skill directly against a simulator
without the brain-first planning loop of :class:`i2o2i_nav.agent.i2o2i_agent.I2O2IAgent`.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, Optional

from i2o2i_nav.common.logging import get_logger
from i2o2i_nav.common.types import (
    BuildingState,
    ControlCommand,
    ControlMode,
    DomainState,
    EpisodeSummary,
    FailureType,
    LocationState,
    Pose,
    PolicyRequest,
    PolicyResponse,
    WorkflowPhase,
)
from i2o2i_nav.control.local_controller import LocalController
from i2o2i_nav.recording.event_recorder import EventRecorder
import numpy as np

from i2o2i_nav.recording.frame_recorder import FrameRecorder
from i2o2i_nav.recording.video_recorder import VideoRecorder
from i2o2i_nav.sim.base import BaseSimulator
from i2o2i_nav.sim.factory import create_simulator
from i2o2i_nav.policy.base import BasePolicy
from i2o2i_nav.policy.registry import create_policy


logger = get_logger("agent.policy_runner")


class PolicyRunner:
    """Run a single episode with a policy and a simulator."""

    def __init__(self, task_config: Dict[str, Any], out_dir: Path):
        self.task_config = task_config
        self.out_dir = Path(out_dir)
        self.episode_id = task_config.get("episode_id", "unknown")
        self.recorder = EventRecorder(self.out_dir, self.episode_id)
        runner_cfg = task_config.get("runner", {})
        self.record_frame_images = bool(runner_cfg.get("record_frame_images", True))
        self.frame_recorder = FrameRecorder(self.out_dir, save_images=self.record_frame_images)
        video_fps = float(runner_cfg.get("video_fps", 10.0))
        self.video_recorder = VideoRecorder(self.out_dir, fps=int(round(video_fps)))
        self.sim: Optional[BaseSimulator] = None
        self.skill: Optional[BasePolicy] = None
        self.controller = LocalController(task_config.get("controller", {}))
        self.summary = EpisodeSummary(episode_id=self.episode_id)
        self.frame_paths: list[Path] = []
        self.frame_arrays: list[np.ndarray] = []

    def setup(self) -> None:
        sim_config = self.task_config.get("sim", {"backend": "mock"})
        self.sim = create_simulator(sim_config)
        skill_config = self.task_config.get("skill", {"name": "mock"})
        self.skill = create_policy(skill_config["name"], skill_config)
        self.skill.reset()

    def run(self, max_steps: int = 100) -> EpisodeSummary:
        if self.sim is None or self.skill is None:
            self.setup()
        assert self.sim is not None and self.skill is not None

        episode_cfg = {
            "scene_id": self.task_config.get("scene_id", "mock_default"),
            "start_pose": self.task_config.get("start_pose", {}),
            "goal_xyz": self.task_config.get("goal_xyz"),
        }
        obs = self.sim.reset(episode_cfg)
        self.recorder.log_event("episode_start", {"task_config": self._safe_task_config()})
        self._record_frame(obs)

        goal_name = self.task_config.get("goal_name", "target")
        goal_threshold = float(self.task_config.get("goal_threshold", 0.5))
        instruction = self.task_config.get("instruction", "")

        target_xy = self._resolve_target_xy()
        logger.info(
            f"PolicyRunner target_xy={target_xy} "
            f"(target_xy={self.task_config.get('target_xy')}, "
            f"target_pose={self.task_config.get('target_pose')}, "
            f"goal_xyz={self.task_config.get('goal_xyz')})"
        )
        location_state = self._build_location_state()

        for step in range(max_steps):
            self.summary.num_steps = step + 1
            self.recorder.log_step_start(step, obs)

            request = PolicyRequest(
                instruction=instruction,
                observation=obs.copy(),
                location_state=location_state,
                target_xy=target_xy,
                target_building=self.task_config.get("target_building", ""),
                target_poi=self.task_config.get("target_poi", ""),
                metadata={"goal_name": goal_name, "step": step},
            )
            self.recorder.log_skill_request(request)

            t0 = time.time()
            response = self.skill.act(request)
            latency = time.time() - t0
            response.latency_sec = latency
            self.summary.num_skill_calls += 1
            self.summary.total_skill_latency_sec += latency
            self.recorder.log_skill_response(response)

            if response.service_error:
                logger.error(
                    f"Skill service error at step {step}: {response.service_error}; "
                    f"latency={response.latency_sec:.4f}s; "
                    f"raw_output_keys={list(response.raw_output.keys()) if response.raw_output else []}"
                )
                self.recorder.log_progress_warning(
                    "service_error",
                    f"Skill service error: {response.service_error}",
                )
                self.summary.failure_type = FailureType.SERVICE_ERROR
                break

            command = self.controller.update(response)
            self.recorder.log_controller_action(command)

            obs = self.sim.step(command)
            self._record_frame(obs)

            dist = self.sim.distance_to_goal(goal_name)
            if dist <= goal_threshold:
                self.summary.success = True
                self.recorder.log_workflow_event("single_skill", "completed", {"distance": dist})
                break
            if response.stop:
                self.recorder.log_progress_warning(
                    "skill_stop",
                    f"Skill requested stop at distance={dist:.2f}m but goal not reached; continuing",
                )

        else:
            self.recorder.log_progress_warning("max_steps", f"Reached max_steps={max_steps}")
            self.summary.failure_type = FailureType.TIMEOUT

        logger.info(
            f"PolicyRunner finished: success={self.summary.success}, "
            f"failure_type={self.summary.failure_type.value}, "
            f"num_steps={self.summary.num_steps}, "
            f"num_skill_calls={self.summary.num_skill_calls}"
        )
        self._record_final_pose(obs)
        self.summary.trace_path = str(self.recorder.trace_path)
        self.summary.report_path = str(self.recorder.report_path)
        self.video_recorder.write_video(self.frame_arrays, "video.mp4")
        self.recorder.write_summary(self.summary)
        self.recorder.write_report(self.summary)
        return self.summary

    def close(self) -> None:
        if self.skill is not None:
            self.skill.close()
        if self.sim is not None:
            self.sim.close()
        self.recorder.close()

    def _record_frame(self, obs) -> None:
        path = self.frame_recorder.record(obs.rgb_front, obs.step)
        self.frame_paths.append(path)
        self.frame_arrays.append(obs.rgb_front)

    def _record_final_pose(self, obs) -> None:
        metadata = dict(obs.metadata or {})
        final_pose = {
            "x": float(obs.pose.x),
            "y": float(obs.pose.y),
            "z": float(metadata.get("z", self.task_config.get("start_pose", {}).get("z", 0.0))),
            "yaw": float(obs.pose.yaw),
            "yaw_deg": float(math.degrees(obs.pose.yaw)),
        }
        if "pitch_rad" in metadata:
            final_pose["pitch_rad"] = float(metadata["pitch_rad"])
        if "roll_rad" in metadata:
            final_pose["roll_rad"] = float(metadata["roll_rad"])
        self.summary.metadata["final_pose"] = final_pose
        self.recorder.log_event(
            "episode_end",
            {
                "success": self.summary.success,
                "failure_type": self.summary.failure_type.value,
                "final_pose": final_pose,
            },
        )

    def _resolve_target_xy(self) -> Optional[tuple[float, float]]:
        target = self.task_config.get("target_xy")
        if target is not None:
            return (float(target[0]), float(target[1]))
        target_pose = self.task_config.get("target_pose")
        if target_pose is not None:
            return (float(target_pose["x"]), float(target_pose["y"]))
        return None

    def _build_location_state(self) -> LocationState:
        """Build a location state from task config for skill context."""
        sim_cfg = self.task_config.get("sim", {})
        try:
            domain = DomainState(sim_cfg.get("env_kind", "unknown"))
        except ValueError:
            domain = DomainState.UNKNOWN

        building_hint = sim_cfg.get("building_hint", "unknown")
        try:
            building = BuildingState(building_hint)
        except ValueError:
            building = BuildingState.UNKNOWN

        phase_str = self.task_config.get("phase", "exit_nav")
        try:
            phase = WorkflowPhase(phase_str)
        except ValueError:
            phase = WorkflowPhase.EXIT_NAV

        return LocationState(
            domain_state=domain,
            building_state=building,
            floor_state=str(sim_cfg.get("floor_hint", "unknown")),
            place_state=str(sim_cfg.get("place_hint", "unknown")),
            workflow_phase=phase,
        )

    def _safe_task_config(self) -> Dict[str, Any]:
        """Return a redacted, serializable copy of task config for trace."""
        from i2o2i_nav.common.utils import redact_sensitive
        return redact_sensitive({k: v for k, v in self.task_config.items() if k != "instruction"})
