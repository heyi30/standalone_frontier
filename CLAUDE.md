# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Interaction Rules

1. **不要擅自 git commit** — 只有在用户明确要求提交时才执行 `git commit`。可以 `git add`/`git mv` 暂存文件，但 commit 动作必须等用户指令。

## Build & Test

```bash
# Editable install
pip install -e .

# Full test suite (uses PYTHONPATH=src via pyproject.toml)
python -m pytest -q

# Single test file
python -m pytest tests/test_agent_brain_loop.py -q

# Lint (optional dev deps)
pip install -e ".[dev]"
ruff check src/i2o2i_nav/
black --check src/i2o2i_nav/
```

## Run Commands

All scripts are under `scripts/run/`. `run_task.py` is the single native entry point:

| Runner | Entry | Purpose |
|--------|-------|---------|
| PolicyRunner | `scripts/run/run_task.py` | Single-skill tasks without `workflows` |
| I2O2IAgent | `scripts/run/run_task.py` | Long-horizon workflow tasks with `workflows` |

```bash
# Help
PYTHONPATH=src python3 scripts/run/run_task.py --help

# Mock single-skill test (no external deps)
PYTHONPATH=src python3 scripts/run/run_task.py \
  --task configs/tasks/single_policy/skill_uninavid_exitnav.yaml --mock

# Mock brain-first long-horizon test
bash scripts/run/workflows/run_mock_i2o2i_brain.sh

# Real skill (requires external server)
export UNINAVID_SERVER_URL=http://127.0.0.1:8020
export SOCIALNAV_SERVER_URL=http://127.0.0.1:8000
bash scripts/run/single_policy/run_uninavid_exitnav.sh

# IsaacSim single-policy smoke tests
bash scripts/run/single_policy/run_uninavid_indoor_exit.sh
bash scripts/run/single_policy/run_socialnav_route_following.sh
bash scripts/run/single_policy/run_omninav_indoor_exit.sh

# IsaacSim UDP Xbox gamepad camera viewer
bash scripts/tools/launch_isaac_udp_gamepad_camera.sh

# Brain agent with Kimi provider (requires API key)
export KIMI_API_KEY=... KIMI_BASE_URL=... KIMI_MODEL=...
bash scripts/run/workflows/run_exitnav_outdoorroute_kimi.sh

# Kimi-controlled VLN workflow, where Kimi selects UniNaVid/SocialNav/OmniNav slow-fast
export KIMI_API_KEY=...
bash scripts/run/workflows/scripts/run_kimi_vln_workflow.sh
```

## Architecture: Brain-First Execution Loop

The core of the system is `I2O2IAgent.run()` (`src/i2o2i_nav/agent/i2o2i_agent.py`), which implements a two-phase loop:

### Phase 1 — Planning (`_run_planning_loop`)
`BrainAgent` (or deterministic fallback) issues `ExecutiveAction`s to build a `TaskPlan`:

```
Natural language instruction
  → BrainAgent.start_task() / deterministic fallback
  → ExecutiveAction (create_plan / call_tool)
  → CognitiveToolRegistry.call() dispatches to:
      estimate_location → LocationStateEstimator.estimate()
      ground_goal       → TaskDecomposer.resolve_goal()
      decompose_task    → TaskDecomposer.decompose()
  → TaskPlan (ordered SubTask list)
```

### Phase 2 — Execution (`_execution_step` loop)
Each step runs the current `SubTask` through its assigned workflow:

1. **Estimate location** → `LocationStateEstimator.estimate()` reads sim region metadata
2. **Workflow step** → `WorkflowExecutor.run_step()` delegates to the active `Workflow.run_step()`, which calls a `BasePolicy.act()` → returns `PolicyResponse` → `LocalController.update()` converts to `ControlCommand`
3. **Simulate** → `sim.step(command)`
4. **Progress check** → `ProgressMonitor.update()` detects stuck/loop warnings
5. **Transition verify** → If `completion_candidate`, `TransitionVerifier` runs both `is_subgoal_completed()` and `can_switch()` before authorizing the handoff
6. **Brain decide** → `BrainAgent`/deterministic `decide_next()` issues next `ExecutiveAction`

### Critical constraint
`PolicyResponse.stop=True` does NOT directly trigger a workflow switch. The verifier must confirm domain/building/floor state. The brain agent never outputs `ControlCommand` directly — all navigation goes through workflows → skills → controller.

## Code Layout

- **`src/i2o2i_nav/`** — I2O2I native runtime: agent brain, cognitive tools, coordinator, workflows, skills, and sim adapters.
- **`scripts/run/run_task.py`** — Single native task entry point; selects `PolicyRunner` for single-skill tasks and `I2O2IAgent` for workflow tasks.
- **`tests/test_no_d2d_runtime_imports.py`** — AST scan that enforces no `d2d_navagent` imports in `src/i2o2i_nav` or `scripts/run`.

## Configuration Convention

Everything is YAML-driven. Task configs (under `configs/tasks/`) define the full episode: sim, skills, workflows, coordinator, scene metadata. Env vars (`KIMI_API_KEY`, `UNINAVID_SERVER_URL`, `SOCIALNAV_SERVER_URL`) inject secrets and endpoints at runtime — never hardcode.

Mock mode (`--mock` flag) sets `sim.backend = "mock"` and uses `MockPolicy` / `MockSimulator`, requiring no GPU, checkpoint, or external HTTP services.

`SocialNavSkill` supports `final_goal_stop_distance_m` / `goal_stop_distance_m` in its skill config. When the current pose is within that distance of `request.target_xy`, it returns `stop=True` even if `arrive_pred` is below `stop_threshold`; Kimi workflow preserves this final-goal stop instead of treating it as an ignored arrive-threshold stop.

`configs/sim/isaac_3dgs.yaml` stores IsaacSim scene/runtime settings and UDP gamepad camera viewer launch settings, including `usd_path`, GPU, dt, warmup, UDP bind host/port/client, start pose, control speed parameters, and `udp_gamepad_camera.height_probe` height-hold settings. The native IsaacSim ghost-camera rig supports front/back/left/right views using yaw offsets `0/180/+90/-90` degrees when `camera.single_view: false`; `rgb_views` then contains `front`, `back`, `left`, and `right`. The UDP viewer still drives one interactive viewport camera. The viewer uses `+x=front/+y=left/+z=up`, raycasts downward from `0.2m` below the camera to adjust only camera `z`, targeting `1.0m` above ground with a `0.05m` deadzone and `0.1` correction ratio. The viewer status line includes `ground_m`, `z_corr_m`, `avg_loop_ms`, and `avg_isaac_step_ms`.

`configs/sim/camera.yaml` stores UDP gamepad camera viewer collision settings. The viewer enables PhysX sphere sweep collision by default through `udp_gamepad_camera.collision`, currently using radius `0.025m` and skin `0.005m`.

`scripts/run/workflows/python/run_kimi_vln_workflow.py` is a separate experimental Kimi-controlled VLN runner. It uses `configs/agent/kimi.yaml`, `configs/prompts/kimi_vln_workflow.yaml`, and `scripts/run/workflows/python/skill.md`; Kimi receives persistent memory, the first front image, the current front image, pose/distance metadata, and can choose `uninavid`, `socialnav`, or `omninav_slowfast`. Memory files are created through `src/i2o2i_nav/skills/memory_writer.py` under timestamped `out/memory/YYYY-MM-DD_HHMM/` directories. The runner executes one VLN request for about one second of simulator control (`round(1 / controller_dt)` simulator steps), calls Kimi when forced or after pose-distance thresholds, and uses a 3x larger Kimi distance threshold while SocialNav is active.

The native IsaacSim ghost-camera rig binds the active viewport only to the front camera in multi-view mode. Ghost-camera collision resolves blocked diagonal moves by testing x/y components separately so the camera can slide along walls instead of stopping the whole diagonal motion.

`configs/sim/lidar.yaml` stores the camera-bound raycast 2D LiDAR settings used by `src/i2o2i_nav/sim/isaac/lidar.py`: camera-frame mount height, valid range, accumulation, ray density, rotation frequency, and FOV. `IsaacSimConfig.enable_lidar` is the runtime master switch; when enabled, `IsaacSimEnv` binds the raycast LiDAR to the front camera pose and exposes `get_lidar_data()`, `enable_lidar()`, and `disable_lidar()`. The UDP gamepad camera viewer creates this LiDAR on startup for frontier mapping. The C++ frontier mapper internally buckets maps by odom `z`, using hardcoded `0.5m` layers with a `0.2m` deadzone and resetting when entering a new height layer.

## Key Data Contracts

Defined in `src/i2o2i_nav/common/types.py` and `planning_types.py`. All are `@dataclass` with `to_dict()`/`from_dict()` for JSONL serialization:

- **`DomainState`** / **`BuildingState`** / **`LocationState`** — domain (indoor/outdoor/transition/unknown), building (source/target/unknown), floor, place, confidence
- **`WorkflowPhase`** enum — `FLOOR_TRANSITION | EXIT_NAV | OUTDOOR_ROUTE | ENTRANCE_GROUNDING | POST_ENTRY_NAV | DONE`
- **`GroundedGoal`** → **`SubTask`** → **`TaskPlan`** — hierarchical task decomposition
- **`ExecutiveAction`** — structured LLM output: action type + optional tool call / subtask selection
- **`CognitiveToolCall`** / **`CognitiveToolResult`** — tool dispatch envelope
- **`PolicyRequest`** / **`PolicyResponse`** — skill I/O with observation, target_xy, waypoints, actions, and optional `action_magnitudes`
- **`ControlCommand`** — low-level v/w/stop for the simulator
- **`WorkflowResult`** / **`WorkflowStepResult`** — workflow execution outputs

## Output Convention

Every run produces at minimum in `--out-dir`:
- `trace.jsonl` — full step-by-step event stream (task_received, cognitive_tool_call/result, task_plan_created, subtask_started/completed/blocked, skill_request/response, transition_verdict, etc.)
- `summary.json` — episode metrics including `task_plan_version`, `completed_subtasks`, skill call counts/latency
- `analysis_report.md` — human-readable report
- Failed episodes must retain complete trace + report

## External Dependencies

- **UniNaVid server**: `/home/ps/workspace/lwy/two_vln/Uni-NaVid/server/server.py` (HTTP on port 8020)
- **SocialNav server**: `/home/ps/workspace/lwy/two_vln/SocialNav/social_server.py` (HTTP on port 8000)
- **OmniNav server**: refer to its official launch command (Kimi VLN workflow uses OmniNav slow-fast on port 8021 by default)
- **IsaacSim**: `/home/ps/sources/isaacsim_5.1.0/python.sh`
- **USD scenes**: migrated to `assets/scenes/` in this repository

The I2O2I code only communicates with these via HTTP adapters (`src/i2o2i_nav/policy/adapters/`); no model code is vendored.
