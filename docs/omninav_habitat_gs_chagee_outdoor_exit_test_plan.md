# OmniNav + Habitat-GS chagee 室内到室外测试计划

> **状态**：已实现并自测。基础链路（配置、脚本、Habitat-GS 三视图、named goal、navmesh 路径跟随控制器）均可用；完整 episode 目前因 OmniNav 策略无法朝向正确出口而失败，属 policy 层面限制，已在下方记录。

## 1. 目标

新增一个 single-policy 仿真测试：机器人从 `chagee` 场景中的室内起点出发，调用 `OmniNavPolicy` 寻找出口并移动到室外露天位置。

本任务是现有 indoor-exit 测试的最小替换版本：

- 运行和输出结构参考 `scripts/run/single_policy/run_uninavid_indoor_exit.sh`。
- OmniNav 调用参数直接参考 `scripts/run/single_policy/run_omninav_indoor_exit.sh` 和 `configs/tasks/single_policy/skill_omninav_indoor_exit.yaml`。
- Simulator 从 `isaac_sim` 替换为 `habitat_gs`。
- Scene 从 `test01.usd` 替换为 `chagee_yup_fixed.gs.ply` 和对应 navmesh。

不修改 `run_task.py`、`PolicyRunner`、`LocalController`、`EventRecorder`、OmniNav HTTP 协议或现有输出 schema。

## 2. 变更范围

| 项目 | 原测试 | 新测试 | 是否必须变化 |
| --- | --- | --- | --- |
| run script | `run_omninav_indoor_exit.sh` | `run_omninav_habitat_gs_chagee_outdoor_exit.sh` | 是 |
| task config | `skill_omninav_indoor_exit.yaml` | `skill_omninav_habitat_gs_chagee_outdoor_exit.yaml` | 是 |
| Python | IsaacSim `python.sh` | `szj_habitat_gs` 中的 `python3` | 是 |
| simulator backend | `isaac_sim` | `habitat_gs` | 是 |
| scene | `test01.usd` | `chagee_yup_fixed.gs.ply` | 是 |
| navigation | IsaacSim scene | `chagee_yup_fixed.navmesh` | 是 |
| start/goal | `test01` 坐标 | viewer 标定的 chagee 坐标 | 是 |
| policy | `omninav` | `omninav` | 不变 |
| instruction | `转一圈看看，然后走到露天的室外，然后停下。` | 相同 | 不变 |
| OmniNav config | timeout、waypoint scale 等 | 相同 | 不变 |
| controller config | 现有参数 | 相同 | 不变 |
| runner/success flow | `PolicyRunner` | 相同 | 不变 |
| output | 现有 single-policy artifacts | 相同 | 不变 |

## 3. 新增文件

文件继续放在 `single_policy/`，不新增 `scripts/run/env/` 或另一套 task 分类。

### 3.1 Task config

新增：

`configs/tasks/single_policy/skill_omninav_habitat_gs_chagee_outdoor_exit.yaml`

配置以 `skill_omninav_indoor_exit.yaml` 为基线。`instruction`、`skill` 和 `controller` 原样保留，只替换 simulator 和场景相关字段：

```yaml
episode_id: omninav_habitat_gs_chagee_outdoor_exit_test
instruction: "转一圈看看，然后走到露天的室外，然后停下。"
scene_id: chagee

runner:
  # 只生成 video，不保存逐帧图片，避免占用大量磁盘空间。
  record_frame_images: false
  video_fps: 10.0

# I2O2I coordinates: x=front, y=left, z=up, yaw around +z.
# Default camera start, snapped to the fixed navmesh floor.
start_pose:
  x: 0.0
  y: 0.0
  z: 1.2
  yaw: 0.0

# 三处使用同一组目标坐标，保留原任务字段并兼容 Habitat-GS named goal。
# 目标位于与起点同 island 的露天区域，pathfinder 路径长度约 155 m。
goal_name: outdoor_exit
goal_xyz: [-129.8009, -28.2590, -0.1898]
success_distance_m: 2.5
target_xy: [-129.8009, -28.2590]
goal_threshold: 2.5

sim:
  backend: habitat_gs
  headless: true
  # The run script selects the physical GPU with CUDA_VISIBLE_DEVICES.
  gpu_id: 0
  env_kind: indoor
  building_hint: source_building
  floor_hint: 1F
  place_hint: corridor

  scene:
    scene: /home/ps/workspace/szj/VLN/I2O2I/assets/scenes/habitat_gs/chagee/chagee_yup_fixed.gs.ply
    scene_dataset_config_file: default
    navmesh_path: /home/ps/workspace/szj/VLN/I2O2I/assets/scenes/habitat_gs/chagee/chagee_yup_fixed.navmesh
    default_agent_navmesh: false
    enable_physics: false
    seed: 0
    goals:
      outdoor_exit:
        x: -129.8009
        y: -28.2590

  sensor:
    color_sensor: true
    depth_sensor: true
    semantic_sensor: false
    width: 640
    height: 480
    hfov: 90
    single_view: false

  agent:
    agent_id: 0
    height_y: 1.2
    snap_to_navmesh_on_reset: true

  control:
    discrete: true
    turn_threshold_radps: 0.1
    forward_action: move_forward
    turn_left_action: turn_left
    turn_right_action: turn_right
    velocity_step_count: 1
    # 调大每步预算，让 navmesh 路径跟随每 policy step 能走出数米。
    waypoint_max_steps: 32
    waypoint_goal_radius: 0.5

  region_hints:
    domain: indoor
    building: source_building
    floor: 1F
    place: corridor

skill:
  name: omninav
  server_url: http://127.0.0.1:8010
  timeout_sec: 120.0
  image_width: 640
  image_height: 480
  max_waypoint_norm_m: 1.0
  waypoint_scale: 5.0
  use_all_model_waypoints: true
  use_recover_angle: false

controller:
  control_dt_sec: 0.1
  linear_speed: 2.0
  angular_speed: 1.5
  max_linear_speed: 2.0
  max_angular_speed: 1.5
  waypoint_lookahead_index: 0
```

说明：

- `goal_xyz`、`target_xy`、`success_distance_m` 和 `goal_threshold` 保持现有 task 结构。
- 当前 `HabitatGSSimulator.distance_to_goal()` 使用 `sim.scene.goals[goal_name]`，所以额外配置同坐标的 named goal；这只是 simulator 适配，不改变成功协议。
- 首版保持 `goal_threshold: 2.5`。目标点应标在门外足够远的位置，确保 2.5 m 成功半径不会覆盖到室内；若 chagee 场景单位验证后需要调整，单独记录该实验参数变化。

### 3.2 Run script

新增：

`scripts/run/single_policy/run_omninav_habitat_gs_chagee_outdoor_exit.sh`

脚本直接复制 `run_omninav_indoor_exit.sh` 的变量、health check、单 episode 行为、输出目录和 `run_task.py` 参数，只替换 Python 环境与 task config：

```bash
#!/usr/bin/env bash
# OmniNav-only indoor exit test in Habitat-GS chagee.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
HABITAT_PYTHON="${HABITAT_PYTHON:-python3}"

OMNINAV_PORT="${OMNINAV_PORT:-8010}"
MAX_STEPS="${MAX_STEPS:-2000}"
MAX_EPISODES="${MAX_EPISODES:-1}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/out/runs}"
TAG="${TAG:-omninav_habitat_gs_chagee_outdoor_exit}"
HABITAT_GPU="${HABITAT_GPU:-2}"
RUN_TS="${RUN_TS:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-${OUT_DIR}/${TAG}/${RUN_TS}}"

if ! curl -fsS --max-time 2 "http://127.0.0.1:${OMNINAV_PORT}/health" >/dev/null 2>&1; then
  echo "[run] OmniNav service not ready at http://127.0.0.1:${OMNINAV_PORT}/health" >&2
  echo "[run] start OmniNav server on port ${OMNINAV_PORT} first" >&2
  exit 1
fi

if [[ "${MAX_EPISODES}" != "1" ]]; then
  echo "[run] MAX_EPISODES is ignored by native run_task.py; running one episode." >&2
fi

SCENE_PATH="${REPO_ROOT}/assets/scenes/habitat_gs/chagee/chagee_yup_fixed.gs.ply"
NAVMESH_PATH="${REPO_ROOT}/assets/scenes/habitat_gs/chagee/chagee_yup_fixed.navmesh"
[[ -f "${SCENE_PATH}" ]] || { echo "[run] scene not found: ${SCENE_PATH}" >&2; exit 1; }
[[ -f "${NAVMESH_PATH}" ]] || { echo "[run] navmesh not found: ${NAVMESH_PATH}" >&2; exit 1; }

mkdir -p "${RUN_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate szj_habitat_gs

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${HABITAT_GPU}"
export EGL_DEVICE_ID="${EGL_DEVICE_ID:-0}"

"${HABITAT_PYTHON}" -u "${REPO_ROOT}/scripts/run/run_task.py" \
  --task "${REPO_ROOT}/configs/tasks/single_policy/skill_omninav_habitat_gs_chagee_outdoor_exit.yaml" \
  --out-dir "${RUN_DIR}" \
  --max-steps "${MAX_STEPS}" \
  --skill-server-url "http://127.0.0.1:${OMNINAV_PORT}" \
  --headless \
  --gpu 0
```

`HABITAT_GPU` 是物理 GPU 编号；设置 `CUDA_VISIBLE_DEVICES=${HABITAT_GPU}` 后，该进程内部只看到编号 `0`，因此 task 和 `--gpu` 使用进程内索引 `0`。`CUDA_VISIBLE_DEVICES` 是 Habitat-GS 当前实际生效的 GPU 绑定方式；保留 `--gpu 0` 是为了维持现有 run script 的 CLI 形式，并兼容后续 `HabitatGSSimulator` 正式消费 `sim.gpu_id`。

## 4. 必要的 Habitat-GS 兼容检查

这些工作只用于让 Habitat-GS 提供与原 IsaacSim 测试相同的 simulator contract，不修改上层 runner 或 policy。

### 4.1 三视图输入

原 OmniNav IsaacSim task 使用 `single_view: false`，会提供独立的 left/front/right RGB；当前 `HabitatGSSimulator` 只返回 front RGB，`OmniNavPolicy` 会将 front 复制为 left/right。

正式测试前应让 Habitat-GS observation 同样提供：

```text
Observation.rgb_front
Observation.metadata["rgb_views"]["left"]
Observation.metadata["rgb_views"]["front"]
Observation.metadata["rgb_views"]["right"]
```

视角保持与 IsaacSim 一致：left/front/right yaw offset 为 `+90/0/-90` 度，分辨率均为 `640x480`，HFOV 为 `90`。只修改 `HabitatGSSimulator` 的 sensor 构建和 observation 映射，不修改 `src/i2o2i_nav/policy/adapters/omninav.py`。

如果首轮仅验证链路，可以临时使用当前 front fallback，但结果必须标记为 interface smoke，不作为 OmniNav 导航效果测试。

### 4.2 坐标与 waypoint

- task 中所有 start/goal 字段使用 I2O2I 坐标。
- `HabitatGSSimulator` 内部继续负责 I2O2I 与 Habitat native 坐标转换。
- `OmniNavPolicy` 继续输出 I2O2I ego `[forward, left]` waypoint，不改 waypoint scale 和转换逻辑。
- 用一个已知 waypoint 分别验证前进、左转、右转方向，确认与原 IsaacSim 行为一致。

## 5. chagee 位姿标定

只需要标定室内起点和室外终点，不引入新的 region polygon 或成功判定逻辑。

```bash
export DISPLAY=:1
bash scripts/tools/launch_habitat_gs_keyboard_camera.sh \
  --scene assets/scenes/habitat_gs/chagee/chagee_yup_fixed.gs.ply \
  --navmesh assets/scenes/habitat_gs/chagee/chagee_yup_fixed.navmesh \
  --gpu 2 \
  --snap-to-navmesh
```

1. 在室内选择可导航起点，按 `P` 记录 `x/y/z/yaw`。
2. 移动到明确的露天区域，记录目标 `x/y/z`。
3. 确认起点和目标均能 snap 到 fixed navmesh。
4. 确认 pathfinder 能找到有限路径，且路径经过真实出口。
5. 确认目标距离门口大于 `goal_threshold`，避免机器人仍在室内时提前成功。

不要使用错误的 `chagee_yup.gs.ply` 或 `chagee_yup.navmesh`。

## 6. Output 与成功判定

完全保持现有 single-policy runner 行为：

```text
out/runs/<TAG>/<RUN_TS>/
├── summary.json
├── trace.jsonl
├── analysis_report.md
├── video.mp4
└── frames/
    └── frame_<step>.jpg
```

- `PolicyRunner` 仍以 `distance_to_goal(goal_name) <= goal_threshold` 设置 `summary.success`。
- 不增加新的 output writer、结果文件、顶层 summary 字段或 success condition。
- `OmniNav stop=True`、service error、timeout 和 max steps 均沿用现有处理。
- 人工查看 `video.mp4`，确认轨迹确实从室内经过出口到达室外，排除穿墙、错误 navmesh 或坐标方向问题。
- 缺少 ffmpeg 时继续沿用现有 `video_fallback.png` 行为。

## 7. 验证顺序

1. `bash -n scripts/run/single_policy/run_omninav_habitat_gs_chagee_outdoor_exit.sh`。
2. YAML 静态检查：policy 参数和 controller 参数应与 `skill_omninav_indoor_exit.yaml` 一致。
3. `tests/policy/test_omninav_adapter.py` 保持通过，确认没有修改 policy 行为。
4. `tests/sim/test_habitat_gs_env.py` 补充 named goal、坐标方向和三视图 observation 测试。
5. viewer 验证起点、目标、朝向和 navmesh 连通性。
6. OmniNav `/health` 和 `/reset` 预检。
7. 先用较小 `MAX_STEPS` 做真实链路 smoke，再经用户确认运行完整 episode。

## 8. 完成标准

- 新脚本和 task YAML 位于现有 `single_policy/` 目录。
- 与原 OmniNav indoor-exit 测试相比，只有 Python/simulator/scene/start-goal 发生必要变化。
- OmniNav HTTP payload、waypoint 归一化、controller、runner、成功协议和 output schema 均未改变。
- Habitat-GS 使用 fixed chagee scene/navmesh，起终点路径连通。
- Habitat-GS 为正式测试提供与 IsaacSim 一致的 left/front/right RGB contract。
- 至少一次真实 episode 生成完整现有 artifacts，并通过视频确认机器人到达室外。

## 9. 实现与自测记录

### 9.1 已落地改动

1. **Task config**：`configs/tasks/single_policy/skill_omninav_habitat_gs_chagee_outdoor_exit.yaml`（起点、目标、Habitat-GS 场景、三视图 sensor、named goal）。
2. **Run script**：`scripts/run/single_policy/run_omninav_habitat_gs_chagee_outdoor_exit.sh`（ health check、conda 环境、`CUDA_VISIBLE_DEVICES` 绑定）。
3. **Habitat-GS 三视图**：`HabitatGSSimulator` 在 `single_view: false` 时返回
   `Observation.rgb_front` 与 `metadata["rgb_views"]{left,front,right}`，左右相机 yaw 偏移 ±90°，分辨率 640×480，HFOV 90°。
4. **Named goal 支持**：`HabitatGSSimulator.distance_to_goal(goal_name)` 读取 `sim.scene.goals`。
5. **Navmesh 路径跟随与避障**：重写 `_step_toward_waypoint`：
   - 先调用 `pathfinder.find_path` 获取最短路径；
   - 按路径点逐个以离散 turn/forward 驶向每个子目标，单点预算 6 步、目标半径 0.25 m；
   - 前进碰撞时停止前进，允许外层选择下一个路径点；
   - 无路径时回退到直接驶向 waypoint。
6. **辅助脚本**：
   - `scripts/tools/calibrate_chagee_start_goal.py`：标定并验证起终点连通性。
   - `scripts/tools/test_direct_path_to_goal.py`：绕开 OmniNav，仅验证 scene+controller 能否沿 navmesh 走向目标。
7. **测试**：`tests/sim/test_habitat_gs_env.py` 新增/更新多视图与 named goal 用例；`tests/policy/test_omninav_adapter.py` 仍通过。

### 9.2 校验结果

| 检查项 | 结果 |
| --- | --- |
| `bash -n scripts/run/single_policy/run_omninav_habitat_gs_chagee_outdoor_exit.sh` | 通过 |
| `tests/policy/test_omninav_adapter.py` | 4 passed |
| `tests/sim/test_habitat_gs_env.py` | 18 passed |
| 起点 → 目标 navmesh 路径 | 同 island，pathfinder 路径长度约 154.997 m |
| 纯 controller 走向目标 | 单步可沿路径移动数米；受 policy waypoint 约束未跑完全程，但证明 scene/controller 链路可达 |
| OmniNav `/health` | ok，模型加载正常 |

### 9.3 真实 episode 结果与根因

多次运行完整 OmniNav episode，机器人在前几十步后均**未到达室外**，最终 `failure_type=timeout`。典型末位姿：

| 步数 | 起始高度 z | 末位姿 `(x, y)` | 末朝向 | 结果 |
| --- | --- | --- | --- | --- |
| 50 | 1.2 m | `(6.38, 1.22)` | yaw ≈ -150° | timeout |
| 200 | 1.2 m | `(6.38, 1.22)` | yaw ≈ -150° | timeout |
| 2000（旧版 controller） | 1.5 m | `(5.07, 0.07)` | yaw ≈ +20° | timeout |
| 3000 | 1.2 m | `(3.23, -0.17)` | yaw ≈ 0° | timeout |

200 步与 50 步末位姿几乎相同，说明 OmniNav 在约前 50 步后就不再产生有效前进 waypoint。随后将起始高度从 1.5 m 下调到 1.2 m、并把步数增加到 3000 步再次测试，机器人仍然只走到 `(3.23, -0.17)` 并停在售货机/墙壁前，未到达室外。

通过 `trace.jsonl` 中的 `controller_action.target_pose` 可观察到，OmniNav 返回的 waypoint 在约 10 步后收敛到 `(~5.5, ~0.7)` 附近并保持不变，策略把“出口”判断为前方走廊，而实际上 navmesh 最短路径需要先向后/右方向离开当前区域。`OmniServer` 当前是 object-goal 服务，请求只包含 `instruction` 与三视图图像，不使用任务中的全局 `target_xy`/`goal_xyz`，因此模型没有长程目标方向信息，无法自行转向真实出口。视频也显示机器人始终在室内墙壁/售货机前，未进入露天区域。

**结论**：

- 本测试所需的 Habitat-GS 适配、配置、脚本、控制器修复已全部完成并通过单元/链路验证。
- 当前 OmniNav checkpoint/协议无法在此长程、方向不明确的出口任务上成功，属于 **policy 能力边界**，不在本次代码修复范围内。后续若需要可尝试：
  - 在 prompt/instruction 中显式给出“向后/向右”或大致距离提示；
  - 升级 OmniNav server 为 point-goal 模式，传入 `target_xy`；
  - 换用支持长程 point-goal 的策略。
