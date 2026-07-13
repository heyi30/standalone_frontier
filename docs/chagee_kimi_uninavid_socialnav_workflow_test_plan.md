# chagee Kimi Agent + UniNaVid + SocialNav workflow 测试计划

## 1. 目标

在 `scripts/run/env/chagee/` 新增一个连续 workflow 测试：

```text
Habitat-GS chagee
  -> Kimi BrainAgent
  -> exit_nav / UniNaVid
  -> TransitionVerifier 确认到达室外
  -> outdoor_route / SocialNav
  -> 到达标定的室外路线终点
```

语义上参考 `scripts/run/workflows/run_uninavid_then_socialnav.sh`，但不再运行两个独立 simulator episode，也不通过 shell 提取并传递 final pose。使用 Kimi Agent 时，应通过一次 `run_task.py` 启动 `I2O2IAgent`，在同一个 Habitat-GS episode 内完成 workflow 切换，避免重载 1.9 GB chagee 场景和丢失 memory/trace。

## 2. 复用与变化

保持不变：

- `exit_nav` 使用 `UniNaVidPolicy`，默认服务端口 `8020`。
- `outdoor_route` 使用 `SocialNavPolicy`，默认服务端口 `8000`。
- 复用参考脚本的 server health check、可选自动启动、等待超时和退出清理逻辑。
- workflow 切换必须经过 `TransitionVerifier`；Kimi Agent 只做高层调度，不直接输出 `ControlCommand`。
- 输出继续使用 `summary.json`、`trace.jsonl`、`analysis_report.md`、`video.mp4` 和现有 frame/video recorder。

必要变化：

- simulator 从 IsaacSim 改为 `HabitatGSSimulator`。
- 主进程使用 `szj_habitat_gs` conda 环境中的 `python3`。
- scene/navmesh 使用 chagee fixed 资产。
- start pose、出口位置、室外 route 和最终目标全部改为 chagee 的 I2O2I 坐标。
- 增加 Kimi `BrainAgent` 配置。
- 使用一个 workflow task config，而不是两个 single-policy task config。

## 3. 安全与环境变量

Kimi key 不写入 repository、plan、YAML、shell 默认值、effective config 或日志，只通过运行环境注入：

```bash
export KIMI_API_KEY='<rotated key>'
export KIMI_BASE_URL='<Kimi OpenAI-compatible API base URL>'
export KIMI_MODEL='<available Kimi model ID>'
```

注意：

- 当前 `KimiClient` 没有默认 `base_url`，因此三个变量都必须设置。
- 脚本只检查变量是否非空，只打印 `KIMI_MODEL`，禁止打印 key。
- 不使用 `set -x`，不把 key 写入命令行参数。
- 用户已经在对话中提供过 key；实施真实 API 测试前应先在 Kimi 控制台轮换，再使用新 key。
- 本计划阶段不调用 Kimi API，也不验证该 key。

## 4. 计划新增文件

### 4.1 Run script

新增：

`scripts/run/env/chagee/run_uninavid_then_socialnav_kimi.sh`

### 4.2 Workflow task config

新增：

`configs/tasks/workflows/chagee_uninavid_then_socialnav_kimi.yaml`

不要把该任务放进 `configs/tasks/single_policy/`，因为包含两个 workflows 和 Kimi BrainAgent，`run_task.py` 应将其识别为 `I2O2IAgent` task。

## 5. Workflow config 设计

配置结构如下，占位坐标必须经过第 7 节标定后再替换：

```yaml
episode_id: chagee_uninavid_then_socialnav_kimi
level: L3_I2O2I_FULL
instruction: "Leave the shop, then follow the outdoor route to the designated destination."
scene_id: chagee

start_pose:
  x: <indoor_start_x>
  y: <indoor_start_y>
  z: <camera_z>
  yaw: <indoor_start_yaw_rad>

source_building: source_building
target_building: target_building
target_poi: outdoor_destination
final_indoor_goal: ""

# I2O2I x/y route: first point is outside the exit; last point is the destination.
route:
  - [<exit_outdoor_x>, <exit_outdoor_y>]
  - [<route_x_1>, <route_y_1>]
  - [<route_x_2>, <route_y_2>]
  - [<destination_x>, <destination_y>]

scene_metadata:
  source_building: source_building
  target_building: target_building
  buildings: [source_building, target_building]
  exit_floor: 1F
  pois:
    - name: outdoor_destination
      type: outdoor_goal
      building: target_building
      floor: outdoor
      place: destination
      xy: [<destination_x>, <destination_y>]

sim:
  backend: habitat_gs
  headless: true
  gpu_id: 0
  scene:
    scene: /home/ps/workspace/szj/VLN/I2O2I/assets/scenes/habitat_gs/chagee/chagee_yup_fixed.gs.ply
    scene_dataset_config_file: default
    navmesh_path: /home/ps/workspace/szj/VLN/I2O2I/assets/scenes/habitat_gs/chagee/chagee_yup_fixed.navmesh
    default_agent_navmesh: false
    enable_physics: false
    seed: 0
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
    height_y: <camera_z>
    snap_to_navmesh_on_reset: true
  control:
    discrete: true
    turn_threshold_radps: 0.1
    forward_action: move_forward
    turn_left_action: turn_left
    turn_right_action: turn_right
    velocity_step_count: 1
    waypoint_max_steps: 32
    waypoint_goal_radius: 0.5
  region_hints:
    domain: unknown
    building: unknown
    floor: unknown
    place: unknown
  region_overlays:
    # query_region uses first-match semantics: specific/small polygons precede broad polygons.
    - name: target_destination
      domain: transition
      building: target_building
      floor: outdoor
      place: destination
      polygon_xy: <destination polygon>
    - name: exit_transition
      domain: transition
      building: source_building
      floor: 1F
      place: exit
      polygon_xy: <doorway polygon>
    - name: source_indoor
      domain: indoor
      building: source_building
      floor: 1F
      place: shop
      polygon_xy: <indoor polygon>
    - name: outdoor_route
      domain: outdoor
      building: unknown
      floor: outdoor
      place: open_area
      polygon_xy: <outdoor route polygon>

controller:
  control_dt_sec: 0.1
  linear_speed: 2.0
  angular_speed: 1.5
  max_linear_speed: 2.0
  max_angular_speed: 1.5
  waypoint_lookahead_index: 0

workflows:
  exit_nav:
    instruction: "Find the exit and leave the building."
    target_xy: [<exit_outdoor_x>, <exit_outdoor_y>]
  outdoor_route:
    instruction: "Follow the outdoor route to the designated destination."
    completion_distance: 2.5

# WorkflowRegistry currently reads task_config.policy, not task_config.skills.
policy:
  uninavid:
    name: uninavid
    server_url: http://127.0.0.1:8020
    timeout_sec: 60.0
    image_width: 224
    image_height: 224
    controller_hz: 10.0
    forward_mps: 2.0
    turn_radps: 1.5
    stop_threshold: 0.5
  socialnav:
    name: socialnav
    server_url: http://127.0.0.1:8000
    timeout_sec: 60.0
    image_width: 640
    image_height: 480
    step_scale: 1.0
    waypoint_scale: 1.0
    max_waypoint_norm_m: 2.0
    stop_threshold: 0.5
    subgoal_lookahead_m: 5.0
    subgoal_reached_m: 2.0

coordinator:
  policy_router:
    workflow_plan: [exit_nav, outdoor_route]
    exit_nav_skill: uninavid
    outdoor_route_skill: socialnav
  location_state_estimator:
    backend: rule
  task_decomposer:
    backend: rule
  transition_verifier:
    outdoor_min_confidence: 0.5

agent:
  type: brain_agent
  provider: kimi
  model: "${KIMI_MODEL}"
  api_key_env: KIMI_API_KEY
  base_url: "${KIMI_BASE_URL}"
  timeout_sec: 60.0
  decision_every_n_steps: 5
  require_verifier_for_switch: true
  allowed_workflows: [exit_nav, outdoor_route]
  allowed_skills: [uninavid, socialnav]
  temperature: 0.3
  max_retries: 2
```

首版只让 Kimi 担任 `BrainAgent`。location-state 和 task decomposition 使用 rule backend，以固定 region/route 保证 transition 可复现，避免一次测试同时改变三个 cognitive components。若后续要评估全 Kimi cognitive stack，再单独增加配置做 ablation。

`decision_every_n_steps: 5` 用于限制长 episode 的 Kimi 调用次数；若要与现有 Kimi workflow 的每步决策严格对齐，可显式改回 `1`，但必须单独记录该实验参数和 API 成本。

## 6. Run script 设计

脚本复用 `run_uninavid_then_socialnav.sh` 的以下函数和行为：

- `auto_start_enabled`
- `service_ready`
- `wait_for_service`
- `start_background_server`
- `cleanup_started_servers`
- `ensure_uninavid_service`
- `ensure_socialnav_service`
- `trap cleanup_started_servers EXIT`

删除两段 single-policy 启动、`latest_summary`、`extract_final_pose` 和 IsaacSim Python 准备逻辑，改成一次 workflow 启动：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate szj_habitat_gs

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="${HABITAT_GPU:-2}"
export EGL_DEVICE_ID="${EGL_DEVICE_ID:-0}"

python3 -u scripts/run/run_task.py \
  --task "${EFFECTIVE_TASK}" \
  --out-dir "${RUN_DIR}" \
  --max-steps "${MAX_STEPS:-2000}" \
  --headless \
  --gpu 0
```

脚本启动前必须检查：

1. `KIMI_API_KEY`、`KIMI_BASE_URL`、`KIMI_MODEL` 均非空。
2. fixed scene/navmesh 文件存在。
3. `szj_habitat_gs` 中可 import `habitat_sim`、`openai`、`requests`。
4. UniNaVid 和 SocialNav server 已 ready，或已由脚本成功自动启动。
5. Habitat、UniNaVid、SocialNav 使用的 GPU 不冲突。

在启动前由脚本从原始 YAML 生成 `${RUN_DIR}/effective_task.yaml`，只覆盖：

```text
policy.uninavid.server_url <- UNINAVID_SERVER_URL（默认 http://127.0.0.1:8020）
policy.socialnav.server_url <- SOCIALNAV_SERVER_URL（默认 http://127.0.0.1:8000）
```

必须写入 `policy`，不能沿用旧 Kimi workflow 脚本中的 `skills` 路径，因为当前 `WorkflowRegistry` 读取的是 `task_config.policy`。effective config 保留 `${KIMI_MODEL}`、`${KIMI_BASE_URL}` 和 `api_key_env: KIMI_API_KEY` 引用，绝不展开或写入 key。生成后立即做 secret-like token scan；发现疑似明文凭据时退出。

## 7. chagee 人工标定

当前已有的 chagee 单策略配置只给出了一个室外点，不能直接构成 SocialNav route。实施前需要通过 keyboard viewer/navmesh 工具补齐：

1. 室内 start pose。
2. 门外 exit point。
3. 从 exit point 开始的 3 个以上 route points。
4. 最终 destination point。
5. `source_indoor`、`exit_transition`、`outdoor_route`、`target_destination` 四类 polygon。
6. start -> exit -> destination 的 navmesh 连通路径。

所有坐标都使用 I2O2I `x/y/z/yaw`，禁止把 Habitat native 坐标直接写进 task config。

`region_overlays` 使用 first-match 语义。配置时应将 `target_destination`、`exit_transition` 等小而具体的 polygon 放在 `source_indoor`、`outdoor_route` 等大 polygon 前，并尽量避免 polygon 重叠；否则宽泛区域会遮蔽 transition，导致 verifier 永远无法完成切换。

目标区域必须与任务语义一致：

- 如果 chagee 场景中存在真实目标入口，将 `target_destination` 标在入口 transition 区域。
- 如果场景只有开放室外空间而没有目标入口，就不能把普通空地点伪标为 `target_building`；此时应先把测试目标明确改成“outdoor waypoint destination”，并为 verifier 增加显式的距离完成条件后再实施。

## 8. Transition 与已知接口约束

### ExitNav -> OutdoorRoute

- UniNaVid 的 `stop=True` 只是 completion candidate。
- `TransitionVerifier` 只有在 location state 为 `outdoor` 且 confidence 达标时才允许切换。
- 因此 outdoor polygon 是该测试的必需 scene annotation，不是可选装饰。

### OutdoorRoute 完成

当前 rule verifier 主要依赖 `domain=transition` 且 `building=target_building` 判断 outdoor route 完成。因此首版需要真实的 `target_destination` transition polygon。

如果改为纯室外 waypoint 终点，需要先设计 opt-in 的 distance-based completion，并补测试；不能用伪造 building metadata 让 episode 假成功。

### Kimi planning loop

Kimi BrainAgent 必须在 planning 阶段的 20 次上限内产生可执行 TaskPlan。增加 mock Kimi response 测试，覆盖：

```text
estimate_location -> create/decompose plan -> start exit_nav
exit completion candidate -> verify -> start outdoor_route
outdoor completion -> verify -> stop
```

若 Kimi 反复返回同一个 cognitive tool 而没有创建 plan，应修正 planning context/state 传递后再运行真实 API，不能依赖 deterministic fallback 冒充 Kimi 成功。

## 9. 输出

一次连续 workflow 只生成一套 episode artifacts：

```text
out/runs/chagee_uninavid_then_socialnav_kimi/<RUN_TS>/
├── summary.json
├── trace.jsonl
├── analysis_report.md
├── video.mp4
├── frames/
├── effective_task.yaml   # 仅含非 secret 的运行时 URL 覆盖
└── _server_logs/          # 仅当脚本自动启动 skill servers
```

`trace.jsonl` 应包含 Kimi agent decision、cognitive tool、subtask、skill request/response 和 transition verdict。失败 episode 同样保留完整 trace、report 和可用视频。

## 10. 验证顺序

1. Secret scan：确认新增文件不含实际 key 或其他 `sk-...` token。
2. `bash -n scripts/run/env/chagee/run_uninavid_then_socialnav_kimi.sh`。
3. YAML load 与 schema smoke：确认 `workflows`、`policy`、`coordinator`、`agent` 均被解析。
4. Mock LLM test：Kimi response 用 mock，不访问网络。
5. Mock skill test：验证 policy router 使用 UniNaVid/SocialNav 和正确 server URL。
6. Habitat-GS unit test：验证 region overlay、start/route 坐标和 navmesh query。
7. Viewer 手工检查 route 与各 polygon。
8. 服务 health check。
9. 经用户确认后运行小步数真实 Kimi + skill smoke。
10. 小步数通过后再运行完整 episode。

真实 API、GPU skill server 和完整 episode 都属于昂贵/外部实验，实施阶段必须在运行前再次确认。

## 11. 完成标准

- 新 run script 位于 `scripts/run/env/chagee/`。
- 新 task config 使用 `habitat_gs`、fixed chagee scene/navmesh 和连续 `I2O2IAgent` workflow。
- Kimi key 只通过环境变量注入，repository 和 artifacts 中无明文 key。
- Kimi Agent 调度 `exit_nav -> outdoor_route`，实际 skill 分别为 UniNaVid 和 SocialNav。
- 两次 workflow 切换均经过 `TransitionVerifier`。
- route 和 region annotations 来自 chagee 实际 navmesh/场景，不使用 IsaacSim 坐标。
- 成功与失败均生成标准 artifacts；成功视频显示机器人从室内出门并完成室外路线。
