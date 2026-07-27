# I2O2I-Nav Agent System

Indoor–Outdoor–Indoor (I2O2I) 连续跨接口视觉语言导航系统。

## 项目定位

I2O2I-Nav 不训练新的端到端导航策略，而是把现有 VLN policy（UniNaVid、SocialNav、OmniNav）接入一个 **transition-aware 执行协议**：

- **Brain agent** 作为高层大脑，通过结构化 action 调用 cognitive tool；支持 Kimi / DeepSeek / Qwen / OpenAI / Anthropic 等多种 LLM provider
- **CognitiveToolRegistry** 提供受控工具（位置估计、目标 grounding、任务分解、切换验证、进度监控、恢复）；
- **TaskDecomposer** 把自然语言任务分解为有序 `SubTask` / `TaskPlan`；
- **Workflow** 定义阶段目标与交接条件；
- **VLN policy** 产生局部导航决策；
- **Cross-interface coordination**（`LocationState`、`TransitionVerifier`、`LongHorizonMemory`、`RecoveryManager`、`ProgressMonitor`）约束阶段切换与失败恢复。

当前版本聚焦 P0–P4 的长程 agent 架构，最小闭环为：

```text
自然语言任务
  -> BrainAgent (LLM provider agnostic)
  -> estimate_location / ground_goal / decompose_task
  -> TaskPlan
  -> 依次执行 FloorTransition -> ExitNav -> OutdoorRoute
  -> TransitionVerifier 门控每个切换
  -> trace 记录完整 cognitive/tool/workflow 链
```

P5 benchmark schema、IsaacSim/3DGS env adapter、batch runner、`EntranceGrounding` / `PostEntryNav` workflow 等预留但未完整实现。

---

## 整体架构

```text
┌─────────────────────────────────────────────────────────────────────┐
│                         User Instruction                             │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ task text
┌──────────────────────────────▼──────────────────────────────────────┐
│                    BrainAgent                                        │
│   start_task / decide_next -> ExecutiveAction (JSON)                 │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ call_tool / create_plan / start_subtask
┌──────────────────────────────▼──────────────────────────────────────┐
│                  CognitiveToolRegistry                               │
│   estimate_location │ ground_goal │ decompose_task │ verify_transition│
│   update_memory     │ detect_progress │ recover                      │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ TaskPlan / SubTask
┌──────────────────────────────▼──────────────────────────────────────┐
│                  WorkflowExecutor + WorkflowRegistry                 │
│   FloorTransitionWorkflow -> ExitNavWorkflow -> OutdoorRouteWorkflow │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ policy requests
┌──────────────────────────────▼──────────────────────────────────────┐
│                     Policy / Adapter Layer                           │
│   UniNaVid adapter │ SocialNav adapter │ OmniNav adapter │ Mock policy│
└──────────────────────────────┬──────────────────────────────────────┘
                               │ HTTP / local call
┌──────────────────────────────▼──────────────────────────────────────┐
│                     Simulator Layer                                  │
│   IsaacSim (IsaacEnv) │ MockSimulator                                │
└─────────────────────────────────────────────────────────────────────┘
```

核心约束：

- LLM **不直接输出**速度、转角、waypoint 等 `ControlCommand`；
- 阶段切换必须经 `TransitionVerifier` 验证；
- `PolicyResponse.stop` 只是完成候选，不等于子任务完成。

---

## 目录结构

```text
I2O2I/
├── AGENTS.md                 # 给 coding agent 的仓库约定
├── CLAUDE.md                 # 给 Claude Code 的协作指南
├── README.md                 # 本文件
├── pyproject.toml            # 包配置与依赖
├── assets/                   # 场景与机器人资产
│   ├── robots/               # go2w, spot 等机器人描述
│   └── scenes/               # USD / 场景资产（已迁移到本仓库）
├── configs/                  # YAML 配置
│   ├── agent/
│   │   └── kimi.yaml         # brain agent 配置示例（可换 provider）
│   ├── d2d.yaml              # 顶层默认配置与 coordinator 默认值
│   ├── sim/
│   │   ├── camera.yaml       # UDP gamepad camera viewer 防穿模参数
│   │   ├── isaac_3dgs.yaml   # IsaacSim/3DGS 与 UDP gamepad camera viewer 启动参数
│   │   ├── lidar.yaml        # camera-bound raycast 2D LiDAR 参数
│   │   └── mock.yaml         # Mock 场景定义
│   ├── policy/
│   │   ├── omninav_slowfast.yaml   # OmniNav-SlowFast policy 默认参数
│   │   ├── socialnav.yaml          # SocialNav policy 默认参数
│   │   └── uninavid.yaml           # UniNaVid policy 默认参数
│   └── tasks/                # 任务配置
│       ├── single_policy/                        # 单个 VLN policy 任务
│       │   ├── mock_l1_exitnav.yaml
│       │   ├── mock_l2_entrancenav.yaml
│       │   ├── skill_omninav_indoor_exit.yaml
│       │   ├── skill_socialnav_route_following.yaml
│       │   ├── skill_uninavid_exitnav.yaml
│       │   └── skill_uninavid_indoor_exit.yaml
│       └── workflows/                            # 完整 I2O2I task / workflow / agent
│           ├── i2o2i_exitnav_outdoorroute.yaml
│           ├── mock_exitnav_outdoorroute.yaml
│           ├── mock_i2o2i_brain_floor_transition.yaml   # 脑-first 楼层转换 mock
│           └── mock_l3_i2o2i_full.yaml
├── docs/
│   ├── I2O2I_Nav_Proposal.md                  # 项目提案
│   └── cognitive_component_construction_plan.md   # cognitive 组件建设计划
├── out/                      # 运行输出
│   ├── cache/                # 运行时缓存
│   ├── frontier_debug/       # frontier 调试输出
│   ├── runs/                 # episode 运行结果
│   ├── tests/                # 测试产物
│   └── tmp/
├── scripts/
│   ├── run/                  # 运行入口
│   │   ├── run_task.py                       # I2O2I 统一入口
│   │   ├── single_policy/                    # 单个 VLN policy smoke test
│   │   │   ├── run_omninav_indoor_exit.sh
│   │   │   ├── run_socialnav_route_following.sh
│   │   │   ├── run_uninavid_exitnav.sh
│   │   │   └── run_uninavid_indoor_exit.sh
│   │   └── workflows/                        # 完整 I2O2I task / workflow / agent
│   │       ├── run_exitnav_outdoorroute_kimi.sh
│   │       ├── run_mock_i2o2i_brain.sh       # 脑-first mock smoke
│   │       └── run_uninavid_then_socialnav.sh
│   ├── services/             # 外部服务启动脚本
│   │   ├── start_socialnav_server.sh
│   │   └── start_uninavid_server.sh
│   ├── tests/                # smoke test
│   │   ├── test_omninav_slowfast_isaac_loop.py
│   │   ├── test_omninav_slowfast_isaac_loop.sh
│   │   ├── test_skill_isaacsim_short.sh
│   │   └── test_skills_smoke.py
│   ├── tools/                # 工具脚本（含 UDP Xbox 手柄相机 viewer）
│   │   ├── launch_isaac_udp_gamepad_camera.py
│   │   ├── launch_isaac_udp_gamepad_camera.sh
│   │   └── las                       # （占位空文件）
│   └── utils/
│       └── stitch_run_video.py       # 拼接运行视频
├── src/
│   └── i2o2i_nav/            # I2O2I 主代码
│       ├── agent/            # 顶层运行器
│       ├── benchmark/        # benchmark 预留（当前空）
│       ├── common/           # 类型定义、日志、图像工具、工具函数
│       ├── control/          # 局部控制器与策略
│       ├── tools/            # Agent 可调用的认知工具与跨接口协调
│       │   ├── cognitive_tools.py
│       │   ├── location_state/       # 位置状态估计器（rule / llm / hybrid）
│       │   ├── task_decomposer/      # 任务拆分器（rule / llm / hybrid）
│       │   ├── long_horizon_memory/  # 长程记忆
│       │   ├── transition_verifier/  # 阶段切换验证（rule / llm / hybrid）
│       │   ├── spatial_memory/       # 空间拓扑记忆
│       │   ├── spatial_grounding/    # 视觉/地图实体 grounding
│       │   ├── memory.py             # 兼容 shim
│       │   ├── transition_verifier.py# 兼容 shim
│       │   ├── progress_monitor.py
│       │   ├── recovery.py
│       │   └── skill_router.py
│       ├── evaluation/       # 评估预留（当前空）
│       ├── llm/              # LLM 客户端（含 Kimi）
│       ├── recording/        # trace/video/报告记录
│       ├── sim/              # 仿真器抽象与适配（含 native IsaacSim）
│       │   └── isaac/        # IsaacSim native 实现
│       ├── policy/           # VLN policy 抽象与 HTTP adapters
│       │   └── adapters/
│       └── workflows/        # 任务级 workflow
└── tests/                    # pytest 测试套件（按模块分子目录）
    ├── agent/
    │   ├── test_agent_brain_loop.py
    │   ├── test_brain_agent.py
    │   └── test_mock_l3_episode.py
    ├── tools/
    │   ├── test_cognitive_tool_registry.py
    │   ├── location_state/
    │   │   └── test_location_state.py
    │   ├── task_decomposer/
    │   │   └── test_task_decomposer.py
    │   ├── long_horizon_memory/
    │   │   └── test_long_horizon_memory.py
    │   ├── transition_verifier/
    │   │   └── test_transition_verifier.py
    │   ├── spatial_memory/
    │   │   └── test_spatial_memory.py
    │   ├── spatial_grounding/
    │   │   └── test_spatial_grounding.py
    ├── control/
    │   └── test_local_controller.py
    ├── dev/
    │   └── task_decomposer_probe.py
    ├── llm/
    │   └── test_llm_factory.py
    ├── migration/
    │   └── test_no_d2d_runtime_imports.py
    ├── recording/
    │   └── test_trace_redaction.py
    ├── sim/
    │   ├── test_isaac_sim_imports.py
    │   └── test_udp_gamepad_camera_height.py
    ├── policy/
    │   ├── test_omninav_adapter.py
    │   ├── test_omninav_slowfast_adapter.py
    │   ├── test_socialnav_adapter.py
    │   └── test_uninavid_adapter.py
    └── workflows/
        ├── test_floor_transition_workflow.py
        └── test_workflows.py
```

---

## 核心模块说明

### `src/i2o2i_nav/` — I2O2I 主代码

| 子包 | 核心文件 | 职责 |
|------|----------|------|
| `agent/` | `i2o2i_agent.py`, `brain_agent.py`, `policy_runner.py`, `workflow_executor.py` | 顶层 episode 运行器。`I2O2IAgent` 是 brain-first 长程 runner（slow system）；`BrainAgent` 通过 LLM 输出结构化 action（provider 无关）；`PolicyRunner` 直接运行单个 VLN skill（fast system）；`WorkflowExecutor` 执行当前 `SubTask` 的 workflow |
| `common/` | `types.py`, `planning_types.py`, `logging.py`, `image_utils.py`, `utils.py`, `route.py` | 数据契约：`DomainState`、`BuildingState`、`WorkflowPhase`、`GroundedGoal`、`SubTask`、`TaskPlan`、`ExecutiveAction`、`CognitiveToolCall/Result`、`Observation`、`ControlCommand`、`PolicyRequest/Response`、`EpisodeSummary`、敏感信息 redaction、图像工具等 |
| `control/` | `local_controller.py`, `controller_strategy.py` | 把 policy 输出（waypoint plan 或离散动作）转成统一 `ControlCommand`；支持显式物理量（meters/radians）与 legacy 固定速度 fallback |
| `tools/` | `cognitive_tools.py`, `task_decomposer/`, `location_state/`, `long_horizon_memory/`, `transition_verifier/`, `spatial_memory/`, `spatial_grounding/`, `memory.py`, `transition_verifier.py`, `skill_router.py`, `progress_monitor.py`, `recovery.py` | 跨接口协调：`CognitiveToolRegistry` 执行 brain agent 请求的工具；`TaskDecomposer`（rule / llm / hybrid）生成 `TaskPlan`；`LocationStateEstimator`（rule / llm / hybrid）估计域/建筑/楼层；`LongHorizonMemory` 保存 portal/入口/失败证据；`TransitionVerifier` 验证阶段切换；`SpatialMemory` 维护空间拓扑记忆；`SpatialGrounding` 把语义目标对应到视觉/地图实体；`PolicyRouter` 选 workflow/policy；`ProgressMonitor` 检测 stuck；`RecoveryManager` 生成恢复命令 |
| `llm/` | `base.py`, `factory.py`, `openai_compatible_client.py`, `openai_client.py`, `kimi_client.py`, `deepseek_client.py`, `qwen_client.py`, `anthropic_client.py` | LLM 客户端抽象、工厂与多 provider 实现；OpenAI-compatible 客户端共用同一协议，Anthropic 单独实现 |
| `recording/` | `event_recorder.py`, `frame_recorder.py`, `video_recorder.py` | 输出 `trace.jsonl`、帧、视频、`summary.json`、`analysis_report.md` |
| `sim/` | `base.py`, `factory.py`, `mock.py`, `isaac_env.py`, `isaac/` | 仿真器抽象与工厂；`MockSimulator` 用于回归测试；`IsaacSimSimulator` 与 `i2o2i_nav.sim.isaac.*` 原生对接 IsaacSim |
| `policy/` | `base.py`, `registry.py`, `types.py`, `observation_builder.py`, `output_normalizer.py`, `payload_builder.py`, `route_segment_provider.py`, adapters/ | VLN policy 抽象、注册表、observation 构建、输出归一化、payload 构造、户外路段提供者；adapters 含 `mock.py`、`uninavid.py`、`socialnav.py`、`omninav.py`、`omninav_slowfast.py`，通过 HTTP 调用外部服务 |
| `workflows/` | `base.py`, `registry.py`, `exit_nav.py`, `outdoor_route.py`, `floor_transition.py` | 任务级 workflow 注册表与实现：`ExitNavWorkflow`（室内→出口→室外）、`OutdoorRouteWorkflow`（室外路线→目标入口）、`FloorTransitionWorkflow`（楼层转换） |

## 运行器

| 运行器 | 入口脚本 | 用途 | 任务配置特征 |
|--------|----------|------|--------------|
| PolicyRunner | `scripts/run/run_task.py` | 单个 VLN policy smoke test | 不含 `workflows` 字段 |
| I2O2IAgent | `scripts/run/run_task.py` | 完整 workflow / brain agent 长程任务 | 含 `workflows` 字段 |

`scripts/run/run_task.py` 是标准任务入口。建议优先通过 `scripts/run/single_policy/*.sh` 或 `scripts/run/workflows/*.sh` 调用，环境变量（`MAX_STEPS`、`ISAAC_GPU`、`OUT_DIR` 等）已经封装好。实验性的 Kimi 直接调度 VLN runner 使用单独入口 `scripts/run/workflows/scripts/run_kimi_vln_workflow.sh`。

---

## 安装

```bash
cd /home/ps/workspace/szj/VLN/I2O2I
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

---

## 快速开始

### 1. 帮助

```bash
PYTHONPATH=src python3 scripts/run/run_task.py --help
```

### 2. Mock 单段 policy 测试

```bash
PYTHONPATH=src python3 scripts/run/run_task.py \
  --task configs/tasks/single_policy/skill_uninavid_exitnav.yaml \
  --mock --out-dir out/runs/mock
```

### 3. Mock workflow 回归测试（ExitNav -> OutdoorRoute）

```bash
PYTHONPATH=src python3 scripts/run/run_task.py \
  --task configs/tasks/workflows/mock_exitnav_outdoorroute.yaml \
  --mock --out-dir out/runs/mock
```

### 4. Mock 脑-first 长程测试（含 FloorTransition）

```bash
bash scripts/run/workflows/run_mock_i2o2i_brain.sh
```

该脚本使用 `configs/tasks/workflows/mock_i2o2i_brain_floor_transition.yaml`，在二楼起点生成 `TaskPlan：FloorTransition -> ExitNav -> OutdoorRoute`，无需外部服务即可跑通。

### 5. 真实 VLN policy 测试（需先启动外部 server）

每个 VLN policy 的测试输出默认放到 `out/runs/<policy_name_lower>/`：

```bash
# 启动外部服务（OmniNav 请参考其官方启动命令，默认监听 127.0.0.1:8010）
bash scripts/services/start_uninavid_server.sh
bash scripts/services/start_socialnav_server.sh

# I2O2I 原生单 policy
bash scripts/run/single_policy/run_uninavid_exitnav.sh      # -> out/runs/uninavid_exitnav

# 真实 IsaacSim 单 policy
bash scripts/run/single_policy/run_omninav_indoor_exit.sh   # -> out/runs/omninav_indoor_exit
bash scripts/run/single_policy/run_uninavid_indoor_exit.sh  # -> out/runs/uninavid_indoor_exit
bash scripts/run/single_policy/run_socialnav_route_following.sh  # -> out/runs/socialnav_route_following
```

### 6. 长程 LLM brain agent 测试

默认使用 Kimi，也可通过 `agent.llm.provider` 切换为 DeepSeek / Qwen / OpenAI / Anthropic：

```bash
export KIMI_API_KEY=...
export KIMI_BASE_URL=...
export KIMI_MODEL=...
bash scripts/run/workflows/run_exitnav_outdoorroute_kimi.sh
```

或在 task YAML 中指定 provider：

```yaml
agent:
  type: brain_agent
  llm:
    provider: deepseek
    model: deepseek-chat
    api_key_env: DEEPSEEK_API_KEY
```

脚本会自动把 `UNINAVID_SERVER_URL` / `SOCIALNAV_SERVER_URL` 注入到 task config，确保 policy adapter 与 health check 使用同一 endpoint。

### 7. UDP Xbox 手柄相机 viewer

`scripts/tools/launch_isaac_udp_gamepad_camera.sh` 启动 IsaacSim 并监听远程 Xbox 手柄 UDP JSON 包。相机移动复用 `i2o2i_nav.sim.isaac.camera.CameraAction` / `apply_camera_action()`。

IsaacSim 的 `usd_path/headless/physics_dt/rendering_dt/gpu_id/warmup_steps` 以及 UDP 监听参数只从 `configs/sim/isaac_3dgs.yaml` 读取；相机 sphere sweep 防穿模参数只从 `configs/sim/camera.yaml` 读取。`camera.width/height` 同时传给 Camera sensor 和 `SimulationApp` 的 `width/height/window_width/window_height`，用于约束 viewer 实际渲染分辨率。`camera.single_view: false` 时，native IsaacSim ghost-camera rig 会创建 `front/back/left/right` 四个方向视角，默认 yaw offsets 为 `0/180/+90/-90` 度；UDP viewer 仍驱动一个交互式 viewport camera。`udp_gamepad_camera.height_probe` 按 `+x=front/+y=left/+z=up` 约定从相机下方 `0.2m` 向下 raycast，并用距离只修正相机 `z` 轴高度，默认目标离地 `1.0m`、死区 `0.05m`、每步修正比例 `0.1`。viewer 状态行会打印 `ground_m`、`z_corr_m`、`avg_loop_ms` 和 `avg_isaac_step_ms`。

```bash
bash scripts/tools/launch_isaac_udp_gamepad_camera.sh
```

默认启用半径 `0.025m` 的 PhysX sphere sweep，等价于直径 `0.05m` 的相机碰撞体，用于避免相机穿模。native IsaacSim 多视角 ghost-camera rig 会把 active viewport 绑定到前相机；碰撞解析在斜向移动受阻时会分别测试 x/y 分量，使相机可以沿墙面滑动。

### 8. Kimi 直接调度 VLN workflow

`scripts/run/workflows/scripts/run_kimi_vln_workflow.sh` 启动一个实验性 workflow：Kimi 根据系统提示词、持久 memory、第一帧前视图、当前前视图和 pose/distance metadata 决定调用 `uninavid`、`socialnav` 或 `omninav_slowfast`。

```bash
export KIMI_API_KEY=...
bash scripts/run/workflows/scripts/run_kimi_vln_workflow.sh
```

相关文件：

- `scripts/run/workflows/python/run_kimi_vln_workflow.py` —— 主 runner
- `scripts/run/workflows/python/kimi_vln_client.py` —— Kimi prompt 构建与 HTTP 调用
- `scripts/run/workflows/python/skill.md` —— 给 Kimi 的 VLN tool 调用文档
- `configs/prompts/kimi_vln_workflow.yaml` —— 系统提示词
- `configs/tasks/single_policy/skill_omninav_slowfast_indoor_exit.yaml` —— OmniNav slow-fast task/sim 配置

该 runner 每次请求一个 VLN 后执行约 `1 / controller_dt` 个 simulator step；默认 `controller_dt=0.1s` 时等价于执行 10 步。SocialNav active 时，触发下一次 Kimi 决策的位移阈值是基础阈值的 3 倍。记忆文件由 `src/i2o2i_nav/skills/memory_writer.py` 写入 `out/memory/YYYY-MM-DD_HHMM/`。

### 9. Habitat-GS 键盘相机 viewer

`scripts/tools/launch_habitat_gs_keyboard_camera.sh` 在 `szj_habitat_gs` conda 环境中启动 Habitat-GS 键盘控制相机观察器，用于加载 `.gs.ply` Gaussian Splatting 场景和 `.navmesh` 导航网格，通过 OpenCV 窗口交互漫游。

运行示例（默认 `scene56`）：

```bash
export DISPLAY=:0
bash scripts/tools/launch_habitat_gs_keyboard_camera.sh --gpu 2
```

运行自定义场景（以 `chagee` 修复后的资产为例）：

```bash
export DISPLAY=:0
bash scripts/tools/launch_habitat_gs_keyboard_camera.sh \
  --scene assets/scenes/habitat_gs/chagee/chagee_yup_fixed.gs.ply \
  --navmesh assets/scenes/habitat_gs/chagee/chagee_yup_fixed.navmesh \
  --gpu 2
```

常用参数：

| 参数 | 说明 |
|------|------|
| `--scene` | `.gs.ply` 渲染场景路径 |
| `--navmesh` | `.navmesh` 导航网格路径 |
| `--no-navmesh` | 不加载 navmesh |
| `--gpu` | GPU 索引，同时设置 `CUDA_VISIBLE_DEVICES` 与 `EGL_DEVICE_ID` |
| `--camera-pos x y height_y` | 初始位置 |
| `--yaw-deg` | 初始朝向（度） |
| `--width/--height` | 渲染分辨率 |

键盘控制：

- `W/S`：前进/后退
- `A/D`：左右平移
- `Q/E`：上升/下降
- `←/→`：左右偏航
- `+/-`：调整移动速度
- `P`：打印当前 pose
- `Y`：保存 pose 到 `out/habitat_gs_camera_pose.yaml`
- `R`：重置到初始 pose
- `ESC/0`：退出

注意：ps2 服务器上 GNOME/Xorg 运行在 GPU 2，因此建议使用 `--gpu 2` 并设置 `DISPLAY=:0`；若 `--gpu 0` 可能出现 `could not connect to display` 或渲染/显示不匹配错误。`chagee` 场景需使用修复后的 `chagee_yup_fixed.gs.ply` 与 `chagee_yup_fixed.navmesh`，原始 `chagee_yup.*` 版本 y 轴朝下会导致画面倒立。

### 10. IsaacSim raycast 2D LiDAR

`src/i2o2i_nav/sim/isaac/lidar.py` 提供 camera-bound raycast 2D LiDAR 封装。配置从 `configs/sim/lidar.yaml` 读取，支持设置相机下方挂载高度、最近/最远距离、是否累积点云、水平射线密度、旋转频率和 FOV。

在 IsaacSim task config 中设置 `enable_lidar: true` 后，`IsaacSimEnv` 会把 raycast LiDAR 绑定到 front camera pose 下方，并在 observation metadata 中写入轻量 `lidar` summary。完整数据通过 `IsaacSimSimulator.get_lidar_data()`、`IsaacSimEnv.get_lidar_data()` 或 `CameraBoundRaycastLidar.get_lidar_data()` 获取，开关接口为 `enable_lidar()` / `disable_lidar()`。

`scripts/tools/launch_isaac_udp_gamepad_camera.py` 启动时会同步创建该 raycast 2D LiDAR，并把扫描结果送入 frontier mapper；`+x/front` 为前向，`+y/left` 为左向。C++ frontier mapper 会按传入 odom 的 `z` 自动分层建图，固定每 `0.5m` 一层、`0.2m` 死区，进入新高度层时自动 reset。

### 11. 单元测试

```bash
python -m pytest -q
```

---

## 外部依赖

- **UniNaVid server**: `/home/ps/workspace/lwy/two_vln/Uni-NaVid/server/server.py`
- **SocialNav server**: `/home/ps/workspace/lwy/two_vln/SocialNav/social_server.py`
- **OmniNav server**: 请参考对应官方启动命令（默认监听 `127.0.0.1:8010`）
- **IsaacSim**: `/home/ps/sources/isaacsim_5.1.0/python.sh`
- **USD 场景资产**: 已迁移到本仓库 `assets/scenes/...`

I2O2I 只通过 HTTP adapter 调用外部模型服务，不把模型代码硬拷贝进本仓库。

---

## 输出约定

每个运行目录至少包含：

- 真实 VLN policy 测试：`out/runs/<policy_name_lower>/<timestamp>/`（如 `out/runs/omninav/`、`out/runs/uninavid/`、`out/runs/socialnav/`）
- I2O2I 长程 workflow：`out/runs/i2o2i/`
- mock 测试：`out/runs/mock/`
- 也可通过 `--out-dir` / `TAG` 显式指定

- `trace.jsonl` —— 每步事件流，新增事件包括：
  - `task_received`
  - `cognitive_tool_call` / `cognitive_tool_result`
  - `task_plan_created`
  - `subtask_started` / `subtask_completed` / `subtask_blocked`
  - `replan_requested`
  - 原有的 `agent_decision`、`workflow_event`、`transition_verdict`、`policy_request/response` 等
- `summary.json` —— 指标，含 `task_plan_version` 与 `completed_subtasks`
- `analysis_report.md` —— 可读报告
- `video.mp4`（可选）—— 单视角回放
- `effective_task.yaml`（Kimi 长程脚本）—— 注入 server URL 后的实际 task 配置

失败 episode 同样保留完整 trace 与 report，便于调试。

---

## 开发约定

详见 [`AGENTS.md`](./AGENTS.md) 与 [`CLAUDE.md`](./CLAUDE.md)。关键要点：

- Python 3.10+，snake_case 函数/变量，PascalCase 类，SCREAMING_SNAKE_CASE 常量
- 使用 `dataclasses` 定义数据契约
- API key / base_url / model 只通过环境变量或配置注入，不硬编码到源码
- 阶段切换必须经 `TransitionVerifier`；brain agent 不直接输出 `ControlCommand`
- `src/i2o2i_nav` 与 `scripts/run` 不引入外部 `d2d_navagent` 运行时依赖，`tests/test_no_d2d_runtime_imports.py` 通过 AST 扫描保证这一点
