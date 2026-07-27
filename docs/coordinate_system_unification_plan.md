# Coordinate System Unification Plan

## 目标

统一 I2O2I 项目上层接口的坐标系，使 `HabitatGSSimulator`、`IsaacSimSimulator`、policy、memory、workflow、tool 对外使用一致的坐标语义，而每个 simulator adapter 内部继续使用其原生坐标系。

核心原则：

- 上层只认 I2O2I world convention。
- 系统级坐标约定必须覆盖完整 6DoF：`x/y/z + roll/pitch/yaw`。
- 当前 `common.types.Pose` 只是导航主链路使用的 2D pose view：`x/y/yaw`，不是系统坐标定义的全部。
- Habitat-GS / Habitat-Sim 原生坐标只允许出现在 `src/i2o2i_nav/sim/habitat_gs_env.py` 和调试 viewer 的内部实现里。
- 所有 pathfinder、navmesh、goal、waypoint、region overlay、trace 输出都必须明确自己使用的是 I2O2I convention 还是 simulator-native convention。

## 当前问题

当前代码和配置里已经有坐标混用风险：

- 系统应该按完整 `x/y/z + roll/pitch/yaw` 统一坐标，但当前 `common.types.Pose` 只承载 `x/y/yaw` 子集；文档和代码如果把 `Pose` 等同于完整 6DoF 会误导实现。
- `start_pose.z`、camera height、agent height、viewer pitch、Isaac metadata 等已经存在，说明 `z/roll/pitch` 不能从系统坐标约定里省略。
- `HabitatGSSimulator` 当前把 I2O2I `Pose(x, y)` 直接映射到 Habitat `[x, height, z]`，与 I2O2I `x=front, y=left` 的语义不一致。
- `is_navigable()`、`_step_toward_waypoint()`、`_geodesic_distance()` 也直接使用 `[pose.x, height, pose.y]`，即使 reset 修正了，后续 pathfinder 查询仍会错。
- `region_overlays` 使用字段名 `polygon_xz`，但代码实际用 `overlay.contains(pose.x, pose.y)`；如果上层统一为 2D `Pose(x, y)`，字段名应改为 `polygon_xy`，旧字段只作为兼容输入。
- `scripts/tools/launch_habitat_gs_keyboard_camera.py` 当前仍暴露 Habitat-ish `x, y, height_y` 语义，并且带有 `--scene-up y|z` 分支；这和 adapter 层统一目标不一致。
- Habitat-GS scene asset 可能是 y-up，也可能是原始 z-up PLY。坐标统一 plan 必须区分“仿真器世界坐标转换”和“资产导入/预处理坐标转换”，不能混在 `Pose` 语义里。

## 上层坐标系约定

I2O2I 上层统一采用 ROS / IsaacSim 风格的完整 6DoF frame：

```text
x = world forward/reference east-like axis
y = world left/reference north-like axis
z = up

roll  = rotation around +x
pitch = rotation around +y
yaw   = rotation around +z

yaw = 0      -> facing +x
yaw = +pi/2  -> facing +y
yaw = pi     -> facing -x
yaw = -pi/2  -> facing -y
```

当前代码里的 `common.types.Pose` 是这个 6DoF frame 的导航 2D 投影：

```text
Pose.x   = I2O2I world x, meters
Pose.y   = I2O2I world y, meters
Pose.yaw = yaw around up axis, radians
```

完整姿态中的其他分量目前分散在以下位置：

- `start_pose.z`
- `start_pose.height_y` legacy alias
- `Observation.metadata["z"]` 或 `Observation.metadata["height"]`
- `Observation.metadata["roll"]` / `Observation.metadata["pitch"]`（后续建议补齐）
- simulator config 中的 `agent.height_y` / camera height
- viewer 的 `pitch`

因此正确表述是：

- 系统坐标约定包含完整 `x/y/z + roll/pitch/yaw`。
- 当前 `Pose` 类型未承载 `z/roll/pitch`，只是 2D navigation API。
- Habitat adapter 先修正 `x/y/z/yaw` 的必要转换；viewer、camera、未来 3D tool 应按完整 6DoF 转换处理 `roll/pitch/yaw`。

## Simulator Native 坐标系

### IsaacSim

IsaacSim adapter 当前基本等同 I2O2I convention：

```text
Isaac x = I2O2I x
Isaac y = I2O2I y
Isaac z = up
```

需要做的是文档确认和单位检查，不应在 Isaac path 里引入 Habitat 专用转换。

### Habitat-Sim / Habitat-GS

以 Habitat-Sim agent/world convention 为准：

```text
Habitat x = right
Habitat y = up
Habitat z = back
agent yaw=0 faces -z
```

对应 I2O2I：

```text
I2O2I +x front -> Habitat -z
I2O2I +y left  -> Habitat -x
I2O2I +z up    -> Habitat +y
```

## 6DoF 转换公式

定义 I2O2I 到 Habitat 的坐标基变换矩阵：

```text
C_i2o2i_to_hab =
[[ 0, -1,  0],
 [ 0,  0,  1],
 [-1,  0,  0]]
```

### Position: I2O2I -> Habitat

```text
x_hab = -y_i2o2i
y_hab =  z_i2o2i
z_hab = -x_i2o2i

p_hab = C_i2o2i_to_hab @ p_i2o2i
```

### Position: Habitat -> I2O2I

```text
x_i2o2i = -z_hab
y_i2o2i = -x_hab
z_i2o2i =  y_hab

p_i2o2i = C_i2o2i_to_hab.T @ p_hab
```

### Rotation

完整姿态不能只手写 roll / pitch / yaw 的经验公式。应使用 rotation matrix 或 quaternion 做坐标基变换：

```text
R_hab_body = C_i2o2i_to_hab @ R_i2o2i_body @ C_i2o2i_to_hab.T
R_i2o2i_body = C_i2o2i_to_hab.T @ R_hab_body @ C_i2o2i_to_hab
```

如果使用 quaternion，应等价地转换为 rotation matrix 后做上述 conjugation，再转回 simulator 需要的 quaternion 格式。

### 当前 2D `Pose` 特例

当前导航 `Pose` 假设：

```text
roll = 0
pitch = 0
only yaw is used by planner / policy
```

在这个 planar 特例下，Habitat yaw 数值可以保持和 I2O2I yaw 相同，前提是：

- Habitat yaw 按绕 `+y_hab` 的右手正方向定义。
- Habitat `yaw=0` face `-z_hab`。
- I2O2I `yaw=0` face `+x_i2o2i`。
- I2O2I `+x` 正好映射到 Habitat `-z`。

所以 `yaw_hab = yaw_i2o2i` 只能作为 `roll=pitch=0` 的 2D navigation 特例，不能推广到完整 6DoF camera pose。

## 必须统一的转换入口

建议在 `src/i2o2i_nav/sim/habitat_gs_env.py` 内集中实现以下 helper，并让所有 Habitat-native API 调用只通过它们：

```python
def _i2o2i_xyz_to_habitat(x: float, y: float, z: float) -> tuple[float, float, float]:
    return -y, z, -x

def _habitat_xyz_to_i2o2i(x_hab: float, y_hab: float, z_hab: float) -> tuple[float, float, float]:
    return -z_hab, -x_hab, y_hab

def _i2o2i_xy_to_habitat_xz(x: float, y: float) -> tuple[float, float]:
    return -y, -x

def _habitat_xz_to_i2o2i_xy(x_hab: float, z_hab: float) -> tuple[float, float]:
    return -z_hab, -x_hab

def _i2o2i_pose_to_habitat(pose: Pose, height: float) -> tuple[list[float], list[float]]:
    position = [-pose.y, height, -pose.x]
    # 2D navigation special case: roll=pitch=0, yaw value is preserved.
    rotation = _yaw_to_quat_wxyz(pose.yaw)
    return position, rotation

def _i2o2i_rotation_to_habitat(rotation_i2o2i) -> Any:
    # Full 6DoF path: convert quaternion/Euler to matrix R_i2o2i,
    # apply C @ R_i2o2i @ C.T, then convert to Habitat quaternion.
    ...

def _habitat_state_to_i2o2i_pose(position, rotation) -> Pose:
    x, y = _habitat_xz_to_i2o2i_xy(float(position[0]), float(position[2]))
    # 2D navigation special case: assumes roll=pitch=0.
    yaw = _quat_wxyz_to_yaw([rotation.w, rotation.x, rotation.y, rotation.z])
    return Pose(x=x, y=y, yaw=yaw)
```

需要注意：

- `_habitat_position_to_pose(position)` 只靠 position 不能恢复 yaw/roll/pitch，适合作为低层 position helper，不应作为完整 pose helper。
- `Pose` helper 只能覆盖 2D navigation case；viewer/camera 如果带 pitch 或 roll，必须走完整 rotation matrix/quaternion 转换。

## 需要修改的文件

### 1. `src/i2o2i_nav/common/types.py`

补充 `Pose` docstring，明确：

- `Pose` 是 I2O2I 6DoF world frame 的 2D navigation projection。
- `x/y` 是 world position，不是 body-frame displacement。
- `yaw` 单位是 radians，`yaw=0` faces `+x`。
- `z/roll/pitch` 属于系统坐标约定，但当前 `Pose` 类型不承载它们。
- 如果后续模块需要完整 6DoF，应新增 `Pose6D` / `FramePose`，不要把字段硬塞进现有 `Pose` 后静默改变公共 API。

### 2. `src/i2o2i_nav/sim/habitat_gs_env.py`

需要修正所有 Habitat API 边界：

- `_habitat_position_to_pose(position)`：
  - 当前：`Pose(x=position[0], y=position[2])`
  - 应改：`Pose(x=-position[2], y=-position[0])`

- `_i2o2i_pose_to_habitat(pose, height_y)`：
  - 当前：`[pose.x, height_y, pose.y]`
  - 应改：`[-pose.y, height_y, -pose.x]`

- `get_pose()`：
  - 应从 Habitat agent state 转回 I2O2I pose。

- `_set_agent_pose()`：
  - 输入 `start_pose.x/y/yaw/z` 均按 I2O2I convention 解释。
  - snap 后得到 Habitat-native snapped point，需要再转回 I2O2I only if logging or returning pose。

- `is_navigable(pose)`：
  - `pose` 是 I2O2I pose，传给 `pathfinder.is_navigable()` 前必须转换成 Habitat point。

- `_step_toward_waypoint(target)`：
  - `target` 是 I2O2I pose，`goal_position` 必须转换为 Habitat point。
  - `pose.distance_to(target)` 继续用 I2O2I 2D distance。

- `_geodesic_distance(target)`：
  - start/end 都必须转换成 Habitat point。

- `distance_to_goal()`：
  - `scene.goals` 和 `episode_cfg.goal_pose` 应声明使用 I2O2I `x/y`。

- `query_region()`：
  - overlay polygon 应按 I2O2I `x/y` 判断，不应使用 Habitat x/z。

### 3. `scripts/tools/launch_habitat_gs_keyboard_camera.py`

建议把 viewer 的 public interface 也改成 I2O2I convention：

- `--camera-pos` 帮助文案改成 `[x_i2o2i, y_i2o2i, z_up]`。
- 内部 `_set_agent_pose()` 调用 Habitat API 前做 I2O2I -> Habitat 转换。
- `_get_agent_pose()` 从 Habitat state 转回 I2O2I。
- `_print_pose()` 和 `_save_pose()` 输出可直接复制到 task config 的 I2O2I `start_pose`。
- WASD 更新逻辑按 I2O2I world/body-frame 计算：
  - forward: `x += cos(yaw) * d`, `y += sin(yaw) * d`
  - strafe left: `x += -sin(yaw) * d`, `y += cos(yaw) * d`
- 如果 viewer 支持 `pitch` 或未来支持 `roll`，相机姿态必须按完整 6DoF rotation matrix/quaternion 转换，不能继续假设 yaw 数值保持不变。

关于 `--scene-up`：

- adapter 层不建议长期支持 per-scene up-axis 分支。
- 如果原始 PLY 是 z-up，优先在资产预处理阶段统一旋转成 Habitat y-up，并生成匹配 navmesh。
- viewer 可短期保留 `--scene-up` 作为资产调试选项，但输出 pose 必须标注是否已转换到 I2O2I convention。

### 4. `configs/sim/habitat_gs.yaml`

补充注释：

- 所有 task-facing `start_pose`、goal、region overlay 都使用 I2O2I convention。
- `scene.scene`、`scene.navmesh_path` 是 Habitat-native asset path，不代表 pose 坐标语义。
- `agent.height_y` 是传给 Habitat y-up 的 agent/camera height，不是 `Pose.y`。

### 5. `configs/tasks/workflows/habitat_gs_i2o2i_smoke.yaml`

检查并统一：

- `start_pose.x/y/yaw/z` 使用 I2O2I convention。
- `goal_pose`、`target_xy`、workflow target 使用 I2O2I convention。
- 如果这些值来自旧 viewer 输出，需要先确认 viewer 当时输出的是 Habitat-native 还是 I2O2I。

### 6. `region_overlays` 字段迁移

建议新字段使用：

```yaml
region_overlays:
  - name: source_lobby
    domain: indoor
    building: source_building
    floor: 1F
    place: lobby
    polygon_xy:
      - [0.0, 0.0]
      - [5.0, 0.0]
      - [5.0, 5.0]
      - [0.0, 5.0]
```

兼容策略：

- 新代码优先读 `polygon_xy`。
- 若只有旧字段 `polygon_xz`，先继续兼容，但 warning：`polygon_xz is deprecated; use polygon_xy in I2O2I coordinates`。
- 不要把 I2O2I `Pose.y` 写成 `z`，避免和 3D height 混淆。

## 测试计划

更新 `tests/sim/test_habitat_gs_env.py`，不依赖真实 Habitat-GS：

1. 转换函数测试：
   - I2O2I `(x=1, y=0, z=0.2)` -> Habitat `[0, 0.2, -1]`
   - I2O2I `(x=0, y=1, z=0.2)` -> Habitat `[-1, 0.2, 0]`
   - Habitat `[2, 0.2, -3]` -> I2O2I `(x=3, y=-2)`

2. yaw 测试：
   - `yaw=0` quaternion face `-z_hab`
   - `yaw=pi/2` face `-x_hab`
   - `_quat_wxyz_to_yaw(_yaw_to_quat_wxyz(yaw)) ~= yaw`
   - 明确这些测试只覆盖 `roll=pitch=0` 的 2D navigation special case

3. 完整 rotation 测试：
   - 构造带 `roll/pitch/yaw` 的 rotation matrix。
   - 验证 `R_hab = C @ R_i2o2i @ C.T`。
   - 验证反向转换 `C.T @ R_hab @ C` 可以恢复原始 rotation。
   - 如果暂不实现 `Pose6D`，至少把该测试放在纯函数层，为 viewer/camera 后续接入留接口。

4. reset/get_pose round-trip：
   - `reset(start_pose={x: 3, y: 4, z: 0.2, yaw: 0.7})`
   - fake Habitat internal state 应是 `[-4, 0.2, -3]`
   - `get_pose()` 返回 `Pose(3, 4, 0.7)`

5. pathfinder input 测试：
   - `is_navigable(Pose(1, 2, 0))` 应传入 Habitat point `[-2, height, -1]`
   - `_step_toward_waypoint(Pose(5, 6, 0))` 的 `goal_position` 应是 `[-6, height, -5]`
   - `_geodesic_distance(Pose(...))` 的 start/end 都应是 Habitat-native point

6. region overlay 测试：
   - `polygon_xy` 使用 I2O2I coordinates。
   - 旧 `polygon_xz` 兼容但不作为新配置推荐。

## 实施步骤

1. 文档确认：先确认本 plan 的上层 convention 和公式。
2. 修改 `common.types.Pose` docstring。
3. 修复 `HabitatGSSimulator` 中所有 Habitat API 边界转换。
4. 同步更新 `tests/sim/test_habitat_gs_env.py`。
5. 调整 Habitat-GS viewer public interface，使保存的 pose 能直接进入 task config。
6. 更新 `configs/sim/habitat_gs.yaml` 和 smoke config 注释；必要时转换旧 `start_pose`。
7. 运行最小测试：

```bash
PYTHONPATH=src pytest -q tests/sim/test_habitat_gs_env.py
```

8. 再运行相关 mock/unit 测试：

```bash
PYTHONPATH=src pytest -q tests/sim tests/policy tests/tools
```

9. 真实 Habitat-GS smoke test 手动运行，不放入默认 CI：

```bash
scripts/tools/launch_habitat_gs_keyboard_camera.sh
PYTHONPATH=src python scripts/tests/test_habitat_gs_scene56_load.py
```

## 验收标准

- `HabitatGSSimulator.reset(start_pose={x: 1, y: 0, z: 0.2, yaw: 0})` 后，Habitat agent position 为 `[0, 0.2, -1]`。
- `HabitatGSSimulator.reset(start_pose={x: 0, y: 1, z: 0.2, yaw: 0})` 后，Habitat agent position 为 `[-1, 0.2, 0]`。
- `HabitatGSSimulator.get_pose()` 返回的 I2O2I `Pose(x, y, yaw)` 与输入 start pose 在浮点误差范围内一致。
- 完整 6DoF rotation helper 使用 `C @ R @ C.T`，并通过纯函数测试验证 round-trip；当前 `Pose` path 明确只使用 `roll=pitch=0` 的 yaw 特例。
- `is_navigable()`、`_step_toward_waypoint()`、`_geodesic_distance()` 传给 Habitat pathfinder 的点都是 Habitat-native point。
- `launch_habitat_gs_keyboard_camera.sh` 打印/保存的 `start_pose` 能直接复制到 I2O2I task config。
- `PYTHONPATH=src pytest -q tests/sim/test_habitat_gs_env.py` 通过。

## 风险与注意事项

- 历史 episode config、trace、viewer 保存的 pose 可能是旧 Habitat-ish convention；不能无脑复用，需要标记来源并转换。
- Navmesh 文件仍是 Habitat-native 资产，不需要转换；但所有传给 pathfinder 的 query point 必须转换。
- 如果 raw PLY 是 z-up，优先用资产预处理脚本生成 y-up Habitat asset 和对应 navmesh；不要在上层 `Pose` 里混入 asset-up-axis 语义。
- `polygon_xz` 命名容易导致新错误，应迁移到 `polygon_xy`。
- IsaacSim path 不应因为 Habitat-GS 修复而改变实验语义；相关测试要覆盖 IsaacSim import/lazy import 不被破坏。
- 不要把 “当前 `Pose` 不含 `z/roll/pitch`” 理解成系统不需要完整 6DoF；这只是当前导航 API 的简化。

## 后续增强

- 在 `BaseSimulator` 接口文档中明确坐标系约定。
- 抽出 `src/i2o2i_nav/sim/coordinates.py`，集中放置纯函数转换和测试。
- 在 trace metadata 中同时记录：
  - `pose_i2o2i`
  - simulator-native `agent_state.position`
  - `coordinate_system_version`
- 给 viewer 输出文件增加 `coordinate_system: i2o2i_v1` 字段，防止旧 pose 混用。
