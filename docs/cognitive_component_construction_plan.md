# Cognitive Coordination 组件构建计划

参考 `src/i2o2i_nav/coordinator/task_decomposer/` 与 `src/i2o2i_nav/coordinator/location_state/` 的子包拆分模式，将 `SpatialGrounding`、`LongHorizonMemory`、`SpatialMemory`、`TransitionVerifier` 四个组件按统一结构实现/重构。

## 目标结构

```text
src/i2o2i_nav/coordinator/
├── location_state/              # 已存在
├── task_decomposer/             # 已存在
├── spatial_grounding/           # 新建
├── spatial_memory/              # 新建
├── long_horizon_memory/         # 由 memory.py 重构
├── transition_verifier/         # 由 transition_verifier.py 重构
```

每个子包内部统一为：

```text
<component>/
├── __init__.py      # 对外暴露 Protocol + factory
├── base.py          # 抽象协议/基类
├── rule.py          # rule backend
├── llm.py           # llm backend（如适用）
├── hybrid.py        # hybrid backend（如适用）
└── factory.py       # create_xxx(config)
```

---

## 1. SpatialGrounding

### 1.1 职责
将门、出口、楼梯、电梯、标牌、建筑立面、入口和最终语义目标等视觉实体，与 map、POI、navmesh 和局部目标建立对应。输出带置信度的候选实体及其空间关系，供 `LocationStateEstimator`、`TransitionVerifier` 与 workflow 共享。

### 1.2 目标文件

```text
spatial_grounding/
├── __init__.py
├── base.py
├── rule.py
├── llm.py
├── hybrid.py
└── factory.py
```

### 1.3 接口草案

```python
# base.py
class SpatialGroundingProtocol(ABC):
    @abstractmethod
    def ground_targets(
        self,
        instruction: str,
        observation: Observation,
        location_state: LocationState,
        map_context: Optional[Dict[str, Any]] = None,
    ) -> GroundedSpatialEntities:
        """输出语义目标与视觉/地图实体的对应关系。"""

    @abstractmethod
    def match_entity(
        self,
        entity_type: str,          # "portal", "entrance", "stair", "elevator", "sign", ...
        candidates: List[Dict[str, Any]],
        observation: Observation,
        location_state: LocationState,
    ) -> EntityMatchResult:
        """在候选中匹配最符合当前状态与观测的实体。"""
```

### 1.4 关键数据类型（建议新增到 `common/planning_types.py`）

- `GroundedSpatialEntities`：语义目标 → 候选实体列表（含置信度、空间关系、证据来源）
- `EntityMatchResult`：单个匹配结果（entity_id、confidence、source、reason）

### 1.5 Backend 分工

- **rule**：基于 heuristics（距离、朝向、语义标签、navmesh 可达性）匹配。
- **llm**：多模态 LLM 对图像/深度/地图做目标对应，输出结构化 JSON。
- **hybrid**：rule 快速初筛 + llm 对 top-k 候选做复核。

### 1.6 依赖
- `LocationState`
- `Observation`
- map/POI context（`map_context`）
- 多模态 LLM client（llm/hybrid backend）

---

## 2. SpatialMemory

### 2.1 职责
维护跨 episode 或长程的空间拓扑记忆：建筑、楼层、入口、portal、POI、已探索区域、失败区域等。与 `LongHorizonMemory` 的“episode 内事件记忆”互补，更偏向地图/拓扑层面的持久或半持久知识。

### 2.2 目标文件

```text
spatial_memory/
├── __init__.py
├── base.py
├── rule.py          # 基于 navmesh/occupancy/POI 的拓扑更新
├── llm.py           # 可选：用 LLM 做场景摘要/空间关系抽取
└── factory.py
```

> 注：`SpatialMemory` 如果初期只需一个实现，可只保留 `base.py` + `rule.py` + `factory.py`，后续再扩展 `llm.py`/`hybrid.py`。

### 2.3 接口草案

```python
# base.py
class SpatialMemoryProtocol(ABC):
    @abstractmethod
    def update(self, location_state: LocationState, observation: Observation) -> None:
        """根据当前观测更新空间拓扑记忆。"""

    @abstractmethod
    def query(
        self,
        query_type: str,           # "entrance", "portal", "stair", "elevator", "poi"
        building: Optional[str] = None,
        floor: Optional[str] = None,
    ) -> List[SpatialMemoryEntry]:
        """按类型/建筑/楼层查询记忆实体。"""

    @abstractmethod
    def mark_invalid(self, entity_id: str, reason: str) -> None:
        """标记某实体已失败（如错误入口、不可通过 portal）。"""
```

### 2.4 关键数据类型

- `SpatialMemoryEntry`：entity_id、entity_type、building、floor、pose/region、confidence、visited_count、invalid、source

### 2.5 与 `LongHorizonMemory` 的关系

| 维度 | SpatialMemory | LongHorizonMemory |
|---|---|---|
| 粒度 | 空间实体/拓扑 | episode 事件/决策 |
| 生命周期 | 可跨 episode 持久 | 通常单 episode |
| 内容 | 入口、portal、POI、楼层连接 | 成功/失败 portal、路线进度、失败事件 |
| 使用方 | `SpatialGrounding`、planner | `TransitionVerifier`、`RecoveryManager` |

---

## 3. LongHorizonMemory

### 3.1 现状
当前为 `src/i2o2i_nav/coordinator/memory.py` 中的单一 `LongHorizonMemory` dataclass。

### 3.2 目标
保留当前 episode 级语义，但拆分为子包，并为后续 rule/llm 后端扩展留出接口。

### 3.3 目标文件

```text
long_horizon_memory/
├── __init__.py
├── base.py          # LongHorizonMemoryProtocol
├── rule.py          # 当前 dataclass 的实现迁移至此
├── llm.py           # 可选：LLM 辅助摘要/检索
└── factory.py
```

### 3.4 接口草案

```python
# base.py
class LongHorizonMemoryProtocol(ABC):
    @abstractmethod
    def mark_verified(self, portal: Optional[str] = None, entrance: Optional[str] = None) -> None: ...

    @abstractmethod
    def mark_failure(
        self,
        failure_type: FailureType,
        details: Dict[str, Any],
        location_state: Optional[LocationState] = None,
    ) -> None: ...

    @abstractmethod
    def mark_workflow_completed(self, workflow_name: str) -> None: ...

    @abstractmethod
    def update_route_progress(self, progress: float) -> None: ...

    @abstractmethod
    def update_last_reliable_pose(self, pose: Pose) -> None: ...

    @abstractmethod
    def query_candidates(self, candidate_type: str) -> List[str]: ...

    @abstractmethod
    def get_recovery_anchor(self) -> Optional[Pose]: ...

    @abstractmethod
    def summarize_for_skill(self) -> str: ...

    @abstractmethod
    def reset(self) -> None: ...
```

### 3.5 迁移步骤
1. 将 `memory.py` 中的 `LongHorizonMemory` 改名为 `RuleLongHorizonMemory` 放入 `long_horizon_memory/rule.py`。
2. 在 `long_horizon_memory/base.py` 定义 `LongHorizonMemoryProtocol`。
3. `long_horizon_memory/factory.py` 提供 `create_long_horizon_memory(config)`，默认 backend `rule`。
4. 更新所有 `from i2o2i_nav.coordinator.memory import LongHorizonMemory` 为 `from i2o2i_nav.coordinator.long_horizon_memory import LongHorizonMemoryProtocol, create_long_horizon_memory`。
5. 将 `LongHorizonMemory` 作为 `RuleLongHorizonMemory` 的别名或保持 dataclass 名称不变以兼容历史调用。

---

## 4. TransitionVerifier

### 4.1 现状
当前为 `src/i2o2i_nav/coordinator/transition_verifier.py` 中的单一 `TransitionVerifier` 类。

### 4.2 目标
拆分为子包，支持 rule 与 llm/hybrid 后端。当前 rule 实现保留为默认。

### 4.3 目标文件

```text
transition_verifier/
├── __init__.py
├── base.py          # TransitionVerifierProtocol
├── rule.py          # 当前 TransitionVerifier 迁移至此
├── llm.py           # LLM 做 precondition / completion / consistency 判断
├── hybrid.py        # rule 快速否决 + LLM 复核
└── factory.py
```

### 4.4 接口草案

```python
# base.py
class TransitionVerifierProtocol(ABC):
    @abstractmethod
    def can_switch(
        self,
        current_workflow: WorkflowPhase,
        next_workflow: WorkflowPhase,
        location_state: LocationState,
        memory: LongHorizonMemoryProtocol,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> TransitionVerdict: ...

    @abstractmethod
    def is_subgoal_completed(
        self,
        workflow: WorkflowPhase,
        observation: Observation,
        location_state: LocationState,
        skill_response: SkillResponse,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> TransitionVerdict: ...

    @abstractmethod
    def is_belief_consistent(
        self,
        location_state: LocationState,
        map_evidence: Optional[Dict[str, Any]],
        visual_evidence: Optional[Dict[str, Any]],
        memory: LongHorizonMemoryProtocol,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> TransitionVerdict: ...
```

### 4.5 迁移步骤
1. 将 `transition_verifier.py` 中的 `TransitionVerifier` 改名为 `RuleTransitionVerifier` 放入 `transition_verifier/rule.py`。
2. `transition_verifier/base.py` 定义 `TransitionVerifierProtocol`。
3. `transition_verifier/factory.py` 提供 `create_transition_verifier(config)`，默认 backend `rule`。
4. 更新 `i2o2i_agent.py`、`cognitive_tools.py`、workflow 等引用点。

---

## 5. 公共依赖与类型调整

### 5.1 新增/调整类型
建议在 `src/i2o2i_nav/common/planning_types.py` 或新增 `src/i2o2i_nav/common/spatial_types.py` 中定义：

- `GroundedSpatialEntities`
- `EntityMatchResult`
- `SpatialMemoryEntry`

### 5.2 CognitiveTools 更新
`src/i2o2i_nav/coordinator/cognitive_tools.py` 中的 `CognitiveToolRegistry` 需支持新增组件：

- `spatial_grounding`
- `spatial_memory`
- `long_horizon_memory`
- `transition_verifier`

### 5.3 Agent 集成
`I2O2IAgent` 初始化时统一通过 factory 创建：

```python
self.spatial_grounding = create_spatial_grounding(cognitive_cfg.get("spatial_grounding"))
self.spatial_memory = create_spatial_memory(cognitive_cfg.get("spatial_memory"))
self.long_horizon_memory = create_long_horizon_memory(cognitive_cfg.get("long_horizon_memory"))
self.transition_verifier = create_transition_verifier(cognitive_cfg.get("transition_verifier"))
```

---

## 6. 配置扩展

`configs/d2d.yaml` 中 `cognitive` 块扩展为：

```yaml
cognitive:
  location_state_estimator:
    backend: rule
    llm: { ... }
  task_decomposer:
    backend: rule
    llm: { ... }
  spatial_grounding:
    backend: rule
    llm: { ... }
  spatial_memory:
    backend: rule
  long_horizon_memory:
    backend: rule
  transition_verifier:
    backend: rule
    llm: { ... }
```

---

## 7. 测试计划

为每个组件新增/迁移对应测试文件到 `tests/cognitive/`：

```text
tests/cognitive/
├── test_cognitive_tool_registry.py      # 已存在
├── test_location_state.py               # 已存在
├── test_task_decomposer.py              # 已存在
├── test_spatial_grounding.py            # 新增
├── test_spatial_memory.py               # 新增
├── test_long_horizon_memory.py          # 由 test_memory.py 迁移/扩展
└── test_transition_verifier.py          # 由 test_transition_verifier.py 迁移/扩展
```

测试覆盖：
- factory 根据 backend 创建正确实现
- rule backend 的核心 happy path 与边界条件
- llm backend 的 client 配置与 fallback
- hybrid backend 的 rule→llm 调用链路
- protocol 接口一致性

---

## 8. 实施顺序建议

1. **LongHorizonMemory**（风险最低，当前实现直接迁移）
2. **TransitionVerifier**（当前实现直接迁移，但引用点多）
3. **SpatialMemory**（新组件，先实现 rule backend）
4. **SpatialGrounding**（依赖 SpatialMemory 与 LocationState，最后实现）
5. 更新 `CognitiveToolRegistry` 与 `I2O2IAgent`
6. 更新配置与测试
7. 全量 `pytest` 回归

---

## 9. 风险与注意事项

- `LongHorizonMemory` 当前被 `TaskDecomposerProtocol` 接口直接引用（`memory: Optional[LongHorizonMemory]`）。重构为 protocol 后，类型提示需改为 `LongHorizonMemoryProtocol`。
- `TransitionVerifier` 当前构造函数接收 `config: Dict[str, Any]`，新 factory 需保持兼容。
- `SpatialGrounding` 与 `SpatialMemory` 是新增概念，需先明确数据类型再实现 backend，避免后续大量返工。
- 建议每次重构/新增一个组件后都跑一遍 `pytest -q`，避免累积错误。
