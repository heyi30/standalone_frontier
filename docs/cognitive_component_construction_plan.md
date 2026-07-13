# Cognitive Coordination 组件构建计划

本文档用于指导 `src/i2o2i_nav/tools/` 下 cognitive coordination 组件的拆分、补齐与集成。当前已完成子包化的参考实现是：

- `src/i2o2i_nav/tools/location_state/`
- `src/i2o2i_nav/tools/task_decomposer/`

后续新增或重构组件应复用这两个 tool 的结构：`base.py` 定义 protocol，`rule.py` 提供确定性默认实现，`llm.py` / `hybrid.py` 作为可选后端，`factory.py` 通过 `backend` 配置创建实例。

## 0. 设计约束

### 0.1 项目边界

- 当前只覆盖 cognitive coordination runtime：goal grounding、task decomposition、location state、memory、spatial grounding、transition verification。
- 不在本计划内实现 benchmark P5 相关模块，包括 benchmark loader、annotations、metrics、IsaacSim/3DGS env adapter、batch runner、baselines。
- 不改变现有 workflow phase、skill adapter 协议、episode 输出 schema。
- 不改变训练、评测、数据 split、checkpoint 或已报告结果。

### 0.2 实现原则

- 默认 backend 必须是 `rule`，保证 mock / unit tests 不依赖 GPU、checkpoint 或外部 HTTP service。
- `llm` backend 只能通过 config / env 注入 model、base_url、API key；源码不得硬编码。
- `hybrid` backend 应采用 rule 初筛或快速否决，再选择性调用 LLM。
- 所有 factory 都接受 `Dict[str, Any] | None`，缺省配置等价于 `{"backend": "rule"}`。
- 重构已有单文件模块时必须保留兼容 import，至少在一个迁移周期内支持旧路径。
- 数据类型优先放在 `src/i2o2i_nav/common/planning_types.py`；如果空间类型继续增长，再拆到 `common/spatial_types.py`。

### 0.3 与现有 tool 的对齐

参考模式：

```text
<component>/
├── __init__.py
├── base.py
├── rule.py
├── llm.py
├── hybrid.py
└── factory.py
```

其中 `location_state` 与 `task_decomposer` 当前已使用：

- `LocationStateEstimatorProtocol`
- `TaskDecomposerProtocol`
- `create_location_state_estimator(config)`
- `create_task_decomposer(config)`
- `_BACKENDS = {"rule": ..., "llm": ..., "hybrid": ...}`

新增组件应保持同样的命名、错误风格和 backend 行为。

## 1. 目标结构

```text
src/i2o2i_nav/tools/
├── location_state/              # 已存在
├── task_decomposer/             # 已存在
├── spatial_grounding/           # 新建
├── spatial_memory/              # 新建
├── long_horizon_memory/         # 由 memory.py 迁移
├── transition_verifier/         # 由 transition_verifier.py 迁移
├── memory.py                    # 兼容 shim，保留旧 import
└── transition_verifier.py       # 兼容 shim，保留旧 import
```

迁移完成后的 import 目标：

```python
from i2o2i_nav.tools.long_horizon_memory import (
    LongHorizonMemoryProtocol,
    RuleLongHorizonMemory,
    LongHorizonMemory,
    create_long_horizon_memory,
)
from i2o2i_nav.tools.transition_verifier import (
    TransitionVerifierProtocol,
    RuleTransitionVerifier,
    TransitionVerifier,
    create_transition_verifier,
)
```

`LongHorizonMemory` 与 `TransitionVerifier` 作为兼容别名保留，避免一次性修改所有调用点。

## 2. SpatialGrounding

### 2.1 职责

`SpatialGrounding` 将自然语言目标、视觉实体与地图/POI/navmesh 候选建立对应关系。它不直接发控制命令，只输出结构化候选、置信度和证据，供 `TaskDecomposer`、`LocationStateEstimator`、`TransitionVerifier`、workflow 使用。

典型实体：

- `portal`: 门、通道、室内外连通口
- `entrance`: 建筑入口
- `exit`: 建筑出口
- `stair`: 楼梯
- `elevator`: 电梯
- `sign`: 标牌
- `poi`: 最终语义目标
- `building`: 建筑或建筑立面

### 2.2 文件结构

```text
spatial_grounding/
├── __init__.py
├── base.py
├── rule.py
├── llm.py
├── hybrid.py
└── factory.py
```

### 2.3 接口草案

```python
class SpatialGroundingProtocol(ABC):
    @abstractmethod
    def ground_targets(
        self,
        instruction: str,
        observation: Observation,
        location_state: LocationState,
        map_context: Optional[Dict[str, Any]] = None,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> GroundedSpatialEntities:
        """Ground semantic targets to visual/map entities."""

    @abstractmethod
    def match_entity(
        self,
        entity_type: str,
        candidates: List[Dict[str, Any]],
        observation: Observation,
        location_state: LocationState,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> EntityMatchResult:
        """Select the best candidate entity for the current observation/state."""
```

### 2.4 数据类型

建议新增到 `common/planning_types.py`：

```python
@dataclass
class SpatialEntityCandidate:
    entity_id: str
    entity_type: str
    name: str = ""
    pose: Optional[Pose] = None
    region: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    source: str = "unknown"
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GroundedSpatialEntities:
    raw_instruction: str
    candidates: List[SpatialEntityCandidate] = field(default_factory=list)
    selected_entity_id: Optional[str] = None
    confidence: float = 0.0
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EntityMatchResult:
    entity_id: Optional[str]
    entity_type: str
    confidence: float
    source: str
    reason: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
```

### 2.5 Backend 分工

- `rule`: 基于 entity type、语义标签、距离、朝向、楼层、navmesh 可达性和 `LocationState` 做匹配。必须可离线运行。
- `llm`: 使用图像、可选深度/地图文本、候选列表，让多模态 LLM 返回结构化 JSON。失败时 fallback 到 `rule`。
- `hybrid`: rule 生成 top-k 候选；LLM 只复核 top-k 或消歧，不扫描无限候选。

### 2.6 首版最小实现

首版只要求：

- `create_spatial_grounding({"backend": "rule"})` 可用。
- `rule.match_entity()` 能从候选中返回最高置信候选或空结果。
- `rule.ground_targets()` 能把 `map_context["entities"]` / `map_context["pois"]` 转为 `GroundedSpatialEntities`。
- LLM / hybrid 可以先提供 class skeleton，但不要在默认路径调用外部服务。

## 3. SpatialMemory

### 3.1 职责

`SpatialMemory` 维护空间实体和拓扑记忆，关注“哪里有什么”和“是否访问/失败过”。它和 `LongHorizonMemory` 的区别是：前者偏空间拓扑，可跨 episode 或场景复用；后者偏当前 episode 的事件、决策和恢复上下文。

### 3.2 文件结构

```text
spatial_memory/
├── __init__.py
├── base.py
├── rule.py
├── llm.py           # 可选，首版可不实现真实调用
└── factory.py
```

如果首版没有 `llm` 实现，可以不注册 `llm` backend；但 factory 错误信息必须清晰列出 supported backends。

### 3.3 接口草案

```python
class SpatialMemoryProtocol(ABC):
    @abstractmethod
    def update(
        self,
        location_state: LocationState,
        observation: Observation,
        entities: Optional[GroundedSpatialEntities] = None,
    ) -> None:
        """Update spatial/topological memory from current observation."""

    @abstractmethod
    def query(
        self,
        query_type: str,
        building: Optional[str] = None,
        floor: Optional[str] = None,
        include_invalid: bool = False,
    ) -> List[SpatialMemoryEntry]:
        """Query remembered entities by type/building/floor."""

    @abstractmethod
    def mark_invalid(self, entity_id: str, reason: str) -> None:
        """Mark an entity as invalid or failed."""

    @abstractmethod
    def reset_episode(self) -> None:
        """Clear episode-local state while preserving persistent entries if enabled."""
```

### 3.4 数据类型

```python
@dataclass
class SpatialMemoryEntry:
    entity_id: str
    entity_type: str
    name: str = ""
    building: str = "unknown"
    floor: str = "unknown"
    pose: Optional[Pose] = None
    region: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    visited_count: int = 0
    invalid: bool = False
    invalid_reason: str = ""
    source: str = "unknown"
    evidence: Dict[str, Any] = field(default_factory=dict)
```

### 3.5 与 LongHorizonMemory 的边界

| 维度 | SpatialMemory | LongHorizonMemory |
|---|---|---|
| 粒度 | 空间实体、拓扑、POI、portal | episode 事件、workflow 进度、失败记录 |
| 生命周期 | 可配置为跨 episode 或单 scene 持久 | 默认单 episode |
| 典型写入 | observed entrance、invalid portal、visited POI | mark_failure、mark_verified、route_progress |
| 典型读取 | SpatialGrounding、planner、TransitionVerifier | RecoveryManager、SkillRouter、TransitionVerifier |

首版不要引入数据库或长期落盘格式，除非后续明确需要可复现实验产物。

## 4. LongHorizonMemory

### 4.1 现状

当前实现位于：

```text
src/i2o2i_nav/tools/memory.py
```

类名为 `LongHorizonMemory`，已经被 `agent`、`workflows`、`task_decomposer`、`recovery`、`skill_router`、`transition_verifier` 和测试直接 import。

### 4.2 目标

将实现迁移到子包，但保持旧 import 可用：

```text
long_horizon_memory/
├── __init__.py
├── base.py
├── rule.py
├── llm.py           # 可选 skeleton
└── factory.py
```

`memory.py` 改为兼容 shim：

```python
from i2o2i_nav.tools.long_horizon_memory import (
    LongHorizonMemory,
    LongHorizonMemoryProtocol,
    RuleLongHorizonMemory,
    create_long_horizon_memory,
)
```

### 4.3 接口草案

```python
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

### 4.4 迁移要求

1. 将当前 dataclass 实现复制到 `long_horizon_memory/rule.py`，命名为 `RuleLongHorizonMemory`。
2. 在 `long_horizon_memory/__init__.py` 中提供 `LongHorizonMemory = RuleLongHorizonMemory` 兼容别名。
3. `create_long_horizon_memory(config)` 默认返回 `RuleLongHorizonMemory`。
4. 第一阶段不强制修改所有旧 import；只新增新路径测试，确保旧路径仍通过。
5. 第二阶段再逐步把内部类型提示从 `LongHorizonMemory` 改为 `LongHorizonMemoryProtocol`。

## 5. TransitionVerifier

### 5.1 现状

当前实现位于：

```text
src/i2o2i_nav/tools/transition_verifier.py
```

类名为 `TransitionVerifier`，负责：

- `can_switch(...)`
- `is_subgoal_completed(...)`
- `is_belief_consistent(...)`

它是 workflow 切换的授权点。`PolicyResponse.stop=True` 不能绕过它直接切换 workflow。

### 5.2 目标

拆分为子包并支持 rule / llm / hybrid：

```text
transition_verifier/
├── __init__.py
├── base.py
├── rule.py
├── llm.py
├── hybrid.py
└── factory.py
```

旧文件 `transition_verifier.py` 改为兼容 shim，并导出 `TransitionVerifier = RuleTransitionVerifier`。

### 5.3 接口草案

```python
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
    ) -> TransitionVerdict:
        """Authorize or reject workflow transition."""

    @abstractmethod
    def is_subgoal_completed(
        self,
        workflow: WorkflowPhase,
        observation: Observation,
        location_state: LocationState,
        policy_response: PolicyResponse,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> TransitionVerdict:
        """Verify whether current subgoal is complete."""

    @abstractmethod
    def is_belief_consistent(
        self,
        location_state: LocationState,
        map_evidence: Optional[Dict[str, Any]],
        visual_evidence: Optional[Dict[str, Any]],
        memory: LongHorizonMemoryProtocol,
        spatial_memory: Optional[SpatialMemoryProtocol] = None,
    ) -> TransitionVerdict:
        """Check consistency between current belief and evidence."""
```

### 5.4 Backend 分工

- `rule`: 当前逻辑原样迁移，作为默认实现。
- `llm`: 只对 precondition、completion、belief consistency 做结构化判断；输出必须转换为 `TransitionVerdict`。
- `hybrid`: rule hard reject 优先；只有 rule 认为 ambiguous / low-confidence 时调用 LLM 复核。

### 5.5 迁移要求

1. 保持 `TransitionVerdict` 使用 `common/types.py` 中的现有定义。
2. 保持构造函数 `__init__(config: Dict[str, Any])` 兼容。
3. `create_transition_verifier(config)` 默认 backend 为 `rule`。
4. 第一阶段保留 `from i2o2i_nav.tools.transition_verifier import TransitionVerifier` 可用。
5. `CognitiveToolRegistry`、`I2O2IAgent` 后续可切到 factory，但不能改变 verifier 授权语义。

## 6. CognitiveToolRegistry 与 Agent 集成

### 6.1 Registry 增量扩展

当前 `CognitiveToolRegistry` 已注册：

- `estimate_location`
- `ground_goal`
- `decompose_task`
- `verify_transition`
- `update_memory`
- `detect_progress`
- `recover`

新增组件后建议扩展为：

- `ground_spatial_entities`: 调用 `SpatialGroundingProtocol.ground_targets`
- `query_spatial_memory`: 查询 `SpatialMemoryProtocol.query`
- `update_spatial_memory`: 写入观测到的空间实体

这些 tool 应返回 `CognitiveToolResult`，不要让 LLM 直接修改全局状态。

### 6.2 Agent 初始化

目标形态：

```python
cognitive_cfg = coord_config.get("cognitive", coord_config)

self.location_estimator = create_location_state_estimator(
    cognitive_cfg.get("location_state_estimator", {})
)
self.task_decomposer = create_task_decomposer(
    cognitive_cfg.get("task_decomposer", {})
)
self.long_horizon_memory = create_long_horizon_memory(
    cognitive_cfg.get("long_horizon_memory", {})
)
self.transition_verifier = create_transition_verifier(
    cognitive_cfg.get("transition_verifier", {})
)
self.spatial_memory = create_spatial_memory(
    cognitive_cfg.get("spatial_memory", {})
)
self.spatial_grounding = create_spatial_grounding(
    cognitive_cfg.get("spatial_grounding", {})
)
```

为降低风险，建议先只引入 factory 与兼容别名，再改 `I2O2IAgent` 初始化路径。

## 7. 配置扩展

建议配置块：

```yaml
cognitive:
  location_state_estimator:
    backend: rule
    llm:
      provider: openai_compatible
      model: ${I2O2I_LOCATION_MODEL}
      base_url: ${I2O2I_LLM_BASE_URL}
      api_key_env: I2O2I_LLM_API_KEY

  task_decomposer:
    backend: rule
    validation:
      fallback_to_rule_on_error: true
      allow_blocked_unknown_goal: true

  spatial_grounding:
    backend: rule
    top_k: 5

  spatial_memory:
    backend: rule
    persist: false

  long_horizon_memory:
    backend: rule

  transition_verifier:
    backend: rule
```

注意：

- 不要把真实 API key 写入 YAML。
- 若现有 config 仍使用 `coordination.location_state_estimator` 或平铺字段，factory 调用处需保留兼容读取。
- 默认配置必须能在无网络、无 GPU、无外部服务条件下运行 unit tests。

## 8. 测试计划

### 8.1 文件布局

建议统一放在 `tests/tools/` 下：

```text
tests/tools/
├── location_state/
│   └── test_location_state.py
├── task_decomposer/
│   └── test_task_decomposer.py
├── spatial_grounding/
│   └── test_spatial_grounding.py
├── spatial_memory/
│   └── test_spatial_memory.py
├── long_horizon_memory/
│   └── test_long_horizon_memory.py
├── transition_verifier/
│   └── test_transition_verifier.py
└── test_cognitive_tool_registry.py
```

当前仓库仍有部分旧测试位于 `tests/tools/test_memory.py`、`tests/tools/test_transition_verifier.py`。迁移时可先保留旧文件，再逐步移动，避免一次性大 diff。

现有 `location_state` 与 `task_decomposer` 已形成两类测试资产：

- 离线 unit tests：`tests/tools/location_state/test_location_state.py`、`tests/tools/task_decomposer/test_task_decomposer.py`，使用 `FakeLLMClient` 覆盖 `rule` / `llm` / `hybrid` / factory / fallback。
- 手工 LLM smoke scripts：`test_location_state_standalone.py`、`test_task_decomposer_standalone.py`，依赖真实 `KIMI_API_KEY`，会在 `test_pictures/` 或 `test_cases/` 下写入 `result_<timestamp>.json`。

新增组件应优先复制第一类离线 unit test 模式。第二类 standalone script 只作为手工验证入口，不应纳入默认 pytest，也不要把新生成的 `result_<timestamp>.json` 作为必须产物。

### 8.2 覆盖要求

每个组件至少覆盖：

- factory 默认 backend 为 `rule`
- invalid backend 抛出 `ValueError`，错误信息包含 supported backends
- protocol 实例能被 registry / agent 接收
- rule backend happy path
- rule backend 空输入 / unknown / low-confidence 边界
- 兼容旧 import 路径

LLM / hybrid 测试要求：

- 使用 mock client，不访问真实服务。
- 验证 JSON parse / validation / fallback。
- 不依赖 API key、网络、GPU。
- mock response 必须与当前实现 schema 对齐。例如当前 `LLMTaskDecomposer` 使用 combined call，测试 JSON 应包含顶层 `goal` 与 `subtasks`，而不是旧的 goal-only 或 plan-only response。

### 8.3 具体 case 设计

以下 case 按当前代码实现设计，可直接作为 `pytest` 函数拆分。命名只作建议，重点是输入设置和断言。

#### 8.3.1 SpatialMemory

目标文件：`tests/tools/spatial_memory/test_spatial_memory.py`

已有基础 case：

- `test_factory_default_backend_is_rule`
- `test_factory_invalid_backend_raises`
- `test_update_adds_entities`
- `test_query_filters_by_building_and_floor`
- `test_mark_invalid_excludes_from_query`
- `test_reset_episode_clears_entries`
- `test_persist_prevents_reset`

建议补充 case：

- `test_update_existing_entity_increments_visit_and_keeps_max_confidence`
  - 输入：同一个 `entity_id="entrance_1"` 连续 update 两次，第一次 confidence=0.6，第二次 confidence=0.9。
  - 断言：`visited_count == 2`，`confidence == 0.9`，entry 数量仍为 1。

- `test_update_existing_entity_does_not_lower_confidence`
  - 输入：同一个 entity 先 confidence=0.9，再 confidence=0.4。
  - 断言：最终 `confidence == 0.9`，避免低置信观测覆盖高置信记忆。

- `test_update_existing_entity_refreshes_pose_when_present`
  - 输入：第一次 candidate 无 pose 或旧 pose，第二次 candidate 带 `Pose(3, 4, 0.5)`。
  - 断言：entry.pose 更新为新 pose。

- `test_query_sorts_by_confidence_desc`
  - 输入：三个 `entity_type="entrance"`，confidence 分别为 0.3、0.9、0.6。
  - 断言：`query("entrance")` 返回顺序为 0.9、0.6、0.3。

- `test_query_excludes_other_entity_types`
  - 输入：同时写入 `entrance`、`stair`、`poi`。
  - 断言：`query("entrance")` 只返回 entrance。

- `test_mark_invalid_preserves_reason`
  - 输入：`mark_invalid("entrance_1", "wrong entrance")`。
  - 断言：`include_invalid=True` 查询到 entry，且 `invalid is True`、`invalid_reason == "wrong entrance"`。

- `test_mark_invalid_unknown_entity_is_noop`
  - 输入：空 memory 上调用 `mark_invalid("missing", "not found")`。
  - 断言：不抛异常，`entries` 仍为空。

- `test_to_dict_serializes_entries`
  - 输入：写入一个带 name、region、confidence 的 candidate。
  - 断言：`to_dict()["entries"]["..."]` 包含 `entity_id`、`entity_type`、`visited_count`、`confidence`、`persist`。

- `test_update_without_entities_is_noop`
  - 输入：`entities=None`，observation 为普通 `rgb_front`。
  - 断言：当前实现不从图像派生实体，`entries` 仍为空。

#### 8.3.2 SpatialGrounding

目标文件：`tests/tools/spatial_grounding/test_spatial_grounding.py`

已有基础 case：

- `test_factory_default_backend_is_rule`
- `test_factory_llm_backend`
- `test_factory_hybrid_backend`
- `test_factory_invalid_backend_raises`
- `test_ground_targets_from_map_context`
- `test_ground_targets_empty_map_context`
- `test_match_entity_selects_best_candidate`
- `test_match_entity_no_candidates_returns_empty`

建议补充 case：

- `test_ground_targets_respects_top_k_before_selection`
  - 输入：`top_k=2`，`entities` 第 3 个 confidence 最高。
  - 断言：只保留前两个候选，`selected_entity_id` 不能选第 3 个；明确当前实现是输入顺序 top-k，不是全局排序 top-k。

- `test_ground_targets_zero_confidence_has_no_selected_entity`
  - 输入：多个候选 confidence 都为 0.0。
  - 断言：`selected_entity_id is None`，`confidence == 0.0`。

- `test_ground_targets_candidate_fields_are_preserved_in_evidence`
  - 输入：candidate dict 包含 `entity_id`、`entity_type`、`name`、`confidence`、`building`、`floor`。
  - 断言：输出 `SpatialEntityCandidate.evidence` 保留原始 dict，`source == "map_context"`。

- `test_ground_targets_ignores_pois_until_supported`
  - 输入：`map_context={"pois": [...]}` 但没有 `entities`。
  - 断言：当前实现返回空 candidates。这个 case 用于锁定现状；如果后续支持 `pois`，同步修改测试和 plan。

- `test_match_entity_ignores_non_matching_type`
  - 输入：候选中 confidence 最高的是 `stair`，另一个较低的是 `entrance`。
  - 断言：`match_entity("entrance", ...)` 选择 entrance，不被 stair 干扰。

- `test_match_entity_missing_confidence_defaults_to_zero`
  - 输入：候选缺少 `confidence` 字段。
  - 断言：不抛异常，返回 confidence 0.0。

- `test_llm_backend_delegates_to_rule_skeleton`
  - 输入：`LLMSpatialGrounding({"top_k": 1})`，带两个 entities。
  - 断言：结果与 `RuleSpatialGrounding({"top_k": 1})` 行为一致；当前 LLM skeleton 不访问外部服务。

- `test_hybrid_returns_rule_result_when_confident`
  - 输入：最高 confidence=0.9。
  - 断言：`HybridSpatialGrounding.ground_targets` 返回 rule 结果，`evidence["source"] == "rule"`。

- `test_hybrid_falls_back_to_llm_skeleton_when_low_confidence`
  - 输入：最高 confidence=0.4。
  - 断言：当前 LLM skeleton 仍返回 rule 等价结果；后续接入真实 LLM 后改为 mock client 验证 fallback 调用。

#### 8.3.3 LongHorizonMemory

目标文件：`tests/tools/long_horizon_memory/test_long_horizon_memory.py`

已有基础 case：

- `test_memory_rejects_failed_portal`
- `test_memory_verified_portal_excludes_rejected`
- `test_memory_route_progress`
- `test_memory_recovery_anchor`
- `test_factory_default_backend_is_rule`
- `test_factory_invalid_backend_raises`
- `test_new_import_path`

建议补充 case：

- `test_mark_verified_deduplicates_portals_and_entrances`
  - 输入：重复调用 `mark_verified(portal="p1", entrance="e1")`。
  - 断言：`verified_portals == ["p1"]`，`visited_entrances == ["e1"]`。

- `test_wrong_entrance_failure_rejects_entrance`
  - 输入：先 `mark_verified(entrance="main")`，再 `mark_failure(FailureType.WRONG_ENTRANCE, {"entrance": "main"})`。
  - 断言：`"main" in rejected_entrances`，`query_candidates("entrance") == []`。

- `test_mark_failure_records_location_state`
  - 输入：`mark_failure(..., location_state=LocationState(...))`。
  - 断言：最后一个 `failure_events` 包含 `location_state` dict。

- `test_mark_workflow_completed_deduplicates`
  - 输入：重复完成同一 workflow。
  - 断言：`completed_workflows` 不重复。

- `test_write_event_appends_timestamped_values`
  - 输入：连续 `write_event("note", {"a": 1})`、`write_event("note", {"b": 2})`。
  - 断言：`extra["note"]` 长度为 2，元素包含 `timestamp` 和 `value`。

- `test_reset_clears_all_episode_state`
  - 输入：填充 verified/rejected/progress/failures/pose/extra 后 reset。
  - 断言：列表为空、`route_progress == 0.0`、`last_reliable_pose is None`、`extra == {}`。

- `test_to_dict_contains_recovery_pose_and_extra`
  - 输入：设置 pose 和 extra。
  - 断言：`to_dict()["last_reliable_pose"]` 是 dict，`extra` 被保留。

- `test_legacy_memory_import_is_rule_alias`
  - 输入：`from i2o2i_nav.tools.memory import LongHorizonMemory`。
  - 断言：实例是 `RuleLongHorizonMemory` / `LongHorizonMemoryProtocol`，保证 shim 未破坏。

#### 8.3.4 TransitionVerifier

目标文件：`tests/tools/transition_verifier/test_transition_verifier.py`

已有基础 case：

- `test_can_switch_to_outdoor_requires_outdoor_domain`
- `test_exit_not_completed_in_transition_zone`
- `test_exit_completed_in_outdoor`
- `test_belief_consistency_detects_conflict`
- `test_factory_default_backend_is_rule`
- `test_factory_llm_backend`
- `test_factory_hybrid_backend`
- `test_factory_invalid_backend_raises`
- `test_new_import_path`

建议补充 case：

- `test_can_switch_to_floor_transition_requires_indoor_and_floor_mismatch`
  - 输入 A：indoor 2F，context `target_floor="1F"`。
  - 断言 A：can_switch True。
  - 输入 B：indoor 1F，context `target_floor="1F"`。
  - 断言 B：can_switch False，missing evidence 包含 `floor_mismatch_and_indoor_domain`。

- `test_can_switch_to_exit_nav_requires_exit_floor_when_context_given`
  - 输入：indoor 2F，context `target_floor="1F"`。
  - 断言：can_switch False，reason 包含 `exit floor 1F not reached`。

- `test_can_switch_to_outdoor_rejects_low_confidence_outdoor`
  - 输入：domain OUTDOOR，confidence 0.3，默认 `outdoor_min_confidence=0.5`。
  - 断言：can_switch False。

- `test_can_switch_to_post_entry_requires_target_building`
  - 输入 A：`building_state=TARGET_BUILDING`。
  - 断言 A：can_switch True。
  - 输入 B：`building_state=SOURCE_BUILDING`。
  - 断言 B：can_switch False。

- `test_floor_transition_completed_requires_target_floor_and_confidence`
  - 输入 A：indoor 1F，confidence 0.8，context `target_floor="1F"`。
  - 断言 A：current_completed True。
  - 输入 B：indoor 2F 或 confidence 0.2。
  - 断言 B：current_completed False。

- `test_outdoor_route_completed_requires_transition_at_target_building`
  - 输入：`domain_state=TRANSITION` 且 `building_state=TARGET_BUILDING`。
  - 断言：current_completed True。
  - 反例：OUTDOOR/UNKNOWN building 不应完成。

- `test_entrance_grounding_completed_requires_target_building`
  - 输入：target building vs source building。
  - 断言：只有 target building 完成。

- `test_post_entry_completed_by_stop_or_arrive_pred`
  - 输入 A：`PolicyResponse(stop=True)`。
  - 输入 B：`PolicyResponse(arrive_pred=0.6)`。
  - 断言：两者均 current_completed True；`arrive_pred=0.4` 且 stop False 为 False。

- `test_belief_consistency_with_missing_evidence_is_consistent`
  - 输入：`map_evidence=None` 或 `visual_evidence=None`。
  - 断言：can_switch True，failure_type 为 `FailureType.NONE`。

- `test_llm_backend_delegates_to_rule_skeleton`
  - 输入：`create_transition_verifier({"backend": "llm"})`，调用 `can_switch`。
  - 断言：与 `RuleTransitionVerifier` 同输入结果一致；当前 LLM skeleton 不访问外部服务。

- `test_hybrid_preserves_rule_hard_reject`
  - 输入：indoor 状态切 outdoor_route，confidence 0.9。
  - 断言：仍然 can_switch False，避免 hybrid 因高 confidence 绕过 hard constraint。

#### 8.3.5 CognitiveToolRegistry 集成

目标文件：`tests/tools/test_cognitive_tool_registry.py`

建议补充 case：

- `test_registry_accepts_new_memory_and_verifier_protocol_instances`
  - 输入：`create_long_horizon_memory({})`、`create_transition_verifier({})` 传入 registry。
  - 断言：已有 `estimate_location` / `ground_goal` / `verify_transition` 仍可调用。

- `test_registry_update_memory_uses_long_horizon_protocol`
  - 输入：调用 `update_memory`，event 为 `mark_verified` / `mark_failure` / `update_route_progress`。
  - 断言：返回 `memory_summary` 且底层 memory 状态变化符合预期。

- `test_registry_verify_transition_uses_factory_verifier`
  - 输入：factory 创建的 `RuleTransitionVerifier`，构造 current_subtask/next_subtask/location_state。
  - 断言：输出包含 `completion_verdict` 和 `switch_verdict`，且二者可序列化。

如果后续 registry 接入 `spatial_grounding` / `spatial_memory` tool，再新增：

- `test_registry_ground_spatial_entities_returns_serializable_candidates`
- `test_registry_query_spatial_memory_filters_invalid_entries`
- `test_registry_update_spatial_memory_does_not_mutate_via_llm_directly`

### 8.4 推荐验证命令

最小验证：

```bash
PYTHONPATH=src pytest -q tests/tools/location_state tests/tools/task_decomposer
```

新增组件后逐步扩展：

```bash
PYTHONPATH=src pytest -q tests/tools/spatial_memory
PYTHONPATH=src pytest -q tests/tools/spatial_grounding
PYTHONPATH=src pytest -q tests/tools/long_horizon_memory tests/tools/transition_verifier
PYTHONPATH=src pytest -q tests/tools/test_cognitive_tool_registry.py
```

最终 smoke：

```bash
PYTHONPATH=src pytest -q tests/tools tests/agent tests/workflows
```

真实 VLN skill smoke test 依赖外部 server，只在 server 可用且用户确认后手动运行。

## 9. 实施顺序

### Phase 1: 稳定现有两个 tool

1. 保持 `location_state` 与 `task_decomposer` 的子包结构作为模板。
2. 确认 LLM backend 的 fallback 不破坏 rule-only 测试。
3. 将 `TaskDecomposerProtocol` 中的 memory 类型迁移计划标注为后续步骤，不在此阶段强改所有调用点。

### Phase 2: LongHorizonMemory 子包化

1. 新建 `long_horizon_memory/`。
2. 添加 `LongHorizonMemoryProtocol`、`RuleLongHorizonMemory`、factory。
3. 将 `memory.py` 改为 shim。
4. 增加新旧 import 测试。
5. 跑 `tests/tools/test_memory.py` 和相关 agent/workflow 测试。

### Phase 3: TransitionVerifier 子包化

1. 新建 `transition_verifier/`。
2. 迁移当前逻辑为 `RuleTransitionVerifier`。
3. 添加 protocol、factory、兼容别名。
4. 保留 verifier 授权逻辑不变。
5. 跑 transition/workflow/registry 测试。

### Phase 4: SpatialMemory 首版

1. 新增数据类型 `SpatialMemoryEntry`。
2. 新建 `spatial_memory/` rule backend。
3. 支持 in-memory update/query/mark_invalid/reset_episode。
4. 暂不引入持久化文件，避免影响实验产物管理。

### Phase 5: SpatialGrounding 首版

1. 新增 `SpatialEntityCandidate`、`GroundedSpatialEntities`、`EntityMatchResult`。
2. 新建 `spatial_grounding/` rule backend。
3. 接入 `map_context` 与 `SpatialMemory` 查询结果。
4. LLM/hybrid 只加 skeleton 或 mockable backend，不作为默认路径。

### Phase 6: Registry 与 Agent 接入

1. `CognitiveToolRegistry` 构造函数接收可选 `spatial_grounding`、`spatial_memory`。
2. 新增 spatial tool call，但默认不改变现有 task flow。
3. `I2O2IAgent` 从 factory 创建新组件。
4. 保持旧 config 可运行。

## 10. 风险与注意事项

- `LongHorizonMemory` 当前 import 点多，必须用 shim 降低迁移风险。
- `TransitionVerifier` 是 workflow 切换授权点，不能因为 LLM 置信度高就绕过 rule hard constraints。
- `SpatialGrounding` 和 `SpatialMemory` 是新增概念，首版应先定义稳定数据契约，再接入复杂逻辑。
- `CognitiveToolRegistry` 新增 tool 时要保持工具调用可序列化，避免直接暴露不可 JSON 化对象。
- LLM raw response 只能保存截断/脱敏 preview，图像 base64 需通过 `redact_image_base64` 处理。
- 任何可能改变 episode 输出、trace、metrics 的行为都应作为单独变更说明，不能混在纯重构中。

## 11. Definition of Done

一个组件视为完成时应满足：

- 子包结构完整，`__init__.py` 暴露 protocol、rule class、factory。
- factory 支持默认 `rule` backend 和 invalid backend 检查。
- 旧 import 路径兼容或已有明确迁移说明。
- rule backend 有离线单元测试。
- LLM/hybrid 如存在，测试使用 mock client 并覆盖 fallback。
- `PYTHONPATH=src pytest -q` 的相关最小测试通过。
- 文档和 config 示例与实际参数名一致。
