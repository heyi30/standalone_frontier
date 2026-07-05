# 重命名 `skills` / `coordinator` 目录计划

## 背景与动机

当前目录命名存在语义模糊：

- `src/i2o2i_nav/skills/` 实际存放的是 **VLN/导航 policy 适配器**（UniNaVid、SocialNav、OmniNav 等），但 "skill" 一词在机器人/导航领域也常被理解为更高层的 agent 能力。
- `src/i2o2i_nav/coordinator/` 实际存放的是 **Agent 可调用的认知工具与跨接口协调逻辑**（位置估计、任务拆分、切换验证、记忆、恢复等），但 "coordinator" 对新人不够直观。

为了让术语与职责一一对应，计划做如下重命名：

| 原路径 | 新路径 | 新含义 |
|---|---|---|
| `src/i2o2i_nav/skills/` | `src/i2o2i_nav/policy/` | 各类开源/私有导航 policy 的适配器 |
| `src/i2o2i_nav/coordinator/` | `src/i2o2i_nav/tools/` | Agent 可调用的认知工具（被 `CognitiveToolRegistry` 注册和调用） |

> 注：这是**术语层的重构**，不改变任何业务逻辑。

---

## 目标命名方案

### `policy/` —— 导航策略层

存放所有与具体 policy 模型交互的代码：

```text
src/i2o2i_nav/policy/
├── base.py                     # BasePolicy（原 BaseSkill）
├── registry.py                 # PolicyRegistry（原 SkillRegistry）
├── types.py
├── observation_builder.py
├── output_normalizer.py
├── payload_builder.py
├── route_segment_provider.py
└── adapters/
    ├── mock.py                 # MockPolicy（原 MockSkill）
    ├── uninavid.py             # UniNaVidPolicy（原 UniNaVidSkill）
    ├── socialnav.py            # SocialNavPolicy（原 SocialNavSkill）
    ├── omninav.py              # OmniNavPolicy（原 OmniNavSkill）
    └── omninav_slowfast.py     # OmniNavSlowFastPolicy（原 OmniNavSlowFastSkill）
```

### `tools/` —— Agent 可调用的认知工具层

存放所有被 `CognitiveToolRegistry` 暴露给 Agent 的工具：

```text
src/i2o2i_nav/tools/
├── cognitive_tools.py          # CognitiveToolRegistry（原 coordinator.cognitive_tools）
├── location_state/             # 位置状态估计 tool
├── task_decomposer/            # 任务拆分 tool
├── transition_verifier.py      # 切换验证 tool
├── memory.py                   # 长程记忆 tool
├── progress_monitor.py         # 进度监控 tool
├── recovery.py                 # 恢复策略 tool
├── skill_router.py             # policy/workflow 路由（注意与 policy 区分）
└── base.py（可选）             # 如果未来想给 tool 层抽象一个 BaseCognitiveTool
```

---

## 核心类型重命名

为了避免 `policy/` 目录里出现 `SkillRequest` 这种命名错位，需要同步调整核心数据契约：

| 原类型 | 新类型 | 位置 |
|---|---|---|
| `BaseSkill` | `BasePolicy` | `src/i2o2i_nav/policy/base.py` |
| `SkillRegistry` | `PolicyRegistry` | `src/i2o2i_nav/policy/registry.py` |
| `create_skill` | `create_policy` | `src/i2o2i_nav/policy/registry.py` |
| `SkillRequest` | `PolicyRequest` | `src/i2o2i_nav/common/types.py` |
| `SkillResponse` | `PolicyResponse` | `src/i2o2i_nav/common/types.py` |
| `SkillRunner` | `PolicyRunner` | `src/i2o2i_nav/agent/skill_runner.py` |
| `skill_router` | `policy_router` | 类/变量/配置字段 |
| `preferred_skill` | `preferred_policy` | task config / workflow config |

`CognitiveToolRegistry` 中的工具名**保持可读名称不变**（如 `estimate_location`、`ground_goal`、`decompose_task`），只改内部实现路径。

---

## 详细执行步骤

### Phase 1：数据契约与 policy 层

1. 在 `src/i2o2i_nav/common/types.py` 中：
   - 新增 `PolicyRequest`（等同于原 `SkillRequest`）
   - 新增 `PolicyResponse`（等同于原 `SkillResponse`）
   - 保留 `SkillRequest` / `SkillResponse` 作为别名（兼容层），并标记 `DeprecationWarning`

2. 重命名目录：
   - `src/i2o2i_nav/skills/` → `src/i2o2i_nav/policy/`

3. 在 `policy/` 内：
   - `base.py`：`BaseSkill` → `BasePolicy`，`act(request: PolicyRequest) -> PolicyResponse`
   - `registry.py`：`SkillRegistry` → `PolicyRegistry`，`create_skill` → `create_policy`
   - 所有 adapters：`class XXXSkill` → `class XXXPolicy`

4. 全局替换：
   - `from i2o2i_nav.skills` → `from i2o2i_nav.policy`
   - `BaseSkill` → `BasePolicy`
   - `SkillRequest` → `PolicyRequest`
   - `SkillResponse` → `PolicyResponse`

### Phase 2：coordinator → tools 层

1. 重命名目录：
   - `src/i2o2i_nav/coordinator/` → `src/i2o2i_nav/tools/`

2. 全局替换导入：
   - `from i2o2i_nav.coordinator` → `from i2o2i_nav.tools`
   - `from i2o2i_nav.coordinator.location_state` → `from i2o2i_nav.tools.location_state`
   - `from i2o2i_nav.coordinator.task_decomposer` → `from i2o2i_nav.tools.task_decomposer`

3. 内部文件保持原类名（如 `TransitionVerifier`、`LongHorizonMemory` 等），只改包路径。

### Phase 3：agent 层适配

1. `src/i2o2i_nav/agent/skill_runner.py` → `policy_runner.py`（或保持文件名但改内部引用）
2. `I2O2IAgent` 中：
   - `self.router` 的 `skill_preferences` → `policy_preferences`
   - `workflow_to_skill` → `workflow_to_policy`
3. `BrainAgent` / `WorkflowExecutor` 中所有 `SkillRequest/SkillResponse` 引用更新

### Phase 4：配置与脚本

1. 重命名目录：
   - `configs/skills/` → `configs/policy/`
2. 更新 YAML 字段：
   - `skills:` → `policy:`
   - `preferred_skill:` → `preferred_policy:`
   - `skill_router:` → `policy_router:`
3. 更新 `configs/d2d.yaml` 中的默认值
4. 更新 `scripts/run/*.sh` 中涉及 `SKILL_*` / `skills` 的环境变量与注释

### Phase 5：文档

1. `README.md`：
   - 更新目录结构
   - 更新核心模块表
   - 更新所有 "skill" 指代 policy 的段落
2. `AGENTS.md`：
   - 更新 "HTTP skill adapter" 等术语为 "HTTP policy adapter"
   - 更新交接原则中的 `SkillResponse` 为 `PolicyResponse`
3. `CLAUDE.md`：如有相关术语，同步更新
4. 新增术语说明：建议在 README 顶部加一段 "Policy vs. Skill" 的定义

### Phase 6：测试

1. 重命名测试目录：
   - `tests/skills/` → `tests/policy/`
2. 更新所有测试文件中的导入与类型名
3. 运行全量测试：
   ```bash
   PYTHONPATH=src python -m pytest -q
   ```
4. 运行 AST 扫描：
   ```bash
   PYTHONPATH=src python -m pytest tests/migration/test_no_d2d_runtime_imports.py -v
   ```

---

## 验证清单

- [ ] `src/i2o2i_nav/skills/` 已不存在
- [ ] `src/i2o2i_nav/coordinator/` 已不存在
- [ ] `src/i2o2i_nav/policy/` 存在且所有 adapters 以 `Policy` 结尾
- [ ] `src/i2o2i_nav/tools/` 存在
- [ ] 全量 pytest 通过
- [ ] `README.md` 目录结构与核心模块表已更新
- [ ] `AGENTS.md` 术语已更新
- [ ] `configs/skills/` 已不存在
- [ ] `configs/policy/` 存在
- [ ] 运行 `bash scripts/run/workflows/run_mock_i2o2i_brain.sh` 通过

---

## 风险与缓解

| 风险 | 影响 | 缓解措施 |
|---|---|---|
| 导入路径大面积变更 | 高 | 用 `grep`/`sed` 批量替换 + IDE refactor，完成后全量 pytest |
| 配置字段变更导致旧任务失效 | 高 | 保留旧字段别名 1 个版本，打印 deprecation warning |
| `SkillRequest`/`SkillResponse` 历史 trace 不兼容 | 中 | 保留类型别名，JSON 序列化字段名不变 |
| 外部脚本/用户习惯 | 中 | 在 README 显式说明术语变更，保留迁移说明 1 个月 |
| `skill` 与 `policy` 新含义仍可能混淆 | 中 | 在 README 和 AGENTS.md 增加 "Policy vs. Skill" 术语表 |

---

## 回滚方案

由于本次重构是纯目录/命名变更，不涉及算法修改，回滚方案为：

1. 如果全量测试未通过，直接 `git checkout` 回退到重构前 commit。
2. 如果已合并但发现外部依赖问题，可通过保留的兼容别名（`SkillRequest`/`SkillResponse`）临时过渡。

---

## 建议的提交策略

不要一次性提交所有改动。建议分 3 个 commit：

1. `refactor: rename skills/ to policy/ and update policy types`
2. `refactor: rename coordinator/ to tools/ and update imports`
3. `docs: update README/AGENTS for policy/skill terminology`

这样 review 时可以按 phase 检查，也便于回滚。
