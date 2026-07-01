# I2O2I\_Nav\_Proposal

# I2O2I\-Nav: A 3DGS Benchmark and Transition\-Aware Skill Agent for Indoor–Outdoor–Indoor Vision\-Language Navigation

**工作定位：**定义一个 **Indoor → Outdoor → Indoor** 的连续跨接口 VLN（视觉语言导航） benchmark，并研究使现有导航策略能够在该任务中可靠交接的状态、验证与恢复协议。

**Code**: /home/ps/workspace/szj/VLN/I2O2I

## Related Work

### 任务定义：现有 VLN（视觉语言导航） 多为边界清晰的单段任务

真实任务往往由多个导航接口连续组成：室内起点 → 找到并离开源建筑 → 室外路线执行 → 找到正确入口 → 进入目标建筑/POI（兴趣点） → 到达进入后的室内语义目标。

以 R2R（房间到房间导航） 为例，一条 instruction 对应 Matterport3D 室内环境内的一段参考轨迹；任务默认在同一建筑内部完成，起点、终点、拓扑图和成功条件都处于统一的室内接口。RxR（扩展房间到房间导航）、VLN\-CE（连续环境视觉语言导航） 等连续环境版本扩展了控制方式，但核心 episode 仍以室内 instruction following 为主。室外 VLN（视觉语言导航）、POI（兴趣点） navigation 或 final\-meters 工作也通常聚焦一段室外路线、目标附近，或一次 outdoor\-to\-indoor 转换。

这些任务对各自子能力很重要，但它们通常不要求 agent 在一个 episode 中持续维护同一语义目标，并依次处理建筑出口、室外路径、目标入口和进入后的室内目标。I2O2I 的难点不只是距离更长，而是每次接口切换都会改变可用感知、定位工具、坐标语义和完成条件。

### Benchmark：缺少可执行、可诊断的室内—室外一体场景

**现有问题**：现有室内 benchmark 多使用 Matterport3D/Habitat 等室内场景，例如 R2R（房间到房间导航）、RxR（扩展房间到房间导航）、VLN\-CE（连续环境视觉语言导航）；它们缺少与另一栋目标建筑相连的真实室外道路、多个可选入口和进入后的目标室内区域。室外或 POI（兴趣点） benchmark 则往往缺少源建筑内部、有效出口和后续室内语义目标。BridgeNav、POINav 等工作覆盖了入口或 final meters，但尚未构成完整的 indoor → outdoor → indoor closed\-loop episode。

除了场景连续性，I2O2I benchmark 还需要补齐以下评测基础：

- **可执行性**：3DGS（3D 高斯泼溅） 视觉渲染之外，需要 navmesh、collision、traversability 和 agent control；

- **跨接口标注**：building、floor、room、exit portal、entrance、室外路径、目标点和阶段边界；

- **可诊断指标**：除了 End\-to\-End Success，还应报告 exit、outdoor arrival、entrance、post\-entry、false transition 和 recovery；

- **公平信息条件**：明确 vision\-only、map\-assisted 与 oracle\-map，并让所有 baseline 使用相同的动作预算、停止规则和碰撞规则。

因此，benchmark 的目标不是简单拼接室内外资产，而是构造能复现接口转换、定位失败和恢复过程的连续评测环境。

### VLN（视觉语言导航） 策略与执行：组件能力无法保证长程任务可靠完成

OmniNav、Uni\-NaVid、MTU3D、Qwen\-RobotNav、ABot\-N0 等 generalist / exploration\-aware model，以及 AgentVLN、SkillNav 等 skill\-based 方法，可能具备其中若干阶段的能力。其中 MTU3D 将 visual grounding 与 active exploration 统一建模，说明“边移动边理解场景”对 embodied navigation 很重要。但组件或单一通用策略具备探索、grounding 或子任务执行能力，不代表连续 I2O2I 任务能可靠完成。关键失败发生在“系统相信阶段已经完成”与“环境中阶段确实完成”不一致时：

- **false exit**：仍在门厅或走廊，却切换到室外路线；

- **wrong handoff**：当前状态不满足 skill precondition，仍调用了下一个 skill；

- **wrong entrance / wrong\-building**：到达目标附近却进入错误门、店铺或建筑；

- **post\-entry failure**：进入正确建筑后无法恢复室内目标、楼层或服务点；

- **map\-visual contradiction**：地图、视觉和拓扑证据相互冲突；

- **long\-horizon memory drift**：遗忘已经访问的入口、失败路径或阶段性结论，重复探索。

- **goal / route ambiguity**：高层目标可对应多个 POI、入口或室内服务点，planner 未能把它分解为可验证的子目标；

- **localization and coordinate mismatch**：室内 pose、室外地图坐标、楼层与 portal 的对应关系漂移或缺失，导致路线虽正确却无法落到当前控制接口；

- **control and progress mismatch**：上游 skill 输出的 waypoint、动作频率或停止信号不适配下游 controller，造成原地振荡、过早停止或碰撞；

- **dynamic blockage and safety conflict**：人群、临时关闭的门或不可通行区域使原计划失效，系统需要在进度、可通行性和社会规范之间重新决策。

- **observation uncertainty**：入口标识被遮挡、弱光、反光或局部视角不足时，单帧 VLM/OCR 证据不可靠，系统应保留 `unknown` 状态并触发复核，而非强制切换；

- **stale decision and service delay**：VLM、地图或外部 policy 的响应延迟可能使 waypoint 与当前动态环境脱节，需要由 progress monitor 和 local controller 约束执行时效。

因此，本项目要回答的不是“是否存在一个万能导航模型”，而是：在相同 navigation skills 与信息条件下，怎样分解目标、跟踪当前位置状态、验证跨域转换、保存长程任务证据，并在失败、阻塞或控制不匹配后恢复？后续 benchmark 将同时报告阶段成功、接口失败与恢复结果，以定位系统瓶颈。

## Framework

**现状**：现有 VLN（视觉语言导航） / Embodied Navigation 工作大多在单一 domain 内评估：室内 VLN（视觉语言导航）、室外街景/POI（兴趣点） 导航，或者 outdoor\-to\-indoor 的最后几米。这里的 **POI（Point of Interest）** 指具有明确名称或服务语义的目标地点，例如某栋教学楼、咖啡店、便利店、前台或取餐柜台。真实服务机器人任务经常需要从一个室内位置出发，离开当前建筑，经室外到达另一栋建筑或 POI（兴趣点），再进入室内完成最终目标。

**目标**：本项目不训练一个替代所有现有模型的端到端 policy，也不将通用 agentic navigation architecture 作为独立创新。它将已有导航能力接入一个面向连续跨接口任务的执行协议：workflow 定义阶段目标与交接条件，policy 产生局部导航决策，状态闭环负责判断“当前在哪里、是否真的完成转换、失败后如何恢复”。本文拟提出 **I2O2I\-Nav**：一个基于真实 3DGS（3D 高斯泼溅） compound scenes 的 Indoor–Outdoor–Indoor 导航 benchmark，以及用于该 benchmark 的 transition\-aware execution protocol。

![Image](https://internal-api-drive-stream.feishu.cn/space/api/box/stream/download/authcode/?code=MjU3ZTc3ZGY1YWExYmM1MTdkNzA3NDk3NTM4YjllM2NfOWE5NGM5YWJkNjU2ZTgyMzYwOTE5MWIzMmE2NjllYmFfSUQ6NzY1NTY4MjA0MTM2MjY5NzE1Ml8xNzgyNzUwMDUxOjE3ODI4MzY0NTFfVjM)

框架采用“workflow 编排执行底座、跨接口状态闭环约束交接”的分层：

- **Task\-Level Navigation Workflows（顶层任务级导航流程）**：`ExitNav`、`FloorTransition`、`OutdoorRoute`、`EntranceGrounding`、`PostEntryNav`。每个 workflow 定义一个 I2O2I 阶段的目标、前置条件、完成条件和失败恢复；它会调用下列底层能力，而不是与它们并列。

- 例如，`ExitNav` workflow 不重训一个“找出口模型”：它调用室内 VLN policy 接近出口，借助位置状态、portal 和视觉证据验证是否已到室外；若仍在门厅或出口被阻塞，则通过 memory 与 recovery 改选出口或重新定位。其他 workflow 以同样方式编排已有 policy 和认知协调技能。

    - **VLN Policies（基础导航策略）**：`OmniNav`、`UniNaVid`、`SocialNav`；后续可加入 `InternVLN`、object\-goal 或 point\-goal policy。它们各自定义观测输入、目标表示和动作 / waypoint 输出。

    - **Execution Components（执行组件）**：每个 policy 对应的 adapter、地图 / route tool adapter、output normalizer 和 `LocalController`。它们负责将 workflow 的统一状态与目标转换为 policy 所需输入，并将不同 policy 的输出转换为统一 waypoint / control target，再由 controller 执行。

    - **Cross\-Interface Coordination（跨接口协调）**：`LocationStateEstimator`、`TransitionVerifier`、`LongHorizonMemory`、`RecoveryManager` 构成方法的核心闭环：维护 domain、building、floor、place 与 phase；在交接前检查前置条件、完成证据及其一致性；保存可靠 portal、入口、路线和失败证据；在错误转换或阻塞后回退。`TaskDecomposer`、`SpatialGrounding`、`ProgressMonitor` 与 `SkillRouter` 是支撑这一闭环的实现组件，而非独立的通用 agentic 架构主张。

### 核心贡献

1. 定义 I2O2I continuous navigation task：在同一闭环 episode 中评测 source indoor exit、outdoor route、target entrance 与 post\-entry semantic goal。

2. 提出并检验面向跨接口交接的执行协议：以显式 `LocationState`、workflow precondition、transition completion verification、跨阶段记忆与恢复来约束已有导航模块的组合。

3. 提供以真实 compound 3DGS 场景为载体、含可执行几何及跨接口语义—拓扑标注的分级 benchmark、阶段指标和 failure taxonomy；3DGS rendering 本身不是本文的独立创新。

## Method: Components and Implementation Details

### Task Definition

每个 episode 提供初始多模态观测、高层指令，以及可选的地图、POI（兴趣点） database 和长程记忆。机器人在给定 action space 内调用 navigation skills 完成任务。

任务从源建筑的室内位置出发。机器人需要先找到有效出口并进入室外可通行区域；随后沿室外路线到达目标建筑或 POI（兴趣点） 附近，识别并穿过正确入口；最后在目标建筑内部到达指定的语义目标，例如前台、房间、柜台或取餐点。

成功采用分阶段判定，而不仅看最终距离：

|指标|判定|
|---|---|
|`ExitSuccess`|从源建筑通过有效出口，到达室外可通行区域|
|`OutdoorArrival`|到达目标建筑或 POI（兴趣点） 的规定邻域|
|`EntranceSuccess`|穿过目标建筑或 POI（兴趣点） 的正确入口|
|`PostEntrySuccess`|在目标建筑内部到达最终语义目标|
|`EndToEndSuccess`|上述阶段均成功完成|

系统在执行中维护以下当前位置状态；它们由 `LocationStateEstimator` 估计，并作为 skill routing、verification 和 recovery 的依据：

|状态|含义与候选值|
|---|---|
|`domain_state`|所在域：`indoor`、`outdoor`、`transition`、`semi-outdoor` 或 `unknown`|
|`building_state`|所在建筑：`source-building`、`target-building`、`other-building` 或 `unknown`|
|`floor_state`|当前楼层：`B1`、`1F`、`2F` 等，或 `unknown`|
|`place_state`|局部位置：room、corridor、lobby、portal、stair、elevator、sidewalk、road、plaza 等|
|`transition_state`|任务阶段：未离开、已离开、到达目标附近、已进入正确入口、已到达最终目标|

### Task\-Level Navigation Workflows

Task\-level workflow 是 I2O2I 任务的顶层执行单元：它不替代 VLN policy 产生动作，而是为一个阶段定义目标、前置条件、完成条件、调用顺序和失败处理，并据此编排底层 policy、执行组件与认知协调技能。

- `ExitNav`：从源建筑室内出发，调用室内 VLN policy 到达候选出口，并以 portal、位置状态和室外可通行性证据确认是否真正离开建筑。

- `FloorTransition`：处理楼梯、电梯等楼层切换；只有 floor state 与局部拓扑一致时，才将任务交给后续 workflow。

- `OutdoorRoute`：依据全局 route segment 推进至目标建筑或 POI（兴趣点）附近，同时持续检查路线进度和局部可通行性。

- `EntranceGrounding`：从多个入口候选中识别目标建筑的正确入口，验证 building identity、入口位置和可通过性。

- `PostEntryNav`：进入目标建筑后，调用室内 instruction\-goal 或 object\-goal policy 到达前台、房间、柜台等最终语义目标。

所有 workflow 遵循相同的执行闭环：先检查当前位置状态是否满足前置条件，再构造局部目标并调用对应 policy；执行过程中监控进度和证据一致性；满足完成条件后才交接给下一 workflow，否则由 recovery 进行重定位、回退或改选路线。以 `ExitNav` 为例，它并不训练一个新的“找出口模型”，而是复用室内 VLN policy；若视觉上看似出门、但 portal 或可通行区域证据不足，则保持当前阶段而非提前切换到室外导航。

### VLN Policies

VLN policies 是开源的提供基础导航决策的可替换VLN模块，包装成 skill 接口接入到系统中。系统当前接入：

室内：`OmniNavSkill fast`、`OmniNavSkill slow and fast`、`UniNaVidSkill`

室外： `SocialNavSkill`

前两者主要承担室内 instruction\-goal 导航，后者面向室外 route\-following、局部避障与社会行走约束。后续可按同一接口加入 `InternVLNSkill`、ObjectGoal 或 PointGoal policy。

policy 的选择由 workflow 的阶段目标和目标表示决定，而不是简单按“室内 / 室外”硬切换。例如，`PostEntryNav` 可调用 instruction\-goal policy 或 object\-goal policy；`OutdoorRoute` 则优先调用能接收 route segment 的 outdoor policy。policy 输出只是一项候选导航决策，是否停止、是否切换阶段仍由 workflow 和验证机制共同决定。

### Execution Components

执行组件负责处理不同开源 policy 的输入输出差异，并将高层 workflow 的意图稳定地落到机器人控制层。它包括三部分：

- **Policy Adapter**：VLN的接口。将统一的 workflow request 转换为特定 policy 所需的观测、instruction、local goal、route segment 或历史上下文；每个 adapter 管理对应模型的 `reset`、`act` 和可选 `close` 生命周期。

- **Route / Output Adapter**：route tool adapter 提供全局路线和局部 route segment；output normalizer 将各 policy 的离散动作、waypoint、局部轨迹或停止信号转换为统一的 navigation target，并保留 confidence、progress 与 reason 等元信息。

- **LocalController**：跟踪统一 waypoint 或局部轨迹，执行局部避障、traversability constraint 和控制跟踪；它向 workflow 返回实际执行状态，而不自行决定阶段切换。

统一请求包含 instruction、observation、`LocationState`、local goal、route segment 和必要的 memory summary；统一响应包含 waypoint 或 local trajectory、`stop`、progress、confidence 和 reason。adapter 只向目标 policy 传递其真正需要的字段，以避免把不同 policy 的原生输入空间强行混为一体。

### Cognitive Coordination Skills

Cognitive Coordination Skills（认知协调技能）包括 `TaskDecomposer`、`LocationStateEstimator`、`SpatialGrounding`、`LongHorizonMemory`、`TransitionVerifier`、`ProgressMonitor`、`SkillRouter` 和 `RecoveryManager`。方法重点是将这些功能落到 I2O2I 的跨接口状态闭环：关键交接必须依赖可检查的 `LocationState`、precondition、completion evidence 与恢复记录，而非单次 policy 的停止或切换信号。

#### `TaskDecomposer`

输入为高层**自然语言指令**、起终点先验、地图 / POI（兴趣点）信息和当前记忆。它将目标拆成可执行的阶段目标，例如“离开源建筑—沿室外路线到达目标建筑—确认入口—到达室内语义目标”，并为每个阶段生成目标表示、候选 workflow 和完成条件。首版采用规则模板与 VLM 辅助解析；它是执行协议的支撑实现，不主张新的通用任务分解方法。

#### `LocationStateEstimator`

该模块在每步维护 `domain`、`building`、`floor`、`place`、`phase` 和 `confidence`：分别描述机器人所在域、建筑、楼层、局部位置、任务阶段及估计可信度。它融合 VLM/OCR/RGB\-D、pose、navmesh、portal、map、route、GPS 与历史拓扑证据；若证据不足或相互冲突，显式输出 `unknown`，禁止 workflow 执行不可逆的阶段切换。

#### `SpatialGrounding`

Sam3

该模块把门、出口、楼梯、电梯、标牌、建筑立面、入口和最终语义目标等视觉实体，与 map、POI（兴趣点）记录、navmesh 和局部目标建立对应。输出为带置信度的候选实体及其空间关系，例如“前方门是否为目标建筑入口”或“该楼梯是否通向目标楼层”。这些结果供 `LocationStateEstimator`、`TransitionVerifier` 与 workflow 共享。

#### `LongHorizonMemory`

情景层面

事件的记录：文字、图片，主要记录关键节点。

该模块保存跨接口交接所需的结构化状态与证据，包括已验证的 portal、building/floor identity、landmark、候选入口、路线进度、可靠回退节点、已完成子目标和失败路径。它不保存所有原始观测，而是维护可供后续 workflow 查询的摘要与证据来源；例如，`EntranceGrounding` 可排除已验证错误的入口，`PostEntryNav` 可继承已确认的建筑与楼层状态。其目标是避免跨接口后丢失已验证的任务事实，而非提出通用 memory architecture。

ObjectMemory：时间感知的物体追踪层，解决“物体是否还在那里”的不确定性

指数置信度衰减effective\_confidence = base\_confidence \* exp\(\-lambda \* elapsed\_seconds\)

#### **`Spatial`****`Memory`**

空间层面，建图，参考sysnav、INHerit\-SG、MapNav

栅格地图、物体 \(x,y\)、

#### `VLN policy change`

OmniNva 切换到 SocialNav，提前启动下一个 VLN skill server\.

#### `RecoveryManager`

该模块根据失败类型执行分级恢复：状态不确定时先重定位；false exit 时重新搜索出口；wrong entrance 时回到室外并重排候选；路线阻塞或长期无进展时回退到最近可靠节点并重新规划。恢复后的状态、证据和失败原因写入 `LongHorizonMemory`，避免重复执行已被证伪的选择。

#### `TransitionVerifier`

该模块在 workflow 交接前检查三类条件：下一个 workflow 的 precondition 是否成立、当前子目标是否真实完成、视觉 / 地图 / portal / 记忆证据是否一致。它不同于泛化的任务反思：输出与 I2O2I 接口直接对应的状态结论、缺失证据和失败类型。`ExitNav` 只有在跨越有效 portal 且位于室外可通行区域后才结束；`EntranceGrounding` 只有在目标建筑身份和正确入口均被确认后，才能交给 `PostEntryNav`。验证失败时系统保持当前阶段或转入恢复，而不是仅返回二值结果。

#### `ProgressMonitor`

该模块持续比较路线推进、目标距离、重复轨迹、停滞时间、局部碰撞和 policy 置信度，识别 premature stop、循环、无进展或 skill stuck。它输出阶段级 progress signal 与异常告警，供 `SkillRouter` 决定继续执行、重新观测，或交由 `RecoveryManager` 处理。

#### `SkillRouter`

该模块根据 `TaskDecomposer` 给出的阶段计划、`LocationState`、workflow precondition、progress signal 和 verification result，选择、保持或切换当前 workflow。它不直接按“室内 / 室外”切换 policy：只有状态与证据支持交接时，才从 `ExitNav` 转入 `OutdoorRoute`，或从 `EntranceGrounding` 转入 `PostEntryNav`；低置信度时优先请求复核或恢复。该 router 采用显式规则实现，用于检验状态闭环，而非作为新的 learned routing claim。

#### `Problem-to-Component Mapping`

该映射连接第 1 节的失败模式与第 5 节的 baseline、ablation 和 failure injection。

#### 建图

|主要问题|对应组件|预期可观测结果|
|---|---|---|
|goal / route ambiguity|`TaskDecomposer`、`SpatialGrounding`、`SkillRouter`|子目标分解正确率、Skill Mismatch Rate|
|false exit、wrong handoff、wrong entrance|`LocationStateEstimator`、`TransitionVerifier`|False Transition Rate、Wrong Entrance Rate|
|post\-entry failure、memory drift|`LongHorizonMemory`、`PostEntryNav`、`RecoveryManager`|Post\-Entry Success、重复探索次数、Recovery Success Rate|
|map\-visual contradiction、坐标不一致|`LocationStateEstimator`、`SpatialGrounding`、map/portal alignment|状态估计准确率、重定位成功率|
|观测不确定、证据不足|state confidence、`TransitionVerifier`、`RecoveryManager`|`unknown` 状态占比、错误切换率、复核后正确率|
|skill stuck、控制不匹配、动态阻塞或延迟|`ProgressMonitor`、`LocalController`、`RecoveryManager`、`SocialNavSkill`|无进展率、Collision/Off\-Navmesh Rate、Recovery Success Rate、响应延迟|

## 4\. Benchmark Proposal: I2O2I\-Nav

### 4\.1 相关 benchmark

下表选择室内 VLN（视觉语言导航）、连续控制、out\-to\-in、POI（兴趣点） final\-meters、active exploration / grounding，以及 3DGS（3D 高斯泼溅）可执行仿真环境中最具代表性的 benchmark / simulator。它们并非互相替代，而是分别覆盖 I2O2I 的不同子段、能力或环境基础设施。

|Benchmark / work|场景格式与规模|数据 / episode 形式|可借鉴点与相对 I2O2I 的缺口|
|---|---|---|---|
|R2R（房间到房间导航）|90 个 Matterport3D 室内 scans；全景 viewpoint graph|7,189 条路径、21,567 条英文 route instructions|室内 language\-guided route following；不含室外道路、目标建筑入口和进入后的第二段室内任务|
|RxR（扩展房间到房间导航）|90 个 Matterport3D 室内 scans；全景 viewpoint graph|16,522 条路径、126,069 条多语言 instructions|更大规模的室内 multilingual VLN（视觉语言导航）；仍假设单一室内环境|
|VLN\-CE（连续环境视觉语言导航） / RxR\-CE|将 R2R（房间到房间导航）/RxR（扩展房间到房间导航） 场景接入 Habitat 的连续控制环境|复用 R2R（房间到房间导航）/RxR（扩展房间到房间导航） 的任务 split，而非新增独立场景集|连续控制、室内路径执行与停止；不评测 indoor–outdoor handoff|
|MTU3D|面向 3D scene understanding 的 active exploration / grounding 任务设置|连接 visual grounding、frontier exploration、navigation 和 embodied QA 等能力|借鉴“移动是为了理解场景”的评测思想；但不定义跨建筑 indoor → outdoor → indoor 连续 episode|
|Habitat\-GS|基于动态 3D Gaussian Splatting 的高保真导航仿真环境，并接入 Habitat\-Sim|提供可渲染的 3DGS 场景及 NavMesh、pathfinding、agent control 等执行接口|解决 3DGS 场景的可执行仿真问题；并不定义跨建筑 indoor → outdoor → indoor 任务或阶段评测|
|BridgeNav|outdoor\-to\-indoor embodied navigation 场景|以论文发布的 out\-to\-in 数据与设置为准|从室外接近并进入建筑；不含源建筑内的 exit、完整室外路线及 post\-entry 语义目标|
|POINav / POINav\-Bench|11 个真实商业区域 3DGS（3D 高斯泼溅） scenes，覆盖约 126,398 m²、163 个 POI（兴趣点）|真实场景中的 closed\-loop POI（兴趣点） final\-meters evaluation|POI（兴趣点） 附近的视觉定位、入口与最终接近；不含室内起点、源建筑出口与跨两栋建筑的连续任务|

R2R（房间到房间导航）、RxR（扩展房间到房间导航） 与 POINav 的规模统计来自各自论文；VLN\-CE（连续环境视觉语言导航） 是对已有室内 VLN（视觉语言导航） 数据的连续控制转换。Habitat\-GS 是环境基础设施而非独立 I2O2I benchmark，其价值在于为 3DGS 场景补齐 Habitat\-Sim 的可执行导航接口。BridgeNav 与 MTU3D 的精确场景和数据量需在最终论文写作前按其公开版本再核对。

I2O2I\-Nav 的定位不是替代这些 benchmark，而是在一个可执行的连续 episode 中联合评测它们分别覆盖的能力：从源建筑室内出发，经过室外路线，到达并进入目标建筑，最后完成目标建筑内的语义导航。它可以借鉴 MTU3D 的 active embodied scene understanding 思路，但评测焦点从“单一场景中的探索与 grounding”转向“跨 indoor、outdoor、entrance、post\-entry 接口维持同一语义目标”。

### 4\.2 Benchmark 构建原则

I2O2I\-Nav 的场景、episode 和执行接口设计遵循五个原则。

1. **连续性**：每个 episode 必须从源建筑室内开始，经由室外连接区，到达目标建筑或 POI（兴趣点） 内部目标。不能把室内、室外和 entrance 分成互不相关的短任务后简单汇总。

2. **可执行性**：3DGS（3D 高斯泼溅） 视觉渲染之外，必须有 navmesh、collision、traversability、agent control 和统一 action / observation contract。

3. **可诊断性**：每个 episode 需要标注阶段边界、portal、入口候选、楼层、目标点和失败类型，使 false exit、wrong entrance、wrong\-building、wrong\-floor、post\-entry failure 和 recovery 都能被单独统计。

4. **主动验证**：参考 MTU3D 的思路，benchmark 不应只测试“看到目标就过去”，还应包含需要移动、换视角、靠近、回退和复核的样例。agent 应该通过探索来确认出口、入口、楼层和目标，而不是依赖单帧判断。

5. **后端无关性**：benchmark 的 task schema、annotation、metrics 和 trace format 不绑定单一 simulator。Habitat 与 IsaacSim 作为两个 execution backends 适配同一套 episode 定义，避免 benchmark 变成某个仿真器的专用任务。

### 4\.3 场景数据

初版计划采集 10–20 个真实 compound 3DGS（3D 高斯泼溅） scenes。每个 scene 是一个可完成完整 I2O2I episode 的空间单元，而不是单栋建筑扫描；它至少连接一个源建筑、室外公共空间和一个目标建筑或 POI（兴趣点）。

|空间组成|最低要求|在任务中的作用|
|---|---|---|
|源建筑室内|房间、走廊及至少一个有效出口；部分场景包含楼梯或电梯|形成室内起点与 ExitNav 子任务|
|室外连接区|广场、道路、人行道或步行通道，可包含岔路、遮挡与标识|形成 outdoor route 与局部避障子任务|
|目标建筑 / POI（兴趣点）|至少一个可识别入口和进入后的室内可达区域|形成 entrance grounding 与 post\-entry 子任务|
|干扰结构|多入口、侧门、相邻店铺或相近建筑|制造 wrong entrance / wrong\-building 的可诊断情形|

建议每个 scene 覆盖 2–5 栋建筑；部分建筑有 2–3 层；每栋有 2–6 个入口。POI（兴趣点） 与最终室内目标可包括咖啡店、便利店、前台、图书馆、食堂窗口、会议室或服务柜台。初版定位为 high\-fidelity closed\-loop evaluation benchmark，而非预训练数据集；场景数量是否足够取决于任务覆盖、标注质量和跨场景划分。

场景选择：

1. 办公：淡水河畔3\+5号楼

2. 居住：南洋北苑、北区博士生公寓楼

3. 学校：包玉刚图书馆\+麦当劳、学生中心大楼\+瑞幸咖啡、

4. 商场：龙湖天街、满天星\+万乐城

### 4\.4 数据层

4\.3 描述场景的空间结构；本节描述每个场景随 benchmark 发布的可执行数据资产。3DGS（3D 高斯泼溅） 本身只提供 photorealistic visual rendering，不足以构成导航 benchmark，需要额外补齐：

|数据资产层|发布内容|用途|
|---|---|---|
|Visual|3DGS（3D 高斯泼溅） photorealistic rendering|提供第一视角观测|
|Geometry|mesh、navmesh、collision 与 traversable area|路径规划、碰撞判定与可执行控制|
|Semantic|room、door、exit、entrance、stairs、elevator、POI（兴趣点）、counter、signage 标注|目标定位、状态估计与入口验证|
|Topological|room–corridor–stair–exit–outdoor path–entrance–target graph|长程规划与 memory 查询|
|Trajectory|reference paths、subgoal boundaries、skill labels、transition points|训练、诊断与分阶段评测|
|Instruction|route\-style、goal\-style、service\-style instructions|定义不同信息条件下的任务|

SAGE\-3D 指出 3DGS（3D 高斯泼溅） 缺少 fine\-grained semantics 和 physical executability，因此需要补充 object\-centric semantic grounding 与 collision/physical interfaces。Habitat\-GS 表明 3DGS（3D 高斯泼溅） 可以接入 Habitat\-Sim，并保留 NavMesh、pathfinding 和 agent control 等接口。本 benchmark 因而同时要求视觉、几何、语义与拓扑层，而不将 3DGS（3D 高斯泼溅） rendering 本身视为完整导航环境。

### 4\.5 Simulator Backends

I2O2I\-Nav 应设计为 simulator\-agnostic benchmark，而不是绑定到 Habitat 或 IsaacSim 的单一 benchmark。核心发布内容是统一的 scene assets、episode schema、annotation、metrics 和 trace schema；不同 simulator 只实现相同的 execution backend contract。

统一 backend contract 至少包括：

- `reset(episode)`：加载 episode、起点、目标和信息条件；

- `observe()`：返回 RGB\-D、pose、semantic / map observation 等可用观测；

- `step(action)`：执行离散动作、连续 waypoint 或 velocity command；

- `get_pose()` / `get_nav_state()`：返回当前位置、楼层、碰撞、是否在 navmesh / traversable area；

- `render()`：渲染第一视角和调试视角；

- `log_trace()`：记录状态估计、skill 调用、transition decision、verification evidence、collision 和 recovery。

两个主要 backend 的分工如下：

|Backend|主要用途|优点|局限|
|---|---|---|---|
|Habitat / Habitat\-GS<br>|大规模、快速、可复现的 benchmark evaluation|与 R2R\-CE、RxR\-CE、Habitat\-GS 等生态兼容；navmesh、pathfinding 成熟|机器人动力学、真实传感器和复杂户外执行建模相对有限|
|IsaacSim|高保真机器人执行、传感器仿真、控制验证和 Go2W sim\-to\-real 前测试|支持真实机器人模型、物理接触、传感器和更细的控制链路|环境更重，安装与复现成本更高，不适合作为唯一默认评测后端|

因此，主 benchmark 结果优先在 Habitat\-style backend 上报告，以保证复现性和运行效率；IsaacSim 用于 high\-fidelity execution、robot embodiment 和真实机器人 case study 前的系统验证。两者共享同一套 task schema、metric 和 trace format，从而保证结果可对齐，而不是形成两个互不兼容的 benchmark。

### 4\.6 Episode 与难度分层

借鉴 MTU3D 对 active exploration / grounding 的关注，I2O2I episode 不只按路径长度划分难度，而按“需要多少主动验证”划分。

- **Easy**：出口、室外路线和目标入口都较明确，主要测试基本跨阶段执行。

- **Medium**：需要在门厅、路口或入口附近移动换视角，才能确认出口、招牌、入口或楼层。

- **Hard**：存在多个相似入口、相邻 POI（兴趣点）、遮挡、弱光、楼层变化或地图—视觉冲突，需要结合历史证据和多步探索。

- **Recovery**：主动加入错误入口、false exit、路线阻塞、wrong\-building 或 wrong\-floor 情形，测试系统能否检测失败、回退和重新规划。

每个 episode 除最终成功外，还应保存完整 trace：状态估计、已访问入口、失败候选、transition decision、verification evidence、recovery action 和每个阶段的停止原因。这些 trace 是区分“路线没走到”和“接口判断错了”的关键。

### 4\.7 任务分级

建议按 domain transition 的数量分三层，而不是按某个具体 skill 命名。这样更容易区分“单一导航能力是否足够”和“跨接口交接是否可靠”。

|Level|名称|任务形式|主要测试点|
|---|---|---|---|
|L1|Single\-Domain Navigation|只在单个建筑室内，或只在户外完成导航；不发生 indoor/outdoor 转换|基础 VLN / SocialNav / grounding 能力，以及单域内停止判断|
|L2|One\-Transition Navigation<br>|跨一个 domain，例如 indoor → outdoor 或 outdoor → indoor|出口发现、入口 grounding、一次 phase handoff 与转换验证|
|L3|Multi\-Transition I2O2I Navigation|跨多个 domain，例如 indoor → outdoor → indoor，并保持同一个长程语义目标|长程目标保持、多次 handoff、wrong\-building / wrong\-floor 与 recovery|

其中 L1 用于确认组件能力上限，L2 用于对标 indoor\-exit、BridgeNav/POINav 等一次跨域或 final\-meters 子问题，L3 才是完整 I2O2I benchmark 的核心任务。

### 4\.8 指令与目标类型

为区分不同信息条件，建议包含多种目标输入形式。这样既能继承 VLN（视觉语言导航） 的 route instruction，又能测试 POI（兴趣点） grounding、reference grounding 和开放语义目标保持。

|输入类型|示例|测试能力|
|---|---|---|
|Route\-style|"出门后右转，穿过广场，进入写着 Starbucks 的门。"|传统 VLN（视觉语言导航） / instruction following|
|Goal\-style|"从当前办公室去最近的星巴克取餐台。"|task decomposition 与长程目标保持|
|Service\-style|"去一个可以买咖啡的地方。"|open semantic reasoning / POI（兴趣点） reasoning|
|Reference\-style|给一张目标入口、招牌、柜台或室内目标图片|visual grounding 与跨视角确认|
|Route\-assisted|给定室外 route 或地图 waypoint，但不直接给出口/入口完成信号|map\-assisted execution 与 transition verification|

Service\-style instruction 需要为每个 episode 标注唯一目标，或显式给出可接受目标集合；否则无法区分合理替代路线与评测歧义。

## 5\. Experiments

### 5\.1 Baselines（基线方法）

基线按从简单到复杂排列。它们的目的不是比较更多模型名称，而是逐步回答：单个通用策略是否足够，简单工程拼接是否足够，加入少量启发式是否足够，以及本文的跨接口执行协议是否真正带来增益。

|Baseline（基线）|组成与运行方式|要回答的问题|
|---|---|---|
|工程baseline|||
|Single Generalist Skill|单独运行`OmniNavSkill` 或 `UniNaVidSkill` 处理整个 episode；不调用外部 route、SocialNav 或 coordinator|检验单一通用 VLN policy 是否能仅凭自身能力跨越全部接口|
|Hard\-Stitched OmniNav \+ SocialNav|OmniNav 负责起始室内与 post\-entry，SocialNav 负责室外；按固定阶段顺序和简单距离/门阈值切换，不使用`LocationStateEstimator`、`TransitionVerifier`、`LongHorizonMemory` 或 `RecoveryManager`|检验“现有 indoor VLN \+ outdoor SocialNav 的直接工程拼接”是否已经足够完成 I2O2I|
|Component Stitching \+ Entrance Heuristic|在硬拼接基础上加入地图路线与简单 entrance candidate 规则；仍使用 rule\-based phase switch|区分“缺一个入口/地图启发式模块”与“缺少状态跟踪、验证、记忆和恢复”两类原因|
|Full I2O2I Agent（本文方法）|与硬拼接使用相同 navigation skills；额外加入 location\-state tracking、precondition、transition verifier、cross\-interface memory 与 recovery|检验跨接口执行协议的完整作用，而非更换更强 executor|

`Oracle Skill Switch` 与 `Oracle Verifier` 不作为外部基线，而作为诊断上限：前者给出正确阶段边界，估计 navigation skills 本身的上限；后者给出正确完成信号，估计 verifier 改进空间。若某个开源 generalist model 无法适配完整 action / observation contract，则只报告其可覆盖的 component benchmark，不把缺失能力伪装为 end\-to\-end 对比。

### 5\.2 Ablations（核心消融实验）

消融只针对第 3\.5 节的四个核心协调机制，按重要性从状态、验证到记忆与恢复展开。`EntranceGrounding`、`PostEntryNav` 等属于 navigation skill 的 component capability，应在 L1/L2/L3 与对应阶段成功率中单独报告，而不是作为主方法消融。

|Ablation（消融）|移除 / 替换内容|要验证的主张|
|---|---|---|
|Full I2O2I Agent|完整系统|作为统一参照|
|Fixed\-phase handoff|用预设阶段顺序和简单阈值替代`LocationStateEstimator + SkillRouter`|显式位置状态与基于 precondition 的交接能降低 wrong handoff / skill mismatch|
|w/o TransitionVerifier|不做 completion / consistency verification|验证 verifier 对 false exit、wrong entrance 与 premature stop 的作用|
|w/o LongHorizonMemory|不读取历史 portal、失败入口和已完成子目标|验证 memory 对重复探索、回环与 post\-entry failure 的作用|
|w/o RecoveryManager|发现失败后停止或继续原计划，不回退重规划|验证 recovery 对阻塞、错误入口和地图—视觉冲突的作用|

### 5\.3 Metrics

|Metric|含义|
|---|---|
|End\-to\-End Success Rate|完整 I2O2I 任务成功|
|Exit Success|是否成功从起始建筑到室外|
|Outdoor Arrival Success|是否到达目标建筑/POI（兴趣点） 附近|
|Entrance Success|是否进入正确入口|
|Post\-Entry Success|进入后是否到达目标室内区域|
|False Transition Rate（虚假转换率）|是否错误判断已经出门/进门|
|Wrong Entrance Rate（错误入口率）|是否进入错误入口/错误建筑/错误店铺|
|Skill Mismatch Rate（技能错配率）|是否调用了不适用 skill|
|Recovery Success Rate|出错后是否能恢复|
|Subgoal Completion F1|子目标完成判断准确性|
|Path Efficiency / SPL|路径效率（Success weighted by Path Length）|
|Collision / Off\-Navmesh Rate|执行是否物理可行|
|VLM（视觉语言模型） Calls / Latency / Cost|agentic system 运行成本|

### 5\.3\.1 评测控制

- 采用 scene\-disjoint train/validation/test split；同一 compound scene 的不同起终点不得跨 split。

- 对 vision\-only、map\-assisted 和 oracle\-map 分别报告结果；所有 baseline 在同一信息条件、动作预算、停止规则和碰撞规则下比较。

- 报告每个阶段的成功率及 End\-to\-End Success，并按 scene 汇总；对存在随机性的模型固定 seed 或报告多次运行的均值和方差。

- 对 service\-style instruction 同时报告是否到达标注目标集合，避免把语义上合理但未标注的替代目标误记为成功或失败。

### 5\.4 Failure Injection（故障注入）

人为注入错误，测试恢复能力：

|注入错误|目标|
|---|---|
|false exit signal（虚假出门信号）|agent 是否能发现仍在室内|
|wrong entrance candidate（错误入口候选）|是否能发现进错入口并回退|
|GPS/map unavailable|是否能切换到视觉/探索策略|
|closed door / blocked corridor|是否能重新规划|
|ambiguous storefront|是否能依赖 signage/memory 选择正确门|
|wrong floor|是否能调用 FloorTransition（楼层转换）|
|map\-visual contradiction（地图\-视觉矛盾）|是否能降低地图置信度并重定位|

## 6\. 关键问题与回应

### 6\.1 任务与 benchmark 的边界

1. **任务是否只是更长的路线？** 不是。I2O2I 要求同一语义目标跨越室内拓扑、室外路线与目标建筑内部语义空间；每次转换都会改变可用定位工具、目标表示、成功条件和动作接口。任务的新增难点是连续状态保持与转换判断，而非单纯增加轨迹长度。

2. **BridgeNav / POINav 已覆盖 outdoor\-to\-indoor 或 POI final meters，是否只是简单扩展？** 两者覆盖了最相关的入口子段。I2O2I 进一步要求 source indoor exit、outdoor route、target\-building identity、正确入口和 post\-entry semantic goal 在同一 episode 中均成立，并将每一阶段及转换失败显式度量。最终论文应逐项核对 POINav 的公开任务定义，避免把尚未确认的差异写成事实。

3. **3DGS benchmark 的新意是什么？** 不是重新提出 3DGS simulator。Habitat\-GS、SAGE\-3D 等工作解决或讨论了 3DGS 的可执行性；I2O2I 使用可执行 3DGS compound scenes 来承载连续跨建筑任务、跨接口标注、阶段指标和 failure taxonomy。

### 6\.2 与通用 agentic navigation 的区分

4. **ABot\-N0 已有 Agentic Planner、Topo\-Memory 与 Self\-Reflector，本文方法是否重复？** 它是最重要的近邻。I2O2I 不主张新的通用 planner、memory 或 self\-reflection architecture；差异应由任务与可检验协议体现：显式 `domain/building/floor/place/phase` 状态、workflow precondition、portal/地图/视觉一致性验证，以及 false exit、wrong\-building、post\-entry failure 与 recovery 的阶段评测。ABot\-N0 的正式评测主要由分离的 component benchmark 构成，不能替代该比较。

5. **Qwen\-RobotNav 也能由上层 planner 切换 VLN、PointNav、ObjNav，并维护 trajectory evidence 和记忆，为什么仍需要 I2O2I？** Qwen\-RobotNav 可作为强 executor 或未来 baseline；其贡献是可配置的统一导航模型与长程 agent interface。I2O2I 关注不同物理/地图接口间的状态对齐、转换完成验证及对应 benchmark。不能声称“首次用 skill 或 planner 组合多种导航模式”。

6. **MTU3D 已经把 visual grounding 和 active exploration 结合起来，是否重复？** 不完全重复。MTU3D 的核心是用统一表示连接 3D grounding、frontier exploration 和多种 embodied navigation / QA 任务，强调主动感知和场景理解。I2O2I 可以借鉴它作为强 grounding / exploration executor，但本文问题是跨 indoor、outdoor、entrance、post\-entry 等接口维持同一语义目标，并显式评测 transition verification、wrong\-building、wrong\-floor 和 recovery。因此不能把“主动探索 \+ 视觉 grounding”写成本文独有创新。

7. **OmniNav、Uni\-NaVid、AgentVLN、SkillNav 等是否足以直接完成？** 它们可承担某些阶段或作为 executor。I2O2I 的问题不是预设它们必然失败，而是在相同信息条件下测量 component success 能否转化为 integrated success，并定位失败是否来自错误交接、入口身份、状态漂移或恢复不足。

### 6\.3 方法是否只是工程拼接

7. **直接串接 indoor VLN、outdoor policy 和 entrance module 是否已经足够？** 这是主实验必须检验、而不能预设的反命题。`Hard-Stitched` baseline 与完整方法应使用相同 component policies、地图条件和控制预算；二者只在显式状态、前置条件、转换验证、记忆和恢复上不同。若阶段指标与消融没有显示差异，就不能把执行协议写成有效方法贡献。

8. **`TransitionVerifier`**** 与一般 self\-reflection 有何不同？** 它不是开放式反思模块，而是在接口交接前输出可评测的结构化结论：下一 workflow 是否满足 precondition、当前子目标是否完成、证据是否一致、缺什么证据及应保持/恢复到哪个阶段。其效果由 false transition、wrong entrance、subgoal\-completion F1 和 recovery success 检验。

9. **是否需要训练新的 VLA 或 unified policy？** 不一定。首版复用现有 policy 作为 executor，先验证 benchmark 与执行协议是否暴露稳定问题；若显式规则成为瓶颈，再在固定任务与信息条件下训练轻量 state estimator、verifier 或 router。本文保持 navigation\-only，VLA/manipulation 属于后续扩展。

### 6\.4 可行性与证据要求

10. **场景数量有限会不会不足？** 10–20 个 compound scenes 只能定位为 high\-fidelity closed\-loop evaluation benchmark，而非预训练数据集。需要采用 scene\-disjoint split、覆盖多入口/楼层/干扰建筑，并以 human teleop 或 heuristic 验证 L1/L2/L3 可解性。

11. **如何保证可复现和公平？** 发布或明确提供 3DGS scenes、navmesh/collision、traversability、语义/拓扑标注、reference trajectories、instructions、评测脚本与 baseline contract；在 vision\-only、map\-assisted、oracle\-map 下使用相同动作预算、停止规则和碰撞规则。

12. **真实机器人如何定位？** 3DGS closed\-loop benchmark 是主证据，2–3 个真实任务仅作 feasibility case study；不将 demo 当作方法有效性的唯一证据。

## 7\. Proposal 完整性检查与论文结构建议

第 1–6 节已经形成从问题到证据的闭环：

|部分|回答的问题|与后续部分的关系|
|---|---|---|
|1\. Related Work|现有任务、benchmark 与策略为何不足|给出需要被解决和诊断的失败模式|
|2\. Framework|benchmark 的目标与跨接口执行协议是什么|明确不主张新的通用 agentic architecture|
|3\. Method|哪些模块分别解决哪些失败模式|给出可 ablate 的机制|
|4\. Benchmark|在何种场景、数据资产和任务层级上检验|为 method 提供可执行、可诊断的环境|
|5\. Experiments|如何证明硬拼接不足，以及各协调模块的作用|将前述主张转为可观测证据|
|6\. 关键问题与回应|与相近工作、工程拼接和可行性的边界|约束 claim strength 与对比方式|

在 pilot 前仍需锁定以下事实性项：场景采集与发布权限、3DGS 到 navmesh/collision 的生成流程、每个 split 的场景与 episode 数量、地图/API 的可用范围、统一 action/observation contract，以及 BridgeNav 等相关 benchmark 的最终公开统计。它们是实施条件，不应在没有证据时写成既成结果。

## 8\. Conference Target

### 8\.1 AAAI 2027

有点紧， DDL 7\.26号

### 8\.2 ICLR 2027

若 benchmark、方法与系统性实验均成熟，可考虑投稿。需要明确：

- benchmark novelty；

- formal task definition；

- transition\-aware skill interface（转换感知技能接口）；

- verifier/recovery algorithm；

- 系统性 ablation，不只是 demo。

写作中需避免将工作呈现为纯工程系统，重点说明 task definition、可检验的方法假设和系统性分析。

### 8\.2 ICRA 2027

若贡献主要体现为系统实现、真实机器人验证和 benchmark 工程，ICRA/IROS 更匹配。

### 8\.3 CVPR/ICCV/ECCV

如果视觉/3DGS（3D 高斯泼溅）/entrance grounding（入口定位）/semantic mapping 是主要贡献，可以考虑。但如果主线是 agentic navigation 和闭环机器人，ICLR/CoRL/ICRA 更合适。

投稿选择应在 pilot 结果出来后，根据主要证据落在 benchmark/method、robot learning/system，还是视觉/3D grounding 再决定。

## 9\. ICLR 2027 每周计划

**基准日期：**2026\-06\-22 → 2026\-08\-30（约 10 周）。下面按实际工作量估计推进节奏，目标是在 W10 形成可提交版本；实际截稿日期以目标会议官方 CFP 为准。

### 9\.1 总览

计划沿五条线推进。前两条是项目主线：系统必须先在 pilot scene 上稳定，benchmark 则以扫描和同步处理为节奏；真机、实验和写作在此基础上逐步展开。

- **系统构建线（W1–W4）**：W1 搭好端到端系统骨架与 VLN policy adapter / execution component；W2 集中实现和单测 `Cognitive Coordination Skills`；W3 完成全链路集成、故障调试与回归测试；W4 留作稳定性缓冲，并冻结用于真机和实验的接口。

- **Benchmark 构建线（W1–W4）**：W1 明确场景覆盖要求并完成选点与 pilot；W2–W3 按每天约一个 scene 扫描，目标为 10–15 个 compound scenes。每个 scene 完成后立即同步重建、geometry、语义/portal 标注和拓扑数据处理，而不是把处理堆到扫描结束后；W4 完成指令、任务和评测定义。

- **Baseline 与消融线（W5–W9）**：仿真中便于快速迭代，优先在冻结 benchmark 上跑强拼接 baseline 和 full system，随后围绕跨接口闭环做关键消融和 failure injection。结果用于指导真机 case study 重点观察的接口交接与恢复行为。

- **真机线（W6–W10）**：W6–W7 完成真机安全、接口和分阶段 smoke test；W8 起与 baseline / full system 实验同步推进，在同一套系统接口和记录协议下做真实环境 case study。真机用于检验系统可执行性，不替代 benchmark 主结果。

- **论文线（W7–W10）**：论文写作集中放在 W7，一周内完成主体初稿；W8–W9 随实验结果补数字、图表和 failure case；W10 做内部 review、格式检查和可提交版本。

### 9\.2 W1: 6/22 – 6/28｜系统骨架 \+ 场景覆盖定义

* [ ] **系统构建**：实现统一 Skill interface 与执行组件，完成 VLN policy adapter（优先 OmniNav、Uni\-NaVid、SocialNav）的最小调用链；搭建 scene loader、agent spawn、step loop、日志和回放骨架。交付物：pilot scene 上可运行的空端到端 loop。

* [ ] **Benchmark**：定义场景覆盖清单：源建筑室内、楼层变化或复杂走廊、可验证出口、室外步行连接、目标建筑多入口或易混淆入口、目标建筑室内语义目标；据此选定 10–15 个 scene 候选并完成 1 个 pilot 扫描。交付物：scene list、扫描 checklist、pilot raw scan。

* [ ] **数据处理准备**：先确定扫描→3DGS reconstruction→geometry / navmesh→语义与 portal 标注的处理步骤、工具和责任分工，不要求 W1 跑完整流水线。交付物：可复用的数据处理 checklist。

* [ ] **准备工作**：精读 BridgeNav、POINav、ABot\-N0 的实验设置，确定后续 baseline 的可比边界。交付物：baseline design note。

### 9\.3 W2: 6/29 – 7/5｜Cognitive Coordination Skills \+ 日常扫描

- **系统构建**：集中实现 `Cognitive Coordination Skills` 的最小可用版本：`TaskDecomposer`、`LocationStateEstimator`、`SpatialGrounding`、`LongHorizonMemory`、`TransitionVerifier`、`ProgressMonitor`、`SkillRouter`、`RecoveryManager`。重点不是追求复杂 agent，而是定义统一状态、证据、precondition 和失败恢复接口。交付物：模块单测 \+ pilot 上的正负样例测试。

- **Benchmark**：每天扫描约 1 个 scene，预计完成 5–7 个；扫描时按覆盖清单补足不同入口、楼层、室外路线和干扰条件。交付物：5–7 个 raw scenes。

- **数据处理**：先为 W1 的 pilot 跑通扫描→3DGS reconstruction→geometry / navmesh→语义与 portal 标注的完整流水线，再对 W2 新扫 scene 同步做重建质检、geometry、portal / POI / floor 标注和拓扑图初版。交付物：pilot processed package \+ 随扫描推进的 per\-scene processed package。

### 9\.4 W3: 7/6 – 7/12｜全链路集成测试 \+ 扫描收尾

- **系统构建**：将 VLN policy adapter、execution component 与认知协调技能接成完整状态闭环；在 pilot 和 1–2 个已处理 scene 上测试 indoor→outdoor→indoor 的交接、错误入口回退、停止验证和长程记忆。交付物：端到端集成测试报告与问题清单。

- **Benchmark**：继续每天扫描约 1 个 scene，完成累计 10–15 个场景。交付物：完整 raw scene collection。

- **数据处理**：继续逐 scene 处理；同步沉淀 instruction / trajectory schema 和评测所需的阶段边界。交付物：完成度可追踪的 scene manifest。

### 9\.5 W4: 7/13 – 7/19｜系统稳定化 \+ Benchmark 定义冻结 \+ 真机准备

- **系统构建**：修复 W3 暴露的问题，完成接口回归测试，并冻结用于后续实验的 skill、state、trace 和评测输入输出 schema。交付物：稳定的 full pipeline。

- **Benchmark**：补齐所有 scene 的语义/拓扑标注、任务起终点、指令与 reference trajectory；实现阶段指标和端到端评测脚本，并用 human teleop / heuristic 验证任务可解。交付物：benchmark v0\.1。

- **真机准备**：选定 1–2 个可控测试场地，梳理机器人传感器、坐标、急停与记录链路的需求清单；先验证单阶段室内和室外执行所需的基础接口。交付物：真机安全与接口准备清单。

### 9\.6 W5: 7/20 – 7/26｜系统回归 \+ 强拼接 Baseline 初跑 \+ Benchmark 质检

- **系统构建**：在多个 scene 上做回归测试，重点检查 LocationState、TransitionVerifier、Memory 与 Recovery 的一致性，以及 policy / controller 的输入输出适配。交付物：release candidate 和回归结果。

- **Baseline**：在冻结 benchmark 上实现并运行强拼接 baseline：相同 VLN policies / execution components，采用固定 phase handoff、无显式状态验证、无跨接口记忆和恢复。它是主对照，用于检验“现有组件简单工程组合”是否足以完成连续任务。交付物：baseline traces 与阶段结果。

- **Benchmark**：处理剩余质量问题，固定 scene split、任务清单和评测协议；不再在主实验期间改变数据定义。交付物：benchmark frozen candidate。

### 9\.7 W6: 7/27 – 8/2｜Benchmark 冻结 \+ 主实验对比 \+ 真机分阶段 smoke test

- **Benchmark**：冻结最终数据定义、split 与评测协议。交付物：frozen benchmark v1\.0。

- **主实验**：在冻结 benchmark 上运行 full system 和强拼接 baseline，保留完整 episode trace；检查二者使用相同组件与信息条件。交付物：主对比的初步结果。

- **真机**：在可控场地完成出口、室外路线、入口 grounding、入楼后导航等分阶段 smoke test，记录 trace 与安全事件。交付物：分阶段真机 case logs。

### 9\.8 W7: 8/3 – 8/9｜关键消融 \+ 论文主体初稿 \+ 真机同步试跑

- **关键消融**：只做三个直接检验核心论点的消融：`w/o LocationState + verified handoff`、`w/o TransitionVerifier`、`w/o LongHorizonMemory + Recovery`。交付物：关键消融表与 trace 示例。

- **论文**：集中写完整主体初稿，包括 Introduction、Related Work、Method、Benchmark、Experiments 框架和关键问题回应；实验数字可先留占位。交付物：full draft skeleton / v0。

- **真机**：与强拼接 baseline / full system 的仿真实验同步，在通过安全审查的单一路线进行一次完整 I2O2I 试跑；重点观察真实执行中的 phase switch、状态验证、入口确认和恢复问题。交付物：真机 E2E case study 初版。

### 9\.9 W8: 8/10 – 8/16｜Failure Injection \+ 分析 \+ 论文修改 \+ 真机 case study

- **Failure Injection**：针对 false exit、wrong entrance、wrong floor、map\-visual contradiction、stuck / blockage 等代表性问题做 failure injection，报告阶段成功、transition success 和 recovery rate。交付物：failure analysis。

- **真机**：同步选择最有代表性的 baseline failure 或 full system recovery case 做复测，用于论文中的 qualitative case，不追求大规模真机统计。交付物：对齐实验结论的真机案例。

- **论文**：把主结果和关键消融填入 W7 初稿，补齐图表占位和 qualitative case 描述。交付物：draft v1。

### 9\.10 W9: 8/17 – 8/23｜主实验完成 \+ 论文 draft v2 \+ 真机素材补录

- **主实验**：补齐 full system、强拼接 baseline，以及条件允许时的单一通用导航器 / direct VLM baseline；完成主结果表、关键消融、失败案例和 trace 可视化。若发现结论不稳，优先复查协议与实现，再决定是否补实验。交付物：figures / tables 初版。

- **真机**：只补录与 failure analysis 直接相关的真实执行片段，例如错误入口、出口误判或恢复成功案例。交付物：failure/recovery case video 与 trace。

- **论文**：根据 failure analysis 完成结果叙事、limitations 和 case study 表述，形成可内部评阅版本。交付物：draft v2。

### 9\.11 W10: 8/24 – 8/30｜补充实验 \+ 可提交版本 \+ 真机素材冻结

- **补充实验**：只补支撑核心结论所缺的对照或 seed；不无边界扩展 baseline 或消融。交付物：冻结的实验数字。

- **真机**：冻结真机案例材料，不再把真机作为新的实验分支扩展；仅补齐必要的日志、视频和安全说明。交付物：final real\-robot case package。

- **论文**：内部传阅并完成一轮集中修改，重点检查 claim 是否被证据支撑、benchmark 协议是否足够清楚、case study 是否被适当表述。交付物：submission\-ready draft。

### 9\.12 关键风险与应对

- **3DGS（3D 高斯泼溅）重建质量不达预期**（概率：中）：W1 提前验证 pipeline，保留 2 个备选 scene。

- **核心方法效果不明显**（概率：中）：W2–W3 就在 pilot 与少量已处理场景上做状态闭环测试，W6 先用强拼接 baseline 检验差异，再决定是否补强实现。

- **VLM（视觉语言模型）API 成本/延迟过高**（概率：中）：W2 起记录 cost / latency；在 W3–W5 的回归测试中评估 local cache、batching 或降频策略。

- **标注工作量低估**（概率：中高）：扫描后立即处理和标注，W2 起引入 VLM（视觉语言模型）辅助；若进度落后，优先保证具有完整 I2O2I 链路的核心场景。

- **真实机器人 case study 失败**（概率：中）：W6–W7 先完成真机安全与接口 smoke test，W8 起与 baseline/full system 实验同步推进；其始终只是 case study，不影响 benchmark 主结论。

- **论文写作时间不足**（概率：中）：W7 集中完成主体初稿，W8–W9 只填结果和改叙事，W10 形成可提交版本。

## 10\. MVP 版本

为了控制工作量，建议最小可行版本：

1. 聚焦 navigation\-only I2O2I task。

2. 做 8–12 个 3DGS（3D 高斯泼溅） compound scenes，每个包含至少两栋楼 \+ 室外区域。

3. 任务包括 L1 ExitNav、L2 EntranceNav、L3 I2O2I\-Full。

4. 复用已接入的 navigation policy adapters，并实现 `ExitNav`、`OutdoorRoute`、`EntranceGrounding`、`PostEntryNav` 等 task\-level workflows。

5. 方法重点做三个模块：Location\-State Estimator（所在位置状态估计器）、Transition Verifier（转换验证器）和 Long\-Horizon Spatial\-Task Memory（长程空间任务记忆）。

6. 实验重点做 ablation 和 failure injection（故障注入）。

7. 真实机器人 demo 做 2–3 个即可。

MVP 的核心检验：

> Does I2O2I expose failure modes that are not visible in indoor\-only or
outdoor\-only VLN, and do location\-state tracking, transition verification, and long\-horizon memory
improve recovery under those failures?

## 11\. 参考文献与相关链接

1. **R2R / Room\-to\-Room Navigation**: https://bringmeaspoon\.org/

2. **Vision\-and\-Language Navigation in Continuous Environments \(VLN\-CE\)**: https://github\.com/jacobkrantz/VLN\-CE ; https://jacobkrantz\.github\.io/vlnce/

3. **BridgeNav: Bridging the Indoor\-Outdoor Gap / Out\-to\-In Embodied Navigation**: https://arxiv\.org/abs/2602\.06427

4. **POINav: Benchmarking and Enhancing Final\-Meters Arrival in Real\-World VLN**: https://arxiv\.org/abs/2605\.28237

5. **AgentVLN: Towards Agentic Vision\-and\-Language Navigation**: https://arxiv\.org/abs/2603\.17670

6. **SkillNav: Breaking Down and Building Up: Mixture of Skill\-Based VLN Agents**: https://arxiv\.org/abs/2508\.07642

7. **Qwen\-RobotNav Technical Report**: https://arxiv\.org/abs/2606\.18112 ; https://qwen\.ai/blog?id=qwen\-robotnav

8. **OmniNav: A Unified Framework for Prospective Exploration and Visual\-Language Navigation**: https://arxiv\.org/abs/2509\.25687

9. **Uni\-NaVid: A Video\-based Vision\-Language\-Action Model for Unifying Embodied Navigation Tasks**: https://arxiv\.org/abs/2412\.06224 ; https://pku\-epic\.github\.io/Uni\-NaVid/

10. **Move to Understand a 3D Scene: Bridging Visual Grounding and Exploration for Efficient and Versatile Embodied Navigation / MTU3D**: https://arxiv\.org/abs/2507\.04047

11. **ABot\-N0: VLA Foundation Model for Versatile Embodied Navigation**: https://arxiv\.org/abs/2602\.11598 ; https://amap\-cvlab\.github\.io/ABot\-Navigation/ABot\-N0/

12. **Habitat\-GS: A High\-Fidelity Navigation Simulator with Dynamic Gaussian Splatting**: https://arxiv\.org/abs/2604\.12626 ; https://zju3dv\.github\.io/habitat\-gs/

13. **SAGE\-3D: Towards Physically Executable 3D Gaussian for Embodied Navigation**: https://arxiv\.org/abs/2510\.21307

14. **CA\-Nav: Constraint\-Aware Zero\-Shot VLN\-CE**: https://arxiv\.org/abs/2412\.10137

15. **Uni\-LaViRA: Language\-Vision\-Robot Actions Translation for Unified Embodied Navigation**: https://arxiv\.org/abs/2605\.27582

## 12\. 最终定位句

I2O2I\-Nav studies whether an embodied agent can maintain one semantic goal while crossing indoor–outdoor interfaces, switching heterogeneous navigation skills, verifying transition completion, and recovering from false subgoal completion\.

