# View Segmentation Tool Plan

## 目标

实现一个通用的 view segmentation tool：输入自然语言目标词和 RGB 图像，例如 `door` + `rgb_front`，输出对应目标的 mask、bbox、confidence 和可追溯 evidence。

该 tool 不绑定具体模型。`SAM3`、`YOLO`、`GroundingDINO + SAM`、`OWL-ViT + SAM` 等都应作为 backend 接入。tool 本身只负责统一接口、结果格式、配置和测试策略。

该模块只负责“看图分割指定语义目标”，不负责导航决策、地图匹配或 workflow 切换。后续可以被 `spatial_grounding`、`transition_verifier`、`location_state` 等模块复用。

## 建议目录

新增：

```text
src/i2o2i_nav/tools/view_segmentation/
  __init__.py
  base.py
  factory.py
  mock.py
  sam3_backend.py
  yolo_backend.py          # optional, later

tests/tools/view_segmentation/
  test_view_segmentation.py
```

可选新增：

```text
configs/tools/view_segmentation.yaml
```

## 数据契约

建议新增轻量 dataclass，放在 `view_segmentation/base.py`，避免影响现有公共类型：

```python
@dataclass
class SegmentationMask:
    label: str
    mask: Any
    bbox_xyxy: list[float]
    confidence: float
    source: str = "unknown"
    evidence: dict[str, Any] = field(default_factory=dict)

@dataclass
class SegmentationResult:
    query: str
    masks: list[SegmentationMask]
    selected_index: int | None = None
    confidence: float = 0.0
    backend: str = "unknown"
    error: str | None = None
```

接口：

```python
class ViewSegmentationProtocol(ABC):
    def segment(
        self,
        query: str,
        rgb: np.ndarray,
        *,
        top_k: int = 3,
        threshold: float | None = None,
        context: dict[str, Any] | None = None,
    ) -> SegmentationResult:
        ...
```

## Backend 设计

### `mock` backend

用于单元测试和无 GPU 环境：

- 不导入任何大模型。
- 根据配置返回固定 mask / bbox。
- 测试 factory、schema、阈值过滤、空结果、异常处理。

### `sam3` backend

真实 text-prompted segmentation backend：

- 懒加载 SAM3 依赖，避免普通 unit test 导入失败。
- 模型路径、device、dtype、threshold、top_k 从 config 注入。
- 输入 `query` 使用 LLM 生成的目标词，例如 `door`、`main entrance`、`elevator button`。
- 输入图像为 `np.ndarray` RGB，要求 shape 为 `H x W x 3`。
- 输出 mask 保持为 `np.ndarray[bool]` 或可序列化 RLE，由调用方决定是否写盘。

### `yolo` backend

后续可选 backend：

- 更适合固定类别检测/实例分割，例如 `door`、`person`、`chair`。
- 如果 YOLO 模型不支持开放词汇，需要在 backend 内维护 `query -> class_id` alias map。
- 输出仍然必须适配统一的 `SegmentationResult`。

## 建议配置

```yaml
tools:
  view_segmentation:
    backend: sam3
    model_path: ${SEGMENTATION_MODEL_PATH}
    device: cuda:0
    dtype: bfloat16
    threshold: 0.45
    top_k: 3
    aliases:
      门: door
      电梯: elevator
      楼梯: stairs
```

切换 YOLO 时只改配置：

```yaml
tools:
  view_segmentation:
    backend: yolo
    model_path: ${YOLO_SEG_MODEL_PATH}
    device: cuda:0
    threshold: 0.35
    aliases:
      door: door
      门: door
```

## 与现有工具的关系

- `spatial_grounding`：先用 view segmentation tool 找到图像中的 `door` / `entrance` mask，再把 bbox/mask 作为 visual candidates 参与实体匹配。
- `transition_verifier`：验证是否看到目标门、出口、楼梯、电梯等关键物体，降低 false transition。
- `location_state`：在 indoor / outdoor / transition 判断不确定时，使用门、走廊、建筑入口等视觉证据辅助判断。
- `long_horizon_memory` / `spatial_memory`：记录成功或失败的 query、bbox、mask evidence，避免重复选择错误目标。

## 最小实现步骤

1. 新增 `view_segmentation` tool 包，定义 protocol、result dataclass、factory。
2. 实现 `MockViewSegmentation`，保证无模型环境可测试。
3. 实现 `SAM3ViewSegmentation`，只在实例化或首次调用时导入 SAM3。
4. 在配置中加入 `tools.view_segmentation`，默认 backend 建议为 `mock` 或 `disabled`，真实实验显式切到 `sam3`。
5. 给 `spatial_grounding` 预留可选参数或 adapter，把 segmentation 输出转成 candidate：
   - `entity_type = query`
   - `bbox_xyxy = mask bbox`
   - `confidence = model score`
   - `source = "view_segmentation"`
   - `evidence.backend = "sam3" | "yolo" | ...`
6. 添加 mock 单元测试；真实模型 smoke test 单独放在 `scripts/tests/`，默认不进 CI。

## 测试设计

默认 unit tests 不依赖 GPU、checkpoint 或外部服务：

- `test_factory_mock_backend`
- `test_segment_returns_configured_mask`
- `test_segment_filters_low_confidence`
- `test_segment_empty_query_returns_error`
- `test_model_backend_lazy_import`
- `test_alias_map_normalizes_chinese_query`

真实 smoke test 手动运行：

```bash
PYTHONPATH=src python scripts/tests/test_view_segmentation_smoke.py \
  --backend sam3 \
  --image assets/examples/door_rgb.png \
  --query door \
  --model-path "$SEGMENTATION_MODEL_PATH"
```

成功信号：

- 输出至少一个 mask。
- `selected_index` 非空。
- bbox 在图像范围内。
- `backend` 字段正确记录实际模型。
- 可选写出 overlay 图用于人工检查。

## 风险与注意事项

- SAM3、YOLO、IsaacSim、Habitat-GS 的 Python/CUDA 依赖可能互相冲突，建议只在对应 backend 内懒加载。
- 不要把 checkpoint 路径、API key 或机器专属路径硬编码进源码。
- 不要让普通 unit test 加载大模型。
- LLM 只负责给出 query；segmentation tool 不应依赖 LLM API。
- 如果 query 是中文，例如 `门`，需要通过 alias map 统一转换为 backend 可识别的 label。
- YOLO 这类固定类别模型不能天然支持任意开放词汇，必须明确记录 unsupported query。

## 后续增强

- 支持多 query：`["door", "elevator", "stairs"]`。
- 支持 mask RLE 序列化，便于 trace 写入。
- 支持 overlay/debug image 输出到 episode artifact。
- 与 `spatial_grounding` 的 `GroundedSpatialEntities` 直接打通。
- 加入 negative memory，避免反复选择已验证失败的 mask。
