# I2O2I Agent 开发指南

## 项目范围

- 当前只实现 P0–P4：骨架、skill adapters、execution components、workflows、coordinator、brain agent 调度。
- **暂不实现 P5 benchmark 相关模块**（benchmark loader、annotations、metrics、IsaacSim/3DGS env adapter、batch runner、baselines），等 benchmark 数据集采集后再扩展。
- D2D 迁移已完成：`src/d2d_navagent/` 已移除，`src/i2o2i_nav` 与 `scripts/run` 不再引入 `d2d_navagent` 运行时依赖。

## 代码风格

- Python 3.10+
- snake_case 函数/变量，PascalCase 类，SCREAMING_SNAKE_CASE 常量
- 使用 `dataclasses` 定义数据契约
- 配置优先使用 YAML；API key / base_url / model 只通过环境变量或配置注入，**不硬编码到源码**
- HTTP skill adapter 只负责格式转换和错误处理，不内嵌模型推理逻辑

## 运行约定

- 源码在 `src/i2o2i_nav/`，运行脚本通过 `PYTHONPATH=src` 加载
- Mock 测试不依赖 GPU/checkpoint/外部 HTTP service
- 真实 VLN skill smoke test 依赖 `/home/ps/workspace/lwy/two_vln` 中的 server
- 所有 episode 输出必须包含 `summary.json`、`trace.jsonl`、`analysis_report.md`
- 失败 episode 必须保留完整 trace、report 和可用 video/frames
- USD 场景资产已迁移到本仓库 `assets/scenes/...`，不再引用外部 D2D_NavAgent 仓库

## 测试

- 真实服务 smoke test 只在 server 可用时手动运行
- `tests/test_no_d2d_runtime_imports.py` 通过 AST 扫描保证 `src/i2o2i_nav` 与 `scripts/run` 没有 `d2d_navagent` 运行时导入

## 用户偏好

- **不要擅自提交 git commit**。除非用户明确说“提交”或“commit”，否则只修改代码/文件，不执行 `git commit`、`git merge`、`git push` 等变更仓库历史的操作。可以在建议中列出推荐 commit message，但把最终提交动作留给用户确认。

## 交接原则

- `PolicyResponse.stop=True` 不能直接切换 workflow，必须经 `TransitionVerifier`
- Brain agent 不直接产生 `ControlCommand`，不绕过 verifier
- 真实失败、false transition、wrong entrance 必须进入 trace 和 metrics，不能用几何 fallback 伪造成功
