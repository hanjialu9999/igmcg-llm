# docs/

详细使用文档。

| 文件 | 说明 |
|------|------|
| `MODEL_USAGE_GUIDE.md` | 模型结构、统一加载方式、对话 / 诊断用法。 |
| `TRAINING_GUIDE.md` | 训练流程、关键配置（`configs/pretrain.yaml`）、监控与续训。 |
| `DATA_USAGE.md` | 数据目录结构、语料准备、QA 转换、词表说明。 |
| `TUNING_GUIDE.md` | 采样参数（temperature / top_k / repetition_penalty）调参建议。 |
| `ARCHITECTURE.md` | 2026-10-19 的 R42 架构说明书（历史快照，含大量 R42 参数/消融口径，**已过时**；当前架构以根目录 `README.md` 与 `configs/config_train_8k_r101a.yaml` 为准）。 |
| `H2_CAUSALIZATION_PLAN.md` | H2 泄漏因果化改造方案（B1 逐位置前缀状态 / B2 读侧因果遮蔽 / B3 训推一致化），r43 已实现对应开关；原方案稿保留作设计依据。 |

> 快速上手请看项目根目录的 `README.md`「完整快速开始」章节（原 `QUICK_START.md` 已并入）。
