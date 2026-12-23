# 模型使用指南 (Model Usage Guide)

## 模型结构

定义在 `models/transformer.py` 的 `TransformerModel`：

- **主干**：Pre-LN + RMSNorm + RoPE + SwiGLU（现代 decoder-only LM 配方）
- **可配置混合架构**：通过 `layer_plan` 指定每层类型 —— `attn`（滑动窗口注意力，可选相对位置偏置）/`ssm`（MambaSSM 选择性状态空间）/`hybrid`（并行 attn+ssm）
- 默认配置（`pretrain.yaml`）：6 层纯 `attn`，`d_model=512`、`nhead=8`、`ffn=1024`、`max_seq_length=64`、`vocab_size=8000`
- **权重共享**：输出头复用词嵌入权重（`tie_weights=True`），减少参数并常提升 LM 质量
- **梯度检查点**：训练时可选开启（`gradient_checkpointing=True`），以计算换显存

生成（自回归）由 `TransformerModel.generate()` 实现，支持：
- temperature / top-k / top-p / min-p / repetition_penalty（加性频率惩罚，支持增量 `freq` 计数）/ EOS 惩罚 / min_length
- n-gram 统计先验双轨叠加（`ngram_fn` + `ngram_weight`）
- IGMCG 直觉引导多候选生成（`intuition` 向量 + 综合评分）
- KV-cache 增量解码（纯 attn / 混合架构均支持，SSM 含增量状态缓存）；滑窗层默认开启数值等价的 KV 裁剪（`kv_window_trim=None` 即开，`finally` 恢复原状态；`scripts/generate.py` 对应 `--kv-window-trim on|off`，默认 on）
- `device: Optional[str]=None`：默认跟随 `self.embedding.weight.device`，模型在 DML 上而调用方忘传 `device` 时不再落 CPU

## 加载模型（统一方式）

推荐用 `models.checkpoint.load_model`（一行完成构建 + 加载 + 设备搬运 + `*_config.yaml` 透传增强开关）：

```python
from models.checkpoint import load_model

model, vocab = load_model('checkpoints/final_model.pt', 'checkpoints/vocab.json', device=device)
```

> ⚠️ **安全**：所有 `torch.load` 均使用 `weights_only=True`，防止 pickle RCE；配置单独存为 `*_config.yaml`。

如需手动控制（如调试 / 自定义加载），等价低层写法：

```python
from models.config_loader import load_config, build_model, load_vocab
import torch

config = load_config()                   # 读取 configs/pretrain.yaml
model = build_model(config, device=device)  # 结构与 config 完全一致
vocab = load_vocab('checkpoints/vocab.json')
ckpt = torch.load('checkpoints/final_model.pt', map_location='cpu', weights_only=True)
model.load_state_dict(ckpt['model_state_dict'])
model.to(device)
```

## 查看模型

```bash
python tools/view_model.py
```

## 对话

```bash
python scripts/chat.py
```

`chat.py` 默认从 `checkpoints/final_model.pt` 加载模型与 `checkpoints/vocab.json`，生成参数由命令行参数（`--temperature` / `--top-k` / `--repetition-penalty` / `--max-length` 等）控制。`tools/dialogue_interactive.py` 则会读取仓库根的 `chat_config.json`（由 `scripts/tuning/showcase_optimal_params.py` 回写）作为持久化对话参数。

## 诊断 / 对比

```bash
python tools/diagnose_vocab.py     # 词表编码检查
python tools/compare_epochs.py     # 对比不同 epoch 输出
```

## 注意

- 修改模型结构（层数 / 维度 / 词表大小 / 混合架构）**只改 `configs/pretrain.yaml`**（或 `config_hybrid.yaml` 等），所有训练 / 推理脚本会自动同步，无需改动代码。
- 推理前必须存在与模型词表一致的 `<checkpoint_dir>/vocab.json`（`load_vocab` 自动识别字符级 / BPE 格式）；主线产出在 `checkpoints_train_8k_r100a/vocab.json`。
- 混合架构（含 SSM）的增量推理在 `max_seq_length` 内为 O(L)；纯注意力模型同样用 KV-cache。
- 当前主线权重与配置为 `checkpoints_train_8k_r100a/final_model.pt` + `configs/config_train_8k_r101a.yaml`（词表 12000、上下文 256、软窗口 32、Controller + 睡眠自训练）；许可见根目录 `LICENSE`（PNCNA-1.0，非 OSI 开源）。