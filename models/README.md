# models/

模型定义与基础设施。

| 文件 | 说明 |
|------|------|
| `transformer.py` | `TransformerModel`（纯注意力）与 `MambaSSM`（SSM 混合）主干。架构为 Pre-LN + RMSNorm + RoPE + SwiGLU；`generate()` 支持 temperature / top-k / 重复惩罚 / 特殊 token 屏蔽，并带 KV-cache。RoPE 的 cos/sin 在**实例级缓存**（`_cache` + `RLock`，线程安全，可选类级共享缓存），按 `(device, head_dim)` 缓存整张位置表并切片，训练时跨层、生成时逐 token 均命中同一张表（避免原实现每步重算）。`MambaSSM` 的选择性扫描已用**并行前缀扫描**向量化（log2(L) 步、数值稳定），消除逐时间步 for 循环：大幅加快 CPU 训练，并避免低功耗 iGPU 上 DML 因单步 kernel 过多触发 TDR 设备重置。注意力可选 **QK-Norm** 与**可学习每层温度**；block 可选**门控残差** / **混合路径门控**（hybrid 块内 attn/ssm 两路各自门控），均经 `config['model']` 开关控制（默认开；加载无该键的旧权重时默认关，向后兼容）。 |
| `data_utils.py` | `BaseTokenizer` / `CharTokenizer` / `BPETokenizer`（字符级零 OOV + 字节回退、BPE 编解码）、`TextDataset`（预编码并缓存 padded tensor）、`LaneBatchSampler`。 |
| `sampling.py` | `sample_next_token` / `apply_repetition_penalty`：增量 `freq` 计数（避免每步重建 `Counter`）、min_p/top_p/全 -inf 回退同步合并。 |
| `inner_penalty.py` | 内/外惩罚 + 睡眠自训练阶段状态机（Wake → Sleep → Consolidation，以 held 外惩罚做接受门）；默认全关，由 `scripts/train_stages.py` 驱动。 |
| `state.py` / `controller.py` / `gates.py` / `hard_gate.py` | `BlockState` 增量解码状态、独立 Controller 与门控模块。 |
| `config_loader.py` | `load_config` / `build_model` / `load_vocab`：统一从 YAML 构建与加载模型，避免各处硬编码结构。 |
| `device.py` | `get_device('auto')` 自动选择 cuda / dml(AMD DirectML) / cpu；也支持显式 `device: 'dml'`。`apply_cpu_threads` 限制 CPU 线程数。已移除无用的 `supports_amp`。 |

> `TransformerModel.generate()` 的 `device` 默认跟随 `self.embedding.weight.device`；增量解码默认开启滑窗层 KV 裁剪（`kv_window_trim` / `set_kv_window_trim`，数值等价，结束恢复原状态），可用 `kv_window_trim=False` 关闭。
>
> 修改模型结构（层数 / 维度 / 词表大小）只需改 `configs/*.yaml`，所有脚本自动同步。
