# 调参指南 (Tuning Guide)

生成质量主要受三个采样参数影响：`scripts/chat.py` 通过命令行参数（`--temperature` / `--top-k` / `--repetition-penalty`）传入；`tools/dialogue_interactive.py` 则持久化到仓库根的 `chat_config.json`。

> **参数口径（2026-12-23）**：`scripts/chat.py` 默认 `temperature=0.7 / top_k=40 / repetition_penalty=2.0`；`scripts/generate.py` CLI 默认 `temperature=0.8 / top_k=50 / repetition_penalty=1.4`（IGMCG 候选生成期固定 2.0）。重复惩罚为**加性频率惩罚**（`logits - penalty * count`，`models/sampling.py:apply_repetition_penalty`），支持增量 `freq` 计数避免每步重建 `Counter`。新增 `--kv-window-trim on|off`（默认 on，数值等价提速，不改变生成参数语义）；采样还支持 `top_p` / `min_p` 截断，min_p/top_p/全 -inf 回退的同步已合并为单次判定。

| 参数 | 含义 | 经验范围 | 本项目推荐 |
|------|------|----------|------------|
| `temperature` | 采样温度，越高越随机 | 0.3 – 1.2 | 0.65 |
| `top_k` | 仅从概率最高的 k 个 token 采样 | 25 – 60 | 40 |
| `repetition_penalty` | 重复惩罚，>1 抑制复读 | 1.2 – 2.5 | 2.0 |

辅助参数：`min_new_tokens`（最小生成长度）、`max_new_tokens`（最大生成长度）、
`context_rounds`（多轮对话上下文轮数）。

## 系统化扫描

```bash
# 固定 top_k=42 / rep=2.0，扫描 temperature
python scripts/tuning/tune_temperature.py

# 固定 temperature=0.65 / rep=2.0，扫描 top_k
python scripts/tuning/tune_topk.py
```

## 展示最优参数

```bash
python scripts/tuning/showcase_optimal_params.py
```

该脚本会用实验得到的最优 `temperature / top_k / repetition_penalty` **合并回写**
到仓库根的 `chat_config.json`，供 `tools/dialogue_interactive.py` 直接使用（`scripts/chat.py` 仍走命令行参数）。

## 调参建议

- **过低温度 / 过小 top_k**：deterministic，容易复读、缺乏多样性。
- **过高温度 / 过大 top_k**：更富创造性，但可能出现不连贯或乱码。
- 推荐在 **temperature 0.6–0.8、top_k 40–50** 区间做小步扫描后再定。
