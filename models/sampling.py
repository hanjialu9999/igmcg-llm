from __future__ import annotations
from typing import Optional, List, Callable, Any, Tuple
from collections import Counter
import torch


def apply_repetition_penalty(logits: torch.Tensor, generated_ids: List[int],
                             penalty: float, device: torch.device,
                             freq: Optional[Counter] = None) -> torch.Tensor:
    """加性频率重复惩罚（INT-1 去重点：sample_step 与 _generate_candidates_batch 共用）。

    对已出现 token 按出现次数减去 penalty*count（对称稳定、无乘性正负不对称问题），
    返回修正后的 logits（原地修改传入张量）。生成路径（model.generate）与 IGMCG 批量
    解码路径（_generate_candidates_batch）统一调用，避免两处惩罚公式漂移。

    `freq`：12-23 可选增量词频计数器。生成循环每次 append token 时同步 +1 并透传，
    避免每步 O(T) 重建 Counter（长生成累计 O(T²) Python 开销）；不传时仍按
    generated_ids 现算，与旧调用方逐位等价。
    """
    if penalty <= 0 or not generated_ids:
        return logits
    freq = Counter(generated_ids) if freq is None else freq
    vocab_size = logits.shape[-1]
    prev_toks = torch.tensor(list(freq.keys()), dtype=torch.long, device=device)
    prev_counts = torch.tensor(list(freq.values()), dtype=torch.float, device=device)
    valid = (prev_toks >= 0) & (prev_toks < vocab_size)
    logits[prev_toks[valid]] -= penalty * prev_counts[valid]
    return logits


def sample_next_token(logits_t: torch.Tensor, *, temperature: float,
                      repetition_penalty: float, generated_ids: List[int],
                      ngram_fn: Optional[Callable[[List[int], str], torch.Tensor]],
                      ngram_weight: float, device: str,
                      pad_id: int, sep_id: int, eos_id: int,
                      generated_len: int, min_length: int, eos_penalty: float,
                      top_k: int, vocab_size: int,
                      raw_logits: Optional[torch.Tensor] = None,
                      temperature_applied: bool = False,
                      bos_id: Optional[int] = None,
                      top_p: float = 1.0,
                      min_p: float = 0.0,
                      freq: Optional[Counter] = None) -> Optional[int]:
    """INT-2：单步采样单一事实来源——model.generate（单序列）与 generate.py 批量候选
    解码（_generate_candidates_batch）共用，消除两套采样循环公式漂移。

    流程：温度缩放 → 加性重复惩罚 → n-gram 先验叠加 → pad/sep/bos 屏蔽 → min_length/eos 处理
    → top_k 截断 → min_p 截断(2026-11-30 新增) → top_p 截断 → 全 -inf 回退 → softmax → multinomial。

    `min_p`：min-p 采样，阈值 = min_p × 当前分布最大概率，低于阈值的 token 屏蔽（至少留 1 个
    最高概率 token）；默认 0.0 = 不截断（历史行为完全不变）。与 top_p 独立，可叠加使用。

    `top_p`：nucleus 截断，按概率从高到低保留到累计概率首次 ≥ top_p 的那个 token（至少留
    1 个）；默认 1.0 = 不截断（与加入前逐位一致）。贪心时 argmax 总在保留集内，不受影响。低置信（probs.max()<0.01）返回
    None 表示提前终止。返回的是 token id（或 None）。

    `bos_id`：R39 加固——BOS 只作为序列起始标记出现（data_utils encode 在位置 0 注入），
    训练 target 从 row[1:] 取，模型从未被监督输出 BOS；不屏蔽则采样可能抽中它，在生成
    文本中插入垃圾标记（decode 时被跳过，但浪费 token 且污染后续 n-gram 上下文）。

    `temperature_applied`：当上游已对主干 logits 应用过温度（n-gram 融合路径，forward 内
    log_softmax(z/τ)），此处不再整体除以 τ（否则会错误缩放 n-gram 先验）。此时若提供了
    未温度化的 raw_logits，回退分支仍用 raw_logits/τ 以恢复正确主干分布。

    `temperature<=0` = 贪心（README:145 承诺语义）：不做除法（避免 0 除出 inf/nan →
    softmax 全 nan → multinomial RuntimeError，实测崩溃），掩码/惩罚处理后直接 argmax。
    注意 ngram_fusion 路径 forward 内对 τ 有 max(0.01,τ) clamp（transformer.py:1761），
    本函数是采样端的对应守卫，两条路径行为才一致。"""
    greedy = temperature <= 0
    lt = logits_t.clone() if (temperature_applied or greedy) else logits_t / temperature
    apply_repetition_penalty(lt, generated_ids, repetition_penalty, device, freq=freq)
    if ngram_fn is not None and ngram_weight != 0.0:
        lt = lt + ngram_weight * ngram_fn(generated_ids, device)
    lt[pad_id] = float('-inf')
    lt[sep_id] = float('-inf')
    if bos_id is not None:
        lt[bos_id] = float('-inf')
    if generated_len < min_length:
        lt[eos_id] = float('-inf')
    else:
        lt[eos_id] = lt[eos_id] + eos_penalty
    if top_k > 0 and top_k < vocab_size:
        top_k_vals = torch.topk(lt, top_k)[0]
        threshold = top_k_vals[..., -1]
        lt[lt < threshold] = float('-inf')
    # 12-23：一次 .all() 同步替代原先 min_p/top_p/回退处最多 3 次 DML→CPU 同步。
    # 非全 -inf 时，top_k/min_p/top_p 各自至少保留 1 个元素（min_p 的 cutoff =
    # min_p×max_prob < max_prob），不会由有限分布变成全 -inf，故一次判定足以覆盖全程。
    all_inf = bool(torch.isinf(lt).all())
    if not all_inf and 0.0 < min_p < 1.0:
        # min-p：相对最高概率的动态阈值，低概率长尾全部屏蔽，至少保留 argmax 一个。
        mp_probs = torch.softmax(lt, dim=-1)
        cutoff = min_p * mp_probs.max()
        keep = mp_probs >= cutoff
        # 零同步兜底：有限分布下 argmax 必满足 keep（min_p<1），NaN 边界则复现旧行为
        keep[torch.argmax(mp_probs)] = True
        lt[~keep] = float('-inf')
    if not all_inf and 0.0 < top_p < 1.0:
        sv, si = torch.sort(lt, descending=True)
        sp = torch.softmax(sv, dim=-1)
        lt[si[(sp.cumsum(-1) - sp) >= top_p]] = float('-inf')
    if all_inf:
        # 全 -inf 回退（设计行为，非 bug）：所有合法 token 都被屏蔽（pad/sep/eos/
        # top_k/惩罚后无候选）的极端边界，放弃已处理分布、用原始温度分布仅屏蔽 pad
        # 以产出合法 token 避免崩溃。raw_logits 为未被惩罚污染的前向原始 logits。
        rb = (raw_logits if raw_logits is not None else logits_t)
        rb = rb.clone()          # L9：不就地改写调用方张量（raw_logits/logits_t）
        if not temperature_applied and not greedy:
            rb = rb / temperature
        rb[pad_id] = float('-inf')
        if bos_id is not None:
            rb[bos_id] = float('-inf')
        lt = rb
    if greedy:
        return torch.argmax(lt).item()
    probs = torch.softmax(lt, dim=-1)
    if probs.max() < 0.01:
        return None
    return torch.multinomial(probs, num_samples=1).item()
def _decode_one_step(model: "TransformerModel", next_token: int,
                      past: Optional[Any], cur_pos: int, *, device: str,
                      use_cache: bool = True, temperature: float = 1.0,
                      temperature_applied: bool = False) -> Tuple[Any, torch.Tensor, int]:
    """单步续前向（KV-cache 驱动）原语，供 model.generate 与 scripts/generate.py
    的批量解码共用，消除两套解码主循环重复的「input_ids=[[tok]] -> forward(past)
    -> cur_pos+=1」驱动逻辑。语义与原 generate 循环体完全一致（数值不变）。

    温度处理：始终把真实 temperature 传给 forward；forward 内部对 ngram_fusion 路径
    自行应用 log_softmax(z/τ)（n-gram 先验不被温度缩放），对非融合路径忽略 τ。
    调用方经 temperature_applied 标志告知 sample_next_token 是否在采样端再除 τ。
    原 bug（已修）：temperature_applied=True 时此处曾把 τ 盖成 1.0，导致后续步
    温度丢失、采样分布与首步不一致（τ=1.0 时无影响，τ≠1.0 时首步冷后续步热）。

    注：temperature_applied 参数保留以维持调用方 API 兼容（generate.py 仍传它），
    但不再影响 forward 接收的温度（始终透传真实 τ）。"""
    input_ids = torch.tensor([[next_token]], dtype=torch.long, device=device)
    logits, past = model.forward(input_ids, past_key_values=past, use_cache=use_cache,
                                 temperature=temperature)
    cur_pos += 1
    return past, logits, cur_pos
