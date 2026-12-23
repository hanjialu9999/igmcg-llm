"""Wake → Sleep → Consolidation 分阶段训练入口（内/外惩罚 + 睡眠自训练）。

与 scripts/train.py 完全解耦：Wake 阶段仍是原 train.py 的正常外训，本脚本加载其 checkpoint
后执行若干轮 Sleep + Consolidation。默认不启用；仅当显式传本脚本时运行。

关键不变量：
- Sleep 不读取任何新外部数据：自生成文本来自模型自身，种子前缀/回放/锚点/held 均取自已有
  wake 数据或验证集。
- λ_int 不属于优化器参数，仅由 wake 锚点外惩罚反馈有界自调；R 对模型参数带梯度。
- 阶段切换前 zero_grad(set_to_none=True)；梯度非有限时跳过该步（nan_guard）。
- Consolidation 不达标则逐位回滚 model + optimizer + λ_int 快照。

12-23 睡眠增强（针对 r101a 3/3 REJECT「自生成越练越顺、拉偏外部 held」）：
- 自生成：wake 真实前缀锚定（可配比例）+ 确定性随机首 token 探索 + 复读质量筛选；
- 自训：混合 wake 回放（零额外前向）防分布漂移 + 自适应 sleep-lr/steps + 轮内锚点早停；
- 接受门：held 外惩罚 + 多样性守卫；连续 REJECT 早停；best_loss 记实际生效 held；
- 速度：nan_guard 由逐梯度同步改为随 clip_grad_norm_dml 一次归约判定；可选 foreach_norm。
- 12-23 拟人化节律：清醒态门开度（复用 held 前向，零额外算力）+ 清醒欠债决定「何时入睡 /
  睡眠频率」；浅睡→深睡→REM 分期调节语料配比与软窗口注意力焦距；两轮间按预算插入清醒刷新；
  跨轮 sleep_memory 记录睡眠质量且不随回滚清零。自训 + 刷新共用同一预算，总算力不增加。
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.config_loader import build_model, load_config
from models.constants import BOS_IDX
from models.data_utils import load_data, load_packed_data
from models.device import get_device, apply_cpu_threads
from models.inner_penalty import InnerPenaltyConfig, InnerPenaltyController
from models.checkpoint import safe_torch_load
from models.utils import (save_checkpoint, _cpu_offload, deep_cpu_copy, state_dict_cpu,
                          optimizer_param_groups, load_optimizer_state)
from train import (set_seed, create_dataloader, validate, clip_grad_norm_dml,
                   find_latest_checkpoint)


def _deep_cpu_state(obj):
    """递归深拷贝到 CPU：utils._cpu_offload 对已在 CPU 的张量仅 detach（共享存储），
    快照必须独立，否则 Sleep 原地更新 optimizer 动量会污染回滚基线。
    12-23：复用 utils.deep_cpu_copy，保留 tied 权重共享以省一半词表内存/磁盘。"""
    return deep_cpu_copy(obj)


def _rng_snapshot():
    s = {'cpu': torch.get_rng_state()}
    if torch.cuda.is_available():
        s['cuda'] = torch.cuda.get_rng_state_all()
    return s


def _rng_restore(s):
    torch.set_rng_state(s['cpu'])
    if 'cuda' in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s['cuda'])


def _rt_snapshot(model):
    """保存运行时增强开关（_rt 字典 + _rt_* 布尔），回滚时逐位恢复。"""
    out = {}
    for name, mod in model.named_modules():
        d = {}
        if isinstance(getattr(mod, '_rt', None), dict):
            d['_rt'] = dict(mod._rt)
        # 注意力焦距（软窗口抖动）：睡眠分期临时调节，回滚时逐位恢复
        if isinstance(getattr(mod, 'soft_window_jitter', None), (int, float)):
            d['soft_window_jitter'] = float(mod.soft_window_jitter)
        for k, v in vars(mod).items():
            if k.startswith('_rt_') and isinstance(v, bool):
                d[k] = v
        if d:
            out[name] = d
    return out


def _rt_restore(model, rt):
    mods = dict(model.named_modules())
    for name, d in rt.items():
        mod = mods.get(name)
        if mod is None:
            continue
        if '_rt' in d and hasattr(mod, '_rt'):
            mod._rt.update(d['_rt'])
        for k, v in d.items():
            if k != '_rt' and hasattr(mod, k):
                setattr(mod, k, v)


def _ce(criterion, logits, tgt):
    """非连续切片（Sleep 的 batch[:, 1:] 在 DML/CPU 上均可能非 contiguous）安全展平。"""
    return criterion(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))


def _clear_grad(optimizer, controller):
    optimizer.zero_grad(set_to_none=True)
    controller.raw_lam.grad = None


def _build_dataloaders(config, device):
    """与 train.py 相同口径构建 train / held 集；held 优先用 val，否则取 train 末尾固定切片。"""
    d = config['data']
    test_split = d.get('test_split', 0.0)
    pack = bool(d.get('pack', False))
    if pack:
        dataset, val_dataset, vocab = load_packed_data(
            d['train_file'], vocab_size=d['vocab_size'],
            max_seq_length=d['max_seq_length'], test_split=test_split,
            seed=config['seed'], max_train_chunks=d.get('pack_max_train_chunks'),
            max_val_chunks=d.get('pack_max_val_chunks'),
            tokenizer_pretok=d.get('tokenizer_pretok', 1),
            vocab_train_only=bool(d.get('vocab_train_only', False)),
            drop_mojibake=bool(d.get('drop_mojibake', False)),
            newline_escape=bool(d.get('newline_escape', False)),
        )
    else:
        dataset, vocab = load_data(
            d['train_file'], vocab_size=d['vocab_size'],
            max_seq_length=d['max_seq_length'], tokenizer_pretok=d.get('tokenizer_pretok', 1),
            long_line_windows=bool(d.get('long_line_windows', False)),
            newline_escape=bool(d.get('newline_escape', False)),
        )
        val_dataset = None
        if test_split > 0:
            from models.data_utils import split_dataset
            dataset, val_dataset = split_dataset(dataset, train_ratio=1.0 - test_split,
                                                 seed=config['seed'])
    bs = int(config['training']['batch_size'])
    train_dl = create_dataloader(dataset, batch_size=bs, shuffle=False, num_workers=0)
    if val_dataset is not None:
        held_dl = create_dataloader(val_dataset, batch_size=bs, shuffle=False, num_workers=0)
        held_source = 'val'
    else:
        # 无 val 集时取训练集末尾固定 5% 作为 held（不涉及新外部数据）
        n_held = max(bs, len(dataset) // 20)
        from torch.utils.data import DataLoader, Subset
        held_ds = Subset(dataset, list(range(max(0, len(dataset) - n_held), len(dataset))))
        held_dl = DataLoader(held_ds, batch_size=bs, shuffle=False, num_workers=0)
        held_source = 'train_tail'
    return train_dl, held_dl, vocab, held_source


def _load_wake_checkpoint(model, optimizer, ckpt_path, device):
    ckpt = safe_torch_load(ckpt_path, map_location='cpu')
    sd = ckpt.get('model_state_dict', ckpt.get('model', ckpt))
    model.load_state_dict(sd)
    if ckpt.get('optimizer_state_dict') is not None:
        load_optimizer_state(optimizer, ckpt['optimizer_state_dict'], device)
    return ckpt


def _clamp(x, lo, hi):
    return min(max(float(x), lo), hi)


def _eval_loss_on_dataloader(model, dataloader, criterion, device, max_batches=None,
                             gate_stats=None):
    """eval 模式下的外部惩罚（逐有效 token 加权 CE，与 train.py validate 同口径）。

    gate_stats 可选：复用同一批前向顺便统计门开度均值（睡眠压力），零额外前向。
    """
    was_training = model.training
    rt_before = _rt_snapshot(model)
    model.eval()
    model.set_enhancements_active(True)  # 与 train.py validate 同口径
    # 免费提速：所有逐批/逐门标量全部在设备侧累加，末尾只做一次 .tolist() 同步。
    # 原实现每批 n_valid 一次 .item()，gate_stats 每个门再 2 次 .item()；
    # held=100 批 × 3 门时单轮可多出 700 次 DML→CPU 同步。
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    tok_sum = torch.zeros((), device=device, dtype=torch.float32)
    gate_sum_dev = torch.zeros((), device=device, dtype=torch.float64) if gate_stats is not None else None
    # 分母为 Σ(n_valid × 有效门数)，使 gate_sum/denom 为「跨门平均开度」∈[0,1]，
    # 与 models/inner_penalty.py:inner_R 的跨门平均口径一致（否则多门相加恒 >1，压力被钳死）
    gate_denom_dev = torch.zeros((), device=device, dtype=torch.float64) if gate_stats is not None else None
    pad_idx = getattr(criterion, 'ignore_index', None)
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if max_batches is not None and i >= max_batches:
                break
            inp = batch['input_ids'].to(device, non_blocking=True)
            tgt = batch['target_ids'].to(device, non_blocking=True)
            logits = model(inp)
            loss = _ce(criterion, logits, tgt)
            n_valid = (float(tgt.numel()) if pad_idx is None
                       else (tgt != pad_idx).sum().to(dtype=torch.float32, device=device))
            # 全忽略批 CE 为 NaN，设备侧屏蔽其贡献（等价于旧版 continue）
            # 注意：不用 torch.nan_to_num —— DML 无该算子会回退 CPU；torch.where 为 DML 原生算子
            safe_loss = torch.where(torch.isfinite(loss), loss.detach().float(), 0.0)
            loss_sum = loss_sum + torch.where(n_valid > 0, safe_loss * n_valid, 0.0)
            tok_sum = tok_sum + n_valid
            if gate_stats is not None:
                vals = getattr(model, '_gate_values', None) or {}
                for v in vals.values():
                    if v is None or v.numel() == 0:
                        continue
                    t = v.float().mean()
                    fin = torch.isfinite(t)
                    # 非有限门跳过（与原 isfinite 判定一致），全程无同步
                    gate_sum_dev = gate_sum_dev + torch.where(fin, t.double(), 0.0) * n_valid.double()
                    gate_denom_dev = gate_denom_dev + torch.where(fin, n_valid.double(), 0.0)
    model.train(was_training)
    _rt_restore(model, rt_before)
    scalars = [loss_sum, tok_sum]
    if gate_stats is not None:
        scalars += [gate_sum_dev, gate_denom_dev]
    out = torch.stack(scalars).tolist()  # 单次同步
    if gate_stats is not None:
        gate_stats['gate_sum'] += out[2]
        gate_stats['tok'] += out[3]
    return out[0] / max(1, int(out[1]))


# 拟人化睡眠分期：浅睡（过渡）→ 深睡（海马重放巩固）→ REM（联想整合）
# 不增加总步数/生成次数，仅改变每期消费的内部语料配比，时间预算恒定。
STAGE_PROFILES = {
    'light': {'replay_delta': +0.25, 'self_wake_frac': 0.80},
    'deep':  {'replay_delta': +0.30, 'self_wake_frac': 0.60},
    'rem':   {'replay_delta': -0.20, 'self_wake_frac': 0.20},
}


def _split_sleep_stages(n_steps, reject_streak=0, pressure=0.5):
    """把总步数分为 (light, deep, rem)：压力高 → 深睡占比升高；睡不好 → 浅睡增多、REM 压缩。"""
    if n_steps < 3:
        return [('deep', max(0, n_steps))]
    p = _clamp(pressure, 0.0, 1.0)
    stress = min(reject_streak, 3)
    light = max(1, int(round(n_steps * (0.10 + 0.05 * stress + 0.10 * (1.0 - p)))))
    rem = max(1, int(round(n_steps * max(0.10, 0.30 - 0.05 * stress - 0.08 * p))))
    light = min(light, n_steps - rem - 1)
    deep = n_steps - light - rem
    return [('light', light), ('deep', deep), ('rem', rem)]


def _split_ultradian_cycles(n_steps, reject_streak=0, pressure=0.5):
    """人类式一夜多周期睡眠：前半夜深睡占优、后半夜 REM 延长（预算 <12 退化为单周期）。

    与 _split_sleep_stages 的总步数完全一致，只重排分期先后与配比，不增加任何算力。
    """
    if n_steps < 12:
        return _split_sleep_stages(n_steps, reject_streak, pressure)
    n1 = max(6, int(round(n_steps * 0.55)))
    n2 = n_steps - n1
    p = _clamp(pressure, 0.0, 1.0)
    first = _split_sleep_stages(n1, reject_streak, _clamp(p + 0.15, 0.0, 1.0))
    second = _split_sleep_stages(n2, max(0, reject_streak - 1), _clamp(p - 0.15, 0.0, 1.0))
    return first + second


def _sleep_pressure(gate_mean, debt, reject_streak=0, interval=1, threshold=0.0):
    """拟人化睡眠压力∈[0,1] 与「是否入睡」判据。

    gate_mean 来自清醒态门开度（复用 base_held 的前向，零额外算力）；
    debt 为清醒累积轮数（睡后释放，没睡好则残留）；reject_streak 为睡眠欠债。
    threshold<=0 时按昼夜节律（debt>=interval）入睡；threshold>0 时压力达标可提前入睡。
    """
    debt_norm = _clamp(debt / max(1, interval), 0.0, 1.0)
    stress = _clamp(0.15 * min(reject_streak, 3), 0.0, 0.45)
    pressure = _clamp(0.60 * _clamp(gate_mean, 0.0, 1.0) + 0.30 * debt_norm + stress, 0.0, 1.0)
    should_sleep = (debt >= interval) or (threshold > 0.0 and pressure >= threshold)
    return pressure, should_sleep


def _stage_batch_plan(bs, stage, base_replay_frac, avail):
    """按分期配比把一个 batch 拆成 (replay, wake_self, rand_self) 三条；严格不超各池容量。"""
    prof = STAGE_PROFILES[stage]
    r = min(avail['replay'], int(round(bs * _clamp(base_replay_frac + prof['replay_delta'], 0.0, 0.9))))
    rem = bs - r
    w = min(avail['wake_self'], int(round(rem * prof['self_wake_frac'])))
    d = min(avail['rand_self'], rem - w)
    left = rem - w - d
    add_w = min(left, avail['wake_self'] - w)
    w += add_w
    left -= add_w
    add_d = min(left, avail['rand_self'] - d)
    d += add_d
    left -= add_d
    r = min(avail['replay'], r + left)
    return r, w, d


def _collect_wake_chunks(anchor_dl, max_batches, pad_idx):
    """从已有 wake 数据收集干净真实 chunk（供前缀种子与回放，绝不涉及新外部数据）。"""
    chunks = []
    for i, batch in enumerate(anchor_dl):
        if i >= max_batches:
            break
        inp = batch['input_ids']
        for row in inp:
            ids = []
            for t in row.tolist():
                ti = int(t)
                if ti == pad_idx:
                    break
                ids.append(ti)
            if len(ids) >= 8:
                chunks.append(ids)
    return chunks


def _seq_quality(seq):
    """返回 (distinct_ratio, repeat_4gram_rate)：低 distinct / 高 4-gram 重复 = 复读塌缩。"""
    n = len(seq)
    distinct = len(set(int(t) for t in seq))
    ratio = distinct / max(1, n)
    grams = [tuple(int(t) for t in seq[i:i + 4]) for i in range(max(0, n - 3))]
    rep4 = 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)
    return ratio, rep4


def _filter_self_seqs(seqs, min_distinct_ratio=0.05, max_repeat_4gram=0.5,
                      origins=None, return_origins=False):
    """滤掉复读/塌缩段；全部不合格时保留重复率最低的一段，避免自生成语料为空。

    origins/return_origins 可选：同步返回保留序列的来源标签（wake/random），
    供睡眠分期按性质配比，无需二次生成。
    """
    if not seqs:
        stats = {'filtered': 0, 'distinct_ratio': 0.0, 'repeat_4gram': 0.0}
        return (([], stats, []) if return_origins else ([], stats))
    scored = [(_seq_quality(s), s) for s in seqs]
    keep_idx = [i for i, ((ratio, rep4), s) in enumerate(scored)
                if ratio >= min_distinct_ratio and rep4 <= max_repeat_4gram]
    if not keep_idx:
        best_i = min(range(len(scored)), key=lambda i: (scored[i][0][1], -scored[i][0][0]))
        keep_idx = [best_i]
    kept = [seqs[i] for i in keep_idx]
    ratios = [_seq_quality(s)[0] for s in kept]
    reps = [_seq_quality(s)[1] for s in kept]
    stats = {
        'filtered': len(seqs) - len(kept),
        'distinct_ratio': sum(ratios) / len(ratios),
        'repeat_4gram': sum(reps) / len(reps),
    }
    if return_origins:
        kept_origins = ([origins[i] for i in keep_idx] if origins is not None
                        else ['random'] * len(keep_idx))
        return kept, stats, kept_origins
    return kept, stats


def _self_generate_corpus(model, device, seq_len, n_seqs, temperature, top_k,
                          repetition_penalty, seed, cycle, vocab_size,
                          wake_prefixes=None, wake_seed_frac=0.0, return_origins=False):
    """纯自生成：wake 真实前缀锚定 + 确定性伪随机首 token 探索，不读任何新外部语料。

    return_origins=True 时返回 (seqs, origins)，origins ∈ {'wake', 'random'}，
    供睡眠分期（浅睡/深睡偏 wake，REM 偏 random）按性质配比，无需重复生成。
    """
    was_training = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed + 10007 * cycle)
    seqs, origins = [], []
    hi = max(2, min(int(vocab_size), int(model.vocab_size)))
    n_wake = int(round(n_seqs * wake_seed_frac)) if wake_prefixes else 0
    for i in range(n_seqs):
        seed_ids = None
        if i < n_wake:
            pref = wake_prefixes[i % len(wake_prefixes)]
            cand = list(pref)
            if len(cand) >= 2 and all(0 < int(t) < hi for t in cand):
                seed_ids = cand
        used_wake = seed_ids is not None
        if not used_wake:
            first = int(torch.randint(1, hi, (1,), generator=g).item())
            seed_ids = [BOS_IDX, first]
        out = model.generate(seed_ids, max_length=seq_len, temperature=temperature,
                             top_k=top_k, repetition_penalty=repetition_penalty,
                             device=str(device), min_length=3)
        cont = out[len(seed_ids):]
        if len(cont) >= 8:
            seqs.append(cont)
            origins.append('wake' if used_wake else 'random')
    model.train(was_training)  # 恢复调用方训练状态，避免后续 Sleep 步停在 eval
    return (seqs, origins) if return_origins else seqs


def _pack_self_seqs(seqs, seq_len, pad_idx=BOS_IDX):
    """把自生成序列打包成 (seq_len+1,) 的块，供 next-token 自训；不足处用 pad_idx 填充。"""
    flat = []
    for s in seqs:
        flat.extend(s)
    if not flat:
        return None
    need = seq_len + 1
    n_full = len(flat) // need
    chunks = [torch.tensor(flat[i * need:(i + 1) * need], dtype=torch.long)
              for i in range(n_full)]
    if not chunks:
        chunks = [torch.tensor(flat[:need] + [pad_idx] * max(0, need - len(flat)),
                               dtype=torch.long)]
    return torch.stack(chunks)


# 睡眠分期注意力焦距（软窗口抖动倍率）：浅睡收拢、深睡稳定、REM 发散促进联想
ATTENTION_FOCUS = {'light': 0.5, 'deep': 0.0, 'rem': 1.5}


def _base_attention_jitter(model):
    for mod in model.modules():
        if hasattr(mod, 'soft_window_jitter'):
            return float(mod.soft_window_jitter)
    return 0.0


def _set_stage_attention(model, stage, base_jitter):
    """按分期调节软窗口抖动；stage=None 表示清醒基线（原样恢复）。

    transformer.py 要求 soft_window_jitter ∈ [0, 1)，故上界钳到 0.95，
    避免高基线 jitter×REM 倍率越界导致窗口乘子为负。
    """
    scale = ATTENTION_FOCUS.get(stage, 1.0)
    val = _clamp(float(base_jitter) * scale, 0.0, 0.95)
    for mod in model.modules():
        if hasattr(mod, 'soft_window_jitter'):
            mod.soft_window_jitter = val


def _wake_refresh_steps(model, optimizer, anchor_dl, criterion, device, steps,
                        lr, clip, foreach_norm, controller):
    """两轮睡眠之间按人类作息插入少量清醒外训（真实 wake 数据，不读新外部数据）。"""
    if steps <= 0:
        return 0
    for pg in optimizer.param_groups:
        pg['lr'] = lr
    model.train()
    model.set_enhancements_active(True)
    data_iter = iter(anchor_dl)
    done = 0
    for _ in range(steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(anchor_dl)
            batch = next(data_iter)
        inp = batch['input_ids'].to(device, non_blocking=True)
        tgt = batch['target_ids'].to(device, non_blocking=True)
        _clear_grad(optimizer, controller)
        logits = model(inp)
        loss = _ce(criterion, logits, tgt)
        loss.backward()
        total_norm = clip_grad_norm_dml(model.parameters(), max_norm=clip,
                                        foreach_norm=foreach_norm)
        # 免费提速：loss 与梯度总范数的有限性合并为单次 .item() 同步
        # （原为两次独立 DML→CPU 同步，合取语义等价；非有限时先清梯度、不 step）
        fin_checks = [torch.isfinite(loss)]
        if total_norm is not None:
            fin_checks.append(torch.isfinite(total_norm))
        if not bool(torch.stack(fin_checks).all().item()):
            _clear_grad(optimizer, controller)
            continue
        optimizer.step()
        done += 1
    _clear_grad(optimizer, controller)
    return done


def _take_wrap(chunks, order, pos, k):
    """从 chunks 按打乱后的 order 环形取 k 条；单条切片 + stack，兼容 DML。"""
    n = len(order)
    return torch.stack([chunks[order[(pos + j) % n]] for j in range(k)], dim=0)


def _snapshot(model, optimizer, controller):
    return {
        'model': state_dict_cpu(model, copy=True),
        'optimizer': _deep_cpu_state(optimizer.state_dict()),
        'controller': controller.snapshot(),
        'training': model.training,
        'rt': _rt_snapshot(model),
        'rng': _rng_snapshot(),
    }


def _restore(snap, model, optimizer, controller, device):
    with torch.no_grad():
        model.load_state_dict(snap['model'])
    load_optimizer_state(optimizer, snap['optimizer'], device)
    controller.restore(snap['controller'])
    model.train(snap['training'])
    _rt_restore(model, snap['rt'])
    _rng_restore(snap['rng'])


def run_stages(args):
    config = load_config(args.config)
    # Sleep 阶段的损失只用 λ_int·R，不叠加 train.py 的固定 gate_cost_lambda·gate_cost_loss；
    # 该配置键保留为 Wake 阶段的历史值，此处仅提示、不重复计价（陷阱 #3）。
    _gcl = float(config['training'].get('gate_cost_lambda', 0.0))
    if _gcl > 0:
        print(f'[Stages] 注意：Wake 配置 gate_cost_lambda={_gcl} 在 Sleep 不叠加，'
              f'由 λ_int·R 单独承担内惩罚')
    ip_cfg = InnerPenaltyConfig.from_dict(config['training'].get('inner_penalty'))
    assert ip_cfg.enabled, 'training.inner_penalty.enabled 必须为 true'
    seed = args.seed if args.seed is not None else config['seed']
    set_seed(seed)
    device = get_device(config.get('device', 'auto'))
    apply_cpu_threads(config['training'].get('cpu_threads'))
    print(f'[Stages] device={device}, inner_penalty={ip_cfg}')

    # 全部新增参数用 getattr 读取，保持旧调用方/单测的 Namespace 兼容
    wake_seed_frac = float(getattr(args, 'wake_seed_frac', 0.5))
    wake_prefix_len = int(getattr(args, 'wake_prefix_len', 32))
    replay_frac = float(getattr(args, 'replay_frac', 0.3))
    min_distinct_ratio = float(getattr(args, 'min_distinct_ratio', 0.05))
    max_repeat_4gram = float(getattr(args, 'max_repeat_4gram', 0.5))
    patience = int(getattr(args, 'patience', 2))
    anchor_patience = int(getattr(args, 'anchor_patience', 3))
    anchor_tol = float(getattr(args, 'anchor_tol', 0.02))
    adapt = bool(getattr(args, 'sleep_adapt', True))
    humanized = bool(getattr(args, 'humanized_sleep', True))
    sleep_interval = int(getattr(args, 'sleep_interval', 1))
    sleep_drive_threshold = float(getattr(args, 'sleep_drive_threshold', 0.0))
    wake_refresh_frac = float(getattr(args, 'wake_refresh_frac', 0.25))
    foreach_norm = bool(config['training'].get('use_foreach_norm_clip', False))

    train_dl, held_dl, vocab, held_source = _build_dataloaders(config, device)
    print(f'[Stages] vocab={len(vocab)}, held_source={held_source}, held_batches={len(held_dl)}')

    # 与 train.py:715-722 同口径：trim_vocab_to_actual 时按分词器实际词表构造模型，否则
    # Wake checkpoint 的 embedding (11910) 与 config 声明的 12000 会 size mismatch。
    if config['model'].get('trim_vocab_to_actual', False):
        config['model']['vocab_size'] = len(vocab)
    model = build_model(config, device=device)
    # 与 train.py:858-871 同口径的 DML lerp 补丁（避免 AdamW 每步回退 CPU）
    opt_name = str(config['training'].get('optimizer', 'adamw')).lower()
    if device.type == 'privateuseone' and opt_name in ('adamw', 'adam'):
        def _dml_foreach_lerp(self_list, end_list, weight):
            torch._foreach_mul_(self_list, 1 - weight)
            torch._foreach_add_(self_list, [g * weight for g in end_list])
            return self_list
        torch._foreach_lerp_ = _dml_foreach_lerp
        def _dml_lerp(self, end, weight):
            return self.mul_(1 - weight).add_(end * weight)
        torch.Tensor.lerp_ = _dml_lerp
        print('[DML] 已 monkey-patch _foreach_lerp_ + lerp_（与 train.py 同口径）')
    _params = optimizer_param_groups(model, float(config['training'].get('weight_decay', 0.0)))
    lr = float(config['training'].get('learning_rate', 0.003))
    optimizer = torch.optim.AdamW(_params, lr=lr,
                                  weight_decay=float(config['training'].get('weight_decay', 0.0)))
    ckpt_path = args.checkpoint or find_latest_checkpoint(config['paths']['checkpoint_dir'])[1]
    assert ckpt_path and os.path.exists(ckpt_path), f'未找到 Wake checkpoint: {ckpt_path}'
    ckpt = _load_wake_checkpoint(model, optimizer, ckpt_path, device)
    print(f'[Stages] 已加载 Wake checkpoint: {ckpt_path}')

    # 在优化器构造之后创建控制器 —— 保证 raw_lam 绝不进入优化器
    controller = InnerPenaltyController(ip_cfg, device)
    # 跨运行睡眠记忆：若 Wake/续训 checkpoint 带 inner_penalty 状态，恢复 λ_int 与睡眠质量记忆
    # （普通 train.py 产出的 checkpoint 无此键，行为完全不变）
    _ip_state = ckpt.get('inner_penalty') if isinstance(ckpt, dict) else None
    if isinstance(_ip_state, dict) and 'raw_lam' in _ip_state:
        controller.load_state_dict(_ip_state)
        print(f'[Stages] 已恢复内惩罚/睡眠记忆: {controller.sleep_memory}')
    # 与 train.py:819 同口径（忽略 PAD，保证 held 外惩罚与 Wake 验证可比）
    criterion = torch.nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    seq_len = int(config['data']['max_seq_length'])
    clip = float(config['training'].get('gradient_clip', 1.0))
    anchor_dl = train_dl  # 只取前 anchor_batches 批，均为 wake 已有数据
    wake_chunks = _collect_wake_chunks(anchor_dl, max(ip_cfg.anchor_batches, 4), vocab.pad_idx)
    wake_prefixes = [c[:max(2, min(wake_prefix_len, seq_len // 2))] for c in wake_chunks] if wake_chunks else None
    replay_chunks = _pack_self_seqs(wake_chunks, seq_len, pad_idx=vocab.pad_idx)
    if replay_chunks is not None:
        replay_chunks = replay_chunks.to(device)
    print(f'[Stages] wake 锚定资源: {len(wake_chunks)} 段（前缀 {len(wake_prefixes or [])}, '
          f'回放块 {0 if replay_chunks is None else replay_chunks.size(0)}）')

    report = {
        'checkpoint': ckpt_path, 'held_source': held_source, 'config': ip_cfg.__dict__,
        'cycles': [], 'early_stop_reason': None, 'best_held': float('inf'), 'best_cycle': 0,
        'adaptation': {'wake_seed_frac': wake_seed_frac, 'replay_frac': replay_frac,
                       'min_distinct_ratio': min_distinct_ratio, 'max_repeat_4gram': max_repeat_4gram,
                       'patience': patience, 'anchor_patience': anchor_patience,
                       'anchor_tol': anchor_tol, 'sleep_adapt': adapt,
                       'humanized_sleep': humanized, 'sleep_interval': sleep_interval,
                       'sleep_drive_threshold': sleep_drive_threshold,
                       'wake_refresh_frac': wake_refresh_frac,
                       'use_foreach_norm_clip': foreach_norm},
    }
    os.makedirs(args.out_dir, exist_ok=True)

    base_sleep_lr = float(args.sleep_lr)
    base_sleep_steps = int(args.sleep_steps)
    cur_lr = base_sleep_lr
    cur_steps = base_sleep_steps
    reject_streak = 0
    debt = 0.0  # 清醒累积：每轮 +1，睡好释放、没睡好残留
    step_rng = torch.Generator().manual_seed(seed + 991)

    for cycle in range(1, args.cycles + 1):
        t_cycle = time.monotonic()
        # 睡眠压力复用 base_held 同一批前向统计门开度，零额外前向（人类：白天越亢奋越需要睡眠巩固）
        gate_stats = {'gate_sum': 0.0, 'tok': 0} if humanized else None
        base_held = _eval_loss_on_dataloader(model, held_dl, criterion, device,
                                             gate_stats=gate_stats)
        gate_mean = gate_stats['gate_sum'] / max(1, gate_stats['tok']) if gate_stats else 0.5
        snap = _snapshot(model, optimizer, controller)
        controller.reset_cycle(base_held)
        planned_steps, planned_lr = cur_steps, cur_lr
        debt += 1.0
        if humanized:
            pressure, do_sleep = _sleep_pressure(gate_mean, debt, reject_streak,
                                                 sleep_interval, sleep_drive_threshold)
            if do_sleep:
                # 清醒刷新与自训共用同一预算，总步数恒 <= planned_steps（不增加算力）
                refresh_steps = min(planned_steps, int(round(
                    planned_steps * wake_refresh_frac * (1.0 - 0.5 * pressure))))
                sleep_budget = max(0, planned_steps - refresh_steps)
            else:
                # 压力不足不入睡：仅少量清醒刷新，省下全部自生成 + 自训算力
                refresh_steps = min(planned_steps, max(1, int(round(
                    planned_steps * wake_refresh_frac * (1.0 - pressure)))))
                sleep_budget = 0
        else:
            pressure, do_sleep, refresh_steps, sleep_budget = 0.5, True, 0, planned_steps
        base_jitter = _base_attention_jitter(model)
        _set_stage_attention(model, None, base_jitter)
        print(f'[Cycle {cycle}] Wake/held L_ext = {base_held:.4f}, λ_int = {controller.lambda_value():.4f}, '
              f'sleep_lr={cur_lr:.2e}, sleep_steps={cur_steps}, pressure={pressure:.3f}, '
              f'sleep={do_sleep}（自训 {sleep_budget} / 清醒刷新 {refresh_steps}）')

        # ---- 清醒刷新：两轮睡眠间（或跳过睡眠时）用真实 wake 数据维持清醒态 ----
        refresh_done = 0
        if refresh_steps > 0:
            refresh_done = _wake_refresh_steps(
                model, optimizer, anchor_dl, criterion, device, refresh_steps,
                lr=cur_lr, clip=clip, foreach_norm=foreach_norm, controller=controller)
            print(f'[Cycle {cycle}] 清醒刷新 {refresh_done}/{refresh_steps} 步')

        sleep_loss_sum = 0.0
        sleep_loss_dev = torch.zeros((), device=device, dtype=torch.float32)
        sleep_steps = 0
        skipped = 0
        inner_early = False
        replay_ratio = 0.0
        distinct = 0
        qstats = {'filtered': 0, 'distinct_ratio': 0.0, 'repeat_4gram': 0.0}
        stage_plan = []
        stage_counts = {}
        if do_sleep and sleep_budget > 0:
            # ---- Sleep：自生成（质量筛选）+ 分期自训（wake 回放）+ 自调 λ_int ----
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr  # 睡眠自训用更小 LR，避免破坏 Wake 权重
            model.train()
            model.set_enhancements_active(True)
            _clear_grad(optimizer, controller)  # 陷阱 #2：阶段切换前清梯度（含 λ_int）
            raw_seqs, raw_origins = _self_generate_corpus(
                model, device, seq_len=min(seq_len, args.sleep_gen_tokens),
                n_seqs=args.sleep_seqs, temperature=args.temperature, top_k=args.top_k,
                repetition_penalty=args.repetition_penalty, seed=seed, cycle=cycle,
                vocab_size=len(vocab), wake_prefixes=wake_prefixes,
                wake_seed_frac=wake_seed_frac, return_origins=True)
            seqs, qstats, seq_origins = _filter_self_seqs(
                raw_seqs, min_distinct_ratio, max_repeat_4gram,
                origins=raw_origins, return_origins=True)
            model.train()  # 自生成后显式回到 train 模式
            self_chunks = _pack_self_seqs(seqs, seq_len, pad_idx=vocab.pad_idx)
            assert self_chunks is not None, 'Sleep 自生成语料为空'
            wake_self_chunks = _pack_self_seqs(
                [s for s, o in zip(seqs, seq_origins) if o == 'wake'],
                seq_len, pad_idx=vocab.pad_idx)
            rand_self_chunks = _pack_self_seqs(
                [s for s, o in zip(seqs, seq_origins) if o == 'random'],
                seq_len, pad_idx=vocab.pad_idx)
            # 分期实际消费的两条自生成池必须与 replay_chunks 同设备，否则 DML/CUDA 上
            # torch.cat 跨设备报错；self_chunks 仅作非空断言，不再搬设备（省一次全量 H2D 拷贝）。
            if wake_self_chunks is not None:
                wake_self_chunks = wake_self_chunks.to(device)
            if rand_self_chunks is not None:
                rand_self_chunks = rand_self_chunks.to(device)
            distinct = len(set(int(t) for s in seqs for t in s))
            print(f'[Cycle {cycle}] Sleep 自生成 {len(seqs)} 段（滤 {qstats["filtered"]}）/ '
                  f'distinct_tokens={distinct}, distinct_ratio={qstats["distinct_ratio"]:.3f}, '
                  f'repeat4={qstats["repeat_4gram"]:.3f}')

            def _shuffled(t):
                return (torch.randperm(t.size(0), generator=step_rng).tolist()
                        if t is not None and t.size(0) > 0 else [])

            wake_order = _shuffled(wake_self_chunks)
            rand_order = _shuffled(rand_self_chunks)
            replay_order = _shuffled(replay_chunks)
            avail = {'replay': len(replay_order), 'wake_self': len(wake_order),
                     'rand_self': len(rand_order)}
            bs = int(args.sleep_batch_size)
            stage_plan = (_split_ultradian_cycles(sleep_budget, reject_streak, pressure)
                          if humanized else [('deep', sleep_budget)])
            stage_i = stage_pos = 0
            wake_pos = rand_pos = replay_pos = 0
            anchor_bad_streak = 0
            replay_taken = batch_taken = 0
            for step in range(sleep_budget):
                while stage_i + 1 < len(stage_plan) and stage_pos >= stage_plan[stage_i][1]:
                    stage_i += 1
                    stage_pos = 0
                stage = stage_plan[stage_i][0]
                stage_counts[stage] = stage_counts.get(stage, 0) + 1
                _set_stage_attention(model, stage if humanized else None, base_jitter)
                r_take, w_take, d_take = _stage_batch_plan(bs, stage, replay_frac, avail)
                parts = []
                if r_take > 0:
                    parts.append(_take_wrap(replay_chunks, replay_order, replay_pos, r_take))
                    replay_pos += r_take
                if w_take > 0:
                    parts.append(_take_wrap(wake_self_chunks, wake_order, wake_pos, w_take))
                    wake_pos += w_take
                if d_take > 0:
                    parts.append(_take_wrap(rand_self_chunks, rand_order, rand_pos, d_take))
                    rand_pos += d_take
                assert parts, 'Sleep 分期批次为空'
                batch = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
                stage_pos += 1
                replay_taken += r_take
                batch_taken += r_take + w_take + d_take
                inp, tgt = batch[:, :-1], batch[:, 1:]
                logits = model(inp)
                loss_ext = _ce(criterion, logits, tgt)
                terms = controller.penalty_terms(model)
                loss_int = terms[0] + terms[1] if terms is not None else logits.new_zeros(())
                total = loss_ext + loss_int
                if ip_cfg.nan_guard and not bool(torch.isfinite(total).all().item()):
                    _clear_grad(optimizer, controller)
                    skipped += 1
                    continue
                total.backward()
                # 免费提速：梯度有限性由 clip_grad_norm_dml 的设备侧总范数一次归约判定，
                # 替代原先逐参数 97 次 .item() DML 同步；非有限时 scale=1 且随后丢弃梯度。
                total_norm = clip_grad_norm_dml(model.parameters(), max_norm=clip,
                                                foreach_norm=foreach_norm)
                if ip_cfg.nan_guard:
                    # 免费提速：λ_int 梯度与总范数的有限性合并为单次 .item() 同步
                    # （原为两次独立 DML→CPU 同步，合取语义与数值完全等价）
                    fin_checks = []
                    if total_norm is not None:
                        fin_checks.append(torch.isfinite(total_norm))
                    if controller.raw_lam.grad is not None:
                        fin_checks.append(torch.isfinite(controller.raw_lam.grad).all())
                    all_finite = (not fin_checks) or bool(torch.stack(fin_checks).all().item())
                    if not all_finite:
                        _clear_grad(optimizer, controller)
                        skipped += 1
                        continue
                optimizer.step()
                _clear_grad(optimizer, controller)
                # 免费提速：设备侧累加自训损失，仅打印/报告时同步（原每步一次 .item()）
                sleep_loss_dev = sleep_loss_dev + loss_ext.detach().float()
                sleep_steps += 1

                if (step + 1) % ip_cfg.signal_every == 0:
                    anchor = _eval_loss_on_dataloader(model, anchor_dl, criterion, device,
                                                      max_batches=ip_cfg.anchor_batches)
                    new_lam = controller.update_from_signal(anchor, baseline=base_held)
                    print(f'  [Sleep/{stage}] step {step + 1}/{sleep_budget} L_ext_self='
                          f'{sleep_loss_dev.item() / max(1, sleep_steps):.4f} anchor={anchor:.4f} '
                          f'λ_int={new_lam:.4f}')
                    if anchor > base_held + anchor_tol:
                        anchor_bad_streak += 1
                    else:
                        anchor_bad_streak = 0
                    if anchor_patience > 0 and anchor_bad_streak >= anchor_patience:
                        inner_early = True
                        print(f'  [Sleep] 锚点连续 {anchor_bad_streak} 次恶化（>{base_held + anchor_tol:.4f}），'
                              f'提前结束本轮自训')
                        break
            replay_ratio = replay_taken / max(1, batch_taken)
            sleep_loss_sum = float(sleep_loss_dev.item())
            _set_stage_attention(model, None, base_jitter)  # 睡前恢复清醒注意力基线

        # ---- Consolidation：held 外惩罚 + 多样性守卫 ----
        new_held = _eval_loss_on_dataloader(model, held_dl, criterion, device)
        reject_reason = None
        if new_held > base_held + args.tolerance:
            reject_reason = f'held {base_held:.4f} -> {new_held:.4f} 超容差 {args.tolerance}'
        elif qstats['distinct_ratio'] < min_distinct_ratio:
            reject_reason = (f'自生成多样性塌缩 distinct_ratio={qstats["distinct_ratio"]:.3f} '
                             f'< {min_distinct_ratio}')
        accepted = reject_reason is None
        if not accepted:
            _restore(snap, model, optimizer, controller, device)
            effective_held = base_held  # 逐位回滚后真实 held 等于本轮起点
            reject_streak += 1
            print(f'[Cycle {cycle}] Consolidation REJECT: {reject_reason}（已逐位回滚）')
            if adapt:
                cur_lr = max(base_sleep_lr * 0.05, cur_lr * 0.5)
                cur_steps = max(1, int(cur_steps * 0.7))
        else:
            effective_held = new_held
            reject_streak = 0
            print(f'[Cycle {cycle}] Consolidation ACCEPT: held {base_held:.4f} -> {new_held:.4f}')
            if adapt:
                cur_lr = min(base_sleep_lr, cur_lr * 1.2)
                cur_steps = min(base_sleep_steps, max(cur_steps, int(cur_steps * 1.15)))
        # 睡眠记忆在回滚之后写入且不被 _restore 清零（跨轮保留「睡得好不好」）
        controller.record_cycle(accepted, sleep_steps, effective_held - base_held)
        if do_sleep:
            debt = 0.0 if accepted else min(debt, 0.5)  # 没睡好则残留困意，下轮更易入睡

        if effective_held < report['best_held']:
            report['best_held'] = effective_held
            report['best_cycle'] = cycle
        report['cycles'].append({
            'cycle': cycle, 'base_held': base_held, 'new_held': new_held,
            'effective_held': effective_held, 'accepted': accepted,
            'reject_reason': reject_reason, 'inner_early_stop': inner_early,
            'sleep_steps': sleep_steps, 'sleep_steps_planned': planned_steps, 'skipped': skipped,
            'sleep_budget': sleep_budget, 'wake_refresh_steps': refresh_done,
            'did_sleep': do_sleep, 'sleep_pressure': pressure, 'gate_mean': gate_mean,
            'sleep_stages': stage_counts, 'stage_plan': stage_plan,
            'sleep_loss_ext': sleep_loss_sum / max(1, sleep_steps),
            'sleep_lr': planned_lr, 'replay_ratio': replay_ratio,
            'distinct_tokens': distinct, 'distinct_ratio': qstats['distinct_ratio'],
            'repeat_4gram': qstats['repeat_4gram'], 'filtered_seqs': qstats['filtered'],
            'lambda_int': controller.lambda_value(), 'last_signal': controller.last_signal,
            'sleep_memory': dict(controller.sleep_memory),
            'elapsed_sec': round(time.monotonic() - t_cycle, 2),
        })
        if patience > 0 and reject_streak >= patience:
            report['early_stop_reason'] = f'连续 {reject_streak} 轮 Consolidation REJECT'
            print(f'[Stages] 早停：{report["early_stop_reason"]}')
            break

    # 保存最终模型（与标准 checkpoint 字段兼容，可直接作为下一轮 Wake 续训）+ 内惩罚状态
    final_ckpt = os.path.join(args.out_dir, 'final_model.pt')
    if not report['cycles']:
        report['best_held'] = float('inf')
    torch.save({
        'epoch': len(report['cycles']),
        'model_state_dict': state_dict_cpu(model, copy=True),
        'optimizer_state_dict': _deep_cpu_state(optimizer.state_dict()),
        'best_loss': report['best_held'],
        'vocab_size': len(vocab),
        'config': config,
        'inner_penalty': controller.state_dict(),
        'stages_report': report,
    }, final_ckpt)
    with open(os.path.join(args.out_dir, 'stages_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'[Stages] 完成，最终模型: {final_ckpt}（best_held={report["best_held"]:.4f}, '
          f'best_cycle={report["best_cycle"]}）')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--cycles', type=int, default=2)
    p.add_argument('--sleep-steps', type=int, default=40)
    p.add_argument('--sleep-seqs', type=int, default=12)
    p.add_argument('--sleep-gen-tokens', type=int, default=128)
    p.add_argument('--sleep-batch-size', type=int, default=6)
    p.add_argument('--sleep-lr', type=float, default=1e-4)
    p.add_argument('--temperature', type=float, default=0.9)
    p.add_argument('--top-k', type=int, default=40)
    p.add_argument('--repetition-penalty', type=float, default=1.5)
    p.add_argument('--tolerance', type=float, default=0.0)
    p.add_argument('--seed', type=int, default=None)
    # 12-23 睡眠增强（默认值保守且保持旧调用兼容）
    p.add_argument('--wake-seed-frac', type=float, default=0.5)
    p.add_argument('--wake-prefix-len', type=int, default=32)
    p.add_argument('--replay-frac', type=float, default=0.3)
    p.add_argument('--min-distinct-ratio', type=float, default=0.05)
    p.add_argument('--max-repeat-4gram', type=float, default=0.5)
    p.add_argument('--patience', type=int, default=2, help='连续 REJECT 多少轮后早停（0=关）')
    p.add_argument('--anchor-patience', type=int, default=3, help='锚点连续恶化几次后提前结束本轮（0=关）')
    p.add_argument('--anchor-tol', type=float, default=0.02)
    p.add_argument('--sleep-adapt', type=int, default=1, help='REJECT 后自适应缩小 sleep-lr/steps')
    # 12-23 拟人化睡眠节律（压力/频率/分期/清醒刷新/注意力焦距）
    p.add_argument('--humanized-sleep', type=int, default=1, help='拟人化睡眠节律（0=回退初版）')
    p.add_argument('--sleep-interval', type=int, default=1,
                   help='最长清醒轮数（>=2 时出现跳过睡眠的清醒轮）')
    p.add_argument('--sleep-drive-threshold', type=float, default=0.0,
                   help='睡眠压力阈值（>0 且 interval>1 时压力达标可提前入睡）')
    p.add_argument('--wake-refresh-frac', type=float, default=0.25,
                   help='单轮预算中清醒刷新占比上限（与自训共用预算，不增加算力）')
    run_stages(p.parse_args())


if __name__ == '__main__':
    main()
