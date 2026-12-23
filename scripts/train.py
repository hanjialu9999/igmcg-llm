import os
import sys
import shutil
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.amp import autocast as torch_autocast, GradScaler
import yaml
import argparse
from pathlib import Path
from datetime import datetime
import json
import random
import time
import numpy as np

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.transformer import TransformerModel
from models.data_utils import load_data, load_packed_data, create_dataloader, split_dataset, LaneBatchSampler
from torch.utils.data import DataLoader
from models.config_loader import build_model, load_config
from models.device import get_device, apply_cpu_threads
from models.utils import (save_checkpoint, cleanup_old_checkpoints,
                              backup_existing_checkpoints, save_final_model, cli_guard,
                              _cpu_offload, state_dict_cpu, optimizer_param_groups, load_optimizer_state)

def find_latest_checkpoint(checkpoint_dir: str):
    """在 checkpoint_dir 中找最新的 model_epoch_*.pt，返回 (epoch, path) 或 (0, None)。"""
    import glob as _glob
    pattern = os.path.join(checkpoint_dir, 'model_epoch_*.pt')
    files = _glob.glob(pattern)
    if not files:
        return 0, None
    # 按 epoch 编号排序取最大
    def _epoch_num(fp):
        try:
            return int(os.path.basename(fp).replace('model_epoch_', '').replace('.pt', ''))
        except ValueError:
            return 0
    files.sort(key=_epoch_num)
    latest = files[-1]
    return _epoch_num(latest), latest


def find_step_checkpoint(checkpoint_dir: str):
    """找最新的 step 级 checkpoint（checkpoint_step*_pct.pt），返回 path 或 None。

    step checkpoint 用于全量训练中断续训：在 25%/50%/80% 进度时保存，
    比 epoch checkpoint 粒度更细，恢复时从对应 batch 续训而非整个 epoch 重来。
    """
    import glob as _glob
    pattern = os.path.join(checkpoint_dir, 'checkpoint_step*pct.pt')
    files = _glob.glob(pattern)
    if not files:
        return None
    # 按修改时间取最新
    files.sort(key=lambda f: os.path.getmtime(f))
    return files[-1]


class AverageMeter:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_lr(eff_step, total_eff, warmup_target, base_lr, eta_min, lr_schedule, wsd_decay_frac):
    """计算第 eff_step 个有效优化步的学习率（统一处理预热与各调度）。

    - warmup: 前 warmup_target 步线性升温到 base_lr
    - cosine: 之后按余弦衰减到 eta_min
    - constant (WSO): 之后保持 base_lr 不变（ICLR2026：利于后续微调的平缓极小值）
    - wsd: 之后保持 base_lr，最后 wsd_decay_frac 比例步内余弦衰减到 eta_min
    """
    if warmup_target > 0 and eff_step <= warmup_target:
        return base_lr * (eff_step / max(1, warmup_target))

    # R38: clamp progress ≤ 1.0——eff_step 超 total_eff（resume 后数据规模变化）时，
    # cosine/wsd 的 cos(π·progress) 周期回升，LR 从 eta_min 重新爬升（静默 bug）。
    progress = min(1.0, (eff_step - warmup_target) / max(1, total_eff - warmup_target))
    if lr_schedule == 'constant':
        return base_lr
    if lr_schedule == 'cosine':
        return eta_min + 0.5 * (base_lr - eta_min) * (1 + math.cos(math.pi * progress))
    if lr_schedule == 'wsd':
        decay_start = 1.0 - wsd_decay_frac
        if progress >= decay_start:
            p = (progress - decay_start) / max(1e-6, wsd_decay_frac)
            return eta_min + 0.5 * (base_lr - eta_min) * (1 + math.cos(math.pi * p))
        return base_lr
    return base_lr


def clip_grad_norm_dml(params, max_norm, foreach_norm=False):
    """GPU 侧梯度裁剪（R38）：全程在设备上计算，无 .item() CPU 同步。

    torch.nn.utils.clip_grad_norm_ 内部 total_norm.item() 每优化步同步一次
    （DML 上 ~0.5-2ms/步）。本实现数学等价：
      scale = min(max_norm / (total_norm + 1e-6), 1)，梯度 *= scale
    与 clip_grad_norm_ 默认 (eps=1e-6, error_if_nonfinite=False) 语义一致：
    非有限 total_norm 时 clip_coef 为 NaN，NaN<1.0 为 False → where 取 1.0 不缩放（同原版）。

    注：原实现在此写 `if clip_coef < 1.0`——bool(0-dim tensor) 触发隐式 .item()
    同步，恰好抵消本函数存在的意义；改用 torch.where 在设备侧选 scale，消除该同步。

    foreach_norm=True（config 开关 training.use_foreach_norm_clip，默认关）：
    总范数改用 torch._foreach_norm 一次算完 87 个梯度的 L2，再堆叠归约，
    省掉逐梯度 pow(2).sum() 的 Python 循环（87×3 次 dispatch → 4 次）。
    实测 7.15ms → 2.17ms（省 ~5ms/步）；fp32 累加顺序不同，范数相对差 ~2e-7。
    """
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return None
    if foreach_norm:
        total_norm = torch.stack(torch._foreach_norm(grads)).pow(2).sum().sqrt()
    else:
        total_sq = torch.zeros((), device=grads[0].device, dtype=grads[0].dtype)
        for g in grads:
            total_sq = total_sq + g.pow(2).sum()
        total_norm = total_sq.sqrt()
    clip_coef = max_norm / (total_norm + 1e-6)
    # clip_coef >= 1.0（含 NaN）→ scale=1.0 不缩放；<1.0 → 用 clip_coef 缩放
    scale = torch.where(clip_coef < 1.0, clip_coef, torch.ones_like(clip_coef))
    torch._foreach_mul_(grads, scale)
    return total_norm



# 进度条里各门的简称（gate_costs 登记名 → 显示键）；没登记的直接用登记名
_GATE_ABBR = {'controller': 'g', 'ctrl_update': 'u', 'layer_skip': 'ls', 'head': 'hd', 'vrc': 'vrc'}


def token_reward_ce_ab(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int,
                       w_correct: float, w_wrong: float) -> torch.Tensor:
    """按"答对/答错"两组权重加权的 CE（权重和归一）。

    w_correct=w_wrong=1 时逐位等于普通 CE；w_correct>1 相当于奖励已答对的 token，
    w_wrong>1 相当于加重答错的惩罚。两阶段课程（用户 2026-11-30：前期只奖励对的、
    后期改成 2 倍惩罚）在训练循环里按运行准确率切换这两组权重即可，函数本身无状态。
    """
    ce = F.cross_entropy(logits, targets, ignore_index=ignore_index, reduction='none')
    valid = targets != ignore_index
    correct = logits.argmax(dim=-1) == targets
    w = torch.where(correct, torch.full_like(ce, float(w_correct)),
                    torch.full_like(ce, float(w_wrong)))
    w = w * valid.to(ce.dtype)
    return (ce * w).sum() / w.sum().clamp_min(1.0)


def token_reward_ce(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int,
                    lam: float) -> torch.Tensor:
    """对称奖惩 CE：等价 token_reward_ce_ab(1−λ, 1+λ)。

    关键数学点：把 ±c **直接加到 loss 上**对梯度没有任何影响（常数平移导数为 0，
    只有 argmax 的对错指示参与，而它对 logits 几乎处处导数为 0）。要真正改变学习，
    奖惩必须**乘在梯度上**，即按"对/错"给每个 token 的 CE 加权；除以权重和是为了
    保持整体梯度尺度（否则早期几乎全错时等于把学习率放大 1+λ 倍）。
    """
    return token_reward_ce_ab(logits, targets, ignore_index, 1.0 - float(lam), 1.0 + float(lam))


def compute_token_loss(logits: torch.Tensor, targets: torch.Tensor, criterion, tr_cfg=None,
                       lam: float = 0.0, state=None):
    """按配置算主 CE：普通 / 对称奖励 λ / 两组权重（可带按准确率的两阶段切换）。

    tr_cfg: {'w_correct','w_wrong','switch_acc','switch_w_correct','switch_w_wrong'}
    state:  {'step','ema','switched'}，跨 batch 由调用方持有；只在 switch_acc>0 时更新。
    返回 (loss, 本步是否刚切换)。每 20 步测一次批内 argmax 准确率（一次 GPU→CPU 同步）。
    """
    tgt = targets.view(-1)
    if tr_cfg is not None:
        if tr_cfg.get('switch_acc', 0) > 0 and not state['switched']:
            state['step'] += 1
            # 至少攒 3 次采样（step 1/21/41）再允许切换：单批准确率抖动大，
            # p80 实测曾出现"第 0 步就切"（批内 41.6% vs held 38.1%），课程等于没跑。
            if state['step'] % 20 == 1 and state['step'] >= 41:
                with torch.no_grad():
                    valid = tgt != criterion.ignore_index
                    acc = float(((logits.argmax(dim=-1) == tgt).float() * valid).sum()
                                / valid.sum().clamp_min(1))
                state['ema'] = acc if state['ema'] is None else 0.9 * state['ema'] + 0.1 * acc
                if state['ema'] >= tr_cfg['switch_acc']:
                    state['switched'] = True
                    wc, ww = tr_cfg['switch_w_correct'], tr_cfg['switch_w_wrong']
                    return token_reward_ce_ab(logits, tgt, criterion.ignore_index, wc, ww), True
        wc, ww = ((tr_cfg['switch_w_correct'], tr_cfg['switch_w_wrong']) if state['switched']
                  else (tr_cfg['w_correct'], tr_cfg['w_wrong']))
        return token_reward_ce_ab(logits, tgt, criterion.ignore_index, wc, ww), False
    if lam > 0:
        return token_reward_ce(logits, tgt, criterion.ignore_index, lam), False
    return criterion(logits, tgt), False


def train_epoch(model, dataloader, optimizer, criterion, device, epoch,
                 warmup_steps=0, base_lr=0.0005, gradient_clip=1.0, scaler=None,
                 use_amp=True, autocast_dtype=torch.float32, grad_accum_steps=1,
                 lr_schedule='cosine', eta_min=0.0, wsd_decay_frac=0.1,
                 show_progress=True, amp_device=None, enhancement_off_prob=0.0,
                 enhancement_schedule=None, complexity_lambda=0.0,
                 complexity_budget=None,                  curriculum_anneal=None,
                 global_step=0, curriculum_total_steps=1,
                 igmcg_sel_prob=0.0, gate_cost_lambda=0.0,
                 skip_batches=0, checkpoint_dir=None, checkpoint_percents=(),
                 checkpoint_meta=None, initial_eff_step=0,
                 controller_active=True, use_foreach_norm_clip=False, lr_total_eff=None,
                 tbptt=False, nan_guard=False, gate_bypass_frac=0.0, gate_cost_ramp_frac=0.0,
                 diag_every=0, token_reward_lambda=0.0, token_reward_cfg=None):
    """Train one epoch with warmup, gradient accumulation and mixed precision.

    - warmup_steps: 预热步数。若 <1 则按"占 LR 调度总有效步数的比例"解释（如 0.1=前 10% 步预热）。
    - lr_total_eff: LR 调度的总有效步数（10-20：main 传 每 epoch 有效步 × epochs，配合
      initial_eff_step 让 warmup / 衰减跨 epoch 只走一遍；此前每个 epoch 都从头 warmup 再衰减）。
      None = 只按本 epoch 计（旧行为）。
    - grad_accum_steps: 梯度累积步数；有效 batch = batch_size * grad_accum_steps。
    - lr_schedule: cosine | constant | wsd（见 compute_lr）。
    - skip_batches: 跳过前 N 个 batch（step checkpoint resume 时续训用）。
    - checkpoint_dir: step checkpoint 保存目录。
    - checkpoint_percents: 在指定进度（如 (0.25, 0.5, 0.8)）保存 step checkpoint。
    - checkpoint_meta: dict 含 scaler 等，传给 step checkpoint 保存。
    - initial_eff_step: resume 续训时已完成的累计有效优化步（R38 修复：此前从 0 重计，
      resume 后 warmup/wsd LR 调度从头爬升，与"不中断训练"不等价）。
    - controller_active: R42 Controller 三阶段训练——False 时本 epoch 强制关闭 Controller
      （_rt_controller=False，跳过 Controller 前向省算力），用于 Generator warmup 阶段。
    - use_foreach_norm_clip: 梯度总范数改用 torch._foreach_norm（config
      training.use_foreach_norm_clip，默认关），省 ~5ms/步的 Python 循环。
    - tbptt: 10-20（training.tbptt）控制器状态跨 batch 携带（截断 BPTT，梯度不跨段）；
      dataloader 须是 LaneBatchSampler（第 b 行前后两批是流里相邻两段）。resume 跳批后从零状态起。
    - nan_guard: 10-20（training.nan_guard，默认关）梯度总范数非有限时不更新（每步多一次同步），
      该步 loss 不计入均值；首次把本步 batch、更新前权重、坏梯度参数名存 checkpoint_dir/nan_dump.pt。
      起因：r64 第 ~489 步 loss NaN，AdamW 吃进 NaN 梯度后权重全坏。
    - gate_bypass_frac / gate_cost_ramp_frac：10-21 R70 先学会再学省（training.controller_gate_bypass_frac /
      gate_cost_ramp_frac）。进度 frac=eff_step/total_eff < bypass 时控制器门恒开、不罚；之后门成本系数
      从 0 线性升到 gate_cost_lambda，用 ramp 段进度（ramp=0 即一步到位）。进度按全程有效步算，跨 epoch 续接。
    - diag_every：10-21（training.diag_every，默认 0 关）每 N 个 batch 打一行诊断：区间平均 loss、区间最大
      梯度范数、门 logit z 范围、门输入 RMS。起因：r64 第 ~1900 步 loss 突升，累计均值进度条看不出来。
    """
    model.train()
    loss_sum = 0.0  # 初始 float，首次 += loss.detach() 后自动提升为 GPU 张量，仅打印时 .item() 同步
    loss_count = 0
    gate_sum = {}  # R60：各门（按名）门控轮次的累计门值（同 loss_sum 只在打印时同步）
    gate_count = {}
    t_start = time.time()
    tokens_total = 0

    # 课程式退火（阶段8.5）：早期全增强学表示，后期按比例随机关闭指定增强（替代固定 SEL）。
    # 仅当未设 enhancement_schedule / enhancement_off_prob 时生效，向后兼容。
    cur_warmup = cur_keys = None
    cur_off_max = 0.0
    if curriculum_anneal is not None and enhancement_schedule is None and enhancement_off_prob <= 0.0:
        cur_warmup = float(curriculum_anneal.get('warmup_frac', 0.3))
        cur_off_max = float(curriculum_anneal.get('off_prob_max', 0.5))
        cur_keys = curriculum_anneal.get('keys', None)  # None=全部增强

    total_steps = len(dataloader)
    total_eff = (total_steps + grad_accum_steps - 1) // grad_accum_steps
    if lr_total_eff is not None:
        total_eff = int(lr_total_eff)
    # warmup_steps 可能为小数（占调度总步数比例）或整数步数；钳制不超过总有效步数，
    # 避免误配过大预热导致全程线性升温、永不进入稳定/衰减期。
    warmup_target = min(int(warmup_steps * total_eff) if 0 < warmup_steps < 1 else int(warmup_steps), total_eff)

    # R38: set_to_none=True——梯度置 None 而非零填充（省 memset 拷贝，无数值影响）
    optimizer.zero_grad(set_to_none=True)
    accumulated = 0
    eff_step = initial_eff_step
    nan_skipped = 0
    last_bad = False
    diag = {'gn': None, 'loss_sum': 0.0, 'loss_count': 0}  # diag_every 区间累计（只在打印时同步）
    tr_state = {'step': 0, 'ema': None, 'switched': False}  # 奖惩两阶段：批准确率 EMA 与切换标记
    has_bypass = gate_bypass_frac > 0 and hasattr(model, '_ctrl_gate_bypass')

    def _nan_report():
        bad = [n for n, p in model.named_parameters()
               if p.grad is not None and not bool(torch.isfinite(p.grad).all().item())]
        msg = (f"  [nan_guard] 第 {eff_step} 步梯度非有限（loss={float(loss.detach()):.4f}），跳过更新；"
               f"坏梯度 {len(bad)} 个：{bad[:6]}")
        (progress.write if progress is not None else print)(msg)
        if nan_skipped == 1 and checkpoint_dir:
            torch.save({'model': state_dict_cpu(model),
                        'input_ids': input_ids.cpu(), 'target_ids': target_ids.cpu(),
                        'igmcg_off': _igmcg_off, 'eff_step': eff_step, 'bad_grads': bad,
                        'loss': float(loss.detach())},
                       os.path.join(checkpoint_dir, 'nan_dump.pt'))

    def step_optimizer():
        """执行一次优化器步进（含 warmup 学习率 + 梯度裁剪），循环内与 epoch 末共用，避免逻辑分叉。"""
        nonlocal eff_step, accumulated, nan_skipped, last_bad
        eff_step += 1
        lr = compute_lr(eff_step, total_eff, warmup_target, base_lr,
                        eta_min, lr_schedule, wsd_decay_frac)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        if scaler is not None:
            scaler.unscale_(optimizer)
            clip_grad_norm_dml(model.parameters(), max_norm=gradient_clip,
                               foreach_norm=use_foreach_norm_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_norm = clip_grad_norm_dml(model.parameters(), max_norm=gradient_clip,
                                            foreach_norm=use_foreach_norm_clip)
            if diag_every > 0 and total_norm is not None:
                diag['gn'] = total_norm.detach() if diag['gn'] is None else torch.maximum(diag['gn'], total_norm.detach())
            last_bad = bool(nan_guard and total_norm is not None and not torch.isfinite(total_norm).item())
            if last_bad:
                nan_skipped += 1
                _nan_report()
            else:
                optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0

    progress = tqdm(dataloader, desc=f"Epoch {epoch}", total=total_steps,
                    initial=skip_batches, leave=True) if (HAS_TQDM and show_progress) else None

    # 创建 iterator，跳过已训 batch（step checkpoint resume 时续训）
    dataloader_iter = iter(progress) if progress is not None else iter(dataloader)
    if skip_batches > 0:
        print(f"  [Resume] 跳过前 {skip_batches} batch...")
        for _ in range(skip_batches):
            next(dataloader_iter, None)

    # 已保存的 step checkpoint 集合（避免重复保存）
    _saved_checkpoints = set()
    ctrl_state = None

    for batch_idx, batch in enumerate(dataloader_iter):
        actual_idx = skip_batches + batch_idx
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        target_ids = batch['target_ids'].to(device, non_blocking=True)

        # 交替/分段增强训练：
        #  - enhancement_schedule（分段，按开关粒度）：按 batch_idx 循环取各分段的增强掩码（dict）。
        #    每个掩码仅切换指定增强（如只动 residual_gate/hybrid_gate，qk_norm/attn_temp 恒开），
        #    关闭的增强本步不更新梯度。多段循环无额外开销（仅切几个布尔开关）。
        #  - enhancement_off_prob（整体随机）：以该概率跳过本批次全部增强。
        # 默认两者皆无 = 始终全开。
        if enhancement_schedule is not None:
            # R38: 用 actual_idx（含 skip_batches）而非 batch_idx——resume 续训时
            # batch_idx 从 0 重计，用它会相位错位（与不中断训练不一致）。
            model.set_enhancements_active(enhancement_schedule[actual_idx % len(enhancement_schedule)])
        elif enhancement_off_prob > 0.0:
            model.set_enhancements_active(random.random() >= enhancement_off_prob)
        elif cur_keys is not None or cur_warmup is not None:
            # 课程退火：frac∈[0,1] 当前训练进度；warmup 内恒开，之后 off 概率线性升到 off_prob_max。
            frac = (global_step + batch_idx) / max(1, curriculum_total_steps)
            if frac < cur_warmup:
                model.set_enhancements_active(True)
            else:
                p_off = cur_off_max * (frac - cur_warmup) / max(1e-6, 1.0 - cur_warmup)
                if random.random() < p_off:
                    model.set_enhancements_active(
                        {k: False for k in cur_keys} if cur_keys else False)
                else:
                    model.set_enhancements_active(True)
        # R42: Controller 三阶段训练——controller_active=False 时强制关闭 Controller
        # （覆盖 enhancement_schedule 的 controller 键，确保 warmup 期整 epoch 关闭）。
        # 跳过 Controller 前向 = 省完整 GatedDeltaNet 计算（层数=controller_layers，当前配置 1 层）。
        if not controller_active and model.controller_enabled:
            model._rt_controller = False
        # R70 先学会再学省：按全程进度定本步门是否恒开；有 ramp 时门成本系数从 bypass 结束起线性升满
        frac = eff_step / max(1, total_eff)
        if has_bypass:
            model._ctrl_gate_bypass = frac < gate_bypass_frac
        lam = gate_cost_lambda
        if gate_cost_ramp_frac > 0:
            lam = gate_cost_lambda * min(1.0, max(0.0, (frac - gate_bypass_frac) / gate_cost_ramp_frac))
        diag_now = diag_every > 0 and (actual_idx + 1) % diag_every == 0
        if diag_every > 0:
            # 每步都记（区间累计）：只在打印步记会被 enhancement_schedule 交替撞上控制器关步（r70 162 行全无 z）
            model._gate_diag = True

        # 阶段8.7 IGMCG-SEL：训练期以 igmcg_sel_prob 概率整批强制关闭 IGMCG 引导（igate 归零），
        # 让模型学会"何时依赖 IGMCG、何时靠自身"——否则 use 门控恒开、无自决意义。
        _igmcg_off = igmcg_sel_prob > 0.0 and random.random() < igmcg_sel_prob
        # Forward pass (optionally under autocast for mixed precision)
        # R36-5: 训练期传入 targets 用于出口层辅助 CE 损失（early_exit 开启时生效；
        #         关闭时 forward 内 targets 被忽略，无开销）
        _st_kw = dict(controller_state=ctrl_state, return_controller_state=True) if tbptt else {}
        if use_amp and amp_device is not None:
            with torch_autocast(amp_device, dtype=autocast_dtype):
                logits = model(input_ids, igmcg_force_off=_igmcg_off, targets=target_ids, **_st_kw).view(-1, model.vocab_size)
                loss, _tr_sw = compute_token_loss(logits, target_ids, criterion, token_reward_cfg,
                                                  token_reward_lambda, tr_state)
        else:
            logits = model(input_ids, igmcg_force_off=_igmcg_off, targets=target_ids, **_st_kw).view(-1, model.vocab_size)
            loss, _tr_sw = compute_token_loss(logits, target_ids, criterion, token_reward_cfg,
                                              token_reward_lambda, tr_state)
        if _tr_sw:
            (progress.write if progress is not None else print)(
                f"[token_reward] 切到第二阶段 @eff_step={eff_step} "
                f"acc_ema={tr_state['ema']:.3f}（阈值 {token_reward_cfg['switch_acc']}）")
        if tbptt and model._controller_state_out is not None:
            ctrl_state = [(S.detach(), z.detach()) for S, z in model._controller_state_out]
        # 第十四轮：层间对比绑定辅助损失——训练期 model._contrastive_loss 累积相邻层 (1-cos_sim)，
        # 以小权重（0.01）加入主 loss，防止深层过度偏离浅层特征。eval 时不计算（_contrastive_loss=None）。
        _cl = getattr(model, '_contrastive_loss', None)
        if _cl is not None:
            loss = loss + 0.01 * _cl
        # R36-5: 提前退出辅助损失——训练期 model._early_exit_aux_loss 累积出口层加权 CE，
        # 以 early_exit_loss_weight 加入主 loss（浅层出口权重大，鼓励浅层学到判别性）。
        _ee = getattr(model, '_early_exit_aux_loss', None)
        if _ee is not None:
            loss = loss + model.early_exit_loss_weight * _ee
        # R36-6: MoE 辅助损失——负载均衡（Switch Transformer）+ router z-loss（ST-MoE）。
        # 训练期 model._moe_load_balance_loss / _moe_z_loss 跨层累积，按各自权重加入主 loss。
        _mlb = getattr(model, '_moe_load_balance_loss', None)
        if _mlb is not None:
            loss = loss + model.moe_load_balance_weight * _mlb
        _mzl = getattr(model, '_moe_z_loss', None)
        if _mzl is not None:
            loss = loss + model.moe_router_z_loss_weight * _mzl
        # 阶段8.2：复杂度约束（正则项）——把"小模型/提速"从弱乘奖励升级为预算硬约束。
        #  - 旧式弱乘：complexity_lambda>0 且未设 budget → loss += λ·comp（λ=1e-4，量级可忽略）。
        #  - 新式 hinge 预算：设 complexity_budget∈(0,1]（相对 max_complexity 的目标占比）→
        #    仅当 comp 超过 target 才惩罚 relu(comp-target)，梯度只在超预算时生效，
        #    且 λ 可设大（如 0.01~0.1），驱动 skip_gate/mixer/learn_window 真正压到低复杂度。
        if complexity_lambda and complexity_lambda > 0:
            comp = model.compute_complexity()
            if complexity_budget is not None and complexity_budget > 0:
                target = float(complexity_budget) * model.max_complexity()
                over = torch.relu(comp - target)
                loss = loss + complexity_lambda * over
            else:
                loss = loss + complexity_lambda * comp
        # 10-20 R60：门成本罚 λ·Σ 单价·mean(g)（model.gate_cost_loss）。只进反向、不进显示的 loss，
        # 训练 loss 仍与不罚的轮次可比；本步没有门（Controller 关步）时为 None。
        _gc = model.gate_cost_loss() if lam > 0 and hasattr(model, 'gate_cost_loss') else None
        _gm = model.gate_means() if hasattr(model, 'gate_means') else {}
        for _gk, _gv in _gm.items():
            gate_sum[_gk] = gate_sum.get(_gk, 0.0) + _gv
            gate_count[_gk] = gate_count.get(_gk, 0) + 1

        # Scale loss for gradient accumulation, then backward
        scaled = (loss if _gc is None else loss + lam * _gc) / grad_accum_steps
        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()

        accumulated += 1

        # Only optimize every grad_accum_steps
        if accumulated % grad_accum_steps == 0:
            step_optimizer()

        # 累加损失：始终用 GPU 张量累加，仅在打印时才 .item() 同步
        # R38: .float() 保证 fp32 累加（bf16/fp16 下长 epoch 尾数不漂移）
        if not (last_bad and accumulated == 0):  # 刚被 nan_guard 跳过的那步不计
            loss_sum = loss_sum + loss.detach().float()
            loss_count += 1
            if diag_every > 0:
                diag['loss_sum'] = diag['loss_sum'] + loss.detach().float()
                diag['loss_count'] += 1
        tokens_total += int(input_ids.numel())
        if diag_now:
            msg = f"  [diag] step {eff_step} loss {float(diag['loss_sum']) / max(1, diag['loss_count']):.4f}"
            if diag['gn'] is not None:
                msg += f" gn_max {float(diag['gn']):.3g}"
            dv = getattr(model, '_gate_diag_vals', None)
            if dv is not None:
                msg += f" z[{float(dv[0]):.1f}, {float(dv[1]):.1f}] x_rms {float(dv[2]):.2f}"
                model._gate_diag_vals = None
            if has_bypass:
                msg += f" bypass {int(model._ctrl_gate_bypass)}"
            if gate_cost_lambda > 0:
                msg += f" lam {lam:.4g}"
            (progress.write if progress is not None else print)(msg)
            sys.stdout.flush()  # stdout 重定向到文件时块缓冲，不 flush 要到训完才落盘
            diag.update(gn=None, loss_sum=0.0, loss_count=0)

        if (actual_idx + 1) % 10 == 0 or actual_idx + 1 == total_steps:
            # 免费提速：avg 与各门均值合并为单次 .tolist() 同步（原每门 1 次 .item()）
            _gate_keys = list(gate_sum)
            _log_vals = torch.stack(
                [loss_sum / loss_count] + [gate_sum[k] / gate_count[k] for k in _gate_keys]
            ).tolist()
            avg = _log_vals[0]
            elapsed = time.time() - t_start
            tps = tokens_total / elapsed if elapsed > 0 else 0.0
            if progress is not None:
                _pf = dict(loss=f"{avg:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.6f}",
                           tok_s=f"{tps:.0f}")
                for _gk, _gv in zip(_gate_keys, _log_vals[1:]):  # 门控轮次：各门累计平均门值
                    _pf[_GATE_ABBR.get(_gk, _gk)] = f"{_gv:.3f}"
                _sw = model.soft_window_mean() if hasattr(model, 'soft_window_mean') else None
                if _sw is not None:
                    _pf['w'] = f"{_sw:.1f}"  # R65：软窗口平均宽
                progress.set_postfix(**_pf)
            else:
                print(f"Epoch {epoch} | Batch {actual_idx + 1}/{total_steps} | "
                      f"Loss: {avg:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f} | "
                      f"Speed: {tps:.0f} tok/s ({elapsed:.0f}s)")

        # ---- Step 级 checkpoint：在指定进度（25%/50%/80%）保存，支持中断续训 ----
        # 全量训练动辄数十小时，仅 epoch 末保存风险过高（OOM/断电/Windows 更新会丢整个 epoch）
        if checkpoint_dir and checkpoint_percents:
            _progress_frac = (actual_idx + 1) / total_steps
            for _pct in checkpoint_percents:
                _threshold = int(_pct * total_steps)
                if actual_idx + 1 == _threshold and _pct not in _saved_checkpoints:
                    _saved_checkpoints.add(_pct)
                    _label = f"step{int(_pct * 100)}pct"
                    _ckpt_path = os.path.join(checkpoint_dir, f'checkpoint_{_label}.pt')
                    _save_dict = {
                        'epoch': epoch,
                        'batch_idx': actual_idx + 1,
                        'global_step': global_step + actual_idx + 1,
                        'model_state_dict': state_dict_cpu(model),
                        'optimizer_state_dict': _cpu_offload(optimizer.state_dict()),
                        'progress_frac': _progress_frac,
                        # R38: 记录 best_loss，resume 时恢复（此前 resume 后 best_loss
                        # 被重置为 inf，训练完成后会丢弃一个更优的模型）
                        'best_loss': checkpoint_meta.get('best_loss', float('inf')) if checkpoint_meta else float('inf'),
                    }
                    if checkpoint_meta:
                        _scaler_ref = checkpoint_meta.get('scaler')
                        if _scaler_ref is not None:
                            _save_dict['scaler_state_dict'] = _scaler_ref.state_dict()
                    torch.save(_save_dict, _ckpt_path)
                    print(f"\n  [Checkpoint] {_label} saved ({_progress_frac:.1%}) at {_ckpt_path}")

    if progress is not None:
        progress.close()

    # Flush any leftover accumulated gradients (rescale if partial bucket)
    if accumulated % grad_accum_steps != 0:
        actual_accum = accumulated % grad_accum_steps
        if actual_accum != grad_accum_steps:
            # 梯度被除以了 grad_accum_steps，但只有 actual_accum 步贡献，需修正比例
            scale = grad_accum_steps / actual_accum
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
        step_optimizer()

    # 复位 R70 运行期开关，验证 / 生成照常走门
    if has_bypass:
        model._ctrl_gate_bypass = False
    if diag_every > 0:
        model._gate_diag = False
        model._gate_diag_vals = None
    if nan_skipped:
        print(f"  [nan_guard] 本 epoch 跳过 {nan_skipped} 步（梯度非有限）")
    return (loss_sum / loss_count).item() if loss_count else 0.0


def validate(model, dataloader, criterion, device, controller_active=True):
    """Validate model

    返回 (val_loss, val_loss_tok) 两个口径：
      val_loss      —— 旧口径（历史曲线用）：先算每 batch 的 per-token 平均 CE，
                       再把各 batch 等权平均。batch 间有效 token 数不等（变长 pad、
                       末尾短批）时，短批被过度代表，得到的不是全数据集逐 token 均值。
      val_loss_tok  —— M11 新口径：loss * 本批有效 token 数累加 / 总有效 token 数，
                       即真正的全数据集逐 token 加权均值；best/early-stop 用它。
    两口径同时返回并各自记录，历史曲线仍可与旧日志逐点对比。
    """
    model.eval()
    model.set_enhancements_active(True)  # 验证用增强开启模式，反映训练所得"开"行为
    # R42: Controller warmup 期验证也关 Controller（与训练态一致，省前向开销）
    if not controller_active and model.controller_enabled:
        model._rt_controller = False
    # GPU 累加 loss，仅在末尾 .item() 同步一次（避免每 batch 的 DML→CPU 同步税）
    loss_sum = torch.zeros(1, device=device)     # 旧口径分子
    loss_count = 0
    tok_sum = torch.zeros(1, device=device)      # M11 新口径分子
    tok_count = 0
    _ignore_index = getattr(criterion, 'ignore_index', None)

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            target_ids = batch['target_ids'].to(device, non_blocking=True)

            # Forward pass
            logits = model(input_ids)

            # Reshape for loss calculation
            logits = logits.view(-1, logits.size(-1))
            target_ids = target_ids.view(-1)

            # Calculate loss
            loss = criterion(logits, target_ids)
            loss_sum = loss_sum + loss.detach()
            loss_count += 1

            # M11: 有效 token 数（criterion 忽略的 pad 不计入权重）
            if _ignore_index is None:
                n_valid = int(target_ids.numel())
            else:
                n_valid = int((target_ids != _ignore_index).sum().item())
            if n_valid > 0:
                tok_sum = tok_sum + loss.detach() * n_valid
                tok_count += n_valid

    legacy = (loss_sum / max(1, loss_count)).item()
    weighted = (tok_sum / max(1, tok_count)).item()
    return legacy, weighted


def controller_warmup_active(epoch, total_epochs, warmup_frac):
    """R42: Controller 三阶段训练切换点——前 warmup_frac 比例 epoch 关闭 Controller。

    进度 = (epoch-1)/max(total_epochs,1)（epoch 从 1 计），进度 >= warmup_frac 时
    开启 Controller。边界语义：epoch=1 时进度为 0（warmup_frac>0 则首 epoch 必关）；
    warmup_frac=0 从第 1 epoch 即开（向后兼容无 warmup 配置）。提取为模块级函数
    供单元测试直接锚定（main() 循环内公式改动——如 >= 改 >、分子 off-by-one——
    会导致 warmup 期算力浪费或 Controller 从未开启，需回归保护）。
    """
    return (epoch - 1) / max(total_epochs, 1) >= warmup_frac


@cli_guard
def main(config_path='configs/pretrain.yaml', resume=False):
    # Load configuration
    config = load_config(config_path)
    
    # Set seed
    set_seed(config['seed'])
    
    # Device: 自动适配 CUDA / DirectML(AMD) / CPU
    device = get_device(config.get('device', 'auto'))
    apply_cpu_threads(config['training'].get('cpu_threads'))
    print(f"Using device: {device}")
    
    # Create checkpoint directory
    checkpoint_dir = config['paths']['checkpoint_dir']

    # 训练前自动备份已有模型，避免覆盖旧 checkpoints
    backup_existing_checkpoints(checkpoint_dir)

    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Load data
    print("Loading data...")
    test_split = config['data'].get('test_split', 0.0)
    # data.pack（缺省关 = 旧行为：每行截到 max_seq_length+1）：先按行切 train/val 再各自打包
    pack = bool(config['data'].get('pack', False))
    tbptt = bool(config['training'].get('tbptt', False))
    if tbptt and not (pack and config['model'].get('controller', False)):
        raise ValueError('training.tbptt 需要 data.pack=true 且 model.controller=true')
    # 10-20 r62 回退诊断：full = 连续块 + 车道 + 带状态；data_only = 连续块 + 车道、不带状态；
    # chunks_only = 只用连续块那批数据、随机打乱、不带状态
    tbptt_mode = config['training'].get('tbptt_mode', 'full')
    if tbptt_mode not in ('full', 'data_only', 'chunks_only'):
        raise ValueError(f'training.tbptt_mode 只能是 full / data_only / chunks_only：{tbptt_mode}')
    if pack:
        dataset, val_dataset, vocab = load_packed_data(
            config['data']['train_file'],
            vocab_size=config['data']['vocab_size'],
            max_seq_length=config['data']['max_seq_length'],
            test_split=test_split, seed=config['seed'],
            max_train_chunks=config['data'].get('pack_max_train_chunks'),
            max_val_chunks=config['data'].get('pack_max_val_chunks'),
            tokenizer_pretok=config['data'].get('tokenizer_pretok', 1),
            vocab_train_only=bool(config['data'].get('vocab_train_only', False)),
            drop_mojibake=bool(config['data'].get('drop_mojibake', False)),
            newline_escape=bool(config['data'].get('newline_escape', False)),
            tbptt=tbptt)
    else:
        dataset, vocab = load_data(
            config['data']['train_file'],
            vocab_size=config['data']['vocab_size'],
            max_seq_length=config['data']['max_seq_length'],
            tokenizer_pretok=config['data'].get('tokenizer_pretok', 1),
            long_line_windows=bool(config['data'].get('long_line_windows', False)),
            newline_escape=bool(config['data'].get('newline_escape', False))
        )
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Dataset size: {len(dataset)}")

    # 词表一致性防护：模型输出词表必须覆盖分词器实际词表大小，否则 embedding / CE 会因
    # token id 越界崩溃或静默错乱（data.vocab_size 与 model.vocab_size 是两个独立配置键，
    # 从不交叉校验，过去仅靠约定一致，属潜伏陷阱）。
    _model_vocab = config['model']['vocab_size']
    if _model_vocab < len(vocab):
        raise ValueError(
            f"model.vocab_size={_model_vocab} 小于分词器词表大小 {len(vocab)}，token id 将越界。"
            f"请保证 data.vocab_size <= model.vocab_size"
            f"（当前 data.vocab_size={config['data']['vocab_size']}）。")

    # 11-26 省参数第一步：白占修正。config 词表大于分词器实际词表时，
    # embedding 与 tied output_head 会多出无用行（当前 12000 vs 11510，白占 490 行）。
    # 11-27 修复：resume 时也必须应用——r77s/r78a 的 checkpoint 本身就是 trim 后的
    # 11510 词表，若跳过则模型按 12000 构造，load_state_dict 会 size mismatch
    # （embedding.weight / output_head.weight / controller.embedding.weight）。
    # 旧模型（r65b/r76x）config 无 trim_vocab_to_actual 字段，不受影响。
    if config['model'].get('trim_vocab_to_actual', False):
        if _model_vocab != len(vocab):
            print(
                f"[省参数] model.vocab_size {_model_vocab} -> {len(vocab)}"
                f"（按实际分词器词表构造 embedding / 输出头，避免白占）"
                + ("（resume 续训）" if resume else "")
            )
            config['model']['vocab_size'] = len(vocab)
    
    # Split into train/validation
    if pack:
        train_dataset = dataset
    elif test_split > 0:
        train_dataset, val_dataset = split_dataset(dataset, train_ratio=1.0 - test_split,
                                                    seed=config['seed'])
        print(f"Split: train={len(train_dataset)}, val={len(val_dataset)} "
              f"(ratio {1.0-test_split:.1f}/{test_split:.1f})")
    else:
        train_dataset, val_dataset = dataset, None
    
    # Create dataloader with parallel data loading
    num_workers = config['data'].get('num_workers', 4)
    if tbptt and tbptt_mode != 'chunks_only':
        dataloader = DataLoader(train_dataset, batch_sampler=LaneBatchSampler(
            len(train_dataset), config['training']['batch_size']))
        print(f"TBPTT({tbptt_mode}): {config['training']['batch_size']} 条车道 × {len(dataloader)} 段")
    else:
        dataloader = create_dataloader(
            train_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=True,
            num_workers=num_workers
        )
    val_dataloader = None
    if val_dataset is not None:
        val_dataloader = create_dataloader(
            val_dataset,
            batch_size=config['training']['batch_size'],
            shuffle=False,
            num_workers=num_workers
        )

    # 10-19：training.init_seed（缺省无 = 旧行为）——数据划分仍用 config['seed']（val 集不变、可比），
    # 只重设模型初始化与 batch 打乱的随机性，用于多 seed 测噪声。
    if config['training'].get('init_seed') is not None:
        set_seed(int(config['training']['init_seed']))
        print(f"  init_seed={config['training']['init_seed']}（划分 seed 仍为 {config['seed']}）")

    # Create model
    print("Creating model...")
    # 阶段8.1：n-gram 神经融合——用训练语料（与模型训练同一份分布）构建统计 n-gram 缓冲，
    # 传入 build_model 供可学习门控融合（缺省关；开启时 ngram_fusion=True 且 ngram_corpus 指向语料）。
    # 构建逻辑统一收敛到 models.checkpoint.build_ngram_model，避免与 generate.py 重复实现。
    from models.checkpoint import build_ngram_model, safe_torch_load
    _ngram_model = build_ngram_model(vocab, config['model'])
    model = build_model(config, device=device, ngram_model=_ngram_model)

    # 可选：torch.compile 加速（仅 CPU/CUDA 支持；与梯度检查点易冲突，自动关闭后者）
    if config['training'].get('compile', False) and hasattr(torch, 'compile') \
            and device.type in ('cpu', 'cuda'):
        compile_ok = True
        if device.type == 'cpu':
            # Inductor CPU 后端需要 C++ 编译器（g++/clang++/MSVC），缺失则直接跳过避免空耗
            if not any(shutil.which(c) for c in
                       ('g++.exe', 'g++', 'clang++.exe', 'clang++', 'cl.exe', 'cl')):
                compile_ok = False
                print("[提示] 未检测到 C++ 编译器，torch.compile(CPU) 不可用，已跳过（安装 MSVC/g++ 后可加速）")
        if compile_ok:
            try:
                torch._dynamo.config.suppress_errors = True  # 编译失败自动回退 eager
                model.set_gradient_checkpointing(False)
                model = torch.compile(model)
                print("torch.compile 已启用（梯度检查点已关闭；编译失败会自动回退 eager）")
            except Exception as e:
                print(f"[警告] torch.compile 初始化失败，回退普通模型: {e}")

    # 第十一轮：量化感知训练（QAT）——config.model.qat_bits>0 时启用伪量化，
    # 让模型在训练时学适应量化噪声，便于后续低比特部署。eval 时自动恒等。
    _qat_bits = int(config.get('model', {}).get('qat_bits', 0) or 0)
    if _qat_bits > 0:
        from models.qat import enable_qat
        enable_qat(model, bits=_qat_bits)
        print(f"[QAT] 已启用 {_qat_bits}bit 量化感知训练（权重+激活双量化，eval 恒等）")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function with label smoothing and optimizer
    # Label smoothing helps prevent overconfidence and improves generalization
    # 注意：PyTorch 的 nn.CrossEntropyLoss 不支持同时使用 label_smoothing > 0 和 ignore_index
    # 因为我们使用 ignore_index=vocab.pad_idx 忽略 padding token，所以必须移除 label_smoothing
    # 若配置中设置了 label_smoothing，将在此处忽略并打印警告
    label_smoothing = config['training'].get('label_smoothing', 0.0)
    if label_smoothing > 0:
        import warnings
        warnings.warn(
            f'label_smoothing={label_smoothing} 已被忽略：'
            f'PyTorch 的 CrossEntropyLoss 不支持同时使用 label_smoothing 和 ignore_index（用于 padding）'
        )
        label_smoothing = 0.0
    
    criterion = nn.CrossEntropyLoss(
        ignore_index=vocab.pad_idx,
        # label_smoothing=config['training'].get('label_smoothing', 0.1)  # 已移除：与 ignore_index 不兼容
    )
    # 2026-11-30：奖惩权重（两阶段课程）。留空=不启用；只写 w 与 switch 之一都算启用。
    _tr_wc = float(config['training'].get('token_reward_w_correct', 0.0) or 0.0)
    _tr_ww = float(config['training'].get('token_reward_w_wrong', 0.0) or 0.0)
    _tr_sacc = float(config['training'].get('token_reward_switch_acc', 0.0) or 0.0)
    token_reward_cfg = None
    if _tr_wc > 0 or _tr_ww > 0 or _tr_sacc > 0:
        token_reward_cfg = dict(
            w_correct=_tr_wc if _tr_wc > 0 else 1.0,
            w_wrong=_tr_ww if _tr_ww > 0 else 1.0,
            switch_acc=_tr_sacc,
            switch_w_correct=float(config['training'].get('token_reward_switch_w_correct', 1.0)),
            switch_w_wrong=float(config['training'].get('token_reward_switch_w_wrong', 2.0)),
        )
        print(f"TokenReward: 一阶段 wc={token_reward_cfg['w_correct']} ww={token_reward_cfg['w_wrong']}"
              + (f" → 二阶段 acc≥{_tr_sacc} 时 wc={token_reward_cfg['switch_w_correct']} "
                 f"ww={token_reward_cfg['switch_w_wrong']}" if _tr_sacc > 0 else "（不切换）"))
    # 优化器工厂：支持 DML 友好的 SGD（避免 AdamW 的 CPU lerp 回退税）
    # 配置键：training.optimizer ∈ {adamw(默认), sgd, adam}；sgd 另读 training.momentum(默认0.9)
    # （2026-09-29 撤掉 use_foreach_optimizer 开关：torch.optim.AdamW/Adam 的 foreach 默认值
    #  就是 None，DML 自动探测已选 foreach 快路径，显式 False 反而慢 40%——开关只有坏处没有好处。
    #  实测取证见第四轮汇报：defaults/param_groups 全等 + 同梯度 10 步权重逐位相等。）

    opt_name = str(config['training'].get('optimizer', 'adamw')).lower()
    # DML 兼容：AdamW/Adam 内部用 torch._foreach_lerp_ 更新 exp_avg，
    # aten::lerp.Scalar_out 不支持 DML，每步回退 CPU + DML↔CPU 数据搬运（严重性能杀手，
    # 实测每步 ~206ms 额外开销，占总训练时间 ~23%）。
    # 数学等价替换：foreach_lerp_(self_list, end_list, w) =
    #   for each i: self_list[i] = (1-w)*self_list[i] + w*end_list[i]
    #   → foreach_mul_(self_list, 1-w) + foreach_add_(self_list, [g*w for g in end_list])
    # 注意：
    #   1) 必须同时 patch torch._foreach_lerp_（AdamW 实际调用）和 torch.Tensor.lerp_
    #      （单张量 fallback 路径），缺一不可。
    #   2) 不能用 add_(end, alpha=w)——DML 的 add_ alpha 参数有 bug（曾致 val_loss 16→7.5）。
    #   3) torch._foreach_mul_ / torch._foreach_add_ 在 DML 上原生支持（已验证）。
    #   4) 模型 forward 无 lerp_ 调用（已 grep 确认），全局 patch 仅影响优化器，安全。
    if device.type == 'privateuseone' and opt_name in ('adamw', 'adam'):
        def _dml_foreach_lerp(self_list, end_list, weight):
            # foreach 版：批量 mul_ + add_，避免 Python 循环开销
            torch._foreach_mul_(self_list, 1 - weight)
            torch._foreach_add_(self_list, [g * weight for g in end_list])
            return self_list
        _orig_foreach_lerp = torch._foreach_lerp_
        torch._foreach_lerp_ = _dml_foreach_lerp
        # 同时 patch 单张量版（部分代码路径可能用单张量 lerp_）
        _orig_lerp = torch.Tensor.lerp_
        def _dml_lerp(self, end, weight):
            return self.mul_(1 - weight).add_(end * weight)
        torch.Tensor.lerp_ = _dml_lerp
        print(f"[DML] 已 monkey-patch _foreach_lerp_ + lerp_ → mul_+add_（避免 AdamW/Adam CPU 回退税）")
    # 10-20：wd>0 时 bias / norm / embedding 不衰减（optimizer_param_groups）；wd=0 单组 = 旧行为
    _params = optimizer_param_groups(model, config['training']['weight_decay'])
    if opt_name == 'sgd':
        # SGD 学习率量级远大于 AdamW，未显式配置时给一个合理的字符级 LM 默认值
        sgd_lr = float(config['training'].get('sgd_learning_rate', config['training']['learning_rate']))
        momentum = float(config['training'].get('momentum', 0.9))
        optimizer = optim.SGD(
            _params,
            lr=sgd_lr,
            momentum=momentum,
            weight_decay=config['training']['weight_decay'],
        )
        print(f"Optimizer: SGD(lr={sgd_lr}, momentum={momentum})  [DML GPU-native, 无 CPU lerp 税]")
    elif opt_name == 'adam':
        optimizer = optim.Adam(
            _params,
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay'],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        print(f"Optimizer: Adam(lr={config['training']['learning_rate']})")
    elif opt_name == 'prodigy':
        # 免学习率优化器（2026-11-30）：D-Adaptation 在线估步长，lr 只是整体缩放系数。
        # 一旦启用，lr/warmup/lr_schedule/eta_min 四个旋钮全部失效并被覆盖成中性值，
        # 避免后面的调度器把 lr 又调回 learning_rate。
        from models.optim_prodigy import Prodigy
        _plr = float(config['training'].get('prodigy_lr', 1.0))
        _pbc = bool(config['training'].get('prodigy_bias_correction', False))
        _psw = bool(config['training'].get('prodigy_safeguard_warmup', False))
        _pdc = float(config['training'].get('prodigy_d_coef', 1.0))
        _pd0 = float(config['training'].get('prodigy_d0', 1e-6))
        optimizer = Prodigy(
            _params,
            lr=_plr,
            betas=(0.9, 0.999),
            weight_decay=config['training']['weight_decay'],
            decouple=True,
            use_bias_correction=_pbc,
            safeguard_warmup=_psw,
            d_coef=_pdc,
            d0=_pd0,
        )
        config['training']['learning_rate'] = _plr
        config['training']['warmup_steps'] = 0
        config['training']['lr_schedule'] = 'constant'
        config['training']['eta_min'] = 0.0
        print(f"Optimizer: Prodigy(lr={_plr} 仅缩放, d0={_pd0}, d_coef={_pdc}, "
              f"bias_correction={_pbc}, safeguard_warmup={_psw})  [免学习率]")
    else:
        optimizer = optim.AdamW(
            _params,
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay'],
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        print(f"Optimizer: AdamW(lr={config['training']['learning_rate']})")

    # 调度基准 lr 须与优化器实际初始 lr 一致：SGD 用 sgd_learning_rate，否则用 learning_rate
    opt_base_lr = (float(config['training'].get('sgd_learning_rate', config['training']['learning_rate']))
                   if opt_name == 'sgd' else float(config['training']['learning_rate']))

    # ---- 续训（resume）：加载最新 checkpoint 恢复训练 ----
    # 优先找 step checkpoint（更细粒度，支持 epoch 中间续训），没有再找 epoch checkpoint
    start_epoch = 1
    best_loss = float('inf')
    _resume_scaler_state = None
    resume_skip_batches = 0  # step checkpoint 恢复时跳过的 batch 数
    resume_global_step = 0   # R38: 恢复累计 global_step，保持课程退火/checkpoint 编号连续
    if resume:
        step_ckpt_path = find_step_checkpoint(checkpoint_dir)
        if step_ckpt_path is not None:
            # step checkpoint：从 epoch 中间续训（如 50% 处中断 → 从 50% 继续）
            print(f"\n[Resume] 从 step checkpoint {step_ckpt_path} 续训")
            ckpt = safe_torch_load(step_ckpt_path, map_location='cpu')
            model.load_state_dict(ckpt['model_state_dict'])
            load_optimizer_state(optimizer, ckpt['optimizer_state_dict'], device)
            start_epoch = ckpt['epoch']  # 当前 epoch 还没训完
            resume_skip_batches = ckpt['batch_idx']
            # R38: 此前 best_loss 被重置为 inf，训练完成后把更优模型当"新 best"保存
            best_loss = ckpt.get('best_loss', float('inf'))
            resume_global_step = ckpt.get('global_step', 0)
            _resume_scaler_state = ckpt.get('scaler_state_dict', None)
            print(f"[Resume] epoch {start_epoch}, 跳过前 {resume_skip_batches} batch (进度 {ckpt.get('progress_frac', 0):.1%}), best_loss={best_loss:.4f}")
        else:
            # 回退到 epoch checkpoint（整个 epoch 已训完，从下一个 epoch 开始）
            resume_epoch, resume_path = find_latest_checkpoint(checkpoint_dir)
            if resume_path is not None:
                print(f"\n[Resume] 从 epoch checkpoint {resume_path} (epoch {resume_epoch}) 续训")
                ckpt = safe_torch_load(resume_path, map_location='cpu')
                model.load_state_dict(ckpt['model_state_dict'])
                load_optimizer_state(optimizer, ckpt['optimizer_state_dict'], device)
                best_loss = ckpt.get('best_loss', float('inf'))
                resume_global_step = ckpt.get('global_step', 0)
                start_epoch = resume_epoch + 1
                _resume_scaler_state = ckpt.get('scaler_state_dict', None)
                print(f"[Resume] best_loss={best_loss:.4f}, 从 epoch {start_epoch} 继续")
            else:
                print("[Resume] 未找到 checkpoint，从头开始训练")

    # ---- 精度 / 梯度累积 / 余弦退火 配置 ----
    precision = str(config['training'].get('precision', 'fp32')).lower()
    grad_accum_steps = int(config['training'].get('grad_accum_steps', 1))
    eta_min = float(config['training'].get('eta_min', 0.0))
    if grad_accum_steps < 1:
        grad_accum_steps = 1

    lr_schedule = str(config['training'].get('lr_schedule', 'cosine')).lower()
    wsd_decay_frac = float(config['training'].get('wsd_decay_frac', 0.1))

    # ---- 混合精度（可选）----
    # bf16：CUDA 与 CPU 均支持（CPU 走 oneDNN bf16 matmul，可提速且动态范围大无需 loss scaling）
    # fp16：仅 NVIDIA CUDA 支持，需要 GradScaler 做 loss scaling
    # AMD DirectML（privateuseone）不支持 AMP/bf16，自动回退 fp32
    use_amp = False
    autocast_dtype = torch.float32
    scaler = None
    amp_device = None
    if precision in ('fp16', 'bf16'):
        if device.type == 'cuda':
            use_amp = True
            amp_device = 'cuda'
            autocast_dtype = torch.float16 if precision == 'fp16' else torch.bfloat16
            # bf16 动态范围大，不需要 loss scaling；fp16 才用 GradScaler
            scaler = torch.amp.GradScaler('cuda') if precision == 'fp16' else None
        elif device.type == 'cpu' and precision == 'bf16':
            # CPU bf16 混合精度（oneDNN 支持），可加速训练且无需 loss scaling
            use_amp = True
            amp_device = 'cpu'
            autocast_dtype = torch.bfloat16
            scaler = None
        else:
            print(f"[警告] precision={precision} 混合精度仅支持 CUDA(fp16/bf16) 与 CPU(bf16)；"
                  f"当前设备 {device} 不支持 AMP/bf16，自动回退 fp32 训练。")
    # 恢复 GradScaler state（fp16 resume 时 scaler scale 已调整，丢失会导致梯度溢出）
    if scaler is not None and _resume_scaler_state is not None:
        scaler.load_state_dict(_resume_scaler_state)
    
    total_batches = len(dataloader)
    total_eff = (total_batches + grad_accum_steps - 1) // grad_accum_steps
    epochs = config['training']['epochs']
    print(f"\n[Training Config]")
    print(f"  Device: {device}")
    print(f"  Precision: {precision} (AMP={use_amp}, scaler={'yes' if scaler else 'no'})")
    print(f"  Batch size: {config['training']['batch_size']}  (grad_accum={grad_accum_steps}, "
          f"effective={config['training']['batch_size'] * grad_accum_steps})")
    print(f"  Steps per epoch: {total_batches} batches, {total_eff} effective (x{epochs} epochs = {total_eff * epochs} total)")
    print(f"  Num workers: {num_workers}")
    print(f"  Epochs: {epochs}")
    print(f"  Learning rate: {config['training']['learning_rate']}  (schedule={lr_schedule}, eta_min={eta_min})")
    print(f"  Early stop patience: {config['training'].get('early_stop_patience', 5)}")

    # 交替/分段增强训练配置：
    #  - enhancement_schedule：分段掩码列表（dict），按 batch 循环切换；缺省键补 True（恒开）。
    #  - enhancement_off_prob：整体随机关闭概率（旧式交替，与 schedule 互斥，schedule 优先）。
    enhancement_schedule = config['training'].get('enhancement_schedule')
    enhancement_off_prob = config['training'].get('enhancement_off_prob', 0.0)
    if enhancement_schedule is not None:
        _full_keys = list(TransformerModel.ENHANCEMENT_KEYS)
        enhancement_schedule = [{**{k: True for k in _full_keys}, **m}
                                for m in enhancement_schedule]
        print(f"  Enhancement schedule: {len(enhancement_schedule)} 段分段（按开关粒度交替）")
    else:
        if enhancement_off_prob > 0:
            print(f"  Enhancement off-prob: {enhancement_off_prob}（整体随机交替）")
    # 课程式退火（阶段8.5）：替代固定 SEL。早期全增强，后期按进度随机关闭指定增强。
    curriculum_anneal = config['training'].get('curriculum_anneal')
    if curriculum_anneal is not None:
        print(f"  Curriculum anneal: {curriculum_anneal}（课程退火替代 SEL 交替）")
    # 互斥校验：enhancement_schedule / enhancement_off_prob / curriculum_anneal 三者只能其一，
    # 否则后者静默覆盖前者（train_epoch 内优先级 schedule > off_prob > curriculum）。主动告警避免误配。
    _n_set = sum([
        enhancement_schedule is not None,
        enhancement_off_prob > 0,
        curriculum_anneal is not None
    ])
    if _n_set > 1:
        print("[warn] 训练增强策略配置冲突：enhancement_schedule / enhancement_off_prob / "
              "curriculum_anneal 同时设置，仅按优先级（schedule > off_prob > curriculum）生效其一，"
              "其余被忽略。建议只保留一个。")
    total_steps_all = total_batches * config['training']['epochs']

    # R42: Controller 三阶段训练配置
    # controller_warmup_frac: 前 N 比例的 epoch 关闭 Controller（Generator 独自 warmup，
    #   省 Controller 前向开销）；之后开启（零初始化信号 → 平滑过渡）。
    #   三阶段：①warmup_frac 前 Generator-only → ②开启 Controller 联合训练 → ③持续微调。
    #   默认 0.0 = 从第 1 epoch 就开 Controller（无 warmup，向后兼容）。
    controller_warmup_frac = float(config['training'].get('controller_warmup_frac', 0.0))
    _has_controller = getattr(model, 'controller_enabled', False)
    if controller_warmup_frac > 0 and _has_controller:
        print(f"  Controller warmup: 前 {controller_warmup_frac:.0%} epochs 关闭 Controller"
              f"（Generator warmup，省前向开销）→ 之后开启（零初始化信号平滑过渡）")
    elif _has_controller:
        print(f"  Controller: 从第 1 epoch 开启（零初始化信号，中性起步）")

    # Training loop
    print("\n[Training] Starting training...")
    history = {'train_loss': [], 'best_epoch': 0}
    best_state = None   # 本次运行内 best epoch 的权重副本（epochs>1 时才留）
    last_epoch = None
    no_improve_epochs = 0
    patience = config['training'].get('early_stop_patience', 5)
    # R38: resume 后 global_step 从恢复值继续（此前从 0 重计，课程退火相位错位）
    global_step = resume_global_step  # 跨 epoch 累计步数，供课程退火计算训练进度

    for epoch in range(start_epoch, config['training']['epochs'] + 1):
        # R42: Controller 三阶段训练——前 warmup_frac 比例的 epoch 关闭 Controller
        _ctrl_active = controller_warmup_active(
            epoch, config['training']['epochs'], controller_warmup_frac)
        if _has_controller and controller_warmup_frac > 0:
            _prev = getattr(model, '_rt_controller', True)
            if _ctrl_active != _prev and epoch > start_epoch:
                print(f"  [R42] Epoch {epoch}: Controller {'ON' if _ctrl_active else 'OFF (warmup)'}"
                      f"（零初始化信号平滑过渡）")
        train_loss = train_epoch(
            model, dataloader, optimizer, criterion, device, epoch,
            warmup_steps=config['training'].get('warmup_steps', 0),
            base_lr=opt_base_lr,
            gradient_clip=config['training']['gradient_clip'],
            scaler=scaler,
            use_amp=use_amp,
            autocast_dtype=autocast_dtype,
            amp_device=amp_device,
            grad_accum_steps=grad_accum_steps,
            lr_schedule=lr_schedule,
            eta_min=eta_min,
            wsd_decay_frac=wsd_decay_frac,
            show_progress=config['training'].get('show_progress', True),
            enhancement_off_prob=config['training'].get('enhancement_off_prob', 0.0),
            enhancement_schedule=enhancement_schedule,
            complexity_lambda=float(config['training'].get('complexity_lambda', 0.0)),
            complexity_budget=config['training'].get('complexity_budget', None),
            curriculum_anneal=curriculum_anneal,
            igmcg_sel_prob=float(config['training'].get('igmcg_sel_prob', 0.0)),
            gate_cost_lambda=float(config['training'].get('gate_cost_lambda', 0.0)),
            tbptt=tbptt and tbptt_mode == 'full',
            nan_guard=bool(config['training'].get('nan_guard', False)),
            gate_bypass_frac=float(config['training'].get('controller_gate_bypass_frac', 0.0)),
            gate_cost_ramp_frac=float(config['training'].get('gate_cost_ramp_frac', 0.0)),
            diag_every=int(config['training'].get('diag_every', 0)),
            # 2026-11-30：对称奖惩 CE（对的 token 权重 1−λ、错的 1+λ，权重和归一）。
            # λ=0 逐位等于普通 CE；只在训练 loss 生效，validate 仍用纯 CE 保持可比。
            token_reward_lambda=float(config['training'].get('token_reward_lambda', 0.0)),
            token_reward_cfg=token_reward_cfg,
            global_step=global_step,
            curriculum_total_steps=total_steps_all,
            # Step 级 checkpoint：在指定进度保存，支持全量训练中断续训
            skip_batches=resume_skip_batches if epoch == start_epoch else 0,
            checkpoint_dir=checkpoint_dir,
            checkpoint_percents=tuple(config['training'].get('checkpoint_percents', [])),
            checkpoint_meta={'scaler': scaler, 'best_loss': best_loss},
            # R38: resume 后 LR 调度从已完成的累计步继续（此前 warmup/衰减从头爬升）；
            # 10-20：再加上前面各 epoch 的有效步，调度按 total_eff×epochs 跨 epoch 只走一遍
            initial_eff_step=(epoch - 1) * total_eff
                             + (resume_skip_batches // grad_accum_steps if epoch == start_epoch else 0),
            lr_total_eff=total_eff * epochs,
            controller_active=_ctrl_active,
            use_foreach_norm_clip=bool(config['training'].get('use_foreach_norm_clip', False)),
        )
        global_step += (total_batches - resume_skip_batches) if epoch == start_epoch else total_batches
        # R39 修复：resume 轮实际只训了 (total_batches - skip_batches) 批却记满
        # total_batches → 课程退火 frac 超前 skip 批，重复 resume 累计漂移。

        history['train_loss'].append(train_loss)

        # Validation
        val_loss = None          # 旧口径：batch 等权平均，仅记录（历史曲线可比）
        val_loss_tok = None      # M11：全数据集逐 token 加权，best/early-stop 用
        if val_dataloader is not None:
            val_loss, val_loss_tok = validate(model, val_dataloader, criterion, device,
                                              controller_active=_ctrl_active)
            print(f"\nEpoch {epoch}/{config['training']['epochs']} | Train Loss: {train_loss:.4f} "
                  f"| Val Loss: {val_loss:.4f} | Val(token加权): {val_loss_tok:.4f}")
        else:
            print(f"\nEpoch {epoch}/{config['training']['epochs']} | Train Loss: {train_loss:.4f}")
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        last_epoch = epoch
        # M11: best/early-stop 依据改为逐 token 加权 val loss（旧口径 val_loss 只入 history）
        epoch_loss = val_loss_tok if val_loss_tok is not None else train_loss
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            history['best_epoch'] = epoch
            no_improve_epochs = 0
            # Save per-epoch checkpoint (skipped when single epoch to avoid redundant file)
            if config['training']['epochs'] > 1:
                save_checkpoint(model, optimizer, epoch, best_loss, checkpoint_dir, len(vocab), config['model'], scaler=scaler, global_step=global_step)
                # 10-20：留一份 best 权重的 CPU 副本，结束时 final_model 存 best 而不是最后一轮
                best_state = state_dict_cpu(model, copy=True)
        else:
            no_improve_epochs += 1
            print(f"No improvement for {no_improve_epochs} epoch(s).")
            if no_improve_epochs >= patience:
                print(f"Early stopping triggered after {no_improve_epochs} epochs without improvement.")
                break

        # R42: DML/CUDA 内存碎片清理——每 epoch 结束后释放未用缓存，防止累积碎片导致
        # 后续 epoch 严重变慢（实测无清理时 epoch 3 比 epoch 2 慢 7x：3.8it/s → 0.6it/s）。
        import gc; gc.collect()
        try:
            import torch_directml; torch_directml.empty_cache()
        except (ImportError, AttributeError):
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("-" * 50)
    
    # R39 修复：清理挪到 save_final_model 之后（此前先删 step ckpt 再保存 final——
    # 若 final save 失败/崩溃，step ckpt 已删且无 final 模型，无可恢复点）。
    # Save final model and vocab
    # 10-20：最后一轮不是 best（没改进 / early stop）时 final 存 best 权重（此前存最后一轮）
    if last_epoch is not None and history['best_epoch'] != last_epoch:
        if best_state is not None:
            model.load_state_dict(best_state)
            print(f"final_model 用 best 权重（epoch {history['best_epoch']}，最后一轮是 epoch {last_epoch}）")
        else:
            print(f"[WARN] best 权重在本次 resume 之前（见 model_epoch_*.pt），final_model 存的是"
                  f"最后一轮 epoch {last_epoch}")
    # CPU-offload 后再保存，确保任意设备（含 DML/CUDA）都能用 weights_only=True 加载
    final_model_path, vocab_path = save_final_model(
        model, vocab, checkpoint_dir, config['model'])

    # Clean up old checkpoints after final save succeeded
    print("\n" + "="*50)
    print("Cleaning up old checkpoints...")
    print("="*50)
    cleanup_old_checkpoints(checkpoint_dir, keep_last_n=5)
    # R38 修复：训练已完成，删除 step 级 checkpoint。
    # 此前 step ckpt 残留，resume 时优先加载它（比 final 更旧）→ 已训完的模型被回滚。
    # 训练中断（OOM/断电）时 step ckpt 仍保留，可正常续训。
    import glob as _glob
    _step_ckpts = _glob.glob(os.path.join(checkpoint_dir, 'checkpoint_step*pct.pt'))
    for _p in _step_ckpts:
        os.remove(_p)
    if _step_ckpts:
        print(f"[Cleanup] 删除 {len(_step_ckpts)} 个已完成训练的 step checkpoint")

    print(f"\nTraining completed!")
    print(f"Best loss: {best_loss:.4f} (Epoch {history['best_epoch']})")
    print(f"Final model saved at {final_model_path}")
    print(f"Vocabulary saved at {vocab_path}")


if __name__ == '__main__':
    # 必须在 if __name__ == '__main__': 中调用 main()，以支持 Windows 多进程
    torch.multiprocessing.freeze_support()
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/pretrain.yaml',
                        help='Path to config file (default: 基座模型预训练配置)')
    parser.add_argument('--resume', action='store_true',
                        help='从 checkpoint_dir 中最新的 checkpoint 续训（恢复模型/优化器/best_loss/epoch）')
    args = parser.parse_args()
    
    main(args.config, resume=args.resume)