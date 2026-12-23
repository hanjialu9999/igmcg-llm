"""内惩罚 / 外惩罚 + 睡眠自训练阶段的核心状态机（默认全关，旧训练路径零变更）。

概念口径（2026-12-22 用户构想）：
- 外惩罚 L_ext：外部语料的交叉熵（正常训练惩罚；睡眠期用自生成文本作为自监督 L_ext）。
- 内惩罚 L_int = λ_int · R：R 为模型内部自约束量（当前取各门开度均值，初值处梯度非零），
  λ_int 由模型自调（不属于优化器参数，按 wake 锚点的外惩罚反馈做有界更新），
  目标是让后续外惩罚更低。
- 阶段：Wake（正常外训，保存锚点）→ Sleep（不吃新外部数据，自生成文本自训 + 调 λ_int）
  → Consolidation（用已持有的 held 外惩罚做接受门，不达标则逐位回滚）。

设计约束（来自 CPU 玩具预演抓到的三个真实陷阱）：
1. R 必须在初值处梯度非零：不能用 |g-0.5|（g=0.5 时梯度恒 0），取门开度均值 g.mean()。
2. 阶段切换前必须 optimizer.zero_grad(set_to_none=True)，避免上一阶段残留梯度污染。
3. 不与现有 gate_cost_lambda 重复计价：R 直接用 _gate_values 均值，不开 gate_costs 加权；
   启用内惩罚时要求 gate_cost_lambda == 0（由 train_stages.py 校验）。
4. λ_int 用 sigmoid 参数化，天然有界 [lambda_min, lambda_max]，不会因 raw 过大产生 NaN。
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Dict, Optional, Tuple

import torch


@dataclass
class InnerPenaltyConfig:
    enabled: bool = False
    lambda_init: float = 0.1          # λ_int 初始值
    lambda_min: float = 0.01          # λ_int 下界
    lambda_max: float = 2.0           # λ_int 上界
    signal_lr: float = 0.05           # 每次标量反馈的相对调整幅度
    signal_tol: float = 1e-4          # 锚点外惩罚改善判定阈值（相对）
    signal_every: int = 5             # 每多少 sleep 步测一次锚点并更新 λ_int
    r_type: str = 'gate_mean'         # gate_mean（门开度均值）或 composite（均值+开度不确定性）
    anchor_batches: int = 2           # 锚点批次数（取自已有 wake 数据，不引入新外部数据）
    nan_guard: bool = True            # sleep 步梯度非有限则跳过更新

    def __post_init__(self) -> None:
        if not self.enabled:
            return
        assert self.lambda_min > 0 and self.lambda_max > self.lambda_min, (
            f'lambda_min/lambda_max 非法: {self.lambda_min}, {self.lambda_max}')
        assert self.lambda_min <= self.lambda_init <= self.lambda_max, (
            f'lambda_init 超出 [lambda_min, lambda_max]: {self.lambda_init}')
        assert 0.0 < self.signal_lr < 0.5, f'signal_lr 需落在 (0, 0.5): {self.signal_lr}'
        assert self.signal_every >= 1, 'signal_every 必须 >= 1'
        assert self.r_type in ('gate_mean', 'composite'), f'不支持的 r_type: {self.r_type}'
        assert self.anchor_batches >= 1, 'anchor_batches 必须 >= 1'

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> 'InnerPenaltyConfig':
        if not d:
            return cls(enabled=False)
        allowed = {f.name for f in fields(cls)}
        unknown = set(d) - allowed
        assert not unknown, f'inner_penalty 未知配置项: {sorted(unknown)}'
        return cls(**d)


class InnerPenaltyController:
    """持有 λ_int（模型自调状态）与 R 计算；λ_int 不进优化器，避免两条更新路径打架。

    反向拆分技巧：L_int = λ_int.detach()·R（更新模型参数） + λ_int·R.detach()（更新 λ_int），
    同一次 backward 即可同时保有 dL/dθ 与 dL/dλ_int，且无交叉二阶项。
    """

    def __init__(self, cfg: InnerPenaltyConfig, device: torch.device):
        self.cfg = cfg
        # 用独立 nn.Parameter 承载，便于 .to(device) / state_dict；调用方须显式排除出优化器。
        self.raw_lam = torch.nn.Parameter(torch.zeros((), device=device, dtype=torch.float32))
        with torch.no_grad():
            self.raw_lam.copy_(torch.tensor(self._norm_to_raw(cfg.lambda_init),
                                            device=self.raw_lam.device, dtype=self.raw_lam.dtype))
        self.anchor_ema: Optional[float] = None
        self.last_signal: Optional[Tuple[float, float, float]] = None  # (anchor_loss, old_lam, new_lam)
        # 12-23 拟人化「睡眠记忆」：跨轮累积睡眠经验（不随单轮回滚清零，像人记得睡得好不好）
        self.sleep_memory: Dict = {
            'sleep_count': 0, 'accepted_count': 0, 'rejected_count': 0,
            'total_sleep_steps': 0, 'best_delta_held': None, 'last_delta_held': None,
        }

    def _norm_to_raw(self, lam: float) -> float:
        lo, hi = self.cfg.lambda_min, self.cfg.lambda_max
        z = min(max((lam - lo) / (hi - lo), 1e-6), 1.0 - 1e-6)
        return math.log(z) - math.log1p(-z)

    def lambda_int(self) -> torch.Tensor:
        """可微的有界 λ_int ∈ [lambda_min, lambda_max]。"""
        lo, hi = self.cfg.lambda_min, self.cfg.lambda_max
        return lo + (hi - lo) * torch.sigmoid(self.raw_lam.float())

    def lambda_value(self) -> float:
        return float(self.lambda_int().detach().item())

    def inner_R(self, model) -> Optional[torch.Tensor]:
        """内惩罚自约束量 R（带梯度，初值处梯度非零）。无有效门时返回 None。

        - gate_mean：各门开度均值（旧行为，向后兼容）
        - composite：0.6·gate_mean + 0.4·mean(4g(1-g))，同时约束门开度与不确定性。
          两者均直接复用本次前向登记的 _gate_values，零额外前向/算子开销；
          g=0.5 处 4g(1-g) 导数为 0，但 gate_mean 项保证总梯度非零（陷阱 #1）。
        """
        vals = getattr(model, '_gate_values', None)
        if not vals:
            return None
        terms = []
        for v in vals.values():
            if v is None or v.numel() == 0:  # 空门：mean() 会是 NaN
                continue
            g = v.float()
            if self.cfg.r_type == 'composite':
                terms.append(0.6 * g.mean() + 0.4 * (4.0 * g * (1.0 - g)).mean())
            else:
                terms.append(g.mean())
        if not terms:
            return None
        r = terms[0]
        for t in terms[1:]:
            r = r + t
        # 免费提速：原本逐门 isfinite(...).item() 会触发 N 次 DML 同步；
        # 先设备侧合成 R 再单次判定，有限时数值逐位一致，任一门非有限则整项作废
        # （penalty_terms 随之返回 None 并清 raw_lam.grad，比丢弃单项更安全）。
        if not bool(torch.isfinite(r).all().item()):
            return None
        return r / len(terms)

    def penalty_terms(self, model) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """返回 (给模型参数的 λ_int.detach()·R, 给 λ_int 的 λ_int·R.detach())。"""
        r = self.inner_R(model)
        if r is None:
            self.raw_lam.grad = None  # 空门时清理上一轮 λ_int 残留梯度
            return None
        lam = self.lambda_int()
        return lam.detach() * r, lam * r.detach().float()

    def reset_cycle(self, anchor_loss: float) -> None:
        """每轮 Cycle 开始时把锚点 EMA 重置到本轮起点，避免跨轮漂移。"""
        if math.isfinite(float(anchor_loss)):
            self.anchor_ema = anchor_loss
            self.last_signal = (anchor_loss, self.lambda_value(), self.lambda_value())

    def update_from_signal(self, anchor_loss: float, baseline: Optional[float] = None) -> float:
        """依 wake 锚点外惩罚的反馈自调 λ_int：下降→增大内惩罚，上升→减小；有界。

        baseline（可选）：本轮睡前锚点；给出时「改善」还必须不差于本轮起点，
        防止 EMA 滞后导致锚点回升却仍放大 λ_int。默认 None 保持旧行为。
        """
        old = self.lambda_value()
        # NaN/inf 锚点不得写进 raw_lam 或 anchor_ema，否则永久污染后续所有信号
        if not math.isfinite(float(anchor_loss)) or not math.isfinite(old):
            self.raw_lam.grad = None
            return old
        if self.anchor_ema is None:
            self.anchor_ema = anchor_loss
            self.last_signal = (anchor_loss, old, old)
            return old
        improved = anchor_loss < self.anchor_ema * (1.0 - self.cfg.signal_tol)
        worse = anchor_loss > self.anchor_ema * (1.0 + self.cfg.signal_tol)
        if baseline is not None and math.isfinite(float(baseline)):
            improved = improved and anchor_loss <= baseline * (1.0 + self.cfg.signal_tol)
            worse = worse or anchor_loss > baseline * (1.0 + self.cfg.signal_tol)
        factor = (1.0 + self.cfg.signal_lr) if improved else ((1.0 - self.cfg.signal_lr) if worse else 1.0)
        new = min(max(old * factor, self.cfg.lambda_min), self.cfg.lambda_max)
        with torch.no_grad():
            self.raw_lam.copy_(torch.tensor(self._norm_to_raw(new),
                                            device=self.raw_lam.device, dtype=self.raw_lam.dtype))
        self.anchor_ema = 0.7 * anchor_loss + 0.3 * self.anchor_ema
        self.last_signal = (anchor_loss, old, new)
        return new

    def record_cycle(self, accepted: bool, steps: int, delta_held: float) -> None:
        """记录一轮睡眠的结果，供后续周期自适应（睡眠记忆，不随回滚清空）。"""
        m = self.sleep_memory
        m['sleep_count'] += 1
        m['accepted_count'] += int(accepted)
        m['rejected_count'] += int(not accepted)
        m['total_sleep_steps'] += int(steps)
        if math.isfinite(float(delta_held)):
            m['last_delta_held'] = float(delta_held)
            if m['best_delta_held'] is None or float(delta_held) < m['best_delta_held']:
                m['best_delta_held'] = float(delta_held)

    def snapshot(self) -> dict:
        return {
            'raw_lam': self.raw_lam.detach().to('cpu', copy=True),
            'anchor_ema': self.anchor_ema,
            'last_signal': self.last_signal,
            'sleep_memory': dict(self.sleep_memory),
        }

    def restore(self, snap: dict) -> None:
        # 睡眠记忆不随单轮回滚清零：始终保留当前实时记忆，而非快照里的旧值；
        # 快照中的 sleep_memory 仅用于 checkpoint 持久化（load_state_dict）。
        with torch.no_grad():
            self.raw_lam.copy_(snap['raw_lam'].to(self.raw_lam.device))
        self.anchor_ema = snap['anchor_ema']
        self.last_signal = snap['last_signal']

    def state_dict(self) -> dict:
        return {'raw_lam': self.raw_lam.detach().to('cpu', copy=True), 'anchor_ema': self.anchor_ema,
                'cfg': self.cfg.__dict__, 'sleep_memory': dict(self.sleep_memory)}

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or 'raw_lam' not in state:
            return  #残缺/旧格式 checkpoint 静默跳过，不阻断 Wake 续训
        raw = torch.as_tensor(state['raw_lam'], dtype=torch.float32,
                              device=self.raw_lam.device)
        old_cfg = state.get('cfg')
        if (isinstance(old_cfg, dict)
                and all(k in old_cfg for k in ('lambda_min', 'lambda_max'))
                and (old_cfg.get('lambda_min') != self.cfg.lambda_min
                     or old_cfg.get('lambda_max') != self.cfg.lambda_max)):
            # 恢复语义是「沿用旧 λ 值」而非旧 raw：先按旧边界还原 λ，再映射到新边界
            old_lo, old_hi = float(old_cfg['lambda_min']), float(old_cfg['lambda_max'])
            if old_hi > old_lo > 0:
                z = torch.sigmoid(raw.float())
                lam = min(max(old_lo + (old_hi - old_lo) * z, self.cfg.lambda_min),
                          self.cfg.lambda_max)
                raw = torch.tensor(self._norm_to_raw(float(lam.item())),
                                   device=self.raw_lam.device, dtype=self.raw_lam.dtype)
        with torch.no_grad():
            self.raw_lam.copy_(raw.to(self.raw_lam.device))
        self.anchor_ema = state.get('anchor_ema')
        if 'sleep_memory' in state and state['sleep_memory']:
            self.sleep_memory = dict(state['sleep_memory'])
