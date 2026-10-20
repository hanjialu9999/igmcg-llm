"""10-20 可学开关的公共部件：硬开关 + 直通梯度 + 训练随机强制开 / 关。

与 R61 Controller 硬门（transformer.py controller_gate_hard）同式：训练 Gumbel-sigmoid 采样，评测 z>0；
前向严格 0/1，反向走采样 sigmoid 的梯度。成本按概率 p=sigmoid(z) 罚（transformer.gate_cost_loss）。
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def _rand(z: torch.Tensor, cpu_noise: bool) -> torch.Tensor:
    return torch.rand(z.shape).to(device=z.device, dtype=z.dtype) if cpu_noise else torch.rand_like(z)


def hard_gate(z: torch.Tensor, training: bool, force_open: float = 0.0,
              force_close: float = 0.0, cpu_noise: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回 (g, p)：g 与 z 同形，前向 0/1；p=sigmoid(z)（成本 / 统计用，带梯度）。

    训练时逐元素以 force_open / force_close 概率把 g 前向改成 1 / 0（梯度照旧），评测不生效。
    cpu_noise：噪声在 CPU 生成再搬过去——在梯度检查点区内采样时用（重算会复原 CPU RNG，DML 的不一定）。
    """
    p = torch.sigmoid(z)
    if training:
        u = _rand(z, cpu_noise).clamp_(1e-6, 1.0 - 1e-6)
        s = torch.sigmoid(z + torch.log(u) - torch.log1p(-u))
    else:
        s = p
    h = (s > 0.5).to(z.dtype)
    g = h + (s - s.detach())  # 括号保证前向严格 0/1
    if training and force_open + force_close > 0:
        r = _rand(z, cpu_noise)
        force = (r < force_open + force_close).to(z.dtype)
        tgt = (r < force_open).to(z.dtype)
        g = g + force * (tgt - g.detach())
    return g, p


def softplus_safe(x: torch.Tensor) -> torch.Tensor:
    """= F.softplus(x)。x>20 直接取 x，与 CPU softplus 默认 threshold=20 同式，CPU 前向反向逐位不变。

    10-20 实测 DML softplus 反向在 x>~88 返回 nan（CPU 为 1）：r64 门 z 到 −91.8 后，
    log g = -softplus(-z) 让约一半的步梯度非有限（nan_guard 跳过 504 步）。DML 没有 log_sigmoid_forward
    （会回退 CPU），所以 logsigmoid 一律写成 -softplus_safe(-x)。
    """
    return torch.where(x > 20.0, x, F.softplus(x.clamp(max=20.0)))


def check_force(name: str, force_open: float, force_close: float) -> None:
    if min(force_open, force_close) < 0 or force_open + force_close > 1:
        raise ValueError(f"{name} 的 force_open/close 须 ≥0 且和 ≤1")
