# -*- coding: utf-8 -*-
"""Prodigy 优化器：免学习率的自适应步长（D-Adaptation 家族）。

来源：Mishchenko & Defazio, "Prodigy: An Expeditiously Adaptive Parameter-Free Learner"
参考实现 `konstmish/prodigy` 的 `prodigyopt/prodigy.py`，算法本体（d 的估计、EMA、
bias correction、growth_rate、decoupled weight decay）与之逐行对应，按本机约束改写三处：

1. 去掉分布式 / FSDP / fp16 / slice 之外的分支（单机 CPU 或 DirectML）；
2. **不用 `add_(t, alpha=)`**：DML 上该参数有历史 bug（曾致 val_loss 16→7.5，见
   `scripts/train.py` 里 lerp_ patch 的注释），一律改成显式乘法；
3. 逐步标量改成"先收集 0-dim 张量、最后一次 `.item()`"，DML 上每步只同步一次，
   而不是每个参数同步两次。

用法与 AdamW 一致：`Prodigy(params, lr=1.0)`，`lr` 只是整体缩放系数，不需要调。
"""

import math
from typing import Optional

import torch
from torch.optim.optimizer import Optimizer


class Prodigy(Optimizer):
    """免学习率优化器。

    Args:
        params: 参数或参数组。
        lr: 总体缩放系数（默认 1.0）。**不是学习率**，不需要按模型宽度/深度调。
        betas: Adam 一阶/二阶动量系数。
        beta3: 估计 d 时的动量系数；None = sqrt(beta2)。
        eps: 数值稳定项（会乘上 d 再进分母）。
        weight_decay: 权重衰减；decouple=True 时为 AdamW 式解耦衰减。
        decouple: 解耦权重衰减。
        use_bias_correction: Adam 偏差校正。
        safeguard_warmup: 早期把 lr 从 d 估计的分母里摘掉，避免起步阶段 d 估计过冲。
        d0: d 的初值（参考实现默认 1e-6）。
        d_coef: d 估计的缩放系数，参考实现称"这是首选调参点"。
        growth_rate: d 每步最大增长倍率（inf = 不限制；1.02 相当于内置 warmup）。
    """

    def __init__(self, params, lr: float = 1.0, betas=(0.9, 0.999), beta3: Optional[float] = None,
                 eps: float = 1e-8, weight_decay: float = 0.0, decouple: bool = True,
                 use_bias_correction: bool = False, safeguard_warmup: bool = False,
                 d0: float = 1e-6, d_coef: float = 1.0, growth_rate: float = float("inf")):
        if not 0.0 < d0:
            raise ValueError(f"Invalid d0 value: {d0}")
        if not 0.0 < lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 < eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")

        defaults = dict(lr=lr, betas=betas, beta3=beta3, eps=eps,
                        weight_decay=weight_decay, decouple=decouple,
                        use_bias_correction=use_bias_correction,
                        safeguard_warmup=safeguard_warmup,
                        d=d0, d0=d0, d_max=d0, d_numerator=0.0,
                        d_coef=d_coef, growth_rate=growth_rate, k=0)
        self.d0 = d0
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        g0 = self.param_groups[0]
        beta1, beta2 = g0["betas"]
        beta3 = g0["beta3"] if g0["beta3"] is not None else math.sqrt(beta2)
        use_bias_correction = g0["use_bias_correction"]
        d = g0["d"]
        d_max = g0["d_max"]
        d0 = g0["d0"]
        d_coef = g0["d_coef"]
        growth_rate = g0["growth_rate"]
        k = g0["k"]
        lr = max(g["lr"] for g in self.param_groups)
        for g in self.param_groups:
            if g["lr"] not in (lr, 0.0):
                raise RuntimeError("Prodigy 只支持参数组 lr 相同（或为 0 冻结）")

        bias_correction = ((1 - beta2 ** (k + 1)) ** 0.5) / (1 - beta1 ** (k + 1)) if use_bias_correction else 1.0
        dlr = d * lr * bias_correction

        d_numerator = g0["d_numerator"] * beta3
        delta_terms = []
        denom_terms = []

        # ---- 第一遍：EMA 更新 + 收集 d 估计所需的标量（全部留在设备上） ----
        for group in self.param_groups:
            decay = group["weight_decay"]
            decouple = group["decouple"]
            safeguard_warmup = group["safeguard_warmup"]
            group_lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Prodigy 不支持稀疏梯度")
                if decay != 0 and not decouple:
                    grad = grad + p * decay  # 耦合衰减：先改梯度（不用 add_ 的 alpha，DML 有 bug）

                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["s"] = torch.zeros_like(p).reshape(-1).clone()
                    state["p0"] = p.detach().reshape(-1).clone()
                    if beta1 > 0:
                        state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                exp_avg_sq = state["exp_avg_sq"]
                s = state["s"]
                p0 = state["p0"]

                if group_lr > 0.0:
                    g_flat = grad.reshape(-1)
                    p_flat = p.reshape(-1)
                    # d 的分子：<g_t, p0 - p_t>
                    delta_terms.append((d / d0) * dlr * (g_flat * (p0 - p_flat)).sum())
                    if beta1 > 0:
                        exp_avg = state["exp_avg"]
                        exp_avg.mul_(beta1).add_(grad * (d * (1 - beta1)))
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=d * d * (1 - beta2))
                    coef = (d / d0) * (d if safeguard_warmup else dlr)
                    s.mul_(beta3).add_(g_flat * coef)
                    denom_terms.append(s.abs().sum())

        if not delta_terms:
            return loss
        # 免费提速：两次标量 .item() 合并为一次 .tolist() 同步（DML 每步省 1 次同步）；
        # 两个求和各自独立、顺序不变，数值逐位一致。
        delta_numerator, d_denom = torch.stack([
            torch.stack(delta_terms).sum(),
            torch.stack(denom_terms).sum(),
        ]).tolist()
        if d_denom == 0.0:
            return loss

        d_hat = d_coef * (d_numerator + delta_numerator) / d_denom
        if d == d0:
            d = max(d, d_hat)
        d_max = max(d_max, d_hat)
        d = min(d_max, d * growth_rate)

        for group in self.param_groups:
            group["d"] = d
            group["d_max"] = d_max
            group["d_hat"] = d_hat
            group["d_numerator"] = d_numerator + delta_numerator
            group["d_denom"] = d_denom

        # ---- 第二遍：用更新后的 d 做参数更新（dlr 沿用本步开头算的，与原版一致） ----
        for group in self.param_groups:
            decay = group["weight_decay"]
            decouple = group["decouple"]
            eps = group["eps"]
            if group["lr"] == 0.0:
                continue  # 冻结组：不建/不更新参数
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "step" not in state:
                    continue  # group_lr==0 的冻结组没建状态
                state["step"] += 1
                exp_avg_sq = state["exp_avg_sq"]
                denom = exp_avg_sq.sqrt().add_(d * eps)
                if decay != 0 and decouple:
                    # p *= (1 - decay*dlr)：等价于参考实现的 add_(p, alpha=-decay*dlr)，
                    # 但绕开 DML 上 add_ 的 alpha bug
                    p.mul_(1.0 - decay * dlr)
                if beta1 > 0:
                    p.addcdiv_(state["exp_avg"], denom, value=-dlr)
                else:
                    p.addcdiv_(p.grad, denom, value=-dlr * d)
            group["k"] = group["k"] + 1
        return loss
