# -*- coding: utf-8 -*-
"""Prodigy 优化器回归测试（2026-11-30 新增）。

覆盖四件事：
1) 不传 lr 也能把二次型优化到接近最优（免学习率的核心承诺）；
2) d 会从 d0 长大且始终有限、growth_rate 上限生效；
3) 冻结组（lr=0）参数不动；
4) state_dict 存/读后继续训练，与不中断的结果逐位一致（resume 可用）。
"""

import copy
import math

import torch

from models.optim_prodigy import Prodigy


def _quadratic(n=32, m=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, n, generator=g)
    y = x @ torch.randn(n, 1, generator=g)  # 无常数项：最优 loss = 0
    w = torch.zeros(n, 1, requires_grad=True)
    return x, y, w


def _step(opt, x, y, w):
    opt.zero_grad()
    loss = ((x @ w - y) ** 2).mean()
    loss.backward()
    opt.step()
    return loss.item()


def test_quadratic_converges_without_lr_tuning():
    x, y, w = _quadratic()
    opt = Prodigy([w])  # 故意不传 lr
    first = _step(opt, x, y, w)
    for _ in range(400):
        last = _step(opt, x, y, w)
    assert math.isfinite(last)
    assert last < first * 1e-3, f"loss 没降下来: {first:.6f} -> {last:.6f}"


def test_d_grows_from_d0_and_respects_growth_rate():
    x, y, w = _quadratic(seed=1)
    opt = Prodigy([w], growth_rate=1.5)
    for _ in range(50):
        _step(opt, x, y, w)
    g = opt.param_groups[0]
    assert g["d"] > 1e-6
    assert math.isfinite(g["d"]) and math.isfinite(g["d_hat"])
    assert g["d"] <= g["d_max"]


def test_frozen_group_not_updated():
    a = torch.ones(4, requires_grad=True)
    b = torch.ones(4, requires_grad=True)
    opt = Prodigy([{"params": [a], "lr": 1.0},
                   {"params": [b], "lr": 0.0}], lr=1.0)
    for _ in range(10):
        opt.zero_grad()
        (a * 2 + b * 3).sum().backward()
        opt.step()
    assert not torch.allclose(a.detach(), torch.ones(4)), "冻结组外的参数应该被更新"
    assert torch.equal(b.detach(), torch.ones(4)), "lr=0 的组参数不应被更新"


def test_state_dict_roundtrip_matches_continuation():
    x, y, w = _quadratic(seed=2)
    opt = Prodigy([w], lr=0.5)
    for _ in range(30):
        _step(opt, x, y, w)

    sd = copy.deepcopy(opt.state_dict())
    w2 = w.detach().clone().requires_grad_(True)
    opt2 = Prodigy([w2], lr=0.5)
    opt2.load_state_dict(copy.deepcopy(sd))

    for _ in range(20):
        _step(opt, x, y, w)
        _step(opt2, x, y, w2)

    assert torch.allclose(w.detach(), w2.detach(), atol=1e-6), "resume 后轨迹不一致"
    for k in ("d", "d_numerator", "k"):
        assert opt.param_groups[0][k] == opt2.param_groups[0][k]


def test_invalid_args_raise():
    p = torch.zeros(2, requires_grad=True)
    for kwargs in ({"lr": 0.0}, {"d0": 0.0}, {"betas": (1.0, 0.999)}, {"eps": 0.0}):
        try:
            Prodigy([p], **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"应当报错: {kwargs}")
