# -*- coding: utf-8 -*-
"""对称奖惩 CE（training.token_reward_lambda）回归测试。

重点验证三件事：
1. λ=0 时逐位等于普通交叉熵（不改变旧行为）；
2. λ>0 时确实按"对/错"加权（对的 1−λ、错的 1+λ），且权重和归一化；
3. 用户最初设想的"直接加 ±c 常数"对梯度没有任何影响——这条写进测试当反例，
   防止以后有人按字面实现以为改了 loss 就改了学习。
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train import compute_token_loss, token_reward_ce, token_reward_ce_ab  # noqa: E402


def _batch(seed=0, n=8, v=12):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, v, generator=g, requires_grad=True)
    targets = torch.randint(0, v, (n,), generator=g)
    return logits, targets


def test_lambda_zero_equals_plain_ce():
    logits, targets = _batch()
    got = token_reward_ce(logits, targets, -100, 0.0)
    ref = F.cross_entropy(logits, targets)
    assert torch.allclose(got, ref, atol=1e-6), (got.item(), ref.item())


def test_weighting_matches_manual_formula():
    logits, targets = _batch(seed=1)
    lam = 0.4
    ce = F.cross_entropy(logits, targets, reduction='none')
    correct = logits.argmax(-1) == targets
    w = torch.where(correct, torch.full_like(ce, 1 - lam), torch.full_like(ce, 1 + lam))
    ref = (ce * w).sum() / w.sum()
    got = token_reward_ce(logits, targets, -100, lam)
    assert torch.allclose(got, ref, atol=1e-6)


def test_ignore_index_excluded():
    logits, targets = _batch(seed=2)
    targets2 = targets.clone()
    targets2[:4] = -100
    got = token_reward_ce(logits, targets2, -100, 0.3)
    ce = F.cross_entropy(logits, targets2, ignore_index=-100, reduction='none')[4:]
    correct = logits.argmax(-1)[4:] == targets2[4:]
    w = torch.where(correct, torch.full_like(ce, 0.7), torch.full_like(ce, 1.3))
    ref = (ce * w).sum() / w.sum()
    assert torch.allclose(got, ref, atol=1e-6)


def test_gradient_differs_and_finite():
    logits, targets = _batch(seed=3)
    # 随机构造下几乎全错（1/12 概率命中），权重会整体相同；显式让一半 token 答对
    targets[:4] = logits.detach()[:4].argmax(-1)
    token_reward_ce(logits, targets, -100, 0.3).backward()
    g1 = logits.grad.clone()
    logits2, targets2 = _batch(seed=3)
    targets2[:4] = logits2.detach()[:4].argmax(-1)
    F.cross_entropy(logits2, targets2).backward()
    g0 = logits2.grad
    assert torch.isfinite(g1).all()
    assert not torch.allclose(g1, g0, atol=1e-8)


def test_additive_constant_has_no_effect_on_grad():
    """反例：把 ±c 当常数加到 loss 上，梯度与不加完全相同（所以那样实现等于没做）。"""
    logits, targets = _batch(seed=4)
    ce0 = F.cross_entropy(logits, targets)
    ce0.backward()
    g0 = logits.grad.clone()

    logits2, targets2 = _batch(seed=4)
    ce = F.cross_entropy(logits2, targets2, reduction='none')
    correct = (logits2.argmax(-1) == targets2).to(ce.dtype)
    s = 2 * correct - 1
    (ce.mean() + 0.3 * s.mean()).backward()  # 用户字面版的"奖励+0.3 / 惩罚−0.3"
    assert torch.allclose(logits2.grad, g0, atol=1e-7)
