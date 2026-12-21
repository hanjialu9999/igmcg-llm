# -*- coding: utf-8 -*-
"""奖惩 CE 的第二组测试：两组权重（w_correct/w_wrong）与两阶段切换。"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train import compute_token_loss, token_reward_ce, token_reward_ce_ab  # noqa: E402


def _batch(seed=0, n=8, v=12):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, v, generator=g), torch.randint(0, v, (n,), generator=g)


def test_ab_weights_manual():
    logits, targets = _batch(seed=5)
    ce = F.cross_entropy(logits, targets, reduction='none')
    correct = logits.argmax(-1) == targets
    w = torch.where(correct, torch.full_like(ce, 1.5), torch.full_like(ce, 1.0))
    ref = (ce * w).sum() / w.sum()
    assert torch.allclose(token_reward_ce_ab(logits, targets, -100, 1.5, 1.0), ref, atol=1e-6)
    assert torch.allclose(token_reward_ce_ab(logits, targets, -100, 1.0, 1.0),
                          F.cross_entropy(logits, targets), atol=1e-6)


def test_two_stage_switch_once():
    crit = torch.nn.CrossEntropyLoss(ignore_index=-100)
    cfg = dict(w_correct=1.5, w_wrong=1.0, switch_acc=0.3,
               switch_w_correct=1.0, switch_w_wrong=2.0)
    state = {'step': 40, 'ema': None, 'switched': False}  # 至少 41 步（3 次采样）才允许切换
    logits, targets = _batch(seed=6)
    targets[:] = logits.detach().argmax(-1)  # 全对 → acc=1.0，应立刻切换
    _, sw1 = compute_token_loss(logits, targets, crit, cfg, 0.0, state)
    assert sw1 is True and state['switched'] is True
    loss2, sw2 = compute_token_loss(logits, targets, crit, cfg, 0.0, state)
    assert sw2 is False
    assert torch.allclose(loss2, token_reward_ce_ab(logits, targets, -100, 1.0, 2.0), atol=1e-6)


def test_lambda_and_ab_agree():
    logits, targets = _batch(seed=7)
    assert torch.allclose(token_reward_ce(logits, targets, -100, 0.3333),
                          token_reward_ce_ab(logits, targets, -100, 1 - 0.3333, 1 + 0.3333), atol=1e-6)
