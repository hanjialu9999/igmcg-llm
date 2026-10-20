"""R61（10-20）controller_gate_hard + controller_signal_norm。

硬开关：前向门值只取 0/1（训练 Gumbel-sigmoid 采样 + 直通梯度，评测 z>0），关时记忆列 logits −30；
定模长：direction、FiLM γ/β 逐位置 RMS 归一后乘 exp(log_scale)，信号整体放大不改变输出。
"""

import math

import pytest
import torch
import torch.nn as nn

from models.model_config import ModelConfig
from models.transformer import TransformerModel


def _cfg(**kw):
    base = dict(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128,
                max_seq_length=32, controller=True, gradient_checkpointing=False,
                controller_direction_causal=True, controller_chunk_scan=True,
                controller_causal_memory=True, controller_gate=True)
    base.update(kw)
    return ModelConfig(**base)


def _build(hard=True, norm=True, **kw):
    torch.manual_seed(0)
    m = TransformerModel.from_config(_cfg(controller_gate_hard=hard, controller_signal_norm=norm, **kw)).eval()
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        c = m.controller
        c.mem_proj.weight.copy_(torch.randn(c.mem_proj.weight.shape, generator=g) * 0.3)
        m.controller_gate_proj.weight.copy_(torch.randn(m.controller_gate_proj.weight.shape, generator=g) * 0.5)
    return m


X = torch.randint(0, 50, (2, 20), generator=torch.Generator().manual_seed(1))


def test_defaults_off_and_requires_gate():
    m = TransformerModel.from_config(_cfg())
    assert not m.controller_gate_hard and not m.controller_signal_norm
    assert not hasattr(m, 'ctrl_dir_log_scale')
    with pytest.raises(ValueError):
        TransformerModel.from_config(_cfg(controller_gate=False, controller_gate_hard=True))


def test_norm_init_nonzero_projs_and_scale():
    m = TransformerModel.from_config(_cfg(controller_signal_norm=True))
    assert m.controller.direction_proj.weight.abs().sum() > 0
    assert all(p.weight.abs().sum() > 0 for p in m.controller.film_projs if isinstance(p, nn.Linear))
    assert m.ctrl_dir_log_scale.item() == pytest.approx(math.log(0.1))
    assert m.ctrl_film_log_scale.shape == (3, 2)


def test_eval_gate_is_binary_and_deterministic():
    m = _build()
    with torch.no_grad():
        a = m(X)
        g = m._ctrl_gate_last
        b = m(X)
    assert set(g.unique().tolist()) <= {0.0, 1.0}
    assert 0 < g.mean().item() < 1  # 随机权重下有开有关
    assert torch.equal(a, b)
    p = m._gate_values['controller']
    assert torch.equal(g, (p > 0.5).to(g.dtype))


def test_train_gate_binary_with_st_gradient():
    m = _build()
    m.train()
    torch.manual_seed(5)
    logits = m(X)
    g = m._ctrl_gate_last
    assert set(g.detach().unique().tolist()) <= {0.0, 1.0}
    (logits.float().pow(2).mean() + m.gate_cost_loss()).backward()
    assert m.controller_gate_proj.weight.grad.abs().sum() > 0
    assert m.ctrl_dir_log_scale.grad is not None and m.ctrl_film_log_scale.grad.abs().sum() > 0


def test_closed_hard_gate_blocks_direction_and_film():
    m = _build()
    with torch.no_grad():
        m.controller_gate_proj.weight.zero_()
        m.controller_gate_proj.bias.fill_(-5.0)
        a = m(X)
        m.controller.direction_proj.weight.add_(0.5)
        for proj in m.controller.film_projs:
            if isinstance(proj, nn.Linear):
                proj.weight.add_(0.2)
        b = m(X)
    assert (a - b).abs().max().item() < 1e-6


def test_signal_scale_invariant():
    m = _build(hard=False)
    with torch.no_grad():
        a = m(X)
        m.controller.direction_proj.weight.mul_(10.0)
        for proj in m.controller.film_projs:
            if isinstance(proj, nn.Linear):
                proj.weight.mul_(10.0)
                proj.bias.mul_(10.0)
        b = m(X)
        m.ctrl_dir_log_scale.add_(1.0)
        c = m(X)
    assert (a - b).abs().max().item() < 1e-4
    assert (a - c).abs().max().item() > 1e-3


@pytest.mark.parametrize('hard,norm', [(True, True), (True, False), (False, True)])
def test_full_vs_incremental_parity(hard, norm):
    m = _build(hard=hard, norm=norm)
    with torch.no_grad():
        full = m(X)
        y, past = m(X[:, :3], use_cache=True)
        ys = [y]
        for t in range(3, 20):
            y, past = m(X[:, t:t + 1], past_key_values=past, use_cache=True)
            ys.append(y)
    assert (full - torch.cat(ys, dim=1)).abs().max().item() < 1e-4


@pytest.mark.parametrize('hard', [True, False])
def test_force_open_gives_signal_when_gate_closed(hard):
    """R64：门学成全关时，强制开的位置前向为 1，门和控制器都拿到梯度；评测不受影响。"""
    m = _build(hard=hard, controller_gate_force_open=0.3, controller_gate_force_close=0.1)
    with torch.no_grad():
        m.controller_gate_proj.weight.zero_()
        m.controller_gate_proj.bias.fill_(-10.0)
        ev = m(X)
    assert m._ctrl_gate_last.abs().max().item() < 1e-3
    m.train()
    torch.manual_seed(5)
    logits = m(X)
    g = m._ctrl_gate_last.detach()
    frac = (g > 0.5).float().mean().item()
    assert 0.1 < frac < 0.5
    logits.float().pow(2).mean().backward()
    assert m.controller_gate_proj.bias.grad.abs().item() > 0
    assert m.controller.direction_proj.weight.grad.abs().sum() > 0
    m.eval()
    with torch.no_grad():
        assert torch.equal(m(X), ev)


def test_force_close_all_and_validation():
    m = _build(controller_gate_force_close=1.0)
    with torch.no_grad():
        m.controller_gate_proj.bias.fill_(10.0)
    m.train()
    m(X)
    assert m._ctrl_gate_last.detach().abs().max().item() == 0.0
    with pytest.raises(ValueError):
        TransformerModel.from_config(_cfg(controller_gate_force_open=0.7, controller_gate_force_close=0.5))
    with pytest.raises(ValueError):
        TransformerModel.from_config(_cfg(controller_gate=False, controller_gate_force_open=0.1))


def test_no_future_leak():
    m = _build()
    x2 = X.clone()
    x2[:, 6:] = (x2[:, 6:] + 7) % 50
    with torch.no_grad():
        assert (m(X)[:, :6] - m(x2)[:, :6]).abs().max().item() < 1e-5
