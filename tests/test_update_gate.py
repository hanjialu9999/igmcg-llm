"""10-20 R66 控制器可学降频（controller_update_gate）：ln_pre 输出逐位置算硬开关 u，u=0 的位置控制器不吃该 token
（各层 mixer α→1、β→0），末层输出保持上一个更新位置的值 → 信号不变；首位恒更新。成本按更新概率罚。
"""

import pytest
import torch
import torch.nn as nn

from models.model_config import ModelConfig
from models.transformer import TransformerModel

X = torch.randint(0, 50, (2, 24), generator=torch.Generator().manual_seed(3))
DIMS = dict(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128, max_seq_length=32)
CTRL = dict(controller=True, controller_direction_causal=True, controller_chunk_scan=True,
            controller_causal_memory=True, controller_update_gate=True)


def _build(**kw):
    base = dict(DIMS, gradient_checkpointing=False, **CTRL)
    base.update(kw)
    torch.manual_seed(0)
    m = TransformerModel(**base).eval()
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
        if m.controller.update_gate:
            m.controller.update_gate_proj.bias.zero_()  # 约一半位置更新
    return m


def _incremental(m, x, first=3):
    y, past = m(x[:, :first], use_cache=True)
    ys = [y]
    for t in range(first, x.size(1)):
        y, past = m(x[:, t:t + 1], past_key_values=past, use_cache=True)
        ys.append(y)
    return torch.cat(ys, dim=1)


class _Fixed(nn.Module):
    """代替 update_gate_proj：按给定 z (B,T) 输出，全量前向用。"""

    def __init__(self, z):
        super().__init__()
        self.z = z

    def forward(self, x):
        return self.z[:, :x.size(1)].unsqueeze(-1).to(x.dtype)


def _film(s):
    return s.film_per_layer[1][0]


def test_config_and_init():
    cfg = ModelConfig.from_dict(dict(DIMS, controller_update_cost=0.2, controller_update_force_open=0.05, **CTRL))
    m = TransformerModel.from_config(cfg)
    c = m.controller
    assert c.update_gate and c.update_force_open == 0.05 and c._hold_idx == c.ctrl_layers + 1
    assert torch.all(c.update_gate_proj.weight == 0) and torch.allclose(c.update_gate_proj.bias, torch.tensor([3.0]))
    assert m.gate_costs['ctrl_update'] == 0.2
    with pytest.raises(ValueError):
        _build(controller_chunk_scan=False)
    with pytest.raises(ValueError):
        _build(controller_update_force_open=0.6, controller_update_force_close=0.5)
    with pytest.raises(ValueError):
        TransformerModel(**DIMS, controller_update_gate=True)


def test_skipped_tokens_have_no_effect_and_signals_hold():
    m = _build()
    pat = torch.tensor([[1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0] * 2] * 2, dtype=torch.bool)
    m.controller.update_gate_proj = _Fixed(torch.where(pat, 5.0, -5.0))
    x2 = X.clone()
    x2[~pat] = (x2[~pat] + 7) % 50
    with torch.no_grad():
        s1, _ = m.controller(X)
        s2, _ = m.controller(x2)
    f = _film(s1)
    assert torch.equal(f[:, 1], f[:, 0]) and torch.equal(f[:, 2], f[:, 0]) and torch.equal(f[:, 9], f[:, 6])
    assert (f[:, 3] - f[:, 0]).abs().max().item() > 1e-4
    assert torch.equal(s1.mem_kv[0][:, 2], s1.mem_kv[0][:, 0])
    for a, b in [(f, _film(s2)), (s1.mem_kv[0], s2.mem_kv[0]), (s1.mem_kv[1], s2.mem_kv[1]),
                 (s1.direction, s2.direction), (s1.state[-1][0], s2.state[-1][0])]:
        assert (a - b).abs().max().item() < 1e-5


@pytest.mark.parametrize('kw', [{}, dict(controller_gate=True, controller_gate_hard=True)])
def test_full_vs_incremental(kw):
    m = _build(**kw)
    with torch.no_grad():
        frac = (m.controller(X)[0].update_prob > 0.5).float().mean().item()
        full = m(X)
        inc = _incremental(m, X)
    assert 0.2 < frac < 0.8
    assert (inc - full).abs().max().item() < 1e-4


def test_eval_deterministic_train_sampled():
    m = _build()
    with torch.no_grad():
        assert torch.equal(m(X), m(X))
        m.train()
        torch.manual_seed(1)
        a = _film(m.controller(X)[0])
        torch.manual_seed(2)
        b = _film(m.controller(X)[0])
    assert (a - b).abs().max().item() > 1e-4


def test_gate_gets_gradient_from_loss_and_cost():
    m = _build()
    m.train()
    m(X).float().pow(2).mean().backward()
    assert m.controller.update_gate_proj.weight.grad.abs().sum() > 0
    m.zero_grad()
    m(X)
    assert set(m.gate_means()) == {'ctrl_update'}
    m.gate_cost_loss().backward()
    assert m.controller.update_gate_proj.bias.grad.item() > 0  # 成本只往少更新推


def test_force_open_close():
    m = _build(controller_update_force_open=1.0)
    ref = _build(controller_update_gate=False)
    ref.load_state_dict(m.state_dict(), strict=False)
    mc = _build(controller_update_force_close=1.0)
    with torch.no_grad():
        m.train()
        ref.train()
        assert (_film(m.controller(X)[0]) - _film(ref.controller(X)[0])).abs().max().item() < 1e-5
        mc.train()
        f = _film(mc.controller(X)[0])
        assert torch.equal(f, f[:, :1].expand_as(f))  # 只有首位更新
        mc.eval()
        f2 = _film(mc.controller(X)[0])
    assert (f2 - f2[:, :1]).abs().max().item() > 1e-4  # 评测不强制


def test_tbptt_segment_and_no_future_leak():
    m = _build()
    x2 = X.clone()
    x2[:, 9:] = (x2[:, 9:] + 7) % 50
    with torch.no_grad():
        assert (m(X)[:, :9] - m(x2)[:, :9]).abs().max().item() < 1e-5
        s, _ = m.controller(X[:, :12])
        s2, _ = m.controller(X[:, 12:], init_state=s.state)
    assert _film(s2).shape == (2, 12, 64)
