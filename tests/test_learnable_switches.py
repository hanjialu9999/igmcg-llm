"""10-20 R67 逐 token 跳层 / R68 注意力头开关 / R69 VRC 每层开关：都走 models/hard_gate.py（训练 Gumbel 采样 +
直通梯度 + 随机强制开 / 关，评测 z>0），init 偏置 +3 ≈ 全开，成本按开的概率罚。
"""

import pytest
import torch

from models.model_config import ModelConfig
from models.transformer import TransformerModel

X = torch.randint(0, 50, (2, 24), generator=torch.Generator().manual_seed(3))
DIMS = dict(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128, max_seq_length=32)
R58 = dict(attn_window=5, alibi=True, alibi_learnable=True, alibi_mem_offset=True, rope_dim_fraction=0.5,
           value_relative_coding=True, value_relative_safe_pow=True, value_relative_matmul=True, output_gate=True)
ALL = dict(layer_skip_gate=True, attn_head_gate=True, vrc_gate=True)


def _build(**kw):
    base = dict(DIMS, gradient_checkpointing=False, **R58)
    base.update(kw)
    torch.manual_seed(0)
    m = TransformerModel(**base).eval()
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    return m


def _incremental(m, x, first=3):
    y, past = m(x[:, :first], use_cache=True)
    ys = [y]
    for t in range(first, x.size(1)):
        y, past = m(x[:, t:t + 1], past_key_values=past, use_cache=True)
        ys.append(y)
    return torch.cat(ys, dim=1)


def _mix(m):
    """跳层门约一半位置开；第 1 层关 2 个头；第 0 层关 VRC。"""
    with torch.no_grad():
        for r in m.layer_skip_routers:
            r.bias.zero_()
        m._head_gate_layers[1].head_gate_z[:2] = -3.0
        m._vrc_gate_layers[0].vrc_gate_z.fill_(-3.0)


def test_config_and_init():
    cfg = ModelConfig.from_dict(dict(DIMS, **R58, **ALL, layer_skip_cost=0.1, attn_head_force_close=0.05))
    m = TransformerModel.from_config(cfg)
    assert len(m.layer_skip_routers) == 2
    assert all(torch.all(r.weight == 0) and r.bias.item() == 3.0 for r in m.layer_skip_routers)
    assert len(m._head_gate_layers) == len(m._vrc_gate_layers) == 3
    assert torch.all(m._head_gate_layers[0].head_gate_z == 3.0) and m._head_gate_layers[0].head_gate_force == (0.0, 0.05)
    assert m.gate_costs == pytest.approx({'layer_skip': 0.2, 'head': 0.12, 'vrc': 0.03})
    with pytest.raises(ValueError):
        _build(vrc_gate=True, value_relative_coding=False)
    with pytest.raises(ValueError):
        _build(layer_skip_gate=True, num_layers=1)
    with pytest.raises(ValueError):
        _build(attn_head_gate=True, attn_head_force_open=0.7, attn_head_force_close=0.7)


def test_init_open_equals_plain_model():
    m = _build(**ALL)
    ref = _build()
    ref.load_state_dict(m.state_dict(), strict=False)
    with torch.no_grad():
        assert (m(X) - ref(X)).abs().max().item() < 1e-5  # x_in + 1·(x − x_in) 有舍入，不逐位相等


def test_closed_switches_cut_their_part():
    m = _build(**ALL)
    with torch.no_grad():
        for r in m.layer_skip_routers:
            r.bias.fill_(-10.0)
        m.layer_skip_routers[0].weight.zero_()
        m.layer_skip_routers[1].weight.zero_()
        a = m(X)
        m.blocks[2].attn.qkv.weight.add_(1.0)  # 全跳的层改权重不影响输出
        assert torch.equal(a, m(X))
        for r in m.layer_skip_routers:
            r.bias.fill_(3.0)
        m._head_gate_layers[1].head_gate_z.fill_(-3.0)
        b = m(X)
        m._head_gate_layers[1].qkv.weight.add_(1.0)  # 头全关的层改 q/k/v 不影响输出
        assert torch.equal(b, m(X))
        m._vrc_gate_layers[0].vrc_gate_z.fill_(-3.0)
        c = m(X)
        m._vrc_gate_layers[0].value_rel_lambda.fill_(0.0)  # VRC 关 = λ 为 0
        assert torch.allclose(c, m(X), atol=1e-6)


@pytest.mark.parametrize('kw', [{}, dict(controller=True, controller_direction_causal=True,
                                         controller_chunk_scan=True, controller_causal_memory=True)])
def test_full_vs_incremental(kw):
    m = _build(**ALL, **kw)
    _mix(m)
    with torch.no_grad():
        full = m(X)
        p = m.gate_means()['layer_skip'].item()
        inc = _incremental(m, X)
    assert 0.2 < p < 0.8
    assert (inc - full).abs().max().item() < 1e-4


def test_gradients_from_loss_and_cost():
    m = _build(**ALL)
    _mix(m)
    m.train()
    m(X).float().pow(2).mean().backward()
    assert m.layer_skip_routers[0].weight.grad.abs().sum() > 0
    assert all(a.head_gate_z.grad.abs().sum() > 0 for a in m._head_gate_layers)
    assert all(a.vrc_gate_z.grad.abs().sum() > 0 for a in m._vrc_gate_layers)
    m.zero_grad()
    m(X)
    assert set(m.gate_means()) == {'layer_skip', 'head', 'vrc'}
    m.gate_cost_loss().backward()
    assert all(r.bias.grad.item() > 0 for r in m.layer_skip_routers)  # 成本只往关推
    assert all((a.head_gate_z.grad > 0).all() and a.vrc_gate_z.grad.item() > 0 for a in m._head_gate_layers)


def test_force_and_train_sampling():
    m = _build(layer_skip_gate=True, layer_skip_force_close=1.0)
    ref = _build(layer_skip_gate=True)
    with torch.no_grad():
        for r in ref.layer_skip_routers:
            r.bias.fill_(-30.0)
            r.weight.zero_()
        ref.load_state_dict({k: v for k, v in m.state_dict().items() if 'layer_skip' not in k}, strict=False)
        m.train()
        ref.train()
        assert torch.allclose(m(X), ref(X), atol=1e-6)  # 训练全强制跳 = 全关
        m.eval()
        assert (m(X) - ref(X)).abs().max().item() > 1e-3  # 评测不强制
        h = _build(attn_head_gate=True)
        h.train()
        torch.manual_seed(1)
        a = h(X)
        torch.manual_seed(2)
        b = h(X)
        torch.manual_seed(1)
        assert torch.equal(a, h(X))
    assert (a - b).abs().max().item() > 0  # 训练按 (样本,头) 采样，偶尔关头


def test_no_future_leak():
    m = _build(**ALL)
    _mix(m)
    x2 = X.clone()
    x2[:, 9:] = (x2[:, 9:] + 7) % 50
    with torch.no_grad():
        assert (m(X)[:, :9] - m(x2)[:, :9]).abs().max().item() < 1e-5
