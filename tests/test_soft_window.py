"""10-20 R65 可学软边窗口（attn_soft_window）：滑窗层每头 w=exp(log_soft_w)，logits 加 logsigmoid((w−d)/τ)。

w 经主 loss 和窗口成本拿梯度；训练时 w 按层随机抖动，评测不抖；增量解码与全量一致，KV 裁到 w+10τ 近似等价。
"""

import pytest
import torch

from models.model_config import ModelConfig
from models.mixers import SlidingWindowCausalSelfAttention
from models.transformer import TransformerModel

W = 5
X = torch.randint(0, 50, (2, 24), generator=torch.Generator().manual_seed(3))
R58 = dict(attn_window=W, alibi=True, alibi_learnable=True, alibi_mem_offset=True, rope_dim_fraction=0.5,
           value_relative_coding=True, value_relative_safe_pow=True, output_gate=True)
CTRL = dict(controller=True, controller_direction_causal=True, controller_chunk_scan=True,
            controller_causal_memory=True, controller_gate=True)


def _build(soft=True, tau=1.0, jitter=0.0, **kw):
    base = dict(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128,
                max_seq_length=32, gradient_checkpointing=False, attn_soft_window=soft,
                attn_soft_window_tau=tau, attn_soft_window_jitter=jitter, **R58)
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


def test_config_parse_and_enable():
    cfg = ModelConfig.from_dict(dict(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128,
                                     max_seq_length=32, attn_window=W, attn_soft_window=True,
                                     attn_soft_window_jitter=0.25))
    m = TransformerModel.from_config(cfg)
    layers = [x for x in m.modules() if isinstance(x, SlidingWindowCausalSelfAttention)]
    assert len(m._soft_window_layers) == len(layers) == 3
    for a in layers:
        assert a.soft_window and a.window == 0 and a.soft_window_jitter == 0.25
        assert torch.allclose(a.soft_window_widths(), torch.full((4,), float(W)))
    assert m.soft_window_mean() == pytest.approx(W)
    off = TransformerModel.from_config(ModelConfig.from_dict(dict(vocab_size=50, embedding_dim=64, num_heads=4,
                                                                  num_layers=3, hidden_dim=128, max_seq_length=32,
                                                                  attn_window=W)))
    assert off.soft_window_mean() is None and not any(n.endswith('log_soft_w') for n, _ in off.named_parameters())
    with pytest.raises(ValueError):
        TransformerModel(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=2, hidden_dim=128,
                         max_seq_length=32, attn_soft_window=True)
    with pytest.raises(ValueError):
        _build(jitter=1.0)


def test_width_gets_main_loss_gradient_and_cost():
    m = _build()
    m.train()
    m(X).float().pow(2).mean().backward()
    assert all(a.log_soft_w.grad.abs().sum() > 0 for a in m._soft_window_layers)
    m.zero_grad()
    c = m.gate_cost_loss()
    assert c.item() == pytest.approx(0.1 * W / 32, rel=1e-5)
    c.backward()
    assert all((a.log_soft_w.grad > 0).all() for a in m._soft_window_layers)  # 成本只往小推


def test_wider_window_changes_output():
    m = _build()
    with torch.no_grad():
        a = m(X)
        for layer in m._soft_window_layers:
            layer.log_soft_w.add_(1.0)
        b = m(X)
    assert (a - b).abs().max().item() > 1e-3


def test_jitter_only_in_training():
    m = _build(jitter=0.25)
    with torch.no_grad():
        e1, e2 = m(X), m(X)
        m.train()
        torch.manual_seed(1)
        t1 = m(X)
        torch.manual_seed(2)
        t2 = m(X)
        torch.manual_seed(1)
        t1b = m(X)
    assert torch.equal(e1, e2)
    assert (t1 - t2).abs().max().item() > 1e-4
    assert torch.equal(t1, t1b)
    m0 = _build(jitter=0.0)
    with torch.no_grad():
        ev = m0(X)
        m0.train()
        assert (m0(X) - ev).abs().max().item() < 1e-5


@pytest.mark.parametrize('kw', [{}, CTRL])
def test_full_vs_incremental_and_trim(kw):
    m = _build(tau=0.5, **kw)
    with torch.no_grad():
        full = m(X)
        off = _incremental(m, X)
        assert m.set_kv_window_trim(True) == 3
        on = _incremental(m, X)
    assert m._soft_window_layers[0]._soft_trim == 10  # ceil(5 + 10·0.5)
    assert (off - full).abs().max().item() < 1e-4
    assert (on - full).abs().max().item() < 1e-3


def test_trim_recomputed_after_training_and_state_dict_roundtrip():
    m = _build(tau=0.5)
    with torch.no_grad():
        m.set_kv_window_trim(True)
        _incremental(m, X)
        assert m._soft_window_layers[0]._soft_trim == 10
        m.train()
        m(X)
        assert m._soft_window_layers[0]._soft_trim is None
        m.eval()
        for layer in m._soft_window_layers:
            layer.log_soft_w.fill_(2.0)
        ref = m(X)
    m2 = _build(tau=0.5)
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        assert torch.equal(m2(X), ref)
        m2.set_kv_window_trim(True)
        _incremental(m2, X)
    assert m2._soft_window_layers[0]._soft_trim == 13  # ceil(e^2 + 5)


def test_no_future_leak():
    m = _build(**CTRL)
    x2 = X.clone()
    x2[:, 9:] = (x2[:, 9:] + 7) % 50
    with torch.no_grad():
        assert (m(X)[:, :9] - m(x2)[:, :9]).abs().max().item() < 1e-5


def test_soft_window_bias_lookup_matches_reference():
    """12-23 长序列提速：1D 距离表 softplus + 查表展开与原 (d−w)/τ 全矩阵逐位等价（含梯度与多缓存键）。"""
    from models.hard_gate import softplus_safe

    def _ref(layer, Tq, Tkv, start_pos, mem_cols):
        dev = layer.log_soft_w.device
        qpos = torch.arange(start_pos, start_pos + Tq, device=dev, dtype=torch.float32).unsqueeze(1)
        kpos = torch.arange(-mem_cols, Tkv - mem_cols, device=dev, dtype=torch.float32).unsqueeze(0)
        d = (qpos - kpos).clamp_min(0.0)
        w = layer.soft_window_widths()
        bias = -softplus_safe((d - w.view(1, -1, 1, 1)) / layer.soft_window_tau)
        if mem_cols > 0:
            bias = bias * (torch.arange(Tkv, device=dev) >= mem_cols).to(bias.dtype)
        return bias

    a = _build(tau=0.5, jitter=0.0)._soft_window_layers[0]
    b = _build(tau=0.5, jitter=0.0)._soft_window_layers[0]
    with torch.no_grad():
        b.load_state_dict(a.state_dict())
    cases = [(24, 24, 0, 0), (24, 28, 0, 4), (7, 28, 17, 4), (32, 36, 0, 4)]
    for Tq, Tkv, start_pos, mem_cols in cases:
        got = a._soft_window_bias(Tq, Tkv, a.log_soft_w.device, start_pos, mem_cols)
        ref = _ref(b, Tq, Tkv, start_pos, mem_cols)
        assert got.shape == ref.shape == (1, 4, Tq, Tkv)
        assert (got - ref).abs().max().item() < 1e-6
    # 反向梯度亦等价（查表 scatter-add 回到 log_soft_w）
    Tq, Tkv, start_pos, mem_cols = cases[-1]
    a.log_soft_w.grad = None
    b.log_soft_w.grad = None
    a._soft_window_bias(Tq, Tkv, a.log_soft_w.device, start_pos, mem_cols).sum().backward()
    _ref(b, Tq, Tkv, start_pos, mem_cols).sum().backward()
    assert (a.log_soft_w.grad - b.log_soft_w.grad).abs().max().item() < 1e-6
