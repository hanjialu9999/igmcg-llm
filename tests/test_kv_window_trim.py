"""10-20 KV 裁窗口（TransformerModel.set_kv_window_trim）：增量解码时滑窗层 present 只留最近 window 个 token。

序列长于窗口时，裁与不裁、与全量前向的输出一致；RoPE / Controller 的绝对位置改由 _kv_abs_pos 计数。
"""

import pytest
import torch

from models.transformer import TransformerModel

W = 5
X = torch.randint(0, 50, (2, 24), generator=torch.Generator().manual_seed(3))
R58 = dict(attn_window=W, alibi=True, alibi_learnable=True, alibi_mem_offset=True, rope_dim_fraction=0.5,
           value_relative_coding=True, value_relative_safe_pow=True, char_merge=True,
           char_merge_incremental_buffer=True, output_gate=True)
CTRL = dict(controller=True, controller_direction_causal=True, controller_chunk_scan=True,
            controller_causal_memory=True)


def _build(**kw):
    base = dict(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128,
                max_seq_length=32, gradient_checkpointing=False)
    base.update(kw)
    torch.manual_seed(0)
    m = TransformerModel(**base).eval()
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():  # 放开零初始化的参数（Controller 输出投影、门等），否则测不出这些路径
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    return m


def _kv_len(p):
    kv = p.attn_kv if hasattr(p, 'attn_kv') else p[0]
    return kv[0].size(2)


def _incremental(m, x, first=3, step=1):
    y, past = m(x[:, :first], use_cache=True)
    ys = [y]
    for t in range(first, x.size(1), step):
        y, past = m(x[:, t:t + step], past_key_values=past, use_cache=True)
        ys.append(y)
    return torch.cat(ys, dim=1), past


@pytest.mark.parametrize('kw,tol', [
    (R58, 1e-4),
    (dict(R58, **CTRL), 1e-4),
    (dict(R58, **CTRL, controller_gate=True), 1e-4),
    (dict(R58, kv_cache_int8=True), 5e-2),
])
def test_trim_matches_full_and_untrimmed(kw, tol):
    m = _build(**kw)
    with torch.no_grad():
        full = m(X)
        off, past_off = _incremental(m, X)
        assert m.set_kv_window_trim(True) == 3
        on, past_on = _incremental(m, X)
    assert all(_kv_len(p) == X.size(1) for p in past_off)
    assert all(_kv_len(p) == W for p in past_on)
    assert (off - full).abs().max().item() < tol
    assert (on - full).abs().max().item() < tol
    if not kw.get('kv_cache_int8'):
        assert (on - off).abs().max().item() < 1e-5


def test_trim_chunked_and_new_sequence_resets_position():
    # 多 token 增量步：VRC / Controller 开时本来就与全量差 2e-4 / 3e-2（不裁也一样，另案），这里只比裁与不裁
    m = _build(**R58, **CTRL)
    x2 = (X + 11) % 50
    with torch.no_grad():
        full2 = m(x2)
        a_off, _ = _incremental(m, X, first=7, step=4)
        m.set_kv_window_trim(True)
        a_on, _ = _incremental(m, X, first=7, step=4)
        b, _ = _incremental(m, x2)  # 接着换新序列：位置计数应从 0 重来
    assert (a_on - a_off).abs().max().item() < 1e-5
    assert (b - full2).abs().max().item() < 1e-4
    assert m._kv_abs_pos == X.size(1)


def test_global_layers_not_trimmed():
    m = _build(**dict(R58, attn_window=0))
    with torch.no_grad():
        full = m(X)
        assert m.set_kv_window_trim(True) == 0
        on, past = _incremental(m, X)
    assert all(_kv_len(p) == X.size(1) for p in past)
    assert (on - full).abs().max().item() < 1e-4
    assert m.set_kv_window_trim(False) == 0 and not m._kv_window_trim
