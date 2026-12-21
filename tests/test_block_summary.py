# -*- coding: utf-8 -*-
"""块摘要注意力旁路（候选 A）回归测试。

覆盖：默认关 + 配置贯通；输出零初始化（起步恒等）；严格因果（改未来 token 不改过去 logits）；
全量 vs 增量逐 token 的 parity；反传梯度有限。
"""
import torch

try:
    import torch_directml  # noqa: F401
except Exception:
    pass

from models.model_config import ModelConfig
from models.transformer import TransformerModel

BASE = dict(vocab_size=60, embedding_dim=64, num_heads=4, num_layers=2, hidden_dim=128,
            max_seq_length=32, attn_window=8, attn_soft_window=True, alibi=True)


def _model(**kw):
    torch.manual_seed(0)
    return TransformerModel.from_config(ModelConfig.from_dict(dict(BASE, **kw))).eval()


def test_default_off_and_plumbed():
    assert ModelConfig(vocab_size=60, embedding_dim=64, num_heads=4, num_layers=2,
                       hidden_dim=128, max_seq_length=32).block_summary is False
    m = _model()
    assert m._block_summary_layers == []
    m2 = _model(block_summary=True, block_summary_size=8, block_summary_dim=16)
    assert len(m2._block_summary_layers) == 2
    assert all(layer.block_summary.block_size == 8 for layer in m2._block_summary_layers)


def test_zero_init_output_identity():
    m = _model(block_summary=True, block_summary_dim=16)
    for layer in m._block_summary_layers:
        assert torch.count_nonzero(layer.block_summary.out.weight) == 0


def test_causal_future_does_not_change_past():
    m = _model(block_summary=True, block_summary_dim=16)
    torch.manual_seed(1)
    ids = torch.randint(0, 60, (1, 24))
    ids2 = ids.clone()
    ids2[:, 16:] = torch.randint(0, 60, (1, 8))
    with torch.no_grad():
        a = m(ids)
        b = m(ids2)
    assert torch.allclose(a[:, :16], b[:, :16], atol=1e-5), (a[:, :16] - b[:, :16]).abs().max()


def test_prefix_incremental_parity():
    m = _model(block_summary=True, block_summary_size=4, block_summary_dim=16)
    torch.manual_seed(2)
    ids = torch.randint(0, 60, (1, 20))
    with torch.no_grad():
        full = m(ids)
        first, presents = m(ids[:, :7], use_cache=True)
        outs = [first]
        for t in range(7, 20):
            lg, presents = m(ids[:, t:t + 1], past_key_values=presents, use_cache=True)
            outs.append(lg)
        inc = torch.cat(outs, dim=1)
    diff = (full - inc).abs().max().item()
    assert diff < 1e-4, f"parity diff {diff:.2e}"


def test_backward_finite():
    m = _model(block_summary=True, block_summary_dim=16)
    m.train()
    # 输出投影零初始化 → 起步恒等，此时分支梯度本就为 0；先扰动一下才能验反向通路
    with torch.no_grad():
        for layer in m._block_summary_layers:
            layer.block_summary.out.weight.normal_(0, 0.02)
    torch.manual_seed(3)
    ids = torch.randint(0, 60, (2, 16))
    logits = m(ids)
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 60), ids[:, 1:].reshape(-1))
    loss.backward()
    for layer in m._block_summary_layers:
        g = layer.block_summary.q.weight.grad
        assert g is not None and torch.isfinite(g).all()
    assert torch.isfinite(loss)
