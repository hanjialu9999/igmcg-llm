"""R59（10-20）controller_gate：主干第 0 层输出逐位置算一个总门 g，三路 Controller 信号共用。

direction 改加在第 1 层输入（×g）、FiLM（i>0）γ/β ×g、mem_kv（i>0）记忆列 logits + log g；
第 0 层记忆列不受门控。init w=b=0 → g=0.5。
"""

import pytest
import torch
import torch.nn as nn

from models.memory import MemoryBank
from models.model_config import ModelConfig
from models.transformer import TransformerModel


def _build(gate=True, **kw):
    cfg = ModelConfig(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128,
                      max_seq_length=32, controller=True, gradient_checkpointing=False,
                      controller_direction_causal=True, controller_chunk_scan=True,
                      controller_causal_memory=True, controller_gate=gate, **kw)
    m = TransformerModel.from_config(cfg).eval()
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():  # 放开零初始化的输出投影，否则测不出三路信号
        c = m.controller
        c.mem_proj.weight.copy_(torch.randn(c.mem_proj.weight.shape, generator=g) * 0.3)
        c.direction_proj.weight.copy_(torch.randn(c.direction_proj.weight.shape, generator=g) * 0.1)
        for proj in c.film_projs:
            if isinstance(proj, nn.Linear):
                proj.weight.copy_(torch.randn(proj.weight.shape, generator=g) * 0.05)
        if gate:
            m.controller_gate_proj.weight.copy_(torch.randn(m.controller_gate_proj.weight.shape, generator=g) * 0.5)
    return m


X = torch.randint(0, 50, (2, 20), generator=torch.Generator().manual_seed(1))


def test_default_off_and_init_half():
    assert not hasattr(_build(gate=False), 'controller_gate_proj')
    cfg = ModelConfig(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128,
                      max_seq_length=32, controller=True, controller_gate=True)
    m = TransformerModel.from_config(cfg).eval()
    with torch.no_grad():
        m(X)
    assert m._ctrl_gate_last.shape == (2, 20, 1)
    assert torch.allclose(m._ctrl_gate_last, torch.full_like(m._ctrl_gate_last, 0.5))
    m._rt_controller = False
    with torch.no_grad():
        m(X)
    assert m._ctrl_gate_last is None


def test_gate_full_vs_incremental_parity():
    m = _build()
    with torch.no_grad():
        full = m(X)
        y, past = m(X[:, :3], use_cache=True)
        ys = [y]
        for t in range(3, 20):
            y, past = m(X[:, t:t + 1], past_key_values=past, use_cache=True)
            ys.append(y)
    assert (full - torch.cat(ys, dim=1)).abs().max().item() < 1e-4


def test_gate_no_future_leak():
    m = _build()
    x2 = X.clone()
    x2[:, 6:] = (x2[:, 6:] + 7) % 50
    with torch.no_grad():
        assert (m(X)[:, :6] - m(x2)[:, :6]).abs().max().item() < 1e-5


def _perturb_dir_film(m):
    with torch.no_grad():
        m.controller.direction_proj.weight.add_(0.5)
        for proj in m.controller.film_projs:
            if isinstance(proj, nn.Linear):
                proj.weight.add_(0.2)


@pytest.mark.parametrize('bias,changes', [(-60.0, False), (0.0, True)])
def test_closed_gate_blocks_direction_and_film(bias, changes):
    m = _build()
    with torch.no_grad():
        m.controller_gate_proj.weight.zero_()
        m.controller_gate_proj.bias.fill_(bias)
        a = m(X)
        _perturb_dir_film(m)
        b = m(X)
    d = (a - b).abs().max().item()
    assert (d > 1e-3) if changes else (d < 1e-6)


@pytest.mark.parametrize('positional', [False, True])
@pytest.mark.parametrize('meta', [None, {'retrieval_gate': torch.tensor(0.3)}])
def test_inject_memory_logit_bias(positional, meta):
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 4, 10, 16), torch.randn(2, 4, 10, 16), torch.randn(2, 4, 10, 16)
    mk, mv = torch.randn(2, 3, 16), torch.randn(2, 3, 16)
    if positional:
        mk, mv = mk.unsqueeze(1).expand(-1, 10, -1, -1), mv.unsqueeze(1).expand(-1, 10, -1, -1)
    lg = torch.nn.functional.logsigmoid(torch.randn(2, 10, 1))
    meta_g = dict(meta or {}, mem_logit_bias=lg)
    k0, v0, b0 = MemoryBank.inject_memory(q, k, v, mk, mv, meta, -1e9)
    k1, v1, b1 = MemoryBank.inject_memory(q, k, v, mk, mv, meta_g, -1e9)
    assert torch.equal(k0, k1) and torch.equal(v0, v1)
    ref = lg.unsqueeze(1) if b0 is None else b0 + lg.unsqueeze(1)
    assert b1.shape == (2, 4, 10, 3)
    assert (b1 - ref).abs().max().item() < 1e-6
    assert 'mem_logit_bias' in meta_g  # 不改调用方的 meta


def test_gate_grad_flows():
    m = _build().train()
    m(X).float().pow(2).mean().backward()
    assert m.controller_gate_proj.weight.grad.abs().sum().item() > 0


def test_gate_cost_loss_registry():
    # R60：门成本罚 = 单价·mean(g)；Controller 关步 / 门控关时 None；梯度把门往小推
    m = _build(controller_gate_cost=0.5).train()
    assert m.gate_costs == {'controller': 0.5}
    m(X)
    g = m._ctrl_gate_last
    gc = m.gate_cost_loss()
    assert abs(gc.item() - 0.5 * g.mean().item()) < 1e-6
    assert abs(m.gate_means()['controller'].item() - g.mean().item()) < 1e-6
    gc.backward()
    assert m.controller_gate_proj.bias.grad.item() > 0
    m._rt_controller = False
    m(X)
    assert m.gate_cost_loss() is None and m.gate_means() == {}
    off = _build(gate=False).train()
    off(X)
    assert off.gate_costs == {} and off.gate_cost_loss() is None


@pytest.mark.parametrize('lam', [0.0, 5.0])
def test_train_epoch_gate_cost_lambda(lam):
    # λ 只进反向：λ>0 时门偏置比 λ=0 时降得更多（同种子同数据）
    from torch.utils.data import DataLoader
    from scripts.train import train_epoch

    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, i):
            x = torch.randint(0, 50, (12,), generator=torch.Generator().manual_seed(i))
            return {'input_ids': x, 'target_ids': x}

    def run(lam_):
        torch.manual_seed(0)
        m = _build().train()
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        train_epoch(m, DataLoader(_DS(), batch_size=2), opt, torch.nn.CrossEntropyLoss(), 'cpu', 1,
                    base_lr=0.1, warmup_steps=0, lr_schedule='cosine', eta_min=0.1,
                    show_progress=False, grad_accum_steps=1, use_amp=False, gate_cost_lambda=lam_)
        return m.controller_gate_proj.bias.item()

    if lam == 0.0:
        assert run(0.0) == pytest.approx(run(0.0))
    else:
        assert run(lam) < run(0.0) - 1e-3


@pytest.mark.parametrize('kw', [dict(num_layers=1), dict(memory_size=4)])
def test_gate_rejects_unsupported(kw):
    base = dict(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128,
                max_seq_length=32, controller=True, controller_gate=True)
    base.update(kw)
    with pytest.raises(ValueError):
        TransformerModel(**base)
