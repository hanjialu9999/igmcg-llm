"""10-20 hard_gate.softplus_safe：DML softplus 反向在输入 >~88 返回 nan（CPU 为 1）。
r64 门 z 到 −91.8 后 log g = -softplus(-z) 让约一半的步梯度非有限；软窗口 (d−w)/τ 同理。"""
import pytest
import torch
import torch.nn.functional as F

try:
    import torch_directml  # noqa: F401  与 test_round42 同：提前注册 DML 后端
except Exception:
    pass

from models.hard_gate import softplus_safe
from models.transformer import TransformerModel

XS = torch.cat([torch.linspace(-120, 120, 961), torch.tensor([20.0, 20.0001, 19.9999, 88.0, 92.0, -92.0])])


def _dml_device():
    try:
        import torch_directml
    except Exception:
        pytest.skip("torch_directml 未安装，DML 不可用")
    if not getattr(torch_directml, "is_available", lambda: False)():
        pytest.skip("DML 设备不可用")
    return torch_directml.device()


def _grad(f, x):
    x = x.clone().requires_grad_(True)
    y = f(x)
    y.sum().backward()
    return y.detach().cpu(), x.grad.cpu()


def test_cpu_bitwise_equal_to_softplus():
    y0, g0 = _grad(F.softplus, XS)
    y1, g1 = _grad(softplus_safe, XS)
    assert torch.equal(y0, y1) and torch.equal(g0, g1)


def test_dml_grad_finite_and_matches_cpu():
    dev = _dml_device()
    y_cpu, g_cpu = _grad(F.softplus, XS)
    y, g = _grad(softplus_safe, XS.to(dev))
    assert torch.isfinite(g).all()
    assert torch.allclose(y, y_cpu, atol=1e-5) and torch.allclose(g, g_cpu, atol=1e-5)


def test_dml_closed_controller_gate_grads_finite():
    """门 z≈−100（r64 现场同量级）时整模型反向在 DML 上全有限。"""
    dev = _dml_device()
    torch.manual_seed(0)
    m = TransformerModel(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128,
                         max_seq_length=32, gradient_checkpointing=False, controller=True,
                         controller_layers=1, controller_mem_slots=4, controller_direction=True,
                         controller_film=True, controller_memory_compress=True,
                         controller_direction_causal=True, controller_causal_memory=True,
                         controller_chunk_scan=True, controller_gate=True, controller_gate_hard=True,
                         controller_gate_force_open=0.1, controller_gate_force_close=0.1)
    with torch.no_grad():
        m.controller_gate_proj.bias.fill_(-100.0)
    m.to(dev).train()
    x = torch.randint(0, 50, (2, 24), generator=torch.Generator().manual_seed(3)).to(dev)
    m(x).float().pow(2).mean().backward()
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad.cpu()).all()]
    assert bad == []
    assert m.controller_gate_proj.weight.grad is not None
