"""12-22 提速：Controller chunk_wy 块长可配（controller_chunk_size，默认 16=旧行为）。

验收点：
  - 默认值 16 保持向后兼容（旧配置不写该键时 Controller mixer.chunk_size == 16）
  - C=16 与 C=32 前向/反向数值等价（fp32 误差 ≤1e-5）
  - α→1 时 C=32 前向/反向有限
  - ModelConfig 校验非法值
"""
import pytest
import torch

try:
    import torch_directml  # noqa: F401  提前注册 DML 后端
except Exception:
    pass

from models.model_config import ModelConfig
from models.transformer import TransformerModel


def _base_dict(**overrides):
    d = {
        'vocab_size': 100, 'embedding_dim': 32, 'num_heads': 4, 'num_layers': 2,
        'hidden_dim': 64, 'max_seq_length': 64,
        'controller': True, 'controller_layers': 1, 'controller_chunk_scan': True,
    }
    d.update(overrides)
    return d


def _build(controller_chunk_size, seed=42):
    torch.manual_seed(seed)
    mc = ModelConfig.from_dict(_base_dict(controller_chunk_size=controller_chunk_size))
    return TransformerModel.from_config(mc)


def test_default_chunk_size_backward_compat():
    mc = ModelConfig.from_dict(_base_dict())
    assert mc.controller_chunk_size == 16
    m = TransformerModel.from_config(mc)
    assert m.controller.mixers[0].chunk_size == 16


@pytest.mark.parametrize('invalid', [0, -1])
def test_invalid_chunk_size(invalid):
    with pytest.raises(AssertionError):
        ModelConfig.from_dict(_base_dict(controller_chunk_size=invalid))


@pytest.mark.parametrize('alpha_logit', [-2.0, 4.6])
def test_chunk_size_32_matches_16(alpha_logit):
    m16, m32 = _build(16), _build(32)
    m32.load_state_dict(m16.state_dict())
    m16.eval()
    m32.eval()
    gdn16, gdn32 = m16.controller.mixers[0], m32.controller.mixers[0]
    assert gdn16.chunk_size == 16 and gdn32.chunk_size == 32
    with torch.no_grad():
        go = gdn16._gate_out
        gdn16.alpha_beta_proj.bias[:go].fill_(alpha_logit)
        gdn32.alpha_beta_proj.bias[:go].fill_(alpha_logit)

    x = torch.randn(2, 37, 32)
    o16, _ = gdn16(x)
    o32, _ = gdn32(x)
    assert torch.isfinite(o16).all() and torch.isfinite(o32).all()
    assert (o16 - o32).abs().max().item() < 1e-5

    o16.mean().backward()
    o32.mean().backward()
    g16 = gdn16.alpha_beta_proj.weight.grad
    g32 = gdn32.alpha_beta_proj.weight.grad
    assert torch.isfinite(g16).all() and torch.isfinite(g32).all()
    assert (g16 - g32).abs().max().item() < 1e-5
