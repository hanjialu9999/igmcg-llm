"""12-23 控制器能力/低代价优化回归测试。

1. direction_causal：torch.cumsum 替代 tril@x（DML 原生无回退，前向/反向逐位等价）。
2. controller_input_source：'embedding'（默认=旧行为逐位不变）/ 'block0'（读主干第 0 层
   上下文输出，零新增参数、旧 checkpoint 兼容），含训练/增量解码 parity 与 DML 无回退。
"""
import warnings

import pytest
import torch

try:
    import torch_directml  # noqa: F401  提前注册 DML 后端
except Exception:
    pass

from models.model_config import ModelConfig
from models.transformer import TransformerModel


def _cfg(**overrides):
    d = dict(
        vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128,
        max_seq_length=32, controller=True, gradient_checkpointing=False,
        controller_direction_causal=True, controller_chunk_scan=True,
        controller_causal_memory=True,
    )
    d.update(overrides)
    return ModelConfig.from_dict(d)


def _build_nonzero(**overrides):
    """放开零初始化的 Controller 输出投影，确保测出的信号与梯度确实是控制器贡献。"""
    torch.manual_seed(7)
    m = TransformerModel.from_config(_cfg(**overrides)).eval()
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        c = m.controller
        c.mem_proj.weight.copy_(torch.randn(c.mem_proj.weight.shape, generator=g) * 0.3)
        c.direction_proj.weight.copy_(torch.randn(c.direction_proj.weight.shape, generator=g) * 0.1)
        for proj in c.film_projs:
            if isinstance(proj, torch.nn.Linear):
                proj.weight.copy_(torch.randn(proj.weight.shape, generator=g) * 0.05)
    return m


def _dev():
    try:
        import torch_directml
        return [torch.device('cpu'), torch_directml.device()]
    except Exception:
        return [torch.device('cpu')]


# ============================================================
# 1. direction_causal cumsum 等价性与 DML 无回退
# ============================================================

@pytest.mark.parametrize('dev', _dev())
def test_cumsum_matches_tril_matmul_fwd_bwd(dev):
    B, T, D = 2, 16, 64
    torch.manual_seed(0)
    x = torch.randn(B, T, D, device=dev, requires_grad=True)
    tri = torch.tril(torch.ones(T, T)).to(dev)
    y_ref = torch.matmul(tri, x)
    y_new = torch.cumsum(x, dim=1)
    assert (y_ref - y_new).abs().max().item() < 1e-5  # CPU fp32 累加误差 ~1.9e-6；DML 实测 0.0
    y_ref.sum().backward(retain_graph=True)
    g_ref = x.grad.clone()
    x.grad = None
    y_new.sum().backward()
    assert (g_ref - x.grad).abs().max().item() < 1e-6


def test_controller_direction_causal_no_prefix_tri_cache():
    m = _build_nonzero()
    assert not hasattr(m.controller, '_prefix_tri_cache')
    x = torch.randint(0, 50, (2, 12))
    assert torch.isfinite(m(x)).all()


# ============================================================
# 2. controller_input_source 配置与校验
# ============================================================

def test_input_source_default_and_validation():
    assert _cfg().controller_input_source == 'embedding'
    assert TransformerModel.from_config(_cfg()).controller_input_source == 'embedding'
    with pytest.raises(AssertionError):
        _cfg(controller_input_source='bad')
    with pytest.raises(AssertionError):
        _cfg(controller_input_source='block0', num_layers=1)
    with pytest.raises(ValueError):
        TransformerModel(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=2,
                         hidden_dim=128, max_seq_length=32,
                         controller_input_source='block0', controller=False)
    with pytest.raises(ValueError):
        TransformerModel(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=1,
                         hidden_dim=128, max_seq_length=32,
                         controller_input_source='block0', controller=True)


# ============================================================
# 3. embedding / block0 输入来源正确性
# ============================================================

@pytest.mark.parametrize('source', ['embedding', 'block0'])
def test_controller_receives_expected_input(source):
    m = _build_nonzero(controller_input_source=source)
    x = torch.randint(0, 50, (2, 10))
    captured = {}
    orig = m.controller.forward

    def spy(*args, **kwargs):
        captured['external_input'] = kwargs.get('external_input')
        return orig(*args, **kwargs)

    m.controller.forward = spy
    hooked = []

    def hook(_mod, _inp, out):
        hooked.append(out[0] if isinstance(out, tuple) else out)

    h = m.blocks[0].register_forward_hook(hook)
    try:
        with torch.no_grad():
            m(x)
    finally:
        h.remove()
        m.controller.forward = orig
    assert len(hooked) == 1
    ext = captured['external_input']
    expected_emb = m.embedding(x) * (m.embedding_dim ** 0.5)
    if source == 'embedding':
        assert ext is None  # 旧路径：控制器内部自己算 embedding*sqrt(D)
        controller_in = m.controller.ln_pre(expected_emb)
        assert torch.isfinite(controller_in).all()
    else:
        assert ext is not None and ext.shape == hooked[0].shape
        assert (ext - hooked[0]).abs().max().item() < 1e-6
        # 确实不是原始词向量（第 0 层上下文化生效）
        assert (ext - expected_emb).abs().max().item() > 1e-4


@pytest.mark.parametrize('source', ['embedding', 'block0'])
def test_input_source_backward_finite(source):
    m = _build_nonzero(controller_input_source=source)
    m.train()
    x = torch.randint(0, 50, (2, 10))
    out = m(x)
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert torch.isfinite(m.controller.mem_proj.weight.grad).all()
    assert torch.isfinite(m.controller.direction_proj.weight.grad).all()


# ============================================================
# 4. 训练（全量）vs 增量解码 parity
# ============================================================

@pytest.mark.parametrize('source', ['embedding', 'block0'])
def test_input_source_full_vs_incremental_parity(source):
    m = _build_nonzero(controller_input_source=source)
    x = torch.randint(0, 50, (2, 14), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        full = m(x)
        y, past = m(x[:, :3], use_cache=True)
        ys = [y]
        for t in range(3, 14):
            y, past = m(x[:, t:t + 1], past_key_values=past, use_cache=True)
            ys.append(y)
    assert (full - torch.cat(ys, dim=1)).abs().max().item() < 1e-4


@pytest.mark.parametrize('source', ['embedding', 'block0'])
def test_input_source_with_controller_gate_parity(source):
    """r101a 同口径（硬门+信号定模长+门 RMS 归一）下全量/增量 parity。"""
    m = _build_nonzero(
        controller_input_source=source, controller_gate=True, controller_gate_hard=True,
        controller_gate_norm=True, controller_signal_norm=True)
    x = torch.randint(0, 50, (2, 14), generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        full = m(x)
        y, past = m(x[:, :3], use_cache=True)
        ys = [y]
        for t in range(3, 14):
            y, past = m(x[:, t:t + 1], past_key_values=past, use_cache=True)
            ys.append(y)
    assert (full - torch.cat(ys, dim=1)).abs().max().item() < 1e-4


@pytest.mark.parametrize('source', ['embedding', 'block0'])
def test_input_highway_x0_includes_direction(source):
    """input_highway 开启且无总门时，两源都应让 x0 = embedding 输出 + 本源 direction。"""
    m = _build_nonzero(input_highway=True, controller_gate=False,
                       controller_signal_norm=False, controller_input_source=source)
    x = torch.randint(0, 50, (2, 10))
    cap = {}
    orig_ctrl = m.controller.forward
    orig_proj = m.input_highway_proj.forward

    def ctrl_spy(*args, **kwargs):
        sig, presents = orig_ctrl(*args, **kwargs)
        cap['dir'] = sig.direction.detach()
        return sig, presents

    m.controller.forward = ctrl_spy
    # 取最后一次投影输入：block0 源下 x0 在 i==1 补进 direction 后会重算一次
    m.input_highway_proj.forward = lambda t, _o=orig_proj, _c=cap: (_c.__setitem__('x0', t.detach()), _o(t))[1]
    try:
        with torch.no_grad():
            m(x)
    finally:
        m.controller.forward = orig_ctrl
        m.input_highway_proj.forward = orig_proj
    emb = m.embedding(x) * (m.embedding_dim ** 0.5)
    direction = cap['dir']
    if direction.dim() == 2:
        direction = direction.unsqueeze(1)
    assert (cap['x0'] - (emb + direction)).abs().max().item() < 1e-6
    assert (cap['x0'] - emb).abs().max().item() > 1e-6


def test_block0_has_no_new_parameters():
    """block0 只改接线不改参数结构 → 旧 checkpoint 可直接加载。"""
    a = TransformerModel.from_config(_cfg(controller_input_source='embedding'))
    b = TransformerModel.from_config(_cfg(controller_input_source='block0'))
    assert set(a.state_dict()) == set(b.state_dict())
    with torch.no_grad():
        b.load_state_dict(a.state_dict())
    x = torch.randint(0, 50, (2, 8))
    assert torch.isfinite(b(x)).all()


# ============================================================
# 5. DML 实机无 CPU 回退
# ============================================================

def test_input_source_dml_no_cpu_fallback():
    try:
        import torch_directml
    except Exception:
        pytest.skip('torch_directml 不可用')
    dev = torch_directml.device()
    for source in ('embedding', 'block0'):
        m = _build_nonzero(controller_input_source=source).to(dev)
        x = torch.randint(0, 50, (2, 12)).to(dev)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            out = m(x)
            out.sum().backward()
        fb = [str(w.message) for w in caught if 'fall back to run on the CPU' in str(w.message)]
        assert not fb, f'controller_input_source={source} DML 回退: {fb[:2]}'
        assert torch.isfinite(out).all()
