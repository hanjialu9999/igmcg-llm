"""R70（10-21）控制器门修稳：bias_init / zcap / norm / bypass / 校验 / config / train_epoch 调度。"""

import math
import sys

sys.path.insert(0, r"F:\Projects\igmcg-llm")

import pytest
import torch

from models.model_config import ModelConfig
from models.transformer import TransformerModel

BASE = dict(
    vocab_size=50,
    embedding_dim=64,
    num_heads=4,
    num_layers=3,
    hidden_dim=128,
    max_seq_length=32,
    gradient_checkpointing=False,
    controller=True,
    controller_layers=1,
    controller_mem_slots=4,
    controller_direction=True,
    controller_film=True,
    controller_memory_compress=True,
    controller_direction_causal=True,
    controller_causal_memory=True,
    controller_chunk_scan=True,
    controller_gate=True,
    controller_gate_hard=True,
    controller_gate_force_open=0.0,
    controller_gate_force_close=0.0,
)

X = torch.randint(0, 50, (2, 16), generator=torch.Generator().manual_seed(7))


def _model(**kw):
    args = dict(BASE)
    args.update(kw)
    torch.manual_seed(0)
    return TransformerModel(**args)


def test_bias_init_applied():
    m = _model(controller_gate_bias_init=3.0)
    assert torch.equal(
        m.controller_gate_proj.bias, torch.full_like(m.controller_gate_proj.bias, 3.0)
    )


def test_zcap_clamps_z_and_grads_finite():
    m = _model(controller_gate_zcap=10.0).train()
    with torch.no_grad():
        m.controller_gate_proj.bias.fill_(1000.0)
    m._gate_diag = True
    out = m(X)
    assert m._gate_diag_vals is not None
    zmin, zmax, x_rms = m._gate_diag_vals
    assert torch.isfinite(zmin) and torch.isfinite(zmax) and torch.isfinite(x_rms)
    assert float(zmax) <= 10.0 + 1e-6 and float(zmin) >= -10.0 - 1e-6
    out.float().pow(2).mean().backward()
    bad = [
        n
        for n, p in m.named_parameters()
        if p.grad is not None and not bool(torch.isfinite(p.grad).all())
    ]
    assert bad == []


def test_norm_gives_unit_rms_gate_input():
    m = _model(controller_gate_norm=True).train()
    seen = []
    h = m.controller_gate_proj.register_forward_pre_hook(
        lambda mod, inp: seen.append(inp[0].detach())
    )
    try:
        m(X)
    finally:
        h.remove()
    assert len(seen) == 1
    rms = seen[0].float().pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_bypass_open_gate_no_cost_no_grad():
    m = _model().train()
    assert m.gate_costs.get("controller", 0.0) > 0
    m._ctrl_gate_bypass = True
    out = m(X)
    assert torch.equal(m._ctrl_gate_last, torch.ones_like(m._ctrl_gate_last))
    assert "controller" not in m._gate_values
    assert m.gate_cost_loss() is None
    out.float().pow(2).mean().backward()
    g = m.controller_gate_proj.weight.grad
    assert g is None or bool((g == 0).all())


def test_validation_errors():
    kw = dict(BASE)
    kw.update(
        controller_gate=False, controller_gate_hard=False, controller_gate_zcap=10.0
    )
    with pytest.raises(ValueError):
        TransformerModel(**kw)
    with pytest.raises(ValueError):
        _model(controller_gate_zcap=-1.0)


def test_config_roundtrip_to_model():
    mc = dict(
        vocab_size=50,
        embedding_dim=64,
        num_heads=4,
        num_layers=3,
        hidden_dim=128,
        max_seq_length=32,
        controller=True,
        controller_gate=True,
        controller_gate_norm=True,
        controller_gate_zcap=7.5,
        controller_gate_bias_init=2.0,
    )
    cfg = ModelConfig.from_dict(mc)
    assert cfg.controller_gate_norm is True
    assert cfg.controller_gate_zcap == 7.5
    assert cfg.controller_gate_bias_init == 2.0
    m = TransformerModel.from_config(cfg)
    assert m.controller_gate_norm is True
    assert m.controller_gate_zcap == 7.5
    assert m.controller_gate_bias_init == 2.0
    assert torch.allclose(
        m.controller_gate_proj.bias, torch.full_like(m.controller_gate_proj.bias, 2.0)
    )


class _DS(torch.utils.data.Dataset):
    def __len__(self):
        return 16

    def __getitem__(self, i):
        x = torch.randint(0, 50, (12,), generator=torch.Generator().manual_seed(i))
        return {"input_ids": x, "target_ids": x}


def test_train_epoch_bypass_ramp_diag(capsys):
    from torch.utils.data import DataLoader
    from scripts.train import train_epoch

    m = _model().train()
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    flags = []
    h = m.register_forward_pre_hook(
        lambda mod, inp: flags.append(bool(mod._ctrl_gate_bypass))
    )
    try:
        train_epoch(
            m,
            DataLoader(_DS(), batch_size=2),
            opt,
            torch.nn.CrossEntropyLoss(),
            "cpu",
            1,
            base_lr=0.01,
            warmup_steps=0,
            lr_schedule="constant",
            show_progress=False,
            grad_accum_steps=1,
            use_amp=False,
            gate_cost_lambda=0.1,
            gate_bypass_frac=0.5,
            gate_cost_ramp_frac=0.25,
            diag_every=2,
        )
    finally:
        h.remove()

    assert len(flags) == 8
    assert all(flags[:4]) and not any(flags[4:])
    assert m._ctrl_gate_bypass is False and m._gate_diag is False

    lines = [ln for ln in capsys.readouterr().out.splitlines() if "[diag]" in ln]
    assert len(lines) == 4
    lams = [float(ln.split(" lam ")[1].split()[0]) for ln in lines]
    assert lams == sorted(lams)
    assert math.isclose(lams[-1], 0.1, rel_tol=1e-6, abs_tol=1e-9)


def test_train_epoch_diag_z_with_alternating_controller(capsys):
    """10-21：打印步全落在控制器关步（r70 一步开一步关、diag_every 偶数）时仍要有区间内开步的 z。"""
    from torch.utils.data import DataLoader
    from scripts.train import train_epoch

    m = _model().train()
    train_epoch(m, DataLoader(_DS(), batch_size=2), torch.optim.SGD(m.parameters(), lr=0.01),
                torch.nn.CrossEntropyLoss(), "cpu", 1, base_lr=0.01, warmup_steps=0,
                lr_schedule="constant", show_progress=False, grad_accum_steps=1, use_amp=False,
                enhancement_schedule=[{"controller": True}, {"controller": False}], diag_every=2)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "[diag]" in ln]
    assert len(lines) == 4
    assert all(" z[" in ln and "x_rms" in ln for ln in lines)
    assert m._gate_diag is False and m._gate_diag_vals is None
