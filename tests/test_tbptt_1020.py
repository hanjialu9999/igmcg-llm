"""10-20 TBPTT：控制器 GDN 状态跨段携带（init_state）、连续打包 + 车道采样、推理位置取模。"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from models.data_utils import LaneBatchSampler, load_packed_data
from models.mixers import GatedDeltaNet
from models.model_config import ModelConfig
from models.transformer import TransformerModel


def _qkvab(T, B=2, H=3, D=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(B, H, T, D, generator=g, dtype=torch.float64) for _ in range(3))
    k = k / k.norm(dim=-1, keepdim=True)
    a = torch.sigmoid(torch.randn(B, H, T, 1, generator=g, dtype=torch.float64) * 3 + 2)
    b = torch.sigmoid(torch.randn(B, H, T, 1, generator=g, dtype=torch.float64) * 2)
    return q, k, v, a, b


@pytest.mark.parametrize('parallel', [False, True])
@pytest.mark.parametrize('T1,T2', [(16, 21), (37, 64)])
def test_scan_S0_split_equals_full(parallel, T1, T2):
    m = GatedDeltaNet(dim=24, num_heads=3, chunk_wy=True)
    if parallel:
        m.chunk_parallel_min = 1
    xs = _qkvab(T1 + T2)
    rq = torch.randn(4, 3, 8, dtype=torch.float64)
    o, S, r = m._chunk_wy_scan(*xs, read_q=rq)
    o1, S1, r1 = m._chunk_wy_scan(*(t[:, :, :T1] for t in xs), read_q=rq)
    o2, S2, r2 = m._chunk_wy_scan(*(t[:, :, T1:] for t in xs), read_q=rq, S0=S1)
    assert (torch.cat([o1, o2], 2) - o).abs().max().item() < 1e-9
    assert (torch.cat([r1, r2], 1) - r).abs().max().item() < 1e-9
    assert (S2 - S).abs().max().item() < 1e-9


def test_gdn_init_state_matches_full_forward():
    torch.manual_seed(0)
    m = GatedDeltaNet(dim=64, num_heads=4, chunk_wy=True, max_seq_length=128).eval()
    with torch.no_grad():
        m.alpha_beta_proj.weight.normal_(0, 0.3)
    x = torch.randn(2, 80, 64)
    rq = torch.randn(4, 4, 16)
    with torch.no_grad():
        y, pres, r = m.forward_with_reads(x, use_cache=True, read_q=rq)
        y1, p1, r1 = m.forward_with_reads(x[:, :48], use_cache=True, read_q=rq)
        # 等价性检查用连续位置 start_pos=48；训练 TBPTT 每段 start_pos=0（位置不同、数学同一套）
        y2, p2, r2 = m.forward_with_reads(x[:, 48:], use_cache=True, start_pos=48, read_q=rq,
                                          init_state=(p1[2], p1[3]))
    assert (torch.cat([y1, y2], 1) - y).abs().max().item() < 1e-4
    assert (torch.cat([r1, r2], 1) - r).abs().max().item() < 1e-4
    assert (p2[2] - pres[2]).abs().max().item() < 1e-4
    assert (p2[3] - pres[3]).abs().max().item() < 1e-4


def test_init_state_requires_chunk_wy():
    m = GatedDeltaNet(dim=32, num_heads=2, max_seq_length=32)
    S = torch.zeros(1, 2, 16, 16)
    with pytest.raises(NotImplementedError):
        m(torch.randn(1, 4, 32), init_state=(S, torch.zeros(1, 2, 16)))


def _build(period=0):
    cfg = ModelConfig(vocab_size=50, embedding_dim=64, num_heads=4, num_layers=3, hidden_dim=128,
                      max_seq_length=64, controller=True, gradient_checkpointing=False,
                      controller_direction_causal=True, controller_chunk_scan=True,
                      controller_causal_memory=True, controller_pos_period=period)
    m = TransformerModel.from_config(cfg).eval()
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():  # 放开零初始化的输出投影
        c = m.controller
        c.mem_proj.weight.copy_(torch.randn(c.mem_proj.weight.shape, generator=g) * 0.3)
        for proj in c.film_projs:
            if isinstance(proj, nn.Linear):
                proj.weight.copy_(torch.randn(proj.weight.shape, generator=g) * 0.05)
    return m


def test_controller_split_matches_full_signals():
    m = _build()
    x = torch.randint(0, 50, (2, 40), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        full, _ = m.controller(x)
        s1, _ = m.controller(x[:, :24])
        s2, _ = m.controller(x[:, 24:], start_pos=24, init_state=s1.state)
    for a, b in zip(full.mem_kv, s2.mem_kv):
        assert (a[:, 24:] - b).abs().max().item() < 1e-4
    for fa, fb in zip(full.film_per_layer[1:], s2.film_per_layer[1:]):
        assert (fa[0][:, 24:] - fb[0]).abs().max().item() < 1e-4
    assert (full.state[0][0] - s2.state[0][0]).abs().max().item() < 1e-4
    with pytest.raises(ValueError):
        m.controller(x[:, :4], past_kv=[(None, None, s1.state[0][0], s1.state[0][1])], init_state=s1.state)


def test_model_returns_state_and_advances_when_controller_off():
    m = _build()
    x = torch.randint(0, 50, (2, 16), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        m(x)
        assert m._controller_state_out is None                 # 不要状态时不存
        m(x, return_controller_state=True)
        on = m._controller_state_out
        m._rt_controller = False
        m(x, return_controller_state=True)
        off = m._controller_state_out
        m._rt_controller = True
    assert on is not None and off is not None
    assert (on[0][0] - off[0][0]).abs().max().item() < 1e-6
    assert not off[0][0].requires_grad


def test_model_state_carries_into_next_segment():
    m = _build()
    x = torch.randint(0, 50, (2, 32), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        y0 = m(x[:, 16:])
        m(x[:, :16], return_controller_state=True)
        y1 = m(x[:, 16:], controller_state=m._controller_state_out, return_controller_state=True)
    assert (y0 - y1).abs().max().item() > 1e-5                 # 带状态改变了下一段输出


def test_incremental_controller_pos_wraps(monkeypatch):
    m = _build(period=8)
    seen = []
    orig = m.controller.forward

    def spy(*a, **kw):
        seen.append(kw.get('start_pos'))
        return orig(*a, **kw)
    monkeypatch.setattr(m.controller, 'forward', spy)
    x = torch.randint(0, 50, (1, 5))
    with torch.no_grad():
        _, past = m(x, use_cache=True)
        tok = x[:, -1:]
        for _ in range(6):
            _, past = m(tok, past_key_values=past, use_cache=True)
    assert seen[0] == 0 and seen[1:] == [5, 6, 7, 0, 1, 2]


def test_lane_sampler_order():
    s = LaneBatchSampler(10, 3)
    assert len(s) == 3
    assert list(s) == [[0, 3, 6], [1, 4, 7], [2, 5, 8]]
    with pytest.raises(ValueError):
        LaneBatchSampler(2, 3)


def test_packed_tbptt_contiguous(tmp_path):
    lines = [f'第{i}篇{chr(0x4e00 + i) * (i % 7 + 3)}结束。' for i in range(60)]
    f = tmp_path / 'c.txt'
    f.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    kw = dict(vocab_size=500, max_seq_length=8, test_split=0.2, seed=3, tokenizer_pretok=2,
              max_train_chunks=20, max_val_chunks=5)
    tr0, va0, _ = load_packed_data(str(f), **kw)
    tr1, va1, _ = load_packed_data(str(f), tbptt=True, **kw)
    assert len(tr1) == 20
    t = tr1.tokens.numpy()
    assert (t[1:, 0] == t[:-1, -1]).all()                      # 相邻块首尾相接（重叠 1 token）
    assert np.array_equal(va0.tokens.numpy(), va1.tokens.numpy())  # val 不受影响


def test_train_epoch_tbptt_passes_detached_state(monkeypatch):
    from torch.utils.data import DataLoader
    from scripts.train import train_epoch

    class _DS(torch.utils.data.Dataset):
        def __len__(self):
            return 6

        def __getitem__(self, i):
            x = torch.randint(0, 50, (12,), generator=torch.Generator().manual_seed(i))
            return {'input_ids': x, 'target_ids': x}

    m = _build().train()
    got, outs = [], []
    orig = m.forward

    def spy(*a, **kw):
        got.append(kw.get('controller_state'))
        r = orig(*a, **kw)
        outs.append(m._controller_state_out)
        return r
    monkeypatch.setattr(m, 'forward', spy)
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    train_epoch(m, DataLoader(_DS(), batch_sampler=LaneBatchSampler(6, 2)), opt, torch.nn.CrossEntropyLoss(),
                'cpu', 1, base_lr=0.01, show_progress=False, use_amp=False, tbptt=True,
                enhancement_schedule=[{'controller': True}, {'controller': False}])
    assert len(got) == 3 and got[0] is None
    for prev, cur in zip(outs[:-1], got[1:]):
        assert not cur[0][0].requires_grad
        assert torch.equal(prev[0][0].detach(), cur[0][0])
