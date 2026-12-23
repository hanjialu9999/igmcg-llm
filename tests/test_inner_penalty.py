"""内/外惩罚 + 睡眠自训练阶段：机制与端到端单测（CPU，默认全关不影响旧路径）。"""
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from models.inner_penalty import InnerPenaltyConfig, InnerPenaltyController
from models.transformer import TransformerModel
from models.model_config import ModelConfig


class GateToy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_logit = torch.nn.Parameter(torch.zeros(()))
        self.w = torch.nn.Parameter(torch.tensor(1.0))
        self._gate_values = {}

    def forward(self, x):
        g = torch.sigmoid(self.gate_logit)
        self._gate_values = {'controller': g.expand(x.shape[0])}
        return self.w * x


def test_config_default_off_and_validation():
    assert InnerPenaltyConfig.from_dict(None).enabled is False
    assert InnerPenaltyConfig.from_dict({'enabled': False}).enabled is False
    with pytest.raises(AssertionError):
        InnerPenaltyConfig.from_dict({'enabled': True, 'lambda_init': 9.0})
    with pytest.raises(AssertionError):
        InnerPenaltyConfig.from_dict({'enabled': True, 'r_type': 'unknown'})
    with pytest.raises(AssertionError):
        InnerPenaltyConfig.from_dict({'enabled': True, 'bogus': 1})


def test_lambda_bounded_and_differentiable():
    cfg = InnerPenaltyConfig(enabled=True, lambda_init=0.1, lambda_min=0.01, lambda_max=2.0)
    c = InnerPenaltyController(cfg, torch.device('cpu'))
    assert math.isclose(c.lambda_value(), 0.1, rel_tol=1e-5)
    for raw in (-100.0, 100.0):
        with torch.no_grad():
            c.raw_lam.fill_(raw)
        lam = c.lambda_int()
        assert torch.isfinite(lam) and cfg.lambda_min - 1e-6 <= lam.item() <= cfg.lambda_max + 1e-6
        lam.backward()
        assert torch.isfinite(c.raw_lam.grad)
        c.raw_lam.grad = None


def test_gate_mean_gradient_nonzero_at_init():
    """陷阱 #1 回归：R 在门初值 0.5 处必须有非零梯度（不能用 |g-0.5|）。"""
    cfg = InnerPenaltyConfig(enabled=True)
    c = InnerPenaltyController(cfg, torch.device('cpu'))
    m = GateToy()
    m(torch.zeros(2))
    r = c.inner_R(m)
    assert r is not None and math.isclose(r.item(), 0.5, rel_tol=1e-5)
    r.backward()
    assert m.gate_logit.grad is not None and abs(m.gate_logit.grad.item()) > 1e-3


def test_penalty_terms_connect_model_and_lambda():
    """同一次 backward 同时给模型参数与 λ_int 梯度，且无交叉二阶项。"""
    cfg = InnerPenaltyConfig(enabled=True)
    c = InnerPenaltyController(cfg, torch.device('cpu'))
    m = GateToy()
    m(torch.zeros(2))
    terms = c.penalty_terms(m)
    assert terms is not None
    for_model, for_lam = terms
    assert for_model.requires_grad and for_lam.requires_grad
    (for_model + for_lam).backward()
    assert m.gate_logit.grad is not None and abs(m.gate_logit.grad.item()) > 0
    assert c.raw_lam.grad is not None and abs(c.raw_lam.grad.item()) > 0


def test_scalar_signal_updates_bounded_and_reproducible():
    cfg = InnerPenaltyConfig(enabled=True, lambda_init=0.1, lambda_min=0.01,
                             lambda_max=2.0, signal_lr=0.05, signal_tol=1e-4)
    c = InnerPenaltyController(cfg, torch.device('cpu'))
    assert c.lambda_value() == pytest.approx(0.1, rel=1e-5)
    assert c.update_from_signal(1.0) == pytest.approx(0.1, rel=1e-5)  # 首帧只设 ema
    assert c.update_from_signal(0.5) == pytest.approx(0.105, rel=1e-4)  # 下降→增大 λ_int
    assert c.update_from_signal(50.0) == pytest.approx(0.09975, rel=1e-3)  # 上升→减小
    for _ in range(200):
        c.update_from_signal(0.01)
    assert c.lambda_value() <= cfg.lambda_max + 1e-8
    for _ in range(200):
        c.update_from_signal(100.0)
    assert c.lambda_value() >= cfg.lambda_min - 1e-8


def test_snapshot_restore_exact():
    cfg = InnerPenaltyConfig(enabled=True)
    c = InnerPenaltyController(cfg, torch.device('cpu'))
    c.update_from_signal(1.0)
    c.update_from_signal(0.4)
    snap = c.snapshot()
    before = c.lambda_value(), c.anchor_ema, c.last_signal
    c.update_from_signal(100.0)
    c.restore(snap)
    assert (c.lambda_value(), c.anchor_ema, c.last_signal) == before


def test_pack_self_seqs():
    from scripts.train_stages import _pack_self_seqs
    chunks = _pack_self_seqs([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], seq_len=4)
    assert chunks.shape == (2, 5)
    assert chunks[0, 0].item() == 1 and chunks[1, 4].item() == 10
    assert _pack_self_seqs([], seq_len=4) is None


def _tiny_model():
    torch.manual_seed(7)
    mc = ModelConfig.from_dict({
        'vocab_size': 300, 'embedding_dim': 16, 'num_heads': 2, 'num_layers': 1,
        'hidden_dim': 32, 'max_seq_length': 16, 'controller': True,
        'controller_layers': 1, 'controller_chunk_scan': False,
        'gate_costs': {},
    })
    return TransformerModel.from_config(mc)


def test_stages_runner_end_to_end_cpu(tmp_path):
    """端到端：加载 Wake checkpoint → Sleep 自生成自训 + 调 λ_int → Consolidation 门。"""
    from scripts.train_stages import run_stages
    import argparse

    model = _tiny_model()
    ckpt = tmp_path / 'wake.pt'
    torch.save({'model_state_dict': model.state_dict()}, ckpt)
    # 构造极小配置：train/val 文件由语料加载器读取
    corpus = tmp_path / 'tiny.txt'
    lines = [' '.join(str((i + j) % 30 + 1) for j in range(12)) for i in range(20)]
    corpus.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    cfg = {
        'seed': 42, 'device': 'cpu',
        'data': {'train_file': str(corpus), 'vocab_size': 32, 'max_seq_length': 16,
                 'test_split': 0.2, 'pack': False, 'tokenizer_pretok': 1},
        'model': {'vocab_size': 300, 'embedding_dim': 16, 'num_heads': 2, 'num_layers': 1,
                  'hidden_dim': 32, 'max_seq_length': 16, 'controller': True,
                  'controller_layers': 1, 'controller_chunk_scan': False},
        'paths': {'checkpoint_dir': str(tmp_path / 'ckpt')},
        'training': {'batch_size': 2, 'learning_rate': 0.001, 'weight_decay': 0.0,
                     'gradient_clip': 1.0, 'gate_cost_lambda': 0.0,
                     'inner_penalty': {'enabled': True, 'signal_every': 1, 'anchor_batches': 1}},
    }
    import yaml
    cfg_path = tmp_path / 'cfg.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    out_dir = tmp_path / 'out'
    args = argparse.Namespace(config=str(cfg_path), checkpoint=str(ckpt),
                              out_dir=str(out_dir), cycles=1, sleep_steps=2,
                              sleep_seqs=2, sleep_gen_tokens=12, sleep_batch_size=2,
                              sleep_lr=1e-4,
                              temperature=0.9, top_k=8, repetition_penalty=1.2,
                              tolerance=1.0, seed=None)
    run_stages(args)
    import json
    rep = json.loads((out_dir / 'stages_report.json').read_text(encoding='utf-8'))
    assert len(rep['cycles']) == 1
    c0 = rep['cycles'][0]
    assert c0['sleep_steps'] == 2 or c0['skipped'] > 0
    assert (out_dir / 'final_model.pt').exists()
    # 最终 checkpoint 与标准训练 checkpoint 字段兼容（可作下一轮 Wake 续训）
    ck = torch.load(out_dir / 'final_model.pt', map_location='cpu', weights_only=True)
    for key in ('epoch', 'model_state_dict', 'optimizer_state_dict', 'best_loss',
                'vocab_size', 'config', 'inner_penalty'):
        assert key in ck, f'最终 checkpoint 缺少标准字段 {key}'


def test_empty_or_nonfinite_gate_clears_lambda_grad():
    """空门 / NaN 门返回 None 且清理 raw_lam 残留梯度。"""
    cfg = InnerPenaltyConfig(enabled=True)
    c = InnerPenaltyController(cfg, torch.device('cpu'))
    m = GateToy()
    m(torch.zeros(2))
    for_model, for_lam = c.penalty_terms(m)
    (for_model + for_lam).backward()
    assert c.raw_lam.grad is not None
    m._gate_values = {}
    assert c.penalty_terms(m) is None and c.raw_lam.grad is None
    m._gate_values = {'controller': torch.tensor([], requires_grad=True)}
    assert c.inner_R(m) is None
    m._gate_values = {'controller': torch.tensor([float('nan')], requires_grad=True)}
    assert c.penalty_terms(m) is None and c.raw_lam.grad is None


def test_nonfinite_signal_does_not_corrupt_lambda():
    """NaN/inf 锚点外惩罚不得污染 λ_int 与 anchor_ema。"""
    cfg = InnerPenaltyConfig(enabled=True, lambda_init=0.1)
    c = InnerPenaltyController(cfg, torch.device('cpu'))
    assert c.update_from_signal(1.0) == pytest.approx(0.1, rel=1e-5)
    assert c.update_from_signal(0.5) == pytest.approx(0.105, rel=1e-4)
    before = (c.lambda_value(), c.anchor_ema, c.last_signal)
    for bad in (float('nan'), float('inf'), float('-inf')):
        assert c.update_from_signal(bad) == pytest.approx(before[0], rel=1e-9)
    assert (c.lambda_value(), c.anchor_ema, c.last_signal) == before


def test_deep_snapshot_restores_optimizer_rng_training_and_rt():
    """回滚快照必须深拷贝 optimizer 状态，并完整恢复 RNG / training / 增强开关。"""
    from scripts.train_stages import (_snapshot, _restore, _deep_cpu_state,
                                      _rt_snapshot, _rt_restore)
    torch.manual_seed(123)
    m = _tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    c = InnerPenaltyController(InnerPenaltyConfig(enabled=True), torch.device('cpu'))
    x = torch.randint(0, 100, (2, 8))
    y = torch.randint(0, 100, (2, 8))
    logits = m(x)
    torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).backward()
    opt.step()
    m.train()
    m.set_enhancements_active(True)
    snap = _snapshot(m, opt, c)
    # 深拷贝验证：改动优化器动量不得影响快照
    exp_avg = next(st['exp_avg'] for st in opt.state.values() if 'exp_avg' in st)
    saved = exp_avg.clone()
    exp_avg.fill_(999.0)
    assert not torch.equal(next(st['exp_avg'] for st in snap['optimizer']['state'].values()
                                if 'exp_avg' in st), exp_avg)
    assert _deep_cpu_state({'a': saved})['a'].shape == saved.shape
    # 改动 RNG / training / rt
    torch.rand(32)
    m.eval()
    m.set_enhancements_active(False)
    assert _rt_snapshot(m) != snap['rt']
    _restore(snap, m, opt, c, torch.device('cpu'))
    assert m.training is True
    assert _rt_snapshot(m) == snap['rt']
    assert torch.equal(torch.get_rng_state(), snap['rng']['cpu'])
    assert torch.equal(next(st['exp_avg'] for st in opt.state.values()
                            if 'exp_avg' in st), saved)


def test_self_generate_and_eval_restore_training_and_rt():
    """Sleep 自生成与锚点评估结束后必须恢复调用方 training 与增强开关。"""
    from scripts.train_stages import (_self_generate_corpus, _eval_loss_on_dataloader,
                                      _rt_snapshot)
    from torch.utils.data import DataLoader, TensorDataset
    m = _tiny_model()
    m.train()
    m.set_enhancements_active(True)
    rt_before = _rt_snapshot(m)
    seqs = _self_generate_corpus(m, torch.device('cpu'), seq_len=12, n_seqs=1,
                                 temperature=0.9, top_k=8, repetition_penalty=1.2,
                                 seed=7, cycle=1, vocab_size=100)
    assert m.training is True
    assert _rt_snapshot(m) == rt_before
    ds = TensorDataset(torch.randint(0, 100, (2, 8)), torch.randint(0, 100, (2, 8)))
    dl = DataLoader(ds, batch_size=2, collate_fn=lambda b: {
        'input_ids': torch.stack([x[0] for x in b]),
        'target_ids': torch.stack([x[1] for x in b]),
    })
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0)
    _eval_loss_on_dataloader(m, dl, criterion, torch.device('cpu'))
    assert m.training is True
    assert _rt_snapshot(m) == rt_before


def test_ce_handles_noncontiguous_sleep_slice():
    """Sleep 的 batch[:, 1:] 在多条自生成序列打包后非 contiguous，CE 必须安全展平。"""
    from scripts.train_stages import _ce
    torch.manual_seed(11)
    batch = torch.randint(1, 100, (5, 257))
    logits_batch = torch.randn(5, 257, 100, requires_grad=True)
    tgt = batch[:, 1:]
    logits = logits_batch[:, 1:]
    assert not tgt.is_contiguous()
    crit = torch.nn.CrossEntropyLoss(ignore_index=0)
    a = _ce(crit, logits, tgt)
    b = crit(logits_batch[:, 1:].contiguous().reshape(-1, 100),
             batch[:, 1:].contiguous().reshape(-1))
    assert torch.allclose(a, b, atol=1e-6)
    a.backward()
    assert logits_batch.grad is not None


def test_pack_self_seqs_uses_pad_idx():
    """不足块用 pad_idx 填充，供 CrossEntropyLoss(ignore_index=pad_idx) 忽略。"""
    from scripts.train_stages import _pack_self_seqs
    chunks = _pack_self_seqs([[3, 4, 5]], seq_len=8, pad_idx=0)
    assert chunks.shape == (1, 9)
    assert chunks[0, :3].tolist() == [3, 4, 5]
    assert chunks[0, 3:].tolist() == [0] * 6


def test_load_state_dict_handles_missing_raw_and_cfg_range_change():
    """跨运行恢复：残缺 state 安全跳过；cfg 边界变化时沿用旧 λ 值而非旧 raw。"""
    from models.inner_penalty import InnerPenaltyConfig, InnerPenaltyController
    dev = torch.device('cpu')
    cfg = InnerPenaltyConfig(enabled=True, lambda_min=0.01, lambda_max=2.0)
    c = InnerPenaltyController(cfg, dev)
    c.load_state_dict({})  # 不得 KeyError
    assert abs(c.lambda_value() - 0.1) < 1e-6
    c.load_state_dict({'raw_lam': torch.tensor(0.0),
                       'cfg': {'lambda_min': 0.01, 'lambda_max': 2.0}})
    assert abs(c.lambda_value() - 1.005) < 1e-3  # sigmoid(0)=0.5 映射到 [0.01,2.0]
    # 旧边界 [0.01, 1.0] 下 raw=0 → λ≈0.505；新边界 [0.01, 2.0] 下应仍是 ≈0.505
    c.load_state_dict({'raw_lam': torch.tensor(0.0),
                       'cfg': {'lambda_min': 0.01, 'lambda_max': 1.0}})
    assert abs(c.lambda_value() - 0.505) < 1e-3
    c.load_state_dict({'raw_lam': 0.0})  # 旧格式可能存 Python float
    assert abs(c.lambda_value() - 1.005) < 1e-3
