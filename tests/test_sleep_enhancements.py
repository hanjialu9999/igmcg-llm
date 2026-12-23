"""12-23 睡眠增强单测：composite R / 质量筛选 / wake 前缀与回放 / 早停与自适应 / 速度路径。"""
import argparse
import json
import math
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from models.constants import BOS_IDX
from models.inner_penalty import InnerPenaltyConfig, InnerPenaltyController
from models.model_config import ModelConfig
from models.transformer import TransformerModel
from scripts.train_stages import (_filter_self_seqs, _seq_quality, _take_wrap,
                                  _collect_wake_chunks, _self_generate_corpus,
                                  _pack_self_seqs, _sleep_pressure, _split_sleep_stages,
                                  _stage_batch_plan, _set_stage_attention,
                                  _base_attention_jitter, run_stages)


class GateToy(torch.nn.Module):
    def __init__(self, logit=0.0):
        super().__init__()
        self.gate_logit = torch.nn.Parameter(torch.tensor(logit))
        self._gate_values = {}

    def forward(self, x):
        g = torch.sigmoid(self.gate_logit)
        self._gate_values = {'controller': g.expand(x.shape[0])}
        return x


def test_composite_r_gradient_nonzero_at_init():
    cfg = InnerPenaltyConfig(enabled=True, r_type='composite')
    c = InnerPenaltyController(cfg, torch.device('cpu'))
    m = GateToy()
    m(torch.zeros(2))
    r = c.inner_R(m)
    assert r is not None and math.isclose(r.item(), 0.7, rel_tol=1e-5)
    r.backward()
    assert abs(m.gate_logit.grad.item()) > 1e-3
    terms = c.penalty_terms(m)
    assert terms is not None


def test_reset_cycle_and_baseline_guard():
    cfg = InnerPenaltyConfig(enabled=True, lambda_init=0.1, signal_lr=0.1, signal_tol=1e-4)
    c = InnerPenaltyController(cfg, torch.device('cpu'))
    c.update_from_signal(3.0)
    c.update_from_signal(2.0)  # ema 下降，λ 增大
    lam_before = c.lambda_value()
    c.reset_cycle(2.0)
    # 锚点回升到 2.5（差于本轮起点 2.0），即使 ema 仍低于 2.5 也不得放大 λ_int
    lam_after = c.update_from_signal(2.5, baseline=2.0)
    assert lam_after < lam_before
    assert c.anchor_ema == pytest.approx(0.7 * 2.5 + 0.3 * 2.0)


def test_seq_quality_and_repetition_filter():
    good = list(range(2, 30))
    rep = [1, 2, 3, 4] * 8
    g_ratio, g_rep = _seq_quality(good)
    r_ratio, r_rep = _seq_quality(rep)
    assert g_ratio > r_ratio and g_rep < r_rep
    kept, stats = _filter_self_seqs([good, rep], min_distinct_ratio=0.3, max_repeat_4gram=0.5)
    assert kept == [good] and stats['filtered'] == 1
    # 全不合格时保留重复率最低的一段，不返回空
    kept2, stats2 = _filter_self_seqs([rep, rep], min_distinct_ratio=0.9, max_repeat_4gram=0.1)
    assert len(kept2) == 1 and stats2['filtered'] == 1


def test_take_wrap_matches_direct_slice():
    chunks = torch.arange(30).view(5, 6)
    order = [3, 1, 4, 0, 2]
    assert torch.equal(_take_wrap(chunks, order, 0, 4), chunks[torch.tensor([3, 1, 4, 0])])
    assert torch.equal(_take_wrap(chunks, order, 3, 4), chunks[torch.tensor([0, 2, 3, 1])])


def test_collect_wake_chunks_and_self_generate_prefixes():
    rows = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 0],
                         [1, 11, 12, 13, 14, 15, 16, 17, 18, 0]])
    dl = DataLoader([{'input_ids': rows[0]}, {'input_ids': rows[1]}], batch_size=2,
                    collate_fn=lambda b: {'input_ids': torch.stack([x['input_ids'] for x in b])})
    chunks = _collect_wake_chunks(dl, max_batches=1, pad_idx=0)
    assert chunks == [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 11, 12, 13, 14, 15, 16, 17, 18]]

    class GenToy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vocab_size = 30
            self.calls = []
            self.training = True

        def train(self, mode=True):
            self.training = mode
            return self

        def eval(self):
            return self.train(False)

        def generate(self, token_ids, **kwargs):
            self.calls.append(list(token_ids))
            return list(token_ids) + [9, 8, 7, 6, 5, 4, 3, 2]

    m = GenToy()
    seqs = _self_generate_corpus(m, torch.device('cpu'), seq_len=40, n_seqs=4,
                                 temperature=0.9, top_k=8, repetition_penalty=1.2,
                                 seed=7, cycle=1, vocab_size=30,
                                 wake_prefixes=[[1, 2, 3, 4], [1, 11, 12, 13]],
                                 wake_seed_frac=0.5)
    assert len(seqs) == 4
    assert m.calls[0] == [1, 2, 3, 4]  # 前 2 段用 wake 前缀
    assert m.calls[1] == [1, 11, 12, 13]
    assert m.calls[2][0] == BOS_IDX and len(m.calls[2]) == 2  # 后 2 段用 BOS + 随机首 token
    assert m.training is True


def _tiny_model():
    torch.manual_seed(7)
    mc = ModelConfig.from_dict({
        'vocab_size': 300, 'embedding_dim': 16, 'num_heads': 2, 'num_layers': 1,
        'hidden_dim': 32, 'max_seq_length': 16, 'controller': True,
        'controller_layers': 1, 'controller_chunk_scan': False,
        'gate_costs': {},
    })
    return TransformerModel.from_config(mc)


def _make_cfg(tmp_path):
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
                     'inner_penalty': {'enabled': True, 'signal_every': 1, 'anchor_batches': 1,
                                       'r_type': 'composite'}},
    }
    import yaml
    cfg_path = tmp_path / 'cfg.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    ckpt = tmp_path / 'wake.pt'
    torch.save({'model_state_dict': _tiny_model().state_dict()}, ckpt)
    return cfg_path, ckpt


def _args(cfg_path, ckpt, out_dir, **overrides):
    d = dict(config=str(cfg_path), checkpoint=str(ckpt), out_dir=str(out_dir),
             cycles=3, sleep_steps=2, sleep_seqs=2, sleep_gen_tokens=12,
             sleep_batch_size=2, sleep_lr=1e-4, temperature=0.9, top_k=8,
             repetition_penalty=1.2, tolerance=0.0, seed=None,
             wake_seed_frac=0.5, wake_prefix_len=8, replay_frac=0.5,
             min_distinct_ratio=0.0, max_repeat_4gram=0.5, patience=2,
             anchor_patience=0, anchor_tol=0.02, sleep_adapt=True)
    d.update(overrides)
    return argparse.Namespace(**d)


def test_stages_early_stop_and_adaptive_on_reject(tmp_path):
    cfg_path, ckpt = _make_cfg(tmp_path)
    out = tmp_path / 'out_reject'
    run_stages(_args(cfg_path, ckpt, out, tolerance=-1e9, patience=2, cycles=5))
    rep = json.loads((out / 'stages_report.json').read_text(encoding='utf-8'))
    assert len(rep['cycles']) == 2
    assert '连续 2 轮' in rep['early_stop_reason']
    assert all(not c['accepted'] for c in rep['cycles'])
    assert rep['cycles'][1]['sleep_lr'] < rep['cycles'][0]['sleep_lr']
    assert rep['cycles'][1]['sleep_steps_planned'] < rep['cycles'][0]['sleep_steps_planned']
    assert rep['best_held'] == pytest.approx(rep['cycles'][0]['base_held'])
    ck = torch.load(out / 'final_model.pt', map_location='cpu', weights_only=True)
    assert ck['best_loss'] == pytest.approx(rep['best_held'])


def test_stages_accept_reports_replay_and_best_held(tmp_path):
    cfg_path, ckpt = _make_cfg(tmp_path)
    out = tmp_path / 'out_accept'
    run_stages(_args(cfg_path, ckpt, out, tolerance=1e9, patience=2, cycles=2))
    rep = json.loads((out / 'stages_report.json').read_text(encoding='utf-8'))
    assert len(rep['cycles']) == 2
    assert all(c['accepted'] for c in rep['cycles'])
    assert all(c['replay_ratio'] > 0 for c in rep['cycles'])
    assert all('distinct_ratio' in c and 'repeat_4gram' in c for c in rep['cycles'])
    assert rep['best_held'] <= max(c['base_held'] for c in rep['cycles'])
    assert rep['early_stop_reason'] is None


def test_sleep_pressure_and_stage_split_humanized():
    # 门开度越高（越不选择性）/ 清醒欠债越久 / 连续 REJECT 越多 → 压力越高
    p_lo, s_lo = _sleep_pressure(0.1, 0.5, 0, interval=2, threshold=0.9)
    p_hi, s_hi = _sleep_pressure(0.9, 2.0, 2, interval=2, threshold=0.9)
    assert p_hi > p_lo and not s_lo and s_hi
    # interval=1 时按昼夜节律每轮均可入睡
    assert _sleep_pressure(0.0, 1.0, 0, interval=1, threshold=0.99)[1] is True
    # 同一总步数下压力高 → 深睡更多；睡不好 → 浅睡更多、REM 压缩
    calm = dict(_split_sleep_stages(20, 0, 0.1))
    tense = dict(_split_sleep_stages(20, 0, 0.9))
    bad = dict(_split_sleep_stages(20, 3, 0.5))
    assert tense['deep'] > calm['deep'] and calm['light'] > tense['light']
    assert bad['light'] > calm['light'] and bad['rem'] < calm['rem']
    assert sum(dict(_split_sleep_stages(20, 2, 0.7)).values()) == 20


def test_stage_batch_plan_respects_pool_capacity():
    avail = {'replay': 1, 'wake_self': 1, 'rand_self': 0}
    for stage in ('light', 'deep', 'rem'):
        r, w, d = _stage_batch_plan(6, stage, 0.3, avail)
        assert (r, w, d) == (1, 1, 0)
    avail = {'replay': 10, 'wake_self': 10, 'rand_self': 10}
    for stage in ('light', 'deep', 'rem'):
        r, w, d = _stage_batch_plan(8, stage, 0.3, avail)
        assert r + w + d == 8
        assert r <= 10 and w <= 10 and d <= 10
    # REM 更偏随机探索，深睡更偏 wake 锚定
    r_l, w_l, d_l = _stage_batch_plan(8, 'rem', 0.3, avail)
    r_d, w_d, d_d = _stage_batch_plan(8, 'deep', 0.3, avail)
    assert d_l > d_d and w_l < w_d


def test_stage_attention_focus_and_clamp():
    class JitterToy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.soft_window_jitter = 0.25

    m = torch.nn.Module()
    m.add_module('attn', JitterToy())
    base = _base_attention_jitter(m)
    _set_stage_attention(m, 'light', base)
    light = _base_attention_jitter(m)
    _set_stage_attention(m, 'rem', base)
    rem = _base_attention_jitter(m)
    _set_stage_attention(m, 'deep', base)
    deep = _base_attention_jitter(m)
    assert deep < light < rem  # 深睡最稳定、浅睡收拢、REM 发散
    _set_stage_attention(m, None, base)
    assert _base_attention_jitter(m) == pytest.approx(base)
    _set_stage_attention(m, 'rem', 0.8)  # 0.8*1.5=1.2 越界，须钳到 <1
    assert 0.0 <= _base_attention_jitter(m) < 1.0


def test_filter_self_seqs_preserves_origins():
    good = list(range(2, 30))
    rep = [1, 2, 3, 4] * 8
    kept, stats, origins = _filter_self_seqs(
        [good, rep], 0.3, 0.5, origins=['wake', 'random'], return_origins=True)
    assert kept == [good] and origins == ['wake'] and stats['filtered'] == 1


def test_controller_restore_keeps_live_sleep_memory():
    c = InnerPenaltyController(InnerPenaltyConfig(enabled=True), torch.device('cpu'))
    snap = c.snapshot()
    c.record_cycle(True, 12, -0.01)
    c.restore(snap)
    assert c.sleep_memory['sleep_count'] == 1
    assert c.sleep_memory['total_sleep_steps'] == 12


def test_stages_humanized_rhythm_skips_sleep_and_keeps_budget(tmp_path):
    cfg_path, ckpt = _make_cfg(tmp_path)
    out = tmp_path / 'out_rhythm'
    # interval=2：首轮 debt=1 不睡（只清醒刷新），次轮 debt=2 入睡；总步数不超预算
    run_stages(_args(cfg_path, ckpt, out, tolerance=1e9, patience=0, cycles=3,
                     sleep_steps=4, sleep_interval=2, wake_refresh_frac=0.25))
    rep = json.loads((out / 'stages_report.json').read_text(encoding='utf-8'))
    assert len(rep['cycles']) == 3
    assert rep['cycles'][0]['did_sleep'] is False
    assert rep['cycles'][0]['sleep_steps'] == 0 and rep['cycles'][0]['wake_refresh_steps'] > 0
    assert rep['cycles'][1]['did_sleep'] is True
    assert rep['cycles'][1]['sleep_stages'] and rep['cycles'][1]['stage_plan']
    for c in rep['cycles']:
        assert c['wake_refresh_steps'] + c['sleep_steps'] <= c['sleep_steps_planned']
        assert 0.0 <= c['sleep_pressure'] <= 1.0
    # 跨轮睡眠记忆累积，不随回滚清零
    assert rep['cycles'][-1]['sleep_memory']['sleep_count'] >= 2
    assert _base_attention_jitter(_tiny_model()) >= 0.0


class _MultiGateModel(torch.nn.Module):
    """多门玩具模型：用于验证睡眠压力的跨门平均口径（非门开度求和）。"""

    def __init__(self, device, extra_nan=False):
        super().__init__()
        self.inner = _tiny_model().to(device)
        self.set_enhancements_active = self.inner.set_enhancements_active
        self.extra_nan = extra_nan

    def forward(self, x):
        out = self.inner(x)
        dev = out.device
        gates = {
            'g1': torch.full((x.size(0),), 0.2, device=dev),
            'g2': torch.full((x.size(0),), 0.4, device=dev),
            'g3': torch.full((x.size(0),), 0.6, device=dev),
        }
        if self.extra_nan:
            gates['g_bad'] = torch.full((x.size(0),), float('nan'), device=dev)
        self._gate_values = gates
        return out


def _gate_eval_case(device):
    from scripts.train_stages import _eval_loss_on_dataloader
    ds = []
    for valid in (True, False):
        inp = torch.randint(1, 30, (2, 16), device=device)
        tgt = torch.randint(1, 30, (2, 16), device=device)
        if not valid:
            tgt.zero_()  # 全 PAD 批：CE 为 NaN，必须被设备侧屏蔽
        else:
            tgt[:, -4:] = 0
        ds.append({'input_ids': inp, 'target_ids': tgt})
    model = _MultiGateModel(device).to(device)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0)
    stats = {'gate_sum': 0.0, 'tok': 0}
    loss = _eval_loss_on_dataloader(model, ds, criterion, device, gate_stats=stats)
    return loss, stats['gate_sum'] / max(1, stats['tok'])


@pytest.mark.parametrize('device', [torch.device('cpu')])
def test_eval_loss_on_dataloader_gate_mean_cross_gate(device):
    """多门 + 全忽略批：门开度须跨门平均∈[0,1]，与 inner_R 同口径。"""
    loss, gate_mean = _gate_eval_case(device)
    assert math.isfinite(loss) and loss > 0.0
    assert gate_mean == pytest.approx(0.4, abs=1e-5)


def test_eval_loss_on_dataloader_skips_nonfinite_gate():
    from scripts.train_stages import _eval_loss_on_dataloader
    dev = torch.device('cpu')
    model = _MultiGateModel(dev, extra_nan=True)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=0)
    ds = [{'input_ids': torch.randint(1, 30, (2, 16)),
           'target_ids': torch.randint(1, 30, (2, 16))}]
    stats = {'gate_sum': 0.0, 'tok': 0}
    _eval_loss_on_dataloader(model, ds, criterion, dev, gate_stats=stats)
    assert stats['gate_sum'] / stats['tok'] == pytest.approx(0.4, abs=1e-5)


def test_eval_loss_on_dataloader_dml_no_cpu_fallback():
    """DML 真机：单次同步路径与跨门平均不得触发 CPU 回退。"""
    try:
        import torch_directml
        dev = torch_directml.device()
    except ImportError:
        pytest.skip('torch_directml 未安装')
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        loss, gate_mean = _gate_eval_case(dev)
    assert math.isfinite(loss) and gate_mean == pytest.approx(0.4, abs=1e-4)
    fb = [str(w.message) for w in caught if 'fall back to run on the CPU' in str(w.message)]
    assert not fb, f'DML CPU 回退: {fb[:3]}'


def test_split_ultradian_cycles_budget_and_first_half_deep_bias():
    from scripts.train_stages import _split_ultradian_cycles
    assert _split_ultradian_cycles(4) == _split_sleep_stages(4)
    assert _split_ultradian_cycles(11) == _split_sleep_stages(11)
    for n in (12, 14, 20, 40):
        for streak in (0, 2, 5):
            for p in (0.0, 0.5, 1.0):
                plan = _split_ultradian_cycles(n, streak, p)
                assert sum(k for _, k in plan) == n
                assert all(k > 0 for _, k in plan)
                assert len(plan) == 6  # 两个周期，每周期 3 期
    # 前半夜压力更高 → 深睡占比应高于后半夜
    plan = _split_ultradian_cycles(40, 0, 0.5)
    first_deep = dict(plan[:3]).get('deep', 0) / 22
    second_deep = dict(plan[3:]).get('deep', 0) / 18
    assert first_deep > second_deep


def test_stages_restores_inner_penalty_from_checkpoint(tmp_path):
    """跨运行恢复：Wake checkpoint 带 inner_penalty 时须恢复 λ_int 与睡眠记忆。"""
    cfg_path, ckpt = _make_cfg(tmp_path)
    ip_state = {
        'raw_lam': torch.tensor(-1.5),
        'anchor_ema': 3.25,
        'sleep_memory': {'sleep_count': 7, 'accepted_count': 4, 'rejected_count': 3,
                         'total_sleep_steps': 42, 'best_delta_held': -0.02,
                         'last_delta_held': 0.01},
    }
    torch.save({'model_state_dict': _tiny_model().state_dict(), 'inner_penalty': ip_state}, ckpt)
    out = tmp_path / 'out_restore'
    run_stages(_args(cfg_path, ckpt, out, cycles=1, sleep_steps=1, tolerance=1e9,
                     patience=0, sleep_adapt=False))
    rep = json.loads((out / 'stages_report.json').read_text(encoding='utf-8'))
    assert rep['cycles'][0]['sleep_memory']['sleep_count'] == 8  # 恢复 7 + 本轮 1
    # raw_lam=-1.5 → λ≈0.373（默认 init 0.18 对应 raw_lam≈-3.35）；验证确实恢复而非默认值
    assert 0.30 < rep['cycles'][0]['lambda_int'] < 0.45
