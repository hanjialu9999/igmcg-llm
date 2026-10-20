"""10-20 training.nan_guard：梯度总范数非有限时跳过更新、该步 loss 不计入均值，首次存 nan_dump.pt。
起因：r64 第 ~489 步 loss NaN，AdamW 吃进 NaN 梯度后权重全坏。"""
import math

import torch
from torch.utils.data import DataLoader, Dataset

from models.transformer import TransformerModel


class _DS(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, i):
        x = torch.randint(5, 50, (8,), generator=torch.Generator().manual_seed(i))
        return {'input_ids': x, 'target_ids': x}


def _run(guard, ckpt_dir=None, bad_call=2):
    from scripts.train import train_epoch
    torch.manual_seed(0)
    m = TransformerModel(vocab_size=200, embedding_dim=64, num_heads=4, num_layers=2,
                         hidden_dim=128, max_seq_length=32)
    calls = [0]

    def hook(_mod, _inp, out):  # 第 bad_call 次前向把 ln_f 输出变 NaN
        calls[0] += 1
        return out * float('nan') if calls[0] == bad_call else out

    m.ln_f.register_forward_hook(hook)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    avg = train_epoch(m, DataLoader(_DS(), batch_size=2), opt, torch.nn.CrossEntropyLoss(), 'cpu', 1,
                      base_lr=1e-3, warmup_steps=0, lr_schedule='constant', show_progress=False,
                      grad_accum_steps=1, use_amp=False, nan_guard=guard, checkpoint_dir=ckpt_dir)
    return m, avg


def test_guard_skips_nonfinite_step_and_dumps(tmp_path):
    m, avg = _run(True, str(tmp_path))
    assert all(torch.isfinite(p).all() for p in m.parameters())
    assert math.isfinite(avg)
    d = torch.load(tmp_path / 'nan_dump.pt', weights_only=False)
    assert d['input_ids'].shape == (2, 8) and d['eff_step'] == 2 and len(d['bad_grads']) > 0
    assert math.isnan(d['loss'])


def test_without_guard_weights_go_nan():
    m, avg = _run(False)
    assert math.isnan(avg)
    assert any(not torch.isfinite(p).all() for p in m.parameters())


def test_guard_no_effect_when_finite(tmp_path):
    a, avg_a = _run(True, str(tmp_path), bad_call=0)
    b, avg_b = _run(False, bad_call=0)
    assert avg_a == avg_b and not (tmp_path / 'nan_dump.pt').exists()
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
