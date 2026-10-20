"""10-20 带状态验证：val 流开头连续 lanes×segs 块切成 lanes 条车道（同 LaneBatchSampler），逐段前向，
比较控制器状态跨段携带（carry）/ 每段从零（reset）/ 控制器关（off）的逐段 loss。

python experiments/longrange_20261020/tbptt_eval.py --config C --model M --vocab V --out J [--lanes 6 --segs 40]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from models.checkpoint import load_model
from models.config_loader import load_config
from models.data_utils import LaneBatchSampler, load_packed_data
from models.device import get_device
from scripts.baseline_eval import apply_value_relative_safe_pow


def contiguous_val(config, n_chunks):
    d = config['data']
    _, val, _ = load_packed_data(
        d['train_file'], vocab_size=d['vocab_size'], max_seq_length=d['max_seq_length'],
        test_split=d.get('test_split', 0.0), seed=config['seed'],
        max_train_chunks=d.get('pack_max_train_chunks'), max_val_chunks=n_chunks,
        tokenizer_pretok=d.get('tokenizer_pretok', 1),
        vocab_train_only=bool(d.get('vocab_train_only', False)),
        drop_mojibake=bool(d.get('drop_mojibake', False)),
        newline_escape=bool(d.get('newline_escape', False)), val_contiguous=True)
    return val


@torch.no_grad()
def run(model, val, lanes, mode, device):
    """返回逐段平均 NLL 列表（长度 segs）。"""
    model._rt_controller = mode != 'off'
    state, per_seg = None, []
    for idx in LaneBatchSampler(len(val), lanes):
        rows = val.tokens[idx].long().to(device)
        x, y = rows[:, :-1], rows[:, 1:]
        kw = dict(controller_state=state, return_controller_state=True) if mode == 'carry' else {}
        logits = model(x, **kw)
        per_seg.append(F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1)).item())
        if mode == 'carry':
            state = model._controller_state_out
    return per_seg


def main():
    ap = argparse.ArgumentParser(description='带状态验证（carry / reset / off）')
    ap.add_argument('--config', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--vocab', required=True)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--lanes', type=int, default=6)
    ap.add_argument('--segs', type=int, default=40)
    ap.add_argument('--modes', default='carry,reset,off')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    t0 = time.time()
    config = load_config(a.config)
    device = get_device(a.device)
    model, _ = load_model(a.model, a.vocab, device=device)
    model.eval()
    model.set_enhancements_active(True)
    apply_value_relative_safe_pow(model, True)
    val = contiguous_val(config, a.lanes * a.segs)
    print(f'val 连续块 {len(val)}，{a.lanes} 车道 × {len(val) // a.lanes} 段，L={val.tokens.shape[1]}')
    res = {}
    for mode in a.modes.split(','):
        t = time.time()
        seg = run(model, val, a.lanes, mode, device)
        res[mode] = {'per_seg': seg, 'mean': sum(seg) / len(seg),
                     'mean_from1': sum(seg[1:]) / max(len(seg) - 1, 1)}
        print(f'{mode:6s} mean {res[mode]["mean"]:.4f}  段≥1 {res[mode]["mean_from1"]:.4f}  '
              f'段0 {seg[0]:.4f}  {time.time() - t:.0f}s')
    if 'carry' in res and 'reset' in res:
        d = [c - r for c, r in zip(res['carry']['per_seg'], res['reset']['per_seg'])]
        res['carry_minus_reset_from1'] = sum(d[1:]) / max(len(d) - 1, 1)
        print(f'carry − reset（段≥1）{res["carry_minus_reset_from1"]:+.4f}')
    res['meta'] = {'model': a.model, 'config': a.config, 'lanes': a.lanes, 'segs': len(val) // a.lanes,
                   'secs': round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('写', a.out)


if __name__ == '__main__':
    main()
