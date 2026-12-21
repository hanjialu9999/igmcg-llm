# -*- coding: utf-8 -*-
"""字符级模型多选题 loglikelihood 打分（CMMLU / C-Eval CSV 通用）。

核心思想：不要求模型"会做选择题"（输出 ABCD 字母——它没受过指令微调，做不到），
而是把每个选项文本拼到题干后，用 teacher-forcing 算 P(选项文本 | 题干) 的 NLL，
选 NLL 最低的选项作为模型答案。这是 lm-eval-harness 的 zero-shot 多选标准做法
（GPT-2/3 即如此），对纯续写模型天然适用。

三种打分模式（--mode）：
  cond    正式口径：context=题干，continuation=选项全文。最标准。
  letter  附加口径：context=题干+"答案："，continuation=单字母 ABCD 之一。
          字符级模型对单字母概率校准可能很差，仅作参照，不单独定论。
  full    诊断口径：context=空，continuation=题干+选项全文。
          选项差异会被题干长度稀释，用来看模型是否只是在"复述题干"。

长度归一化（--norm）：
  sum    NLL 总和（偏置：长选项吃亏）
  mean   NLL/token（lm-eval 的 acc_norm 做法，抵消长度偏置）
  两者都报，不单看一个。

⚠ 判读纪律（用户铁律）：
  - 先做 sanity check：随机基线 25%，模型要显著高于 25% 才算"会用这种方式做选择题"。
  - 若不显著高于随机，结论是"该模型不会做选择题"，不是"该模型知识差"——
    此时本跑分无效，应换续写式评测，不得拿绝对值比通用大模型。
  - 不以 loss 定论；多模型只比相对排名。
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from models.checkpoint import load_model
from models.device import get_device, apply_cpu_threads

LETTERS = ['A', 'B', 'C', 'D']


def iter_questions(data_dir, subjects=None, limit=0, seed=0):
    """读 CMMLU 风格 CSV（列 Question/A/B/C/D/Answer），yield dict。"""
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob('*.csv'))
    if subjects:
        want = set(subjects)
        files = [f for f in files if f.stem in want]
    rng = random.Random(seed)
    for f in files:
        with f.open(encoding='utf-8-sig', newline='') as fh:
            rows = list(csv.DictReader(fh))
        rows = [r for r in rows if all(r.get(k, '').strip() for k in ['Question', 'A', 'B', 'C', 'D', 'Answer'])
                and r['Answer'].strip() in LETTERS]
        if limit and len(rows) > limit:
            rows = rng.sample(rows, limit)
        for r in rows:
            yield {
                'subject': f.stem,
                'question': r['Question'].strip(),
                'choices': [r[k].strip() for k in LETTERS],
                'answer': r['Answer'].strip(),
            }


def build_prompt(q):
    """返回 (题干, 带选项列表的完整 prompt)。两种口径分开用：
    cond  只给题干，让模型续写选项文本（真正的 P(答案|题干)）
    letter 给完整题干+选项+"答案："，让模型续写 ABCD 字母
    """
    stem = q['question']
    full = (f"{stem}\n"
            f"A. {q['choices'][0]}\n"
            f"B. {q['choices'][1]}\n"
            f"C. {q['choices'][2]}\n"
            f"D. {q['choices'][3]}\n"
            f"答案：")
    return stem, full


def seq_nll(model, vocab, context, continuation, device, max_seq=256):
    """返回 (nll_sum, n_tokens)：context 不计 loss，只算 continuation 部分的 NLL。"""
    ctx_ids = [vocab.bos_idx] + vocab.encode(context, add_special_tokens=False)
    cont_ids = vocab.encode(continuation, add_special_tokens=False)
    full = ctx_ids + cont_ids
    if len(full) > max_seq:
        # 超长时截 context 头部（保留紧邻选项的尾部上下文，对判断最关键）
        overflow = len(full) - max_seq
        ctx_ids = [vocab.bos_idx] + ctx_ids[1 + overflow:]
        full = ctx_ids + cont_ids
    if not cont_ids:
        return 0.0, 0
    x = torch.tensor([full], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(x)
    logp = F.log_softmax(logits.float(), dim=-1)
    # logits 位置 i 预测 token full[i+1]；continuation 首 token 在 ctx_ids 长度处
    start = len(ctx_ids) - 1
    vals = []
    for j, tid in enumerate(cont_ids):
        pos = start + j
        if pos >= logits.shape[1]:
            break
        vals.append(-float(logp[0, pos, tid].item()))
    return sum(vals), len(vals)


def score_one(model, vocab, q, device, mode, max_seq):
    """返回 {letter: {'sum':..., 'mean':..., 'n':...}}。"""
    stem, full_prompt = build_prompt(q)
    out = {}
    for i, letter in enumerate(LETTERS):
        if mode == 'letter':
            ctx, cont = full_prompt, letter
        elif mode == 'full':
            ctx, cont = '', full_prompt + q['choices'][i]
        else:  # cond：只给题干，续写选项文本（真正的 P(答案文本|题干)）
            ctx, cont = stem + '\n答案：', q['choices'][i]
        s, n = seq_nll(model, vocab, ctx, cont, device, max_seq)
        out[letter] = {'sum': s, 'mean': s / n if n else float('inf'), 'n': n}
    return out


def pick(scores, norm):
    key = 'mean' if norm == 'mean' else 'sum'
    # 同分时按 ABCD 顺序取第一个（确定性）
    return min(LETTERS, key=lambda L: scores[L][key])


def run_model(model_name, ckpt_dir, vocab_path, questions, device, modes, norms, max_seq):
    model, vocab = load_model(ckpt_dir, vocab_path, device=device)
    model.eval()
    model.set_enhancements_active(True)
    t0 = time.time()
    details = []
    for qi, q in enumerate(questions):
        rec = {'subject': q['subject'], 'answer': q['answer'], 'question': q['question'], 'modes': {}}
        for mode in modes:
            sc = score_one(model, vocab, q, device, mode, max_seq)
            rec['modes'][mode] = {'scores': sc,
                                  **{norm: {'pick': pick(sc, norm)} for norm in norms}}
        details.append(rec)
        if (qi + 1) % 100 == 0:
            print(f'  {model_name}: {qi+1}/{len(questions)} ({time.time()-t0:.0f}s)', flush=True)
    # 汇总
    summary = {}
    for mode in modes:
        summary[mode] = {}
        for norm in norms:
            corr = sum(1 for d in details if d['modes'][mode][norm]['pick'] == d['answer'])
            summary[mode][norm] = {'correct': corr, 'n': len(details),
                                   'acc': round(corr / len(details), 4) if details else 0}
    return {'model': model_name, 'seconds': round(time.time() - t0, 1),
            'config': {'modes': modes, 'norms': norms, 'max_seq': max_seq},
            'summary': summary, 'details': details}


def resolve_model(spec):
    """把模型名解析成 (name, ckpt_path, vocab_path)。
    支持：
      name                     → checkpoints_train_8k_<name>/final_model.pt
      name=CKPT_DIR             → 该目录下 final_model.pt / vocab.json
      name=CKPT_DIR|VOCAB_PATH  → 显式路径
      finalfull                 → checkpoints_final_full/
    """
    if '=' in spec:
        name, rest = spec.split('=', 1)
    else:
        name, rest = spec, spec
    if '|' in rest:
        ckpt, vocab = rest.split('|', 1)
    else:
        ckpt, vocab = rest, str(Path(rest) / 'vocab.json')
    # 名字简写：r88a / r90a / finalfull → 项目标准目录
    if not Path(ckpt).exists() and '/' not in ckpt and '\\' not in ckpt:
        if name == 'finalfull':
            ckpt = 'checkpoints_final_full/final_model.pt'
            vocab = 'checkpoints_final_full/vocab.json'
        elif name.startswith('ff_r90a'):
            ckpt = 'checkpoints_final_full_r90a/final_model.pt'
            vocab = 'checkpoints_final_full_r90a/vocab.json'
        else:
            ckpt = f'checkpoints_train_8k_{name}/final_model.pt'
            vocab = f'checkpoints_train_8k_{name}/vocab.json'
    elif Path(ckpt).is_dir() or not str(ckpt).endswith('.pt'):
        ckpt = str(Path(ckpt) / 'final_model.pt')
    return name, ckpt, vocab


def main():
    ap = argparse.ArgumentParser(description='字符级模型多选题 loglikelihood 打分')
    ap.add_argument('--models', nargs='+', required=True,
                    help='模型名，逗号分隔 ckpt|vocab|显示名，如 r88a=F:/x/checkpoints/vocab.json')
    ap.add_argument('--data', required=True, help='CMMLU CSV 根目录（dev/ 或 test/）')
    ap.add_argument('--subjects', nargs='*', default=None, help='限定学科（stem），默认全部')
    ap.add_argument('--limit', type=int, default=0, help='每科抽题数，0=全量')
    ap.add_argument('--total', type=int, default=0, help='全局总题数上限（跨科均匀截断），0=不限')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--modes', default='cond,letter', help='逗号分隔：cond,letter,full')
    ap.add_argument('--norms', default='sum,mean', help='逗号分隔：sum,mean')
    ap.add_argument('--max-seq', type=int, default=256)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=0)
    ap.add_argument('--out', required=True, help='输出 JSON 路径')
    ap.add_argument('--txt', default='', help='同时输出可读 txt 路径')
    args = ap.parse_args()

    apply_cpu_threads(args.threads)
    device = get_device(args.device)
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    norms = [n.strip() for n in args.norms.split(',') if n.strip()]

    questions = list(iter_questions(args.data, args.subjects, args.limit, args.seed))
    if args.total and len(questions) > args.total:
        rng = random.Random(args.seed + 1)
        # 按学科轮转抽样，保证覆盖多学科而非集中前几科
        by_sub = defaultdict(list)
        for q in questions:
            by_sub[q['subject']].append(q)
        subs = sorted(by_sub)
        picked = []
        while len(picked) < args.total:
            progressed = False
            for s in subs:
                if by_sub[s] and len(picked) < args.total:
                    picked.append(by_sub[s].pop(rng.randrange(len(by_sub[s]))))
                    progressed = True
            if not progressed:
                break
        questions = picked
    print(f'题目数 = {len(questions)}（{args.data}）；模式={modes} 归一化={norms}', flush=True)

    results = []
    for spec in args.models:
        name, ckpt, vocab = resolve_model(spec)
        print(f'[{name}] 加载 {ckpt}', flush=True)
        results.append(run_model(name, ckpt, vocab, questions, device, modes, norms, args.max_seq))

    payload = {'params': vars(args), 'n_questions': len(questions),
               'random_baseline': 0.25, 'results': results}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'JSON → {out}', flush=True)

    if args.txt:
        lines = [f'多选题 loglikelihood 跑分（n={len(questions)}, 随机基线=25%）', '']
        for r in results:
            lines.append(f"== {r['model']}  ({r['seconds']}s) ==")
            for mode in modes:
                for norm in norms:
                    s = r['summary'][mode][norm]
                    lines.append(f"  {mode}/{norm}: {s['correct']}/{s['n']} = {s['acc']:.4f}")
            lines.append('')
        Path(args.txt).write_text('\n'.join(lines), encoding='utf-8')
        print(f'TXT → {args.txt}', flush=True)


if __name__ == '__main__':
    main()
