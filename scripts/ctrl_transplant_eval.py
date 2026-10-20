"""10-20 控制器状态搬运评测：主干只看本段，控制器额外读另一段前文，看生成 / loss 有没有变化。

两部分：
  tf  ：val 序列切成 P | Q 两半，只给主干 Q，比较 Q 的 loss——
        off（不开控制器）/ fresh（控制器只读 Q）/ own（控制器读本条 P+Q）/
        other（控制器读别条 P + 本条 Q）/ full（主干、控制器都读 P+Q，参照）。
        own < fresh 且 own < other → 控制器真把前文内容带过来了；own ≈ other < fresh → 只是"热状态"本身有用。
  gen ：先由话题提示 A 生成一段，再用中性提示 B 生成，控制器分别 fresh / 搬 A 的状态 / off，
        同一随机种子；统计 B 生成文本与本话题 A、与其它话题 A 的字二元组重叠（特异重叠 = 本 - 其它）。

用法：
  python scripts/ctrl_transplant_eval.py --config configs/config_train_8k_r58.yaml \
      --model checkpoints_train_8k_r58/final_model.pt --vocab checkpoints_train_8k_r58/vocab.json --out x.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from models.checkpoint import load_model
from models.config_loader import load_config
from models.controller import ControllerOutput
from models.device import apply_cpu_threads
from scripts.baseline_eval import load_val_set, apply_value_relative_safe_pow

TOPICS = [
    "诸葛亮是三国时期蜀汉的丞相，",
    "足球比赛进入下半场，主队前锋",
    "这道红烧肉的做法很简单，先把五花肉",
    "量子计算机利用量子比特",
    "股市今天大幅下跌，上证指数",
    "春天来了，公园里的桃花",
]
NEUTRAL = ["接下来我们说说", "他说：", "总的来说，"]
TF_BUCKETS = ((0, 32), (32, 64), (64, 10 ** 9))


class PrefixHook:
    """新序列首步（past_kv 为空）时让控制器先读 prefix 再读本段，信号只留本段那几位；之后增量步照常。"""

    def __init__(self, controller):
        self.prefix = None
        self._orig = controller.forward
        controller.forward = self

    def __call__(self, token_ids, past_kv=None, use_cache=False, start_pos=0, init_state=None):
        if self.prefix is None or past_kv or init_state is not None:
            return self._orig(token_ids, past_kv=past_kv, use_cache=use_cache, start_pos=start_pos,
                              init_state=init_state)
        prefix = self.prefix.to(token_ids.device).expand(token_ids.size(0), -1)
        sig, presents = self._orig(torch.cat([prefix, token_ids], 1), past_kv=None,
                                   use_cache=use_cache, start_pos=0)
        T = token_ids.size(1)
        cut = lambda t: t[:, -T:] if t is not None and t.dim() >= 3 else t
        mem = None if sig.mem_kv is None else (cut(sig.mem_kv[0]), cut(sig.mem_kv[1]))
        film = None if sig.film_per_layer is None else [
            None if f is None else (cut(f[0]), cut(f[1])) for f in sig.film_per_layer]
        return ControllerOutput(mem_kv=mem, film_per_layer=film, direction=cut(sig.direction),
                                state=sig.state), presents


def _nll(model, x, y, pad_idx):
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                           ignore_index=pad_idx, reduction="none").view(y.shape)


def eval_tf(model, hook, loader, pad_idx, split):
    names = ["off", "fresh", "own", "other", "full"]
    acc = {n: [[0.0, 0] for _ in TF_BUCKETS] for n in names}
    prev_p = None
    with torch.no_grad():
        for batch in loader:
            x, y = batch["input_ids"], batch["target_ids"]
            p, q, yq = x[:, :split], x[:, split:], y[:, split:]
            other_p = torch.roll(p, 1, 0) if p.size(0) > 1 else (prev_p if prev_p is not None else p)
            prev_p = p
            res = {}
            model._rt_controller = False
            hook.prefix = None
            res["off"] = _nll(model, q, yq, pad_idx)
            model._rt_controller = True
            res["fresh"] = _nll(model, q, yq, pad_idx)
            res["full"] = _nll(model, x, y, pad_idx)[:, split:]
            for name, pre in (("own", p), ("other", other_p)):
                hook.prefix = None
                rows = []
                for b in range(q.size(0)):  # prefix 逐条不同，逐条跑
                    hook.prefix = pre[b:b + 1]
                    rows.append(_nll(model, q[b:b + 1], yq[b:b + 1], pad_idx))
                res[name] = torch.cat(rows, 0)
            hook.prefix = None
            valid = yq != pad_idx
            pos = torch.arange(yq.size(1)).unsqueeze(0).expand_as(yq)
            for n in names:
                for k, (lo, hi) in enumerate(TF_BUCKETS):
                    m = valid & (pos >= lo) & (pos < hi)
                    acc[n][k][0] += res[n][m].double().sum().item()
                    acc[n][k][1] += int(m.sum())
    out = {}
    for n in names:
        tot_s = sum(a[0] for a in acc[n]); tot_c = sum(a[1] for a in acc[n])
        out[n] = {"all": tot_s / max(tot_c, 1)}
        for (lo, hi), a in zip(TF_BUCKETS, acc[n]):
            out[n][f"q{lo}-{hi if hi < 10 ** 9 else 'end'}"] = a[0] / max(a[1], 1)
    return out


def _gen(model, vocab, prompt_ids, n, seed, args):
    torch.manual_seed(seed)
    ids = model.generate(list(prompt_ids), max_length=n, temperature=args.temperature, top_k=args.top_k,
                         repetition_penalty=args.rep_penalty, top_p=args.top_p,
                         eos_id=vocab.eos_idx, pad_id=vocab.pad_idx)
    if ids[:len(prompt_ids)] == list(prompt_ids):
        ids = ids[len(prompt_ids):]
    return ids


def _bigrams(s):
    return {s[i:i + 2] for i in range(len(s) - 1) if s[i].strip() and s[i + 1].strip()}


def eval_gen(model, hook, vocab, args):
    enc = lambda s: [vocab.bos_idx] + vocab.encode(s, add_special_tokens=False)
    dec = lambda ids: vocab.decode(ids, skip_special=True)
    model._rt_controller = True
    hook.prefix = None
    a_ids, a_txt = [], []
    for k, t in enumerate(TOPICS):
        p = enc(t)
        g = _gen(model, vocab, p, args.a_len, 1000 + k, args)
        a_ids.append(p + g)
        a_txt.append(t + dec(g))
    a_bg = [_bigrams(s) for s in a_txt]
    samples, stats = [], {c: {"own": 0.0, "other": 0.0, "n": 0} for c in ("fresh", "transplant", "off")}
    for k in range(len(TOPICS)):
        for j, b in enumerate(NEUTRAL):
            pb = enc(b)
            for s in range(args.seeds):
                seed = 7 * k + 31 * j + s
                row = {"topic": k, "b": b, "seed": seed}
                for cond in ("fresh", "transplant", "off"):
                    model._rt_controller = cond != "off"
                    hook.prefix = torch.tensor([a_ids[k]]) if cond == "transplant" else None
                    txt = dec(_gen(model, vocab, pb, args.b_len, seed, args))
                    hook.prefix = None
                    bg = _bigrams(txt) - _bigrams(b)
                    own = len(bg & a_bg[k]) / max(len(bg), 1)
                    oth = sum(len(bg & a_bg[o]) / max(len(bg), 1) for o in range(len(TOPICS)) if o != k)
                    oth /= max(len(TOPICS) - 1, 1)
                    stats[cond]["own"] += own; stats[cond]["other"] += oth; stats[cond]["n"] += 1
                    row[cond] = txt
                    row[cond + "_overlap"] = [round(own, 4), round(oth, 4)]
                samples.append(row)
    for c in stats:
        n = max(stats[c].pop("n"), 1)
        stats[c] = {k: v / n for k, v in stats[c].items()}
        stats[c]["specific"] = stats[c]["own"] - stats[c]["other"]
    return {"a_texts": a_txt, "stats": stats, "samples": samples}


def main():
    ap = argparse.ArgumentParser(description="控制器状态搬运评测")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tf-seqs", type=int, default=120, help="0 = 跳过 tf 部分")
    ap.add_argument("--split", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--a-len", type=int, default=120)
    ap.add_argument("--b-len", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.2)
    args = ap.parse_args()
    t0 = time.time()
    config = load_config(args.config)
    apply_cpu_threads(int(config.get("training", {}).get("cpu_threads", 0) or 0))
    model, vocab = load_model(args.model, args.vocab, device="cpu")
    model.eval()
    model.set_enhancements_active(True)
    if getattr(model, "char_merge_enabled", False):
        model.char_merge.incremental_buffer = True
        model.char_merge.reset_buffer()
    apply_value_relative_safe_pow(model, True)
    if not getattr(model, "controller_enabled", False):
        raise SystemExit("模型没有控制器")
    hook = PrefixHook(model.controller)
    result = {"model": args.model, "split": args.split}
    if args.tf_seqs > 0:
        val_dataset, _ = load_val_set(config, args.tf_seqs)
        loader = torch.utils.data.DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        result["tf"] = eval_tf(model, hook, loader, int(vocab.pad_idx), args.split)
        print(f"[tf] 序列数={len(val_dataset)}（{time.time() - t0:.0f}s）")
        for n, r in result["tf"].items():
            print(f"  {n:6s} " + "  ".join(f"{k}={v:.4f}" for k, v in r.items()))
    if not args.skip_gen:
        result["gen"] = eval_gen(model, hook, vocab, args)
        print(f"[gen] 样本={len(result['gen']['samples'])}（{time.time() - t0:.0f}s）")
        for c, s in result["gen"]["stats"].items():
            print(f"  {c:10s} 本话题重叠={s['own']:.4f} 其它话题={s['other']:.4f} 特异={s['specific']:+.4f}")
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"写入 {args.out}（{time.time() - t0:.0f}s）")


if __name__ == "__main__":
    main()
