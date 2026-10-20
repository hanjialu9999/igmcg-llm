"""生成对比：各模型 Controller 开/关 × 12 提示词 × (greedy 42 + T0.8/T1.1 各 seed 42,0..3)，CPU。
用法: python scripts/gen_cmp.py out.json r47 r48 ... [--max-length N]
      --base 模型先重生成 greedy 开 12 条，与 --ref 比对确定性。"""

import json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def strip_echo(text, prompt, vocab):
    """截掉回显的提示词；英文提示会被分词器归一化（"Hello, how are you" → "hello,howareyou"），两种回显都截。"""
    tk = vocab.encode(prompt)
    if tk and tk[-1] == vocab.eos_idx:
        tk = tk[:-1]
    for pre in (prompt, vocab.decode(tk).strip()):
        if pre and text.startswith(pre):
            return text[len(pre) :]
    return text


def metrics(ss):
    cs = [s["cont"] for s in ss]
    ch = "".join(cs)
    bg = [c[i : i + 2] for c in cs for i in range(len(c) - 1)]
    return {
        "n": len(cs),
        "avg_chars": round(sum(map(len, cs)) / len(cs), 1),
        "distinct1": round(len(set(ch)) / max(1, len(ch)), 4),
        "distinct2": round(len(set(bg)) / max(1, len(bg)), 4),
    }


def setup(name, ckpt_fmt="checkpoints_train_8k_{}"):
    for p in (str(ROOT), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from models.checkpoint import load_model
    from baseline_eval import apply_value_relative_safe_pow

    ck = ROOT / ckpt_fmt.format(name)
    m, v = load_model(str(ck / "final_model.pt"), str(ck / "vocab.json"), device="cpu")
    m.eval()
    m.set_enhancements_active(True)
    if getattr(m, "char_merge_enabled", False):
        m.char_merge.incremental_buffer = True
    apply_value_relative_safe_pow(m, True)
    return m, v


def mark_gates(vocab, ids, gates, thr=0.5, left="〖", right="〗"):
    """10-20 门标注：逐 token 按门值 g>thr 判开，连续开的片段用 〖〗 括起来。
    gates[i] 是预测 ids[i] 那一步（上一位置）的门值；字节级 token 先拼成字符再判（任一字节开即算开）。
    返回 (标注文本, 不带标记的文本, 开门 token 占比)。"""
    pre = getattr(vocab, "BYTE_PREFIX", None)
    special = {getattr(vocab, k, None) for k in ("pad_idx", "bos_idx", "eos_idx", "sep_idx")}
    pieces, buf, bopen, n_open, n = [], [], False, 0, 0
    for tid, g in zip(ids, gates):
        if tid in special:
            continue
        n += 1
        op = g > thr
        n_open += op
        w = vocab.idx2word.get(tid, vocab.idx2word.get(str(tid), "<?>"))
        if pre and isinstance(w, str) and w.startswith(pre):
            buf.append(int(w[len(pre) :]))
            bopen = bopen or op
            continue
        if buf:
            pieces.append((bytes(buf).decode("utf-8", errors="replace"), bopen))
            buf, bopen = [], False
        pieces.append((w.replace("[SEP]", "").replace("[sep]", ""), op))
    if buf:
        pieces.append((bytes(buf).decode("utf-8", errors="replace"), bopen))
    out, prev = [], False
    for s, op in pieces:
        if op != prev:
            out.append(left if op else right)
            prev = op
        out.append(s)
    if prev:
        out.append(right)
    return "".join(out), "".join(s for s, _ in pieces), n_open / max(n, 1)


def gen(m, v, ctrl, setting, temp, seed, p, max_length=None, trace=None):
    """trace 给 dict 时（且模型有总门、控制器开）记录生成 ids 与逐步门值：trace['ids'] / ['gates'] / ['n_prompt']。"""
    import numpy as np, torch
    from scripts.generate import generate_text
    from baseline_eval import GEN_PARAMS

    if getattr(m, "controller_enabled", False):
        m._rt_controller = ctrl == "on"
    if getattr(m, "char_merge_enabled", False):
        m.char_merge.reset_buffer()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    kw = dict(GEN_PARAMS)
    kw["temperature"] = temp
    if max_length is not None:  # 只改本次续写长度，不动共用的 GEN_PARAMS
        kw["max_length"] = max_length
    proj = getattr(m, "controller_gate_proj", None)
    hook = None
    if trace is not None and proj is not None and ctrl == "on":
        gates, orig = [], m.generate
        # 每次前向门投影只调一次，取末位置（预测下一个 token 的那一步）
        hook = proj.register_forward_hook(
            lambda mod, inp, out: gates.append(torch.sigmoid(out[0, -1, 0].float()).item())
        )

        def _gen(*a, **k):
            trace["ids"] = orig(*a, **k)
            return trace["ids"]

        m.generate = _gen
        tk = v.encode(p)
        trace.update(gates=gates, n_prompt=len(tk) - (1 if tk and tk[-1] == v.eos_idx else 0))
    try:
        with torch.no_grad():
            t = generate_text(m, v, p, device="cpu", **kw)
    finally:
        if hook is not None:
            hook.remove()
            del m.generate
    return strip_echo(t, p, v)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="多模型生成对比")
    ap.add_argument("out")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--ref", default="baselines/pack_20261005/r45_r46_gen.json")
    ap.add_argument(
        "--base", default="r45", help="从 ref 取样本并重生成 greedy 开比对确定性"
    )
    ap.add_argument("--ckpt-fmt", default="checkpoints_train_8k_{}")
    ap.add_argument(
        "--max-length",
        type=int,
        help="续写 token 数，缺省用 GEN_PARAMS；受模型 max_seq_length 限制",
    )
    ap.add_argument("--ctrl", default="on,off", help="跑哪些控制器模式，逗号分隔")
    ap.add_argument(
        "--gate-mark",
        action="store_true",
        help="有总门的模型在控制器开时记逐 token 门值，样本加 gate / marked（〖〗=门开）/ gate_open",
    )
    a = ap.parse_args(argv)
    rp = Path(a.ref)
    rp = rp if rp.is_absolute() else ROOT / rp
    ref = json.load(open(rp, encoding="utf-8"))
    PROMPTS, SETS = ref["prompts"], ref["sets"]
    m, v = setup(a.base, a.ckpt_fmt)
    from baseline_eval import GEN_PARAMS

    old = {
        s["prompt"]: s["cont"]
        for s in ref["samples"]
        if s["model"] == a.base and s["controller"] == "on" and s["setting"] == "greedy"
    }
    same = sum(gen(m, v, "on", "greedy", 0.0, 42, p) == old[p] for p in PROMPTS)
    print(f"{a.base} greedy 重生成一致 {same}/{len(PROMPTS)}", flush=True)
    samples = [dict(s) for s in ref["samples"] if s["model"] == a.base]
    if a.max_length is not None and a.max_length != GEN_PARAMS["max_length"]:
        samples = []  # ref 里的基线样本是默认长度，混进来不可比
        print(f"--max-length {a.max_length}：不带入 {a.base} 的 ref 样本", flush=True)
    for n in a.models:
        t0 = time.time()
        m, v = setup(n, a.ckpt_fmt)
        for ctrl in a.ctrl.split(","):
            for setting, temp, seeds in SETS:
                for sd in seeds:
                    for p in PROMPTS:
                        tr = {} if a.gate_mark else None
                        c = gen(m, v, ctrl, setting, temp, sd, p, a.max_length, trace=tr)
                        s = {
                            "model": n,
                            "controller": ctrl,
                            "setting": setting,
                            "seed": sd,
                            "prompt": p,
                            "text": p + c,
                            "cont": c,
                        }
                        if tr and "ids" in tr:
                            ids = tr["ids"][tr["n_prompt"] :]
                            g = tr["gates"][: len(ids)]
                            marked, plain, frac = mark_gates(v, ids, g)
                            s.update(
                                gate=[round(x, 4) for x in g],
                                marked=marked.strip(),
                                gate_open=round(frac, 4),
                                mark_match=plain.strip() == c,
                            )
                        samples.append(s)
        print(f"{n} 完成 {round(time.time() - t0)}s", flush=True)
    met = {}
    for s in samples:
        met.setdefault(f"{s['model']}-{s['controller']}/{s['setting']}", []).append(s)
    met = {k: metrics(x) for k, x in met.items()}
    params = dict(GEN_PARAMS)
    if a.max_length is not None:
        params["max_length"] = a.max_length
    json.dump(
        {
            "params": params,
            "prompts": PROMPTS,
            "sets": SETS,
            "r45_greedy_repro": f"{same}/{len(PROMPTS)}",
            "metrics": met,
            "samples": samples,
        },
        open(a.out, "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=1,
    )
    for k, x in met.items():
        print(k, x)
    return 0


if __name__ == "__main__":
    sys.exit(main())
