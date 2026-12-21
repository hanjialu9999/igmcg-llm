"""生成对比：各模型 Controller 开/关 × 12 提示词 × (greedy 42 + 采样档 seed 42,0..3)，CPU。
用法: python scripts/gen_cmp.py out.json r47 r48 ... [--max-length N] [--eos-penalty F] [--top-p F] [--repetition-penalty F] [--temperature F] [--top-k N] [--min-p F] [--legacy]
      --base 模型先重生成 greedy 开 12 条，与 --ref 比对确定性。
      【2026-11-30 13:15 用户拍板】缺省=新口径(256上限/eos0自然停/top_p0.95/无惩罚rep1.0/温度1.0/top_k0/min_p0.05)，
      采样档统一 T1.0（greedy 保留作确定性对照），题数 12×(1+5)=72，且不带入 r45 旧口径 ref 样本。
      --legacy 显式回历史口径(30字/eos-5/top_p1.0/rep1.4/top_k50/min_p0/T0.8+T1.1，132题)，供 r45 复现；
      --legacy 下再传覆盖参数仍按「值≠历史默认」判定是否去基线。"""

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


def gen(m, v, ctrl, setting, temp, seed, p, max_length=None, trace=None, eos_penalty=None, top_p=None, repetition_penalty=None,
        top_k=None, min_p=None, legacy=False):
    """trace 给 dict 时（且模型有总门、控制器开）记录生成 ids 与逐步门值：trace['ids'] / ['gates'] / ['n_prompt']。
    缺省参数取 baseline_eval.NEW_GEN_PARAMS（新口径）；legacy=True 取 GEN_PARAMS（历史口径，r45 复现专用）。
    各覆盖参数非 None 时覆盖当前口径；top_k<=0 关闭 top-k，min_p=0.05 在 top_k 关闭后兜底。"""
    import numpy as np, torch
    from scripts.generate import generate_text
    from baseline_eval import GEN_PARAMS, NEW_GEN_PARAMS

    if getattr(m, "controller_enabled", False):
        m._rt_controller = ctrl == "on"
    if getattr(m, "char_merge_enabled", False):
        m.char_merge.reset_buffer()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    kw = dict(GEN_PARAMS if legacy else NEW_GEN_PARAMS)
    kw["temperature"] = temp
    if max_length is not None:  # 只改本次续写长度，不动共用的参数表
        kw["max_length"] = max_length
    if eos_penalty is not None:  # 0.0 不加罚收尾、自然停
        kw["eos_penalty"] = eos_penalty
    if top_p is not None:
        kw["top_p"] = top_p
    if repetition_penalty is not None:  # 1.0 无惩罚
        kw["repetition_penalty"] = repetition_penalty
    if top_k is not None:
        kw["top_k"] = top_k
    if min_p is not None:
        kw["min_p"] = min_p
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
        "--legacy", action="store_true",
        help="显式回历史口径(30/eos-5/top_p1/rep1.4/top_k50/min_p0/T0.8+T1.1)；缺省=新口径",
    )
    ap.add_argument(
        "--max-length",
        type=int,
        help="续写 token 数，缺省用当前口径；受模型 max_seq_length 限制",
    )
    ap.add_argument(
        "--eos-penalty", type=float, default=None,
        help="覆盖当前口径的 eos_penalty；新口径缺省 0.0（自然停、不强制撑满）",
    )
    ap.add_argument(
        "--top-p", type=float, default=None,
        help="覆盖 generate_text 的 top_p；新口径缺省 0.95",
    )
    ap.add_argument(
        "--repetition-penalty", type=float, default=None,
        help="覆盖 repetition_penalty；新口径缺省 1.0=无惩罚",
    )
    ap.add_argument(
        "--top-k", type=int, default=None,
        help="覆盖 top_k；新口径缺省 0（关闭 top-k，配 min_p0.05 兜底）",
    )
    ap.add_argument(
        "--min-p", type=float, default=None,
        help="覆盖 min_p；新口径缺省 0.05（关闭 top_k 后按最大概率比例截断）",
    )
    ap.add_argument(
        "--temperature", type=float, default=None,
        help="覆盖采样档温度；新口径缺省 1.0（greedy 档保留作确定性对照）",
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
    PROMPTS, SETS = ref["prompts"], [list(s) for s in ref["sets"]]
    from baseline_eval import GEN_PARAMS, NEW_GEN_PARAMS

    ACTIVE = dict(GEN_PARAMS if a.legacy else NEW_GEN_PARAMS)
    # 采样档：缺省新口径=单一 T1.0（72 题）；--legacy=历史 T0.8/T1.1 两档（132 题）
    eff_temp = a.temperature if a.temperature is not None else ACTIVE["temperature"]
    if a.legacy and a.temperature is None:
        eff_temp = None
    if eff_temp is not None:
        greedy = [list(s) for s in SETS if s[1] == 0.0]
        sample_seeds = next((s[2] for s in SETS if s[1] != 0.0), [42, 0, 1, 2, 3])
        SETS = greedy + [[f"T{eff_temp}", eff_temp, list(sample_seeds)]]
        # 题数 = 提示词数 × 各档 seed 总数（greedy 1 + 采样档 5 = 6 → 12×6=72）。
        # 旧文案误用 len(SETS)（档数=2）当题数打印成 24，实测 json 有 576 样本=4模型×2ctrl×72，纯日志误导。
        n_draws = sum(len(s[2]) for s in SETS)
        print(f"采样档统一为单一温度 {eff_temp}（greedy 保留 temp=0；题数 {len(PROMPTS)}×{n_draws}={len(PROMPTS)*n_draws}）", flush=True)
    # r45 greedy 复现检查只在 --legacy 时做：新口径下 ref 样本会被 gen_changed 全部排除
    # （见下方），该检查无意义，且不该依赖可能已不存在的 r45 checkpoint（2026-12-01 踩坑）。
    if a.legacy:
        # legacy 复现检查依赖 base checkpoint；历史 ckpt（如 r45）可能已删。
        # 缺失时跳过复现检查、照常跑其余模型（与新口径分支对称，2026-12-01 修复）。
        ck = ROOT / a.ckpt_fmt.format(a.base)
        if not (ck / "final_model.pt").exists():
            same = None
            print(f"legacy：{a.base} checkpoint 不存在（{ck}），跳过 greedy 复现检查，照常跑其余模型", flush=True)
        else:
            m, v = setup(a.base, a.ckpt_fmt)
            old = {
                s["prompt"]: s["cont"]
                for s in ref["samples"]
                if s["model"] == a.base and s["controller"] == "on" and s["setting"] == "greedy"
            }
            # 复现检查故意用历史口径 GEN_PARAMS（ref 生成时的口径）验证模型同源；
            # 若这里传新参数，反而会与旧口径 ref 对不上、误报"复现失败"，故 legacy=True。
            same = sum(gen(m, v, "on", "greedy", 0.0, 42, p, legacy=True) == old[p] for p in PROMPTS)
            print(f"{a.base} greedy 重生成一致 {same}/{len(PROMPTS)}", flush=True)
    else:
        same = None
        print(f"新口径：跳过 {a.base} greedy 复现检查（ref 样本不带入，无需加载 base）", flush=True)
    samples = [dict(s) for s in ref["samples"] if s["model"] == a.base]
    # 口径与历史 ref 不同（新口径默认就不同）时，ref 基线样本不可比 → 都排除
    gen_changed = (
        not a.legacy
        or (a.max_length is not None and a.max_length != GEN_PARAMS["max_length"])
        or (a.eos_penalty is not None and a.eos_penalty != GEN_PARAMS["eos_penalty"])
        or (a.top_p is not None and a.top_p != 1.0)
        or (a.repetition_penalty is not None and a.repetition_penalty != GEN_PARAMS["repetition_penalty"])
        or (a.top_k is not None and a.top_k != GEN_PARAMS["top_k"])
        or (a.min_p is not None and a.min_p != 0.0)
        or (eff_temp is not None)  # 改温度会合并采样档、题集结构变
    )
    if gen_changed:
        samples = []
        print(f"口径改动(legacy={a.legacy}, max_length={a.max_length}, eos_penalty={a.eos_penalty}, top_p={a.top_p}, repetition_penalty={a.repetition_penalty}, top_k={a.top_k}, min_p={a.min_p}, temperature={eff_temp})：不带入 {a.base} 的 ref 样本", flush=True)
    for n in a.models:
        t0 = time.time()
        m, v = setup(n, a.ckpt_fmt)
        for ctrl in a.ctrl.split(","):
            for setting, temp, seeds in SETS:
                for sd in seeds:
                    for p in PROMPTS:
                        tr = {} if a.gate_mark else None
                        c = gen(m, v, ctrl, setting, temp, sd, p, a.max_length, trace=tr,
                                eos_penalty=a.eos_penalty, top_p=a.top_p,
                                repetition_penalty=a.repetition_penalty,
                                top_k=a.top_k, min_p=a.min_p, legacy=a.legacy)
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
    params = dict(ACTIVE)
    # legacy 口径的 top_p/top_k/min_p 不在 GEN_PARAMS 里，显式落盘，保证 json 自描述
    params.setdefault("top_p", 1.0)
    params.setdefault("top_k", 50)
    params.setdefault("min_p", 0.0)
    if a.max_length is not None:
        params["max_length"] = a.max_length
    if a.eos_penalty is not None:
        params["eos_penalty"] = a.eos_penalty
    if a.top_p is not None:
        params["top_p"] = a.top_p
    if a.repetition_penalty is not None:
        params["repetition_penalty"] = a.repetition_penalty
    if a.top_k is not None:
        params["top_k"] = a.top_k
    if a.min_p is not None:
        params["min_p"] = a.min_p
    if eff_temp is not None:
        params["temperature_sampling"] = eff_temp  # 采样档统一温度；GREEDY 档 temp=0 保留
    json.dump(
        {
            "params": params,
            "prompts": PROMPTS,
            "sets": SETS,
            "r45_greedy_repro": f"{same}/{len(PROMPTS)}" if same is not None else "skipped(口径无需/ckpt缺失)",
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
