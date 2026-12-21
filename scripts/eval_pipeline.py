"""一键评测流程：4 个 CPU 评测 -> 生成对比 -> 盲评出题 -> 裁判任务。
用法: python scripts/eval_pipeline.py r55 [r54s43 ...] --compare r47 [--compare ...] --work-dir D
      [--tag _r55] [--gen-out PATH] [--gen-max-length N] [--gen-eos-penalty F] [--gen-top-p F] [--gen-repetition-penalty F]
      [--gen-top-k N] [--gen-min-p F] [--gen-temperature F] [--gen-legacy]
      [--blind-off M] [--gate-mark] [--fast-eval] [--ppl-max-seqs N] [--note TEXT] [--skip-eval] [--force] [--dry-run]
【2026-11-30 13:15 用户拍板】缺省=新口径：256上限 + eos0自然停 + top_p0.95 + 无惩罚rep1.0
      + 采样档温度1.0(greedy保留) + top_k0 + min_p0.05；盲评缺省不带 r45 基线（旧口径不可比）。
      --gen-legacy 显式回历史口径(30/eos-5/top_p1/rep1.4/top_k50/min_p0/T0.8+T1.1，带 r45 基线)，供复现；
      --gen-legacy 下再改任一参数仍按「值≠历史默认」去掉基线。"""

import argparse, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import blind_eval

PACK = "baselines/pack_20261005"
BASE = "r45"
# 生成口径默认值：缺省从 baseline_eval.NEW_GEN_PARAMS 动态读取（2026-11-30 13:15 用户拍板）；
# --gen-legacy 走 GEN_PARAMS（历史口径，r45 复现用）。gen_cmp 也按同一口径取默认值。
_GEN_DEFAULT_FALLBACK = {"max_length": 256, "eos_penalty": 0.0, "top_p": 0.95,
                         "repetition_penalty": 1.0, "top_k": 0, "min_p": 0.05, "temperature": 1.0}
_GEN_LEGACY_FALLBACK = {"max_length": 30, "eos_penalty": -5.0, "top_p": 1.0,
                        "repetition_penalty": 1.4, "top_k": 50, "min_p": 0.0, "temperature": None}


def gen_defaults(legacy=False):
    try:
        from baseline_eval import GEN_PARAMS, NEW_GEN_PARAMS
        p = GEN_PARAMS if legacy else NEW_GEN_PARAMS
        return {
            "max_length": p["max_length"],
            "eos_penalty": p["eos_penalty"],
            "top_p": p.get("top_p", 1.0),
            "repetition_penalty": p["repetition_penalty"],
            "top_k": p.get("top_k", 50),
            "min_p": p.get("min_p", 0.0),
            "temperature": p.get("temperature") if not legacy else None,
        }
    except Exception:  # 无 torch 的极简环境（如 dry-run）回退到常量
        return dict(_GEN_LEGACY_FALLBACK if legacy else _GEN_DEFAULT_FALLBACK)


def eval_jobs(name, max_seqs=240, fast=False):
    """返回 [(输出文件名, 子进程 argv)]。

    【11-29 加速】fast=True 只跑 tf on/off 两项（约 4min，跳过 O(T^2) 的 prefix 诊断）；
    默认 False 仍是原 4 项，历史复现与在跑版本不受影响。
    max_seqs 控制两份 3mode 的序列数（默认 240；设 60 可省约 30min，ppl 仅作诊断、不用于定论）。
    """
    ck = f"checkpoints_train_8k_{name}"
    common = [
        "--config",
        f"configs/config_train_8k_{name}.yaml",
        "--model",
        f"{ck}/final_model.pt",
        "--vocab",
        f"{ck}/vocab.json",
        "--device",
        "cpu",
    ]
    tail = [
        "--char-merge-buffer",
        "on",
        "--value-relative-safe-pow",
        "on",
        "--no-gen",
    ]
    specs = [
        (f"{name}_on_packval.json", "tf", "on", []),
        (f"{name}_off_packval.json", "tf", "off", []),
    ]
    # 【11-29 加速】fast 模式跳过两份 3mode（prefix 逐 token O(T^2)，各约 20min）。
    # 3mode 仅用于诊断 TF 泄漏 / train-infer 差异，结构改动版才需要；常规版 ppl 两项足够。
    # max_seqs 默认 240 保持原文件名 r<v>_3mode_240.json；给其他值（如 60）时改后缀避免覆盖历史基准。
    if not fast:
        tag3 = f"_{max_seqs}"
        specs += [
            (
                f"{name}_3mode{tag3}.json",
                "tf,prefix,incremental",
                "on",
                ["--max-seqs", str(max_seqs)],
            ),
            (
                f"{name}off_3mode{tag3}.json",
                "tf,prefix,incremental",
                "off",
                ["--max-seqs", str(max_seqs)],
            ),
        ]
    jobs = []
    for fn, modes, ctrl, extra in specs:
        argv = (
            [sys.executable, "scripts/baseline_eval.py"]
            + common
            + ["--modes", modes]
            + extra
            + ["--controller", ctrl]
            + tail
            + ["--out", f"{PACK}/{fn}"]
        )
        jobs.append((fn, argv))
    return jobs


def plan(a):
    """把命令行参数展开成流程计划（纯函数，不落盘、不起进程）。"""
    new = list(a.models)
    cmp_ = list(a.compare)
    tag = a.tag if a.tag is not None else "_" + "_".join(new)
    gen_out = a.gen_out or f"{PACK}/" + "_".join(cmp_ + new) + "_gen.json"
    gen_cmd = [sys.executable, "scripts/gen_cmp.py", gen_out] + cmp_ + new
    legacy = getattr(a, "gen_legacy", False)
    if legacy:
        gen_cmd += ["--legacy"]
    gen_len = getattr(a, "gen_max_length", None)
    if gen_len is not None:
        gen_cmd += ["--max-length", str(gen_len)]
    gen_eos = getattr(a, "gen_eos_penalty", None)
    if gen_eos is not None:
        gen_cmd += ["--eos-penalty", str(gen_eos)]
    gen_top_p = getattr(a, "gen_top_p", None)
    if gen_top_p is not None:
        gen_cmd += ["--top-p", str(gen_top_p)]
    gen_rep = getattr(a, "gen_repetition_penalty", None)
    if gen_rep is not None:
        gen_cmd += ["--repetition-penalty", str(gen_rep)]
    gen_top_k = getattr(a, "gen_top_k", None)
    if gen_top_k is not None:
        gen_cmd += ["--top-k", str(gen_top_k)]
    gen_min_p = getattr(a, "gen_min_p", None)
    if gen_min_p is not None:
        gen_cmd += ["--min-p", str(gen_min_p)]
    gen_temp = getattr(a, "gen_temperature", None)
    if gen_temp is not None:
        gen_cmd += ["--temperature", str(gen_temp)]
    if getattr(a, "gate_mark", False):
        gen_cmd += ["--gate-mark"]
    # 缺省=新口径 → 与历史 ref 不可比 → 盲评不带 r45 基线；--gen-legacy 才恢复历史口径
    defaults = gen_defaults(legacy=legacy)
    gen_changed = (
        (not legacy)  # 新口径默认就改动，去掉基线
        or (gen_len is not None and gen_len != defaults["max_length"])
        or (gen_eos is not None and gen_eos != defaults["eos_penalty"])
        or (gen_top_p is not None and gen_top_p != defaults["top_p"])
        or (gen_rep is not None and gen_rep != defaults["repetition_penalty"])
        or (gen_top_k is not None and gen_top_k != defaults["top_k"])
        or (gen_min_p is not None and gen_min_p != defaults["min_p"])
        or (gen_temp is not None)  # 改温度合并采样档、题集结构变
    )
    models = ([] if gen_changed else [BASE]) + cmp_ + new
    # --blind-off r58：把 r58 的 controller=off 样本当作模型 r58off 一起盲评（超 4 个先去基线）
    models += [m + "off" for m in getattr(a, "blind_off", None) or []]
    if len(models) > 4:
        models = [m for m in models if m != BASE]
    if len(models) > 4:
        raise SystemExit(f"盲评模型超过 4 个（去掉 {BASE} 后仍超）：{models}")
    evals = [
        (n, fn, argv)
        for n in new
        for fn, argv in eval_jobs(
            n,
            max_seqs=getattr(a, "ppl_max_seqs", 240),
            fast=getattr(a, "fast_eval", False),
        )
    ]
    return {
        "new": new,
        "compare": cmp_,
        "tag": tag,
        "gen_out": gen_out,
        "gen_cmd": gen_cmd,
        "blind_models": models,
        "evals": evals,
        "work_dir": Path(a.work_dir),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="评测一键流程")
    ap.add_argument("models", nargs="+", help="新模型，如 r55 r54s43")
    ap.add_argument("--compare", action="append", default=[], help="对比模型，可多次")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--tag", help="盲评文件后缀，缺省 _<新模型>")
    ap.add_argument("--gen-out", help="gen.json 输出路径")
    ap.add_argument(
        "--gen-legacy", action="store_true",
        help="显式回历史生成口径(30/eos-5/top_p1/rep1.4/top_k50/min_p0/T0.8+T1.1，带 r45 基线)；缺省=新口径",
    )
    ap.add_argument(
        "--gen-max-length", type=int,
        help="传给 gen_cmp 的 --max-length；缺省用当前口径默认（新256/历史30）",
    )
    ap.add_argument(
        "--gen-eos-penalty", type=float,
        help="传给 gen_cmp 的 --eos-penalty；缺省用当前口径默认（新0.0自然停/历史-5.0）",
    )
    ap.add_argument(
        "--gen-top-p", type=float,
        help="传给 gen_cmp 的 --top-p；缺省用当前口径默认（新0.95/历史1.0）",
    )
    ap.add_argument(
        "--gen-repetition-penalty", type=float,
        help="传给 gen_cmp 的 --repetition-penalty；缺省用当前口径默认（新1.0无惩罚/历史1.4）",
    )
    ap.add_argument(
        "--gen-top-k", type=int,
        help="传给 gen_cmp 的 --top-k；缺省用当前口径默认（新0关闭/历史50）",
    )
    ap.add_argument(
        "--gen-min-p", type=float,
        help="传给 gen_cmp 的 --min-p；缺省用当前口径默认（新0.05/历史0.0）",
    )
    ap.add_argument(
        "--gen-temperature", type=float,
        help="传给 gen_cmp 的 --temperature；缺省用当前口径默认（新1.0单一采样档/历史T0.8+T1.1两档）",
    )
    ap.add_argument(
        "--blind-off", action="append", default=[],
        help="把该模型 controller=off 的样本作为 <模型>off 加进盲评，可多次",
    )
    ap.add_argument("--gate-mark", action="store_true", help="传给 gen_cmp：记逐 token 门值并标注")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument(
        "--fast-eval", action="store_true",
        help="【11-29 加速】只跑 tf on/off 两项 ppl，跳过两份 O(T^2) 的 3mode 诊断（省约 35min）",
    )
    ap.add_argument(
        "--ppl-max-seqs", type=int, default=240,
        help="【11-29 加速】3mode 诊断的序列数，默认 240；给 60 省约 30min（ppl 仅诊断、不用于定论）",
    )
    ap.add_argument("--force", action="store_true", help="已有输出也重跑")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--note", help="写进裁判任务的补充说明（如分词不同导致的空格 / 大小写差异）")
    a = ap.parse_args(argv)
    pl = plan(a)
    D = pl["work_dir"]
    if not a.dry_run:
        D.mkdir(parents=True, exist_ok=True)
    log_path = D / "pipeline.log"

    def log(msg):
        print(msg, flush=True)
        if not a.dry_run:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    def run(step, argv_):
        if a.dry_run:
            print(f"[dry-run] {step}: {' '.join(argv_)}", flush=True)
            return True
        t0 = time.time()
        # 子进程输出被重定向时默认按 GBK 编码，中文日志可能报错，统一 UTF-8
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        rc = subprocess.run(argv_, cwd=str(ROOT), env=env).returncode
        log(f"步骤 {step} rc={rc} 秒={round(time.time() - t0, 1)}")
        return rc == 0

    if a.skip_eval:
        log("步骤 eval 跳过（--skip-eval）")
    else:
        for n, fn, cmd in pl["evals"]:
            if (ROOT / PACK / fn).exists() and not a.force:
                log(f"步骤 eval:{n}/{fn} 跳过（已存在）")
                continue
            if not run(f"eval:{n}/{fn}", cmd):
                return 1

    gen_abs = Path(pl["gen_out"])
    gen_abs = gen_abs if gen_abs.is_absolute() else ROOT / gen_abs
    if gen_abs.exists() and not a.force:
        log(f"步骤 gen_cmp 跳过（已存在 {pl['gen_out']}）")
    elif not run("gen_cmp", pl["gen_cmd"]):
        return 1

    tag = pl["tag"]
    items_p = D / f"blind_items{tag}.txt"
    task_p = D / f"judge_task{tag}.md"
    if a.dry_run:
        print(
            f"[dry-run] blind_make: {pl['gen_out']} -> {D} models={pl['blind_models']}"
        )
        print(f"[dry-run] judge_task: {items_p} -> {task_p}")
    else:
        t0 = time.time()
        try:
            blind_eval.make(gen_abs, D, tag, pl["blind_models"])
        except Exception as e:
            log(f"步骤 blind_make rc=1 秒={round(time.time() - t0, 1)} {e}")
            return 1
        log(f"步骤 blind_make rc=0 秒={round(time.time() - t0, 1)}")
        t0 = time.time()
        blind_eval.write_task(items_p, task_p, a.note)
        log(f"步骤 judge_task rc=0 秒={round(time.time() - t0, 1)}")

    key_p = D / f"blind_key{tag}.json"
    jw, jo = D / f"judge_wb{tag}.txt", D / f"judge_oc{tag}.txt"
    print("下一步：")
    print(f"  1) 把 {task_p} 派给两个裁判，各自输出 {jw}、{jo}")
    print(f"  2) python scripts/blind_eval.py score {jw} --key {key_p}")
    print(f"  3) python scripts/blind_eval.py agree {jw} {jo} --key {key_p}")
    print(
        f"  4) python scripts/blind_eval.py mark {pl['gen_out']} --key {key_p} "
        f"--judge wb={jw} --judge oc={jo} --out {D / f'gen_all{tag}_judged.txt'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
