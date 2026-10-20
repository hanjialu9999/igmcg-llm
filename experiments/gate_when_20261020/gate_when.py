# -*- coding: utf-8 -*-
"""带总门（controller_gate_proj）的模型：分析什么情况下打开控制器门。

逐位置记录 p=sigmoid(z)、控制器开/关的 teacher-forcing NLL，按位置 / 字符类别 /
重现距离 / 门值分位 / 模型把握程度分组，并列出高门位置的上下文例子。

例：python experiments/gate_when_20261020/gate_when.py --config configs/config_train_8k_r61.yaml \
      --model checkpoints_train_8k_r61/final_model.pt --vocab checkpoints_train_8k_r61/vocab.json \
      --out-json experiments/gate_when_20261020/r61.json --out-txt experiments/gate_when_20261020/r61.txt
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
from models.device import get_device, apply_cpu_threads
from scripts.baseline_eval import load_val_set, apply_value_relative_safe_pow
from scripts.longrange_eval import (
    CLS_NAMES,
    DIST_NAMES,
    build_class_table,
    distance_group_labels,
    position_bucket_labels,
    position_bucket_names,
)

WINDOW = 64
POS_BUCKETS = (64, 128, 192)
GATE_THRESHOLD = 0.5


def visible(text, limit=24):
    if text is None:
        return "∅"
    out = []
    for ch in str(text):
        if ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ch == " ":
            out.append("␠")
        elif ord(ch) < 32 or ord(ch) == 127:
            out.append("\\x{:02x}".format(ord(ch)))
        else:
            out.append(ch)
    s = "".join(out)
    if not s:
        return "∅"
    if len(s) > limit:
        s = s[:limit] + "…"
    return s


def token_text(vocab, tid):
    try:
        return visible(vocab.decode([int(tid)], skip_special=False))
    except Exception:
        w = getattr(vocab, "idx2word", {}).get(int(tid), "<?>")
        return visible(w)


def group_stats(p, non, noff):
    n = int(p.numel())
    if n == 0:
        return {
            "positions": 0,
            "mean_p": None,
            "open_rate": None,
            "mean_nll_delta": None,
        }
    delta = (non - noff).mean().item()
    return {
        "positions": n,
        "mean_p": round(p.mean().item(), 6),
        "open_rate": round((p > GATE_THRESHOLD).double().mean().item(), 6),
        "mean_nll_delta": round(delta, 6),
    }


def deciles(values, n_groups=10):
    n = int(values.numel())
    order = torch.argsort(values)
    groups = []
    for k in range(n_groups):
        lo = n * k // n_groups
        hi = n * (k + 1) // n_groups
        if hi <= lo:
            continue
        groups.append((k, order[lo:hi]))
    return groups


def collect(model, loader, device, pad_idx, class_table, seqs, batch_size):
    records = {
        "row": [],
        "t": [],
        "x": [],
        "y": [],
        "p": [],
        "nll_on": [],
        "nll_off": [],
        "pos_bucket": [],
        "cls_in": [],
        "cls_tgt": [],
        "dist": [],
    }
    rows_x = []
    rows_y = []
    captured = []

    def hook_fn(module, inputs, output):
        captured.append(output.detach())

    if not hasattr(model, "controller_gate_proj"):
        raise SystemExit("模型没有 controller_gate_proj，无法分析总门")
    handle = model.controller_gate_proj.register_forward_hook(hook_fn)
    pos_names = position_bucket_names(POS_BUCKETS)
    row_base = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            x = batch["input_ids"].to(device)
            y = batch["target_ids"].to(device)
            captured.clear()
            model._rt_controller = True
            logits_on = model(x)
            if not captured:
                raise SystemExit(
                    "控制器开时 controller_gate_proj 未被调用，模型可能没启用总门"
                )
            z = captured[-1]
            p = torch.sigmoid(z.float())[..., 0]
            model._rt_controller = False
            logits_off = model(x)

            nll_on = (
                F.cross_entropy(
                    logits_on.view(-1, logits_on.size(-1)),
                    y.view(-1),
                    ignore_index=pad_idx,
                    reduction="none",
                )
                .view(y.shape)
                .double()
                .cpu()
            )
            nll_off = (
                F.cross_entropy(
                    logits_off.view(-1, logits_off.size(-1)),
                    y.view(-1),
                    ignore_index=pad_idx,
                    reduction="none",
                )
                .view(y.shape)
                .double()
                .cpu()
            )
            x_cpu = x.detach().cpu()
            y_cpu = y.detach().cpu()
            p_cpu = p.detach().cpu().reshape(y.shape)
            dist = distance_group_labels(x_cpu, y_cpu, pad_idx, WINDOW)
            pos = position_bucket_labels(x_cpu.size(1), POS_BUCKETS)
            cls_in = class_table[x_cpu.clamp(max=class_table.numel() - 1)]
            cls_tgt = class_table[y_cpu.clamp(max=class_table.numel() - 1)]

            rows_x.append(x_cpu)
            rows_y.append(y_cpu)
            valid = y_cpu != pad_idx
            rows, ts = valid.nonzero(as_tuple=True)
            for b, t in zip(rows.tolist(), ts.tolist()):
                records["row"].append(row_base + b)
                records["t"].append(t)
                records["x"].append(int(x_cpu[b, t]))
                records["y"].append(int(y_cpu[b, t]))
                records["p"].append(float(p_cpu[b, t]))
                records["nll_on"].append(float(nll_on[b, t]))
                records["nll_off"].append(float(nll_off[b, t]))
                records["pos_bucket"].append(int(pos[t]))
                records["cls_in"].append(int(cls_in[b, t]))
                records["cls_tgt"].append(int(cls_tgt[b, t]))
                records["dist"].append(int(dist[b, t]))
            row_base += int(x_cpu.size(0))
            if (bi + 1) % 20 == 0 or (bi + 1) == len(loader):
                print(
                    f"      batch {bi + 1}/{len(loader)} rows={row_base} "
                    f"positions={len(records['p'])}",
                    flush=True,
                )
    handle.remove()
    all_x = (
        torch.cat(rows_x, dim=0) if rows_x else torch.zeros((0, 0), dtype=torch.long)
    )
    all_y = (
        torch.cat(rows_y, dim=0) if rows_y else torch.zeros((0, 0), dtype=torch.long)
    )
    print(f"      实际序列数={row_base} 位置数={len(records['p'])}")
    return records, all_x, all_y, pos_names


def build_token_table(ids, ps, nll_on, nll_off, vocab, field, min_count=20, top=30):
    acc = {}
    for tid, p, a, b in zip(ids, ps, nll_on, nll_off):
        item = acc.get(tid)
        if item is None:
            item = [0, 0.0, 0, 0.0]
            acc[tid] = item
        item[0] += 1
        item[1] += p
        if p > GATE_THRESHOLD:
            item[2] += 1
        item[3] += a - b
    entries = []
    for tid, (count, psum, nopen, dsum) in acc.items():
        if count < min_count:
            continue
        entries.append(
            {
                "token_id": int(tid),
                "text": token_text(vocab, tid),
                "count": int(count),
                "mean_p": round(psum / count, 6),
                "open_rate": round(nopen / count, 6),
                "mean_nll_delta": round(dsum / count, 6),
            }
        )
    entries.sort(key=lambda e: (-e["mean_p"], -e["count"], e["token_id"]))
    return entries[:top]


def slice_stats(order, ps, nll_on, nll_off):
    sel_p = ps[order]
    return {
        "positions": int(sel_p.numel()),
        "mean_p": round(sel_p.mean().item(), 6),
        "open_rate": round((sel_p > GATE_THRESHOLD).double().mean().item(), 6),
        "mean_nll_delta": round((nll_on[order] - nll_off[order]).mean().item(), 6),
        "mean_nll_off": round(nll_off[order].mean().item(), 6),
    }


def analyse(records, rows_x, vocabulary, class_table, pos_names, examples):
    ps = torch.tensor(records["p"], dtype=torch.float64)
    nll_on = torch.tensor(records["nll_on"], dtype=torch.float64)
    nll_off = torch.tensor(records["nll_off"], dtype=torch.float64)
    n = int(ps.numel())
    overall = {"positions": n}
    if n:
        qs = torch.tensor([0.5, 0.9, 0.99, 0.999], dtype=torch.float64)
        qv = torch.quantile(ps, qs).tolist()
        overall.update(
            {
                "mean_p": round(ps.mean().item(), 6),
                "open_rate": round((ps > GATE_THRESHOLD).double().mean().item(), 6),
                "open_positions": int((ps > GATE_THRESHOLD).sum().item()),
                "p50": round(qv[0], 6),
                "p90": round(qv[1], 6),
                "p99": round(qv[2], 6),
                "p99_9": round(qv[3], 6),
                "p_max": round(ps.max().item(), 6),
                "p_min": round(ps.min().item(), 6),
                "mean_nll_on": round(nll_on.mean().item(), 6),
                "mean_nll_off": round(nll_off.mean().item(), 6),
                "mean_nll_delta": round((nll_on - nll_off).mean().item(), 6),
            }
        )

    def grouped(key, names, values, skip=None):
        out = {}
        for i, name in enumerate(names):
            mask = torch.tensor([v == i for v in values], dtype=torch.bool)
            if skip is not None and name in skip:
                continue
            out[name] = group_stats(ps[mask], nll_on[mask], nll_off[mask])
        return out

    by_position = grouped("pos", pos_names, records["pos_bucket"])
    by_input_class = grouped("cls_in", CLS_NAMES, records["cls_in"])
    by_target_class = grouped("cls_tgt", CLS_NAMES, records["cls_tgt"])
    by_target_distance = grouped("dist_target", DIST_NAMES, records["dist"])
    by_target_distance["ignore"] = group_stats(
        ps[torch.tensor([v < 0 for v in records["dist"]], dtype=torch.bool)],
        nll_on[torch.tensor([v < 0 for v in records["dist"]], dtype=torch.bool)],
        nll_off[torch.tensor([v < 0 for v in records["dist"]], dtype=torch.bool)],
    )

    top_input_tokens = build_token_table(
        records["x"],
        records["p"],
        records["nll_on"],
        records["nll_off"],
        vocabulary,
        "input",
    )
    top_target_tokens = build_token_table(
        records["y"],
        records["p"],
        records["nll_on"],
        records["nll_off"],
        vocabulary,
        "target",
    )

    p_groups = []
    if n:
        for k, order in deciles(ps):
            row = {"decile": k + 1}
            row.update(slice_stats(order, ps, nll_on, nll_off))
            row["p_range"] = [
                round(ps[order].min().item(), 6),
                round(ps[order].max().item(), 6),
            ]
            p_groups.append(row)

    top_p200 = {"positions": 0}
    if n:
        k = min(200, n)
        order = torch.argsort(ps)[-k:]
        top_p200 = slice_stats(order, ps, nll_on, nll_off)
        top_p200["p_range"] = [
            round(ps[order].min().item(), 6),
            round(ps[order].max().item(), 6),
        ]

    nll_deciles = []
    if n:
        for k, order in deciles(nll_off):
            row = {"decile": k + 1}
            row.update(slice_stats(order, ps, nll_on, nll_off))
            row["nll_off_range"] = [
                round(nll_off[order].min().item(), 6),
                round(nll_off[order].max().item(), 6),
            ]
            nll_deciles.append(row)

    top_examples = []
    if n:
        order = torch.argsort(ps, descending=True)[:examples]
        for flat in order.tolist():
            x_ids = rows_x[records["row"][flat]]
            t = records["t"][flat]
            before = x_ids[max(0, t - 30) : t].tolist()
            after = x_ids[t + 1 : t + 9].tolist()
            xt = int(x_ids[t])
            yt = int(records["y"][flat])
            try:
                before_text = vocabulary.decode(before)
            except Exception:
                before_text = ""
            try:
                after_text = vocabulary.decode(after)
            except Exception:
                after_text = ""
            top_examples.append(
                {
                    "row": int(records["row"][flat]),
                    "t": int(t),
                    "context": before_text
                    + "〖"
                    + token_text(vocabulary, xt)
                    + "〗"
                    + after_text,
                    "input_token": token_text(vocabulary, xt),
                    "input_token_id": xt,
                    "target_token": token_text(vocabulary, yt),
                    "target_token_id": yt,
                    "p": round(records["p"][flat], 6),
                    "nll_on": round(records["nll_on"][flat], 6),
                    "nll_off": round(records["nll_off"][flat], 6),
                }
            )

    return {
        "overall": overall,
        "by_position": by_position,
        "by_input_class": by_input_class,
        "by_target_class": by_target_class,
        "by_target_distance": by_target_distance,
        "top_input_tokens": top_input_tokens,
        "top_target_tokens": top_target_tokens,
        "p_deciles": p_groups,
        "top_p200": top_p200,
        "nll_off_deciles": nll_deciles,
        "top_examples": top_examples,
    }


def fmt(v, nd=4):
    if v is None:
        return "-"
    return f"{v:.{nd}f}"


def group_table(lines, title, data, order):
    lines.append("")
    lines.append(title)
    lines.append(
        f"  {'group':<10} {'positions':>9} {'mean_p':>9} {'open_rate':>10} {'mean_delta':>12}"
    )
    for name in order:
        row = data.get(name)
        if row is None:
            continue
        lines.append(
            f"  {name:<10} {row['positions']:>9} {fmt(row['mean_p']):>9} "
            f"{fmt(row['open_rate']):>10} {fmt(row['mean_nll_delta'], 6):>12}"
        )


def render_text(payload):
    meta = payload["meta"]
    res = payload["results"]
    over = res["overall"]
    lines = []
    lines.append("== 带总门模型：什么情况下打开控制器门 ==")
    lines.append(
        f"config={meta['config']} model={meta['model']} sequences={meta['sequences']} "
        f"batch_size={meta['batch_size']} device={meta['device']} pad_idx={meta['pad_idx']}"
    )
    lines.append(
        f"window={meta['window']} pos_buckets={meta['pos_buckets']} open=p>{GATE_THRESHOLD}"
    )
    lines.append("")
    lines.append("[a] 总体")
    if over.get("positions", 0):
        lines.append(f"  位置数={over['positions']}")
        lines.append(
            f"  mean p={fmt(over['mean_p'], 6)}  开门率={fmt(over['open_rate'], 6)}  开门位置数={over['open_positions']}"
        )
        lines.append(
            f"  p 分位: p50={fmt(over['p50'], 6)} p90={fmt(over['p90'], 6)} "
            f"p99={fmt(over['p99'], 6)} p99.9={fmt(over['p99_9'], 6)} max={fmt(over['p_max'], 6)}"
        )
        lines.append(
            f"  NLL: on={fmt(over['mean_nll_on'], 6)} off={fmt(over['mean_nll_off'], 6)} "
            f"delta(on-off)={fmt(over['mean_nll_delta'], 6)}"
        )
    else:
        lines.append("  无有效位置")

    lines.append("")
    lines.append(
        "[b] 分组统计（mean_delta = mean(nll_on - nll_off)，负值表示控制器有帮助）"
    )
    group_table(
        lines, "  按位置桶", res["by_position"], list(res["by_position"].keys())
    )
    group_table(lines, "  按输入字符类别", res["by_input_class"], list(CLS_NAMES))
    group_table(lines, "  按 target 字符类别", res["by_target_class"], list(CLS_NAMES))
    group_table(
        lines,
        "  按 target 距离组",
        res["by_target_distance"],
        list(DIST_NAMES) + ["ignore"],
    )

    lines.append("")
    lines.append("[c] 输入 token mean p 前 30（出现次数 >= 20）")
    lines.append(
        f"  {'text':<14} {'count':>7} {'mean_p':>9} {'open_rate':>10} {'mean_delta':>12} {'id':>7}"
    )
    for e in res["top_input_tokens"]:
        lines.append(
            f"  {e['text']:<14} {e['count']:>7} {fmt(e['mean_p'], 6):>9} "
            f"{fmt(e['open_rate'], 6):>10} {fmt(e['mean_nll_delta'], 6):>12} {e['token_id']:>7}"
        )

    lines.append("")
    lines.append("[c] target token mean p 前 30（出现次数 >= 20）")
    lines.append(
        f"  {'text':<14} {'count':>7} {'mean_p':>9} {'open_rate':>10} {'mean_delta':>12} {'id':>7}"
    )
    for e in res["top_target_tokens"]:
        lines.append(
            f"  {e['text']:<14} {e['count']:>7} {fmt(e['mean_p'], 6):>9} "
            f"{fmt(e['open_rate'], 6):>10} {fmt(e['mean_nll_delta'], 6):>12} {e['token_id']:>7}"
        )

    lines.append("")
    lines.append("[d] 按 p 十分位（等位置数）分组的 mean(nll_on - nll_off)")
    lines.append(
        f"  {'decile':>6} {'positions':>9} {'p_range':>20} {'mean_p':>9} {'open_rate':>10} {'mean_delta':>12}"
    )
    for row in res["p_deciles"]:
        rng = f"[{row['p_range'][0]:.4f},{row['p_range'][1]:.4f}]"
        lines.append(
            f"  {row['decile']:>6} {row['positions']:>9} {rng:>20} "
            f"{fmt(row['mean_p'], 6):>9} {fmt(row['open_rate'], 6):>10} "
            f"{fmt(row['mean_nll_delta'], 6):>12}"
        )
    t2 = res["top_p200"]
    if t2.get("positions"):
        lines.append(
            f"  p 最高的 {t2['positions']} 个位置: mean_p={fmt(t2['mean_p'], 6)} "
            f"open_rate={fmt(t2['open_rate'], 6)} mean_delta={fmt(t2['mean_nll_delta'], 6)} "
            f"p_range=[{t2['p_range'][0]:.4f},{t2['p_range'][1]:.4f}]"
        )

    lines.append("")
    lines.append("[e] 按 nll_off 十分位（等位置数）分组的 mean p")
    lines.append(
        f"  {'decile':>6} {'positions':>9} {'nll_off_range':>22} {'mean_nll_off':>12} {'mean_p':>9} {'open_rate':>10}"
    )
    for row in res["nll_off_deciles"]:
        rng = f"[{row['nll_off_range'][0]:.4f},{row['nll_off_range'][1]:.4f}]"
        lines.append(
            f"  {row['decile']:>6} {row['positions']:>9} {rng:>22} "
            f"{fmt(row['mean_nll_off'], 6):>12} {fmt(row['mean_p'], 6):>9} "
            f"{fmt(row['open_rate'], 6):>10}"
        )

    lines.append("")
    lines.append(f"[f] p 最高的 {len(res['top_examples'])} 个位置")
    for i, ex in enumerate(res["top_examples"], 1):
        lines.append(
            f"  #{i} row={ex['row']} t={ex['t']} p={fmt(ex['p'], 6)} "
            f"nll_on={fmt(ex['nll_on'], 4)} nll_off={fmt(ex['nll_off'], 4)}"
        )
        lines.append(f"     输入={ex['input_token']} target={ex['target_token']}")
        lines.append(f"     上下文: {ex['context']}")
    return "\n".join(lines)


def build_parser():
    ap = argparse.ArgumentParser(description="分析带总门模型的开门前置条件")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-txt", required=True)
    ap.add_argument("--seqs", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--examples", type=int, default=15)
    return ap


def main():
    args = build_parser().parse_args()
    t0 = time.time()
    config = load_config(args.config)
    device = get_device(args.device)
    apply_cpu_threads(int(config.get("training", {}).get("cpu_threads", 0) or 0))
    print(f"[1/3] 加载模型 {args.model} @ {device}")
    model, vocabulary = load_model(args.model, args.vocab, device=device)
    model.eval()
    model.set_enhancements_active(True)
    if getattr(model, "char_merge_enabled", False):
        model.char_merge.incremental_buffer = True
        model.char_merge.reset_buffer()
    apply_value_relative_safe_pow(model, True)
    pad_idx = int(vocabulary.pad_idx)
    class_table = build_class_table(vocabulary)

    print(f"[2/3] 加载 val 前 {args.seqs} 条序列")
    val_dataset, _ = load_val_set(config, args.seqs)
    loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False
    )
    print(f"      val 序列数={len(val_dataset)} batch_size={args.batch_size}")

    print("[3/3] 控制器开/关各前向一遍，记录逐位置门值与 NLL")
    records, rows_x, rows_y, pos_names = collect(
        model, loader, device, pad_idx, class_table, args.seqs, args.batch_size
    )
    results = analyse(
        records, rows_x, vocabulary, class_table, pos_names, args.examples
    )

    payload = {
        "meta": {
            "config": args.config,
            "model": args.model,
            "vocab": args.vocab,
            "sequences": len(val_dataset),
            "batch_size": args.batch_size,
            "device": str(device),
            "pad_idx": pad_idx,
            "window": WINDOW,
            "pos_buckets": list(POS_BUCKETS),
            "gate_threshold": GATE_THRESHOLD,
            "elapsed_s": round(time.time() - t0, 2),
        },
        "results": results,
    }
    report = render_text(payload)
    print()
    print(report)

    out_json = Path(args.out_json)
    out_txt = Path(args.out_txt)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(out_txt, "w", encoding="utf-8", newline="\n") as f:
        f.write(report + "\n")
    print(f"\n已写入 {out_json}")
    print(f"已写入 {out_txt}")


if __name__ == "__main__":
    main()
