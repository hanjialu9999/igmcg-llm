# -*- coding: utf-8 -*-
"""10-20 长距分桶评测：按 target 位置、上下文重现距离（new / near≤窗口 / far>窗口）、字符类别
拆分 teacher-forcing NLL；带 controller_gate 的模型同时统计平均门值（--gate-hist 出直方图）。

例：python scripts/longrange_eval.py --config configs/config_train_8k_r58.yaml \
      --model checkpoints_train_8k_r58/final_model.pt --vocab checkpoints_train_8k_r58/vocab.json \
      --controller on,off --out baselines/pack_20261005/r58_longrange.json
"""

import argparse
import json
import sys
import time
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from models.checkpoint import load_model
from models.config_loader import load_config
from models.device import get_device, apply_cpu_threads
from scripts.baseline_eval import load_val_set, apply_value_relative_safe_pow

DIST_NAMES = ("new", "near", "far")
DIST_NEW, DIST_NEAR, DIST_FAR = 0, 1, 2
DIST_IGNORE = -1
CLS_NAMES = ("cjk", "latin", "digit", "space", "punct", "other")
GATE_HIST_NAMES = (
    "0-0.1",
    "0.1-0.2",
    "0.2-0.3",
    "0.3-0.4",
    "0.4-0.5",
    "0.5-0.6",
    "0.6-0.7",
    "0.7-0.8",
    "0.8-0.9",
    "0.9-1.0",
)


def token_class(s):
    if not s:
        return "other"
    if all("\u4e00" <= ch <= "\u9fff" for ch in s):
        return "cjk"
    if all(ch.isascii() and ch.isalpha() for ch in s):
        return "latin"
    if all("0" <= ch <= "9" for ch in s):
        return "digit"
    if all(ch.isspace() for ch in s):
        return "space"
    if all(unicodedata.category(ch)[0] in "PS" for ch in s):
        return "punct"
    return "other"


def build_class_table(vocab):
    idx2word = getattr(vocab, "idx2word", {})
    ids = []
    for key in idx2word:
        try:
            ids.append(int(key))
        except (TypeError, ValueError):
            continue
    size = max(ids) + 1 if ids else 1
    try:
        size = max(size, int(getattr(vocab, "vocab_size", 0) or 0))
    except (TypeError, ValueError):
        pass
    name_to_idx = {name: i for i, name in enumerate(CLS_NAMES)}
    table = torch.full((size,), name_to_idx["other"], dtype=torch.long)
    for idx, word in idx2word.items():
        try:
            i = int(idx)
        except (TypeError, ValueError):
            continue
        if i < 0 or i >= size:
            continue
        table[i] = name_to_idx[token_class(str(word))]
    return table


def parse_int_list(text):
    return [int(p.strip()) for p in str(text).split(",") if p.strip()]


def position_bucket_spec(buckets):
    bounds = sorted(int(b) for b in buckets)
    spec = []
    prev = 0
    for b in bounds:
        spec.append((prev, b))
        prev = b
    spec.append((prev, None))
    return spec


def position_bucket_names(buckets):
    names = []
    for lo, hi in position_bucket_spec(buckets):
        names.append(f"{lo}+" if hi is None else f"{lo}-{hi - 1}")
    return names


def position_bucket_labels(seq_len, buckets):
    spec = position_bucket_spec(buckets)
    labels = torch.full((int(seq_len),), len(spec) - 1, dtype=torch.long)
    for i, (lo, hi) in enumerate(spec):
        if lo >= seq_len:
            continue
        hi_eff = seq_len if hi is None else min(hi, seq_len)
        labels[lo:hi_eff] = i
    return labels


def distance_group_labels(x, y, pad_idx, window):
    if x.dim() != 2 or y.dim() != 2 or x.shape != y.shape:
        raise ValueError(
            f"x/y 需为同形状二维张量，实际 {tuple(x.shape)} / {tuple(y.shape)}"
        )
    x_list = x.tolist()
    y_list = y.tolist()
    labels = torch.full(x.shape, DIST_IGNORE, dtype=torch.long)
    for b in range(x.size(0)):
        last = {}
        for t in range(x.size(1)):
            last[x_list[b][t]] = t
            yt = y_list[b][t]
            if yt == pad_idx:
                continue
            s = last.get(yt)
            if s is None:
                labels[b, t] = DIST_NEW
            else:
                d = t - s + 1
                labels[b, t] = DIST_NEAR if d <= window else DIST_FAR
    return labels


def label_tokens(x, y, pad_idx, window=64, buckets=(64, 128)):
    dist = distance_group_labels(x, y, pad_idx, window)
    pos = position_bucket_labels(x.size(1), buckets)
    return {
        "dist": dist,
        "pos": pos,
        "dist_names": list(DIST_NAMES),
        "bucket_names": position_bucket_names(buckets),
    }


def _new_bucket():
    return {"nll_sum": 0.0, "tokens": 0, "gate_sum": 0.0}


def _empty_result(dist_names, bucket_names, cls_names=CLS_NAMES):
    return {
        "all": _new_bucket(),
        "pos": {name: _new_bucket() for name in bucket_names},
        "dist": {name: _new_bucket() for name in dist_names},
        "cls": {name: _new_bucket() for name in cls_names},
        "has_gate": False,
        "gate_hist": None,
    }


def _finish_bucket(acc, with_gate):
    loss = acc["nll_sum"] / acc["tokens"] if acc["tokens"] else 0.0
    out = {"loss": round(loss, 6), "tokens": int(acc["tokens"])}
    if with_gate:
        gate = acc["gate_sum"] / acc["tokens"] if acc["tokens"] else 0.0
        out["gate"] = round(gate, 6)
    return out


def _finish_result(result):
    with_gate = bool(result["has_gate"])
    out = {
        "all": _finish_bucket(result["all"], with_gate),
        "pos": {k: _finish_bucket(v, with_gate) for k, v in result["pos"].items()},
        "dist": {k: _finish_bucket(v, with_gate) for k, v in result["dist"].items()},
        "cls": {k: _finish_bucket(v, with_gate) for k, v in result["cls"].items()},
    }
    if with_gate and result["gate_hist"] is not None:
        out["gate_hist"] = result["gate_hist"]
    return out


def precompute_labels(loader, pad_idx, window, buckets):
    labels = []
    bucket_names = position_bucket_names(buckets)
    for batch in loader:
        x = batch["input_ids"]
        y = batch["target_ids"]
        dist = distance_group_labels(x, y, pad_idx, window)
        pos = position_bucket_labels(x.size(1), buckets)
        labels.append({"dist": dist, "pos": pos, "pos_names": bucket_names})
    return labels, bucket_names


def _accumulate(bucket, mask, nll, gate, with_gate):
    bucket["nll_sum"] += float(nll[mask].sum().item())
    bucket["tokens"] += int(mask.sum().item())
    if with_gate:
        bucket["gate_sum"] += float(gate[mask].sum().item())


def eval_buckets(model, loader, labels, device, pad_idx, class_table, gate_hist=False):
    bucket_names = (
        list(labels[0]["pos_names"]) if labels else position_bucket_names([64, 128])
    )
    result = _empty_result(DIST_NAMES, bucket_names)
    hist_counts = torch.zeros(len(GATE_HIST_NAMES), dtype=torch.long)
    with torch.no_grad():
        for batch, lab in zip(loader, labels):
            x = batch["input_ids"].to(device)
            y = batch["target_ids"].to(device)
            logits = model(x)
            nll = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.view(-1),
                ignore_index=pad_idx,
                reduction="none",
            ).view(y.shape)
            nll = nll.double().cpu()
            y_cpu = y.cpu()
            valid = y_cpu != pad_idx
            dist = lab["dist"]
            pos = lab["pos"]
            cls = class_table[y_cpu]
            gate_tensor = getattr(model, "_ctrl_gate_last", None)
            with_gate = isinstance(gate_tensor, torch.Tensor)
            gate = None
            if with_gate:
                gate = gate_tensor.detach().double().cpu().reshape(y.shape)
                result["has_gate"] = True
                if gate_hist:
                    bins = torch.clamp((gate[valid] * 10).long(), min=0, max=9)
                    hist_counts += torch.bincount(bins, minlength=len(GATE_HIST_NAMES))

            for code, name in enumerate(DIST_NAMES):
                _accumulate(
                    result["dist"][name], valid & (dist == code), nll, gate, with_gate
                )
            for i, name in enumerate(bucket_names):
                _accumulate(
                    result["pos"][name],
                    valid & (pos.view(1, -1) == i),
                    nll,
                    gate,
                    with_gate,
                )
            for i, name in enumerate(CLS_NAMES):
                _accumulate(
                    result["cls"][name], valid & (cls == i), nll, gate, with_gate
                )
            _accumulate(result["all"], valid, nll, gate, with_gate)

    if result["has_gate"] and gate_hist:
        result["gate_hist"] = {
            name: int(count)
            for name, count in zip(GATE_HIST_NAMES, hist_counts.tolist())
        }
    return _finish_result(result)


def _loss_delta(on_result, off_result):
    delta = {
        "all": {"loss": round(on_result["all"]["loss"] - off_result["all"]["loss"], 6)}
    }
    for group in ("pos", "dist", "cls"):
        delta[group] = {
            name: {
                "loss": round(
                    on_result[group][name]["loss"] - off_result[group][name]["loss"], 6
                )
            }
            for name in on_result[group]
        }
    return delta


def _print_table(results, meta, delta):
    print("\n== 长距分桶评测 ==")
    print(
        f"val 序列数={meta['val_sequences']} window={meta['window']} "
        f"buckets={meta['buckets']}"
    )
    has_gate = any("gate" in results[c]["all"] for c in results)
    header = f"{'group':<12}"
    for c in results:
        header += f"{c:>22}"
        if has_gate:
            header += f"{c + '.gate':>12}"
    print(header)
    rows = [("all", "all")]
    for group in ("pos", "dist", "cls"):
        for name in results[next(iter(results))][group]:
            rows.append((f"{group}.{name}", name))
    for label, name in rows:
        if label == "all":
            buckets = [results[c]["all"] for c in results]
        else:
            group = label.split(".")[0]
            buckets = [results[c][group][name] for c in results]
        cells = ""
        for bucket in buckets:
            cells += f"{bucket['loss']:.4f}/{bucket['tokens']}".rjust(22)
            if has_gate:
                cells += f"{bucket.get('gate', 0.0):.4f}".rjust(12)
        print(f"{label:<12}" + cells)
    if delta is not None:
        parts = [f"all={delta['all']['loss']:+.4f}"]
        parts += [f"{k}={v['loss']:+.4f}" for k, v in delta["dist"].items()]
        print("delta(on-off): " + ", ".join(parts))


def build_parser():
    ap = argparse.ArgumentParser(description="长距分桶评测（位置 + 重现距离）")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--controller", default="on", help="on / off，或 on,off 一次跑两遍")
    ap.add_argument("--buckets", default="64,128")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument(
        "--gate-hist", action="store_true", help="统计 all 门值 10 等分直方图"
    )
    ap.add_argument("--out", required=True)
    return ap


def main():
    args = build_parser().parse_args()
    t0 = time.time()
    config = load_config(args.config)
    device = get_device(args.device)
    apply_cpu_threads(int(config.get("training", {}).get("cpu_threads", 0) or 0))
    controllers = [c.strip() for c in args.controller.split(",") if c.strip()]
    for c in controllers:
        if c not in ("on", "off"):
            raise SystemExit(f"未知 controller: {c}")
    buckets = parse_int_list(args.buckets)
    if not buckets:
        raise SystemExit("--buckets 不能为空")

    print(f"[1/3] 加载模型 {args.model} @ {device}")
    model, vocab = load_model(args.model, args.vocab, device=device)
    model.eval()
    model.set_enhancements_active(True)
    if getattr(model, "controller_enabled", False):
        model._rt_controller = controllers[0] == "on"
    if getattr(model, "char_merge_enabled", False):
        model.char_merge.incremental_buffer = True
        model.char_merge.reset_buffer()
    apply_value_relative_safe_pow(model, True)
    pad_idx = int(vocab.pad_idx)
    class_table = build_class_table(vocab)

    print("[2/3] 加载 val 集并预计算分组标签")
    val_dataset, _ = load_val_set(config, args.max_seqs)
    bs = args.batch_size or int(config["training"]["batch_size"])
    loader = torch.utils.data.DataLoader(val_dataset, batch_size=bs, shuffle=False)
    labels, bucket_names = precompute_labels(loader, pad_idx, args.window, buckets)
    print(f"      val 序列数={len(val_dataset)} batch_size={bs} buckets={bucket_names}")

    print("[3/3] 逐 controller 跑 teacher-forcing 前向")
    results = {}
    for ctrl in controllers:
        if getattr(model, "controller_enabled", False):
            model._rt_controller = ctrl == "on"
        t = time.time()
        results[ctrl] = eval_buckets(
            model,
            loader,
            labels,
            device,
            pad_idx,
            class_table,
            gate_hist=args.gate_hist,
        )
        print(
            f"      controller={ctrl}: all loss={results[ctrl]['all']['loss']:.4f} "
            f"tokens={results[ctrl]['all']['tokens']} ({time.time() - t:.1f}s)"
        )

    delta = None
    if "on" in results and "off" in results:
        delta = _loss_delta(results["on"], results["off"])

    meta = {
        "config": args.config,
        "model": args.model,
        "controller": controllers,
        "window": args.window,
        "buckets": buckets,
        "val_sequences": len(val_dataset),
        "batch_size": bs,
        "device": str(device),
        "pad_idx": pad_idx,
        "gate_hist": bool(args.gate_hist),
        "elapsed_s": round(time.time() - t0, 2),
    }
    payload = {"meta": meta, "results": results}
    if delta is not None:
        payload["delta_on_minus_off"] = delta

    _print_table(results, meta, delta)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {out_path}")


if __name__ == "__main__":
    main()
