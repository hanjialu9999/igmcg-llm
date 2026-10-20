# -*- coding: utf-8 -*-
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from longrange_eval import (  # noqa: E402
    DIST_FAR,
    DIST_IGNORE,
    DIST_NEAR,
    DIST_NEW,
    build_class_table,
    distance_group_labels,
    eval_buckets,
    label_tokens,
    position_bucket_labels,
    position_bucket_names,
    precompute_labels,
    token_class,
)


def test_distance_groups_manual():
    x = torch.tensor([[5, 1, 2, 3, 4, 7]])
    y = torch.tensor([[5, 9, 5, 5, 5, 7]])
    labels = distance_group_labels(x, y, pad_idx=0, window=2)
    assert labels.tolist() == [
        [DIST_NEAR, DIST_NEW, DIST_FAR, DIST_FAR, DIST_FAR, DIST_NEAR]
    ]


def test_distance_groups_window_boundary():
    x = torch.tensor([[5, 1, 5]])
    y = torch.tensor([[5, 5, 5]])
    assert distance_group_labels(x, y, 0, window=1).tolist() == [
        [DIST_NEAR, DIST_FAR, DIST_NEAR]
    ]
    assert distance_group_labels(x, y, 0, window=2).tolist() == [
        [DIST_NEAR, DIST_NEAR, DIST_NEAR]
    ]


def test_distance_groups_pad_ignored():
    x = torch.tensor([[5, 1, 2, 0, 4]])
    y = torch.tensor([[5, 0, 5, 5, 0]])
    labels = distance_group_labels(x, y, pad_idx=0, window=2)
    assert labels.tolist() == [
        [DIST_NEAR, DIST_IGNORE, DIST_FAR, DIST_FAR, DIST_IGNORE]
    ]


def test_distance_groups_include_current_position():
    x = torch.tensor([[3, 4]])
    y = torch.tensor([[3, 4]])
    labels = distance_group_labels(x, y, pad_idx=0, window=1)
    assert labels.tolist() == [[DIST_NEAR, DIST_NEAR]]


def test_position_buckets_names_and_labels():
    assert position_bucket_names([64, 128]) == ["0-63", "64-127", "128+"]
    labels = position_bucket_labels(256, [64, 128])
    assert labels.shape == (256,)
    assert labels[:64].tolist() == [0] * 64
    assert labels[64:128].tolist() == [1] * 64
    assert labels[128:].tolist() == [2] * 128
    short = position_bucket_labels(10, [64, 128])
    assert short.tolist() == [0] * 10


def test_label_tokens_shapes():
    x = torch.tensor([[5, 1, 2]])
    y = torch.tensor([[5, 0, 2]])
    out = label_tokens(x, y, pad_idx=0, window=2, buckets=[2, 4])
    assert out["dist"].shape == (1, 3)
    assert out["pos"].shape == (3,)
    assert out["bucket_names"] == ["0-1", "2-3", "4+"]


def test_token_class_manual():
    assert token_class("的") == "cjk"
    assert token_class("a") == "latin"
    assert token_class("Ab") == "latin"
    assert token_class("3") == "digit"
    assert token_class(" ") == "space"
    assert token_class("，") == "punct"
    assert token_class(",") == "punct"
    assert token_class("+") == "punct"
    assert token_class("<pad>") == "other"
    assert token_class("a3") == "other"
    assert token_class("") == "other"


def _class_vocab():
    idx2word = {
        0: "<pad>",
        1: "的",
        2: "a",
        3: "3",
        4: " ",
        5: "，",
        6: "+",
        7: "Ab",
        8: "b",
        9: "c",
        10: "<unk>",
        11: "A",
        12: "B",
        13: "C",
        14: "D",
        15: "E",
    }
    return SimpleNamespace(idx2word=idx2word, vocab_size=16)


class _ConstModel(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, x):
        return torch.zeros(x.size(0), x.size(1), self.vocab_size)


class _GateModel(_ConstModel):
    def forward(self, x):
        B, T = x.shape
        t = torch.arange(T, dtype=torch.float32).view(1, T, 1).expand(B, T, 1)
        self._ctrl_gate_last = t / T
        return torch.zeros(B, T, self.vocab_size)


def test_bucket_tokens_sum_to_all():
    x = torch.tensor([[5, 1, 2, 0, 4], [7, 8, 9, 7, 0]])
    y = torch.tensor([[5, 0, 5, 5, 0], [8, 9, 7, 0, 0]])
    loader = [{"input_ids": x, "target_ids": y}]
    labels, names = precompute_labels(loader, pad_idx=0, window=2, buckets=[2, 4])
    assert names == ["0-1", "2-3", "4+"]
    class_table = build_class_table(_class_vocab())

    model = _ConstModel(vocab_size=16)
    result = eval_buckets(
        model,
        loader,
        labels,
        torch.device("cpu"),
        pad_idx=0,
        class_table=class_table,
    )
    total = result["all"]["tokens"]
    assert total == int((y != 0).sum().item())
    assert sum(v["tokens"] for v in result["pos"].values()) == total
    assert sum(v["tokens"] for v in result["dist"].values()) == total
    assert sum(v["tokens"] for v in result["cls"].values()) == total
    assert "gate" not in result["all"]
    assert pytest.approx(result["all"]["loss"], abs=1e-6) == float(
        torch.log(torch.tensor(16.0))
    )
    for group in ("pos", "dist", "cls"):
        for bucket in result[group].values():
            if bucket["tokens"]:
                assert bucket["loss"] == pytest.approx(result["all"]["loss"], abs=1e-6)


def test_gate_average_and_class_tokens():
    x = torch.tensor([[5, 1, 2, 3]])
    y = torch.tensor([[5, 1, 2, 3]])
    loader = [{"input_ids": x, "target_ids": y}]
    labels, _ = precompute_labels(loader, pad_idx=0, window=1, buckets=[2, 4])
    class_table = build_class_table(_class_vocab())
    model = _GateModel(vocab_size=16)

    result = eval_buckets(
        model,
        loader,
        labels,
        torch.device("cpu"),
        pad_idx=0,
        class_table=class_table,
        gate_hist=True,
    )
    assert result["all"]["gate"] == pytest.approx(0.375, abs=1e-6)
    assert result["pos"]["0-1"]["gate"] == pytest.approx(0.125, abs=1e-6)
    assert result["pos"]["2-3"]["gate"] == pytest.approx(0.625, abs=1e-6)
    assert sum(v["tokens"] for v in result["cls"].values()) == result["all"]["tokens"]
    assert result["gate_hist"] == {
        "0-0.1": 1,
        "0.1-0.2": 0,
        "0.2-0.3": 1,
        "0.3-0.4": 0,
        "0.4-0.5": 0,
        "0.5-0.6": 1,
        "0.6-0.7": 0,
        "0.7-0.8": 1,
        "0.8-0.9": 0,
        "0.9-1.0": 0,
    }
