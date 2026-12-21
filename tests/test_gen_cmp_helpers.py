import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gen_cmp


class FakeVocab:
    """encode: 小写、去空格、加 eos；decode: 还原。"""

    eos_idx = 0

    def encode(self, s):
        return [ord(c) for c in s.lower() if c != " "] + [self.eos_idx]

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i != self.eos_idx)


def test_strip_echo_raw():
    v = FakeVocab()
    assert (
        gen_cmp.strip_echo("Hello, how are you世界和平", "Hello, how are you", v)
        == "世界和平"
    )


def test_strip_echo_normalized():
    v = FakeVocab()
    assert (
        gen_cmp.strip_echo("hello,howareyou世界和平", "Hello, how are you", v)
        == "世界和平"
    )


def test_strip_echo_none():
    v = FakeVocab()
    assert gen_cmp.strip_echo("世界和平", "Hello, how are you", v) == "世界和平"
    assert (
        gen_cmp.strip_echo("今天天气真好，我们去公园", "今天天气真好，我们去", v)
        == "公园"
    )


def test_metrics():
    assert gen_cmp.metrics([{"cont": "aab"}, {"cont": "bc"}]) == {
        "n": 2,
        "avg_chars": 2.5,
        "distinct1": 0.6,
        "distinct2": 1.0,
    }


class ByteVocab:
    BYTE_PREFIX = "<b>"
    pad_idx, bos_idx, eos_idx, sep_idx = 0, 1, 2, 3

    def __init__(self):
        self.idx2word = {10: "今天", 11: "天气", 12: "好"}
        for i, b in enumerate("鈥".encode("utf-8")):
            self.idx2word[20 + i] = f"<b>{b}"


def test_mark_gates_spans_and_bytes():
    v = ByteVocab()
    marked, plain, frac = gen_cmp.mark_gates(v, [10, 11, 20, 21, 22, 12, 2], [0.1, 0.9, 0.2, 0.7, 0.1, 0.0, 0.9])
    assert plain == "今天天气鈥好"
    assert marked == "今天〖天气鈥〗好"          # 字节 token 任一开就算整字开；eos 不计
    assert abs(frac - 2 / 6) < 1e-9


def test_gen_trace_real_model():
    import torch
    from models.data_utils import CharTokenizer
    from models.model_config import ModelConfig
    from models.transformer import TransformerModel

    sys.path.insert(0, str(ROOT))
    v = CharTokenizer(vocab_size=200, pretok=2)
    v.train(["今天天气真好，我们去公园散步。", "人工智能的未来是光明的。"] * 3)
    cfg = ModelConfig(vocab_size=len(v.word2idx), embedding_dim=32, num_heads=2, num_layers=2, hidden_dim=64,
                      max_seq_length=64, controller=True, controller_gate=True, gradient_checkpointing=False)
    m = TransformerModel.from_config(cfg).eval()
    with torch.no_grad():
        m.controller_gate_proj.weight.normal_(0, 2.0)
    tr = {}
    # 门追踪用例显式走历史口径：新默认 eos0 自然停会让这个小模型立刻吐 EOS，ids 为空，
    # 那是新口径预期行为；这里要的是「有生成 token 才能验门标注」，故 legacy=True。
    c = gen_cmp.gen(m, v, "on", "T0.8", 0.8, 0, "今天", max_length=12, trace=tr, legacy=True)
    ids = tr["ids"][tr["n_prompt"]:]
    assert len(tr["gates"]) >= len(ids) > 0
    marked, plain, _ = gen_cmp.mark_gates(v, ids, tr["gates"][: len(ids)])
    assert plain.strip() == c
    assert marked.replace("〖", "").replace("〗", "").strip() == c
    assert not hasattr(m.__dict__, "generate") and "generate" not in m.__dict__   # 包装已撤
    tr2 = {}
    gen_cmp.gen(m, v, "off", "T0.8", 0.8, 0, "今天", max_length=4, trace=tr2, legacy=True)
    assert tr2 == {}                                       # 控制器关不记门

