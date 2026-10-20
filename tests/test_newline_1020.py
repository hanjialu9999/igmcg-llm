"""10-20 换行兼容：data.newline_escape → 行内字面 \\n 当段落分隔，分词器 newline=True 时 '\\n' 自成 token。"""
import json

import pytest

from models.config_loader import load_vocab
from models.data_utils import CharTokenizer, TextDataset, load_packed_data
from scripts.blind_eval import _one_line

TEXTS = ['第一段写天气。\n\n  第二段 写 公园。\nHello  world', '只有一段的文章。']


@pytest.mark.parametrize('pretok', [1, 2, 3])
def test_newline_token_roundtrip(pretok):
    v = CharTokenizer(vocab_size=500, pretok=pretok, newline=True)
    v.train(TEXTS)
    assert '\n' in v.word2idx
    ids = v.encode(TEXTS[0])
    assert ids.count(v.word2idx['\n']) == 2       # 连续空行折成一个
    out = v.decode(ids)
    assert out.count('\n') == 2 and not out.startswith('\n')


def test_default_newline_collapses_like_before():
    old = CharTokenizer(vocab_size=500, pretok=2)
    old.train(TEXTS)
    assert '\n' not in old.word2idx
    assert '\n' not in old.decode(old.encode(TEXTS[0]))


def test_save_load_keeps_newline(tmp_path):
    v = CharTokenizer(vocab_size=500, pretok=2, newline=True)
    v.train(TEXTS)
    p = tmp_path / 'vocab.json'
    v.save(str(p))
    assert json.loads(p.read_text(encoding='utf-8'))['newline'] is True
    w = load_vocab(str(p))
    assert w.newline and w.encode(TEXTS[0]) == v.encode(TEXTS[0])
    v0 = CharTokenizer(vocab_size=500, pretok=2)
    v0.train(TEXTS)
    v0.save(str(p))
    assert not load_vocab(str(p)).newline


def test_preprocess_keep_newlines():
    t = ['a  b\n\n\n c \n', 'a b c']
    assert TextDataset._preprocess_texts(t) == ['a b c']   # 旧行为：换行当空白、去重
    assert TextDataset._preprocess_texts(t, keep_newlines=True) == ['a b\nc', 'a b c']


def test_load_packed_newline_escape(tmp_path):
    lines = [f'第{i}篇开头。\\n第二段{chr(0x4e00 + i)}。' for i in range(20)]
    f = tmp_path / 'c.txt'
    f.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    kw = dict(vocab_size=500, max_seq_length=16, test_split=0.2, seed=3, tokenizer_pretok=2)
    tr0, _, v0 = load_packed_data(str(f), **kw)
    tr1, _, v1 = load_packed_data(str(f), newline_escape=True, **kw)
    assert '\n' not in v0.word2idx and not v0.newline
    nl = v1.word2idx['\n']
    assert v1.newline and (tr1.tokens == nl).sum() > 0
    assert '\\' in v0.word2idx                          # 不开时字面反斜杠照旧进词表


def test_blind_one_line():
    assert _one_line('甲\n乙\r\n丙') == '甲↵乙↵丙'


def test_parse_judge_bom():
    from scripts.blind_eval import parse_judge
    assert parse_judge(['\ufeff1 B A', '2 = =']) == {1: ('B', 'A'), 2: (None, None)}


def test_read_judge_lines_encodings(tmp_path):
    from scripts.blind_eval import read_judge_lines
    for enc in ('utf-16', 'utf-8-sig', 'utf-8'):
        p = tmp_path / f'j_{enc}.txt'
        p.write_bytes('1 B A\n2 = =\n'.encode(enc))
        assert read_judge_lines(p) == ['1 B A', '2 = =']
