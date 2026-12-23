from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from models.constants import (SPECIAL_TOKENS, PAD_IDX, UNK_IDX, BOS_IDX,
                              EOS_IDX, SEP_IDX)


class TextDataset(Dataset):
    """Improved dataset with lazy loading and better preprocessing"""
    
    def __init__(self, texts: List[str], vocab: 'BaseTokenizer', max_seq_length: int = 32, preprocess: bool = True,
                 pack: bool = False, max_chunks: Optional[int] = None, seed: int = 42,
                 long_line_windows: bool = False, contiguous: bool = False):
        """
        Args:
            texts: List of text strings
            vocab: BaseTokenizer object (统一分词，训练/推理共用)
            max_seq_length: Maximum sequence length
            preprocess: Whether to preprocess texts (clean, deduplicate)
            pack: 打包模式——各行 [BOS..EOS] 首尾相接成一条流，按 max_seq_length 步长切成
                长 L=max_seq_length+1 的块（相邻块重叠 1 个 token，流里每个 token 都当过目标）。
                关（默认）= 旧行为：每行截到 L、不足补 pad（长行只用到开头）。
            max_chunks: 仅 pack 时有效；块数超过时按 seed 随机抽这么多块（固定子集，便于控步数和复现）；
                contiguous=True（10-20 TBPTT）时改取流开头连续的 max_chunks 块，相邻块首尾相接
            long_line_windows: 仅非 pack 时有效（10-20，data.long_line_windows，缺省关 = 旧行为）：
                长行按步长 max_seq_length 切成多个窗口（末窗带 EOS、不足补 pad），不再只用开头；
                记录 line_ids，split_dataset 据此按行切分。
        """
        self.vocab = vocab
        self.max_seq_length = max_seq_length

        # Preprocess texts
        if preprocess:
            texts = self._preprocess_texts(texts, keep_newlines=getattr(vocab, 'newline', False))

        # 预分词：一次性把全部文本编码为紧凑 int16 张量并释放原始字符串，避免 3.6M 条字符串
        # 与逐样本缓存（encoded_cache）撑爆内存——在 AMD 核显（共享显存）上会触发 DML
        # “GPU 不响应更多命令 / device reset”导致 backward 崩溃。
        L = max_seq_length + 1
        pad = self.vocab.pad_idx
        self.line_ids: Optional[np.ndarray] = None
        if pack:
            arr = self._pack(texts, L, max_chunks, seed, contiguous)
        elif long_line_windows:
            arr, self.line_ids = self._windows(texts, L)
        else:
            # int32 以容纳 vocab_size > 32767 的词表（int16 上限 32767，超界会回绕静默损坏 token id）。
            arr = np.zeros((len(texts), L), dtype=np.int32)
            for i, text in enumerate(texts):
                tokens = self.vocab.encode(text)
                n = len(tokens)
                if n > L:
                    tokens = tokens[:L]
                elif n < L:
                    tokens = tokens + [pad] * (L - n)
                arr[i] = tokens
        self.tokens = torch.from_numpy(arr)  # (N, L) int32，取用时转 long
        self.texts = None  # 释放原始字符串，回收内存

    def _pack(self, texts: List[str], L: int, max_chunks: Optional[int], seed: int,
              contiguous: bool = False) -> np.ndarray:
        """各行编码后拼成一条流，按步长 L-1 切 (N, L) 块；尾部不足一块的丢弃（< L-1 个 token）。"""
        parts = [np.asarray(self.vocab.encode(t), dtype=np.int32) for t in texts]
        stream = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)
        T = L - 1
        n = max((len(stream) - 1) // T, 0)
        starts = np.arange(n, dtype=np.int64) * T
        if max_chunks is not None and n > max_chunks and contiguous:
            starts = starts[:int(max_chunks)]
        elif max_chunks is not None and n > max_chunks:
            starts = np.sort(np.random.RandomState(seed).choice(starts, int(max_chunks), replace=False))
        return stream[starts[:, None] + np.arange(L)]

    def _windows(self, texts: List[str], L: int) -> Tuple[np.ndarray, np.ndarray]:
        """每行单独按步长 L-1 切长 L 的窗口（相邻窗口重叠 1 个 token，每个 token 恰好当一次目标），
        不足补 pad；不超过 L 的行与旧行为相同。返回 (N, L) 与每个窗口的来源行号。"""
        T = L - 1
        parts = [np.asarray(self.vocab.encode(t), dtype=np.int32) for t in texts]
        counts = [max(-(-(len(p) - 1) // T), 1) for p in parts]  # ceil((n-1)/T)，至少 1 个
        arr = np.full((sum(counts), L), self.vocab.pad_idx, dtype=np.int32)
        r = 0
        for p, c in zip(parts, counts):
            for s in range(0, c * T, T):
                w = p[s:s + L]
                arr[r, :len(w)] = w
                r += 1
        return arr, np.repeat(np.arange(len(parts), dtype=np.int64), counts)

    @staticmethod
    def _preprocess_texts(texts: List[str], keep_newlines: bool = False) -> List[str]:
        """Clean and validate texts。keep_newlines（10-20，分词器 newline=True）时逐段折叠空白，
        段间只留一个 '\\n'（空段丢掉）。"""
        cleaned: List[str] = []
        seen: set = set()
        for text in texts:
            # Remove extra whitespace
            if keep_newlines:
                text = '\n'.join(p for p in (' '.join(s.split()) for s in text.split('\n')) if p)
            else:
                text = ' '.join(text.split())
            
            # Skip empty texts
            if len(text.strip()) == 0:
                continue
            
            # Skip duplicate texts (O(1) lookup with set)
            if text not in seen:
                seen.add(text)
                cleaned.append(text)
        
        return cleaned
    
    def __len__(self) -> int:
        return int(self.tokens.shape[0])
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """返回预填充并转为 long tensor 的样本（已预先编码到 self.tokens，热路径零重算）。"""
        row = self.tokens[idx]
        Lm1 = self.max_seq_length
        item = {
            'input_ids': row[:Lm1].long(),
            'target_ids': row[1:Lm1 + 1].long(),
            'length': torch.tensor(Lm1, dtype=torch.long),
        }
        return item


def load_data(data_file: str, vocab_size: int = 5000, max_seq_length: int = 32,
              min_freq: int = 1, vocab: Optional['BaseTokenizer'] = None,
              tokenizer_pretok: int = 1,
              long_line_windows: bool = False,
              newline_escape: bool = False) -> Tuple[TextDataset, 'BaseTokenizer']:
    """Load data from file with validation.

    统一走 `BaseTokenizer`（字符级 `CharTokenizer` 适配字符级 LM）；旧的 `Vocabulary`
    双轨已删除。若未传入 vocab，则按字符级构建（CharTokenizer().train(texts)）。
    newline_escape 见 load_packed_data。
    """
    print(f"Loading data from {data_file}...")

    texts = _read_lines(data_file, newline_escape)

    print(f"Loaded {len(texts)} lines")

    # 构建字符级词表（零 OOV，与推理 load_vocab 同一套分词语义）
    if vocab is None:
        vocab = CharTokenizer(vocab_size=vocab_size, pretok=tokenizer_pretok, newline=newline_escape)
        vocab.train(texts, min_freq=min_freq)
    
    # Create dataset
    dataset = TextDataset(texts, vocab, max_seq_length, preprocess=True,
                          long_line_windows=long_line_windows)
    del texts  # 释放原始字符串列表，避免 3.6M 条字符串常驻内存
    
    # Print dataset statistics
    print(f"\nDataset Statistics:")
    print(f"  Total samples: {len(dataset)}")
    print(f"  Max sequence length: {max_seq_length}")
    
    print(f"\nVocabulary Statistics:")
    print(f"  vocab_size: {len(vocab)}")
    print(f"  special_tokens: {len(vocab.special_tokens)}")
    print(f"  regular symbols: {len(vocab.word2idx) - len(vocab.special_tokens)}")
    
    return dataset, vocab


_MOJIBAKE_MARKS = frozenset('锛銆鈥銉銇銈')


def is_mojibake(line: str) -> bool:
    """10-20：UTF-8 文本被按 GBK 解码后存盘的乱码行（merged_72k.txt 第 31701–39700 行整块）。
    标点 / 假名转错后的标志字（，。“ → 锛 銆 鈥；假名 → 銉 銇 銈）出现 ≥2 个，或汉字里 ≥30%
    （且 ≥3 个）是 UTF-8 三字节首字节 0xE4–0xE9 被 GBK 读成的字。实测块内 7999/8000 命中、块外 58744 行命中 1 行（也是乱码）。"""
    if sum(c in _MOJIBAKE_MARKS for c in line) >= 2:
        return True
    cjk = [c for c in line if '\u4e00' <= c <= '\u9fff']
    n = 0
    for c in cjk:
        try:
            b = c.encode('gbk')
        except UnicodeEncodeError:
            continue
        n += 0xE4 <= b[0] <= 0xE9
    return n >= 3 and n >= 0.3 * len(cjk)


def _read_lines(data_file: str, newline_escape: bool = False) -> List[str]:
    """一行一篇，去首尾空白、丢空行；newline_escape 时行内字面 `\\n` 还原成换行。"""
    with open(data_file, 'r', encoding='utf-8', errors='replace') as f:
        texts = [line.strip() for line in f if line.strip()]
    if newline_escape:
        texts = [t.replace('\\n', '\n') for t in texts]
    return texts


def load_packed_data(data_file: str, vocab_size: int = 5000, max_seq_length: int = 32,
                     test_split: float = 0.1, seed: int = 42,
                     max_train_chunks: Optional[int] = None, max_val_chunks: Optional[int] = None,
                     min_freq: int = 1, vocab: Optional['BaseTokenizer'] = None,
                     tokenizer_pretok: int = 1, vocab_train_only: bool = False,
                     drop_mojibake: bool = False, newline_escape: bool = False, tbptt: bool = False,
                     val_contiguous: bool = False
                     ) -> Tuple[TextDataset, Optional[TextDataset], 'BaseTokenizer']:
    """打包版 load_data + split_dataset：先按行（清洗去重后）随机切 train/val，再各自打包，
    同一行不会同时出现在两边。词表缺省与 load_data 一样用全部行构建；vocab_train_only=True
    （10-20，data.vocab_train_only）时只用切分后的 train 行建，val 独有字符走 byte fallback。
    drop_mojibake=True（10-20，data.drop_mojibake）时切分**之后**从两边滤掉 is_mojibake 行，
    其余行的 train/val 归属不变；词表也不收乱码行。test_split=0 时 val 为 None。
    newline_escape=True（10-20，data.newline_escape）时行内字面 `\\n` 当段落分隔：还原成换行、
    分词器 newline=True（'\\n' 强制进词表、自成 token），生成时解码出真换行。
    tbptt=True（10-20，training.tbptt）时 train 行按 seed 打乱后打包、取流开头连续块（配 LaneBatchSampler
    让控制器状态跨段携带）；val 照旧随机抽块，与非 tbptt 的轮次可比。val_contiguous=True（带状态评测用）
    时 val 改取流开头连续的 max_val_chunks 块（行序同原文件）。"""
    print(f"Loading data from {data_file} (packed)...")
    texts = _read_lines(data_file, newline_escape)
    print(f"Loaded {len(texts)} lines")
    if vocab is None and not vocab_train_only:
        vocab = CharTokenizer(vocab_size=vocab_size, pretok=tokenizer_pretok, newline=newline_escape)
        vocab.train([t for t in texts if not is_mojibake(t)] if drop_mojibake else texts, min_freq=min_freq)
    texts = TextDataset._preprocess_texts(texts, keep_newlines=newline_escape)
    perm = np.random.RandomState(seed).permutation(len(texts))
    n_train = int(len(texts) * (1.0 - test_split))
    train_texts = [texts[i] for i in np.sort(perm[:n_train])]
    val_texts = [texts[i] for i in np.sort(perm[n_train:])]
    del texts
    if drop_mojibake:
        n_tr, n_va = len(train_texts), len(val_texts)
        train_texts = [t for t in train_texts if not is_mojibake(t)]
        val_texts = [t for t in val_texts if not is_mojibake(t)]
        print(f"drop_mojibake: train -{n_tr - len(train_texts)} val -{n_va - len(val_texts)} 行")
    if vocab is None:
        vocab = CharTokenizer(vocab_size=vocab_size, pretok=tokenizer_pretok, newline=newline_escape)
        vocab.train(train_texts, min_freq=min_freq)
    if tbptt:
        train_texts = [train_texts[i] for i in np.random.RandomState(seed).permutation(len(train_texts))]
    train_ds = TextDataset(train_texts, vocab, max_seq_length, preprocess=False,
                           pack=True, max_chunks=max_train_chunks, seed=seed, contiguous=tbptt)
    val_ds = (TextDataset(val_texts, vocab, max_seq_length, preprocess=False,
                          pack=True, max_chunks=max_val_chunks, seed=seed,
                          contiguous=val_contiguous) if val_texts else None)
    print(f"Packed: lines train={len(train_texts)} val={len(val_texts)}；"
          f"chunks train={len(train_ds)} val={len(val_ds) if val_ds is not None else 0}"
          f"（L={max_seq_length + 1}，上限 train={max_train_chunks} val={max_val_chunks}）")
    return train_ds, val_ds, vocab


class LaneBatchSampler:
    """10-20 TBPTT：N 块切成 batch_size 条连续车道（各 N//B 块，尾部余数丢弃），第 t 批取各车道第 t 块，
    行 b 前后两批是流里相邻的两段，控制器状态可按行接着传。不打乱，每个 epoch 顺序相同。"""

    def __init__(self, n: int, batch_size: int):
        self.batch_size = int(batch_size)
        self.lane_len = n // self.batch_size
        if self.lane_len < 1:
            raise ValueError(f'块数 {n} 少于 batch_size {batch_size}')

    def __iter__(self):
        for t in range(self.lane_len):
            yield [b * self.lane_len + t for b in range(self.batch_size)]

    def __len__(self):
        return self.lane_len


def create_dataloader(dataset: TextDataset, batch_size: int = 16, shuffle: bool = True, num_workers: int = 0) -> DataLoader:
    """Create dataloader with better defaults and parallel data loading"""
    import os
    
    # Windows 上的多进程会导致 RuntimeError，使用 num_workers=0
    if os.name == 'nt':
        num_workers = 0
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,  # Windows 改为 0，Linux/Mac 可用 > 0
        pin_memory=torch.cuda.is_available(),  # Use GPU memory if available
        prefetch_factor=2 if num_workers > 0 else None,  # 仅在多进程时预取
        persistent_workers=(num_workers > 0),  # Keep workers alive
        drop_last=shuffle  # Drop last incomplete batch during training
    )


def split_dataset(dataset: TextDataset, train_ratio: float = 0.9, seed: int = 42) -> Tuple[Dataset, Dataset]:
    """Split dataset into train and validation sets"""
    line_ids = getattr(dataset, 'line_ids', None)
    if line_ids is not None:
        # long_line_windows：按来源行切，同一行的窗口不会同时进 train 和 val
        n_lines = int(line_ids.max()) + 1 if len(line_ids) else 0
        perm = torch.randperm(n_lines, generator=torch.Generator().manual_seed(seed)).numpy()
        is_train = np.zeros(n_lines, dtype=bool)
        is_train[perm[:int(n_lines * train_ratio)]] = True
        mask = is_train[line_ids]
        return (torch.utils.data.Subset(dataset, np.flatnonzero(mask).tolist()),
                torch.utils.data.Subset(dataset, np.flatnonzero(~mask).tolist()))
    train_size = int(len(dataset) * train_ratio)
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )
    
    return train_dataset, val_dataset


class BaseTokenizer:
    """分词器基类（BPE 与字符级共用的共享实现，D 项去误继承）。

    统一提供：特殊 token + 256 字节级 fallback 的词表初始化、字符有效性过滤、
    BPE 预分词、符号→id 查表（含 UTF-8 字节回退，OOV=0）、通用 encode/decode。
    具体分词策略（BPE 合并 / 纯字符）由子类 BPETokenizer / CharTokenizer 各自实现。
    """

    BYTE_PREFIX = 'bytes:'  # 字节级 token 前缀，如 bytes:0 ~ bytes:255

    def __init__(self, vocab_size: int = 8000, special_tokens: Optional[List[str]] = None):
        if special_tokens is None:
            special_tokens = list(SPECIAL_TOKENS)
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens
        self.pad_idx = PAD_IDX
        self.unk_idx = UNK_IDX
        self.bos_idx = BOS_IDX
        self.eos_idx = EOS_IDX
        self.sep_idx = SEP_IDX
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        # 1) 特殊 token
        for idx, tok in enumerate(self.special_tokens):
            self.word2idx[tok] = idx
            self.idx2word[idx] = tok
        # 2) 256 个字节级 token（最底层 fallback）：任何字符都能用 UTF-8 字节表示，
        #    彻底避免未登录字变 <???>（OOV 永久为 0）。
        # 注：仅 word2idx 里的 256 个 bytes:N 条目是有效数据；不再单独维护 byte_tokens 列表
        # （曾存在但全仓零读取点，已删除避免冗余）。
        for b in range(256):
            tok = f'{self.BYTE_PREFIX}{b}'
            self.word2idx[tok] = len(self.word2idx)
            self.idx2word[len(self.word2idx) - 1] = tok
        # 单字/子词可用的额度 = 总词表 - 已占用（special + 256 byte）
        self._symbol_cap = self.vocab_size - len(self.word2idx)

    # ---------- 训练 ----------
    def train(self, texts: List[str], min_freq: int = 2, cjk_boost: float = 5.0) -> None:
        """对训练语料跑 BPE，生成子词词表。

        min_freq: 单字/子词进入词表的最低出现次数，过滤一次性噪声。
        cjk_boost: 中文相邻字对的合并优先级加成（默认 5），让中文词组优先
            合并为子词，避免有限的子词额度被英文/数字碎片抢光导致中文几乎
            不合并（实测原版中文多字词为 0）。
        """
        self._cjk_boost = cjk_boost
        # 1) 预分词（BPE 专用：CJK 连续不拆散，使中文相邻字对可合并）
        counter: Counter = Counter()
        for text in texts:
            for w in self._bpe_pre_tokenize(text):
                counter[w] += 1

        # 2) 初始词表 = 高频单字（含 CJK 与非 CJK 字符），过滤低频噪声
        #    仅用 symbol_cap 的 80% 作为单字额度，预留 20% 给 BPE 合并出的子词，
        #    剩余额度已被 special(5) + 256 byte token 占去。
        letters = [w for w, c in counter.items() if c >= min_freq]
        letter_cap = self._symbol_cap - int(self._symbol_cap * 0.2)
        for ch in letters:
            if ch not in self.word2idx:
                self.word2idx[ch] = len(self.word2idx)
            if len(self.word2idx) >= letter_cap:
                break
        self.idx2word = {i: w for w, i in self.word2idx.items()}

        # 3) 字节对合并：统计相邻符号对频次，反复合并最高频对
        # 语料以单字序列表示，逐步合并。预分词单元（连续中文串/英文词）拆成
        # 字符后，仅保留已在词表中的字符参与统计（中文串的字符都是单字，故
        # 中文相邻字对能正确进入 pair_freq 并被合并）。
        sym_freq: Counter = Counter()
        pair_freq: Counter = Counter()
        word_syms = {}  # word -> 词表内字符序列
        for word, cnt in counter.items():
            syms = [c for c in word if c in self.word2idx]
            if len(syms) < 2:
                continue
            word_syms[word] = syms
            for _ in range(cnt):
                for i in range(len(syms) - 1):
                    pair_freq[(syms[i], syms[i + 1])] += 1
                for s in syms:
                    sym_freq[s] += 1

        while len(self.word2idx) < self.vocab_size and pair_freq:
            # 取加权最高频对：中文相邻字对给予 cjk_boost 加成，使其优先合并
            best = max(pair_freq.items(),
                       key=lambda kv: (self._pair_score(kv[0]) * kv[1], kv[0]))
            pair, freq = best
            if self._pair_score(pair) * freq < min_freq:
                break
            a, b = pair
            new_sym = a + b
            if new_sym in self.word2idx:
                # 已存在则仅更新统计，不再合并
                pair_freq.pop(pair, None)
                continue
            self.word2idx[new_sym] = len(self.word2idx)
            self.idx2word[len(self.word2idx) - 1] = new_sym
            self.merges.append(pair)
            # 增量更新：在 word_syms 中把 a b 合并为 new_sym，并同步修正 pair_freq
            # 仅处理受影响位置（a b 处及其左右邻接对），避免每轮全量重算
            for word, cnt in counter.items():
                if word not in word_syms:
                    continue
                syms = word_syms[word]
                if a not in syms or b not in syms:
                    continue
                new_syms = []
                i = 0
                changed = False
                while i < len(syms):
                    if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                        # 移除旧邻接对 (left,a) (a,b) (b,right)，加入 (left,new) (new,right)
                        left = syms[i - 1] if i > 0 else None
                        right = syms[i + 2] if i + 2 < len(syms) else None
                        if left is not None:
                            pair_freq[(left, a)] -= cnt
                        pair_freq[(a, b)] -= cnt
                        if right is not None:
                            pair_freq[(b, right)] -= cnt
                        new_syms.append(new_sym)
                        # 加入新邻接对
                        if left is not None:
                            pair_freq[(left, new_sym)] += cnt
                        if right is not None:
                            pair_freq[(new_sym, right)] += cnt
                        i += 2
                        changed = True
                    else:
                        new_syms.append(syms[i])
                        i += 1
                if changed:
                    word_syms[word] = new_syms
            # 清理计数为 0 的项，避免 max() 取到噪声
            pair_freq = Counter({k: v for k, v in pair_freq.items() if v > 0})
            if len(self.word2idx) >= self.vocab_size:
                break

        self.idx2word = {i: w for w, i in self.word2idx.items()}

    def _truncate_to_vocab(self) -> None:
        """单字阶段若超过 vocab_size，按出现频次保留高频单字。

        注意：本方法当前无调用点（train() 通过 letter_cap + 写入时 len 守卫控制上限）。
        保留以备未来需要显式截断时使用；12-23 核对：末尾已同步重建 idx2word（:471），
        旧注释所称「截断后 idx2word 未同步」已不成立。
        """
        if len(self.word2idx) <= self.vocab_size:
            return
        # special tokens 固定在前，截断普通单字
        keep = dict(list(self.word2idx.items())[:self.vocab_size])
        self.word2idx = keep
        self.idx2word = {i: w for w, i in self.word2idx.items()}

    @staticmethod
    def _is_cjk(ch: str) -> bool:
        # symbol 可能已是合并出的子词（长度>1）；只要含 CJK 字符即视为中文侧
        return any(0x3400 <= ord(c) <= 0x9fff or 0xf900 <= ord(c) <= 0xfaff
                   or 0xff00 <= ord(c) <= 0xffef for c in ch)

    def _pair_score(self, pair: Tuple[str, str]) -> float:
        """合并优先级权重：中文相邻字对给予 cjk_boost 加成，其余为 1。"""
        a, b = pair
        if self._is_cjk(a) and self._is_cjk(b):
            return getattr(self, '_cjk_boost', 5.0)
        return 1.0

    @staticmethod
    def _is_valid_char(ch: str) -> bool:
        """剔除无效/噪声字符：替换符、私用区、未定义码点、控制字符、CJK 扩展/增补区生僻字。"""
        if ch == '\ufffd':
            return False
        o = ord(ch)
        if o < 0x20 or 0x7f <= o < 0xa0:
            return False  # 控制字符 / DEL / C1
        if 0xe000 <= o <= 0xf8ff:
            return False  # 私用区
        if 0xf0000 <= o <= 0xfffff or 0x100000 <= o <= 0x10ffff:
            return False  # 增补私用区
        # 剔除 CJK 扩展区（U+3400 基本区之外）生僻字：扩展 A(U+3400-4DBF)/B+(U+20000+)
        # 这些字符在干净语料中极少出现，混入词表会导致生成偏向生僻乱码汉字。
        if 0x3400 <= o <= 0x4dbf:
            return False  # CJK 扩展 A
        # 覆盖 Ext B/C/D/E/F/G/H（U+20000 起；上界取 0x323af 覆盖至 Ext H 末），
        # 避免新版 unicodedata 收录后 Ext G/H 漏过滤污染词表。
        if 0x20000 <= o <= 0x323af:
            return False  # CJK 扩展 B/C/D/E/F/G/H 等增补汉字
        try:
            unicodedata.name(ch)
        except ValueError:
            return False  # 未定义码点（如 U+2EC9）
        return True

    def _bpe_pre_tokenize(self, text: str) -> List[str]:
        """BPE 专用预分词：CJK 字符保持连续（不逐字插空格），使中文相邻字对
        能被 BPE 合并为词组子词；非 CJK 仍按空格/标点切分。过滤无效字符。"""
        text = ' '.join(text.split()).lower()
        # 标点单独成 token（与训练统计一致）
        text = re.sub(r'([.!?,;:-])', r' \1 ', text)
        out = []
        for w in text.split():
            if w and all(self._is_valid_char(c) for c in w):
                out.append(w)
        return out

    # ---------- 编码/解码 ----------
    def _merge_word(self, word: str) -> List[str]:
        """把单个预分词单元按 merges 规则贪心合并为子词序列。"""
        # 初始为单字
        syms = list(word)
        for a, b in self.merges:
            new_syms = []
            i = 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                    new_syms.append(a + b)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            syms = new_syms
        return syms

    def tokenize(self, text: str) -> List[str]:
        out: List[str] = []
        for w in self._bpe_pre_tokenize(text):
            out.extend(self._merge_word(w))
        return out

    def _sym_to_id(self, sym: str) -> int:
        """符号查表；查不到则回退到 UTF-8 字节级 token，确保任何字符都能编码（OOV=0）。"""
        if sym in self.word2idx:
            return self.word2idx[sym]
        # fallback：拆成 UTF-8 字节，用 bytes:N token 表示
        try:
            bs = sym.encode('utf-8')
        except UnicodeEncodeError:
            bs = sym.encode('utf-8', errors='replace')
        ids = []
        for b in bs:
            tok = f'{self.BYTE_PREFIX}{b}'
            ids.append(self.word2idx.get(tok, self.unk_idx))
        return ids

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        tokens: List[int] = []
        if add_special_tokens:
            tokens.append(self.bos_idx)
        for sym in self.tokenize(text):
            r = self._sym_to_id(sym)
            if isinstance(r, list):
                tokens.extend(r)
            else:
                tokens.append(r)
        if add_special_tokens:
            tokens.append(self.eos_idx)
        return tokens

    def decode(self, token_ids: List[int], skip_special: bool = True) -> str:
        words: List[str] = []
        byte_buf: List[int] = []  # 收集连续的字节级 token，整段还原为字符
        prefix = self.BYTE_PREFIX

        def flush() -> None:
            if byte_buf:
                try:
                    words.append(bytes(byte_buf).decode('utf-8', errors='replace'))
                except Exception:
                    words.append(''.join(chr(b) for b in byte_buf))
                byte_buf.clear()

        for tid in token_ids:
            if skip_special and tid in {self.pad_idx, self.bos_idx, self.eos_idx, self.sep_idx}:
                continue
            w = self.idx2word.get(tid, self.idx2word.get(str(tid), '<?>'))
            if isinstance(w, str) and w.startswith(prefix):
                byte_buf.append(int(w[len(prefix):]))
            else:
                flush()
                words.append(w)
        flush()
        text = ''.join(words)  # BPE 子词直接拼接，无需空格
        text = text.replace('[SEP]', '').replace('[sep]', '')
        return text

    def __len__(self) -> int:
        return len(self.word2idx)

    def save(self, path: str) -> None:
        import json
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'word2idx': self.word2idx,
                'idx2word': {str(k): v for k, v in self.idx2word.items()},
                'merges': [list(m) for m in self.merges],
                'special_tokens': self.special_tokens,
                'bpe': True,
            }, f, ensure_ascii=False, indent=2)


class BPETokenizer(BaseTokenizer):
    """BPE（Byte-pair Encoding）子词分词器。

    继承 BaseTokenizer 的共享词表/编码基础设施，BPE 特有的训练、字节对合并、
    合并后 tokenize 逻辑直接复用基类实现（train / _merge_word / tokenize 定义在基类）。
    单独成类仅为语义清晰：字符级 CharTokenizer 不再"误继承"BPE 分词器。
    """


class CharTokenizer(BaseTokenizer):
    """字符级分词器（学习型分词的词表基座）。

    与 BPETokenizer 差异：不做 BPE 合并，词表 = 单字 + 256 byte token；
    相邻字符的"合并成词"完全交给模型侧的 CharMergeLayer 学习（受 LM loss
    监督），分词器本身只负责字符→索引的零 OOV 映射。导出标记 char:true。

    pretok（10-20，data.tokenizer_pretok，导出到 vocab.json，缺省 1 = 旧行为）：
      1 = 共用 BPE 预分词：转小写、丢空格、含非法字符的整个词（中文常是整段）丢弃；
      2 = 保留大小写与空格（连续空白折成一个空格，空格自成 token），只删非法字符本身，
          全角字母数字转半角（中文标点不动）；
      3 = 同 2，但词间空格只在前词末字符与后词首字符都是 ASCII 时保留（英文词间留，
          中文旁、中英交界的空格去掉；r53 语料空格 16.9 万个里中文旁 12.3 万、交界 3.3 万）。

    newline（10-20，data.newline_escape，导出到 vocab.json，缺省 False = 旧行为把换行当空白折掉）：
      True 时 '\\n' 强制进词表（排在单字前）并自成 token，各段照 pretok 处理，连续空行折成一个。
    """

    # 全角 ０-９ / Ａ-Ｚ / ａ-ｚ → 半角（pretok>=2）
    _FULLWIDTH_ALNUM = {c: c - 0xFEE0 for r in ((0xFF10, 0xFF1A), (0xFF21, 0xFF3B), (0xFF41, 0xFF5B))
                        for c in range(*r)}

    def __init__(self, vocab_size: int = 8000, special_tokens: Optional[List[str]] = None,
                 pretok: int = 1, newline: bool = False):
        super().__init__(vocab_size, special_tokens)
        self.pretok = int(pretok)
        self.newline = bool(newline)

    def _pre_tokenize(self, text: str) -> List[str]:
        if not (self.newline and '\n' in text):
            return self._pre_tokenize_line(text)
        out: List[str] = []
        for para in text.split('\n'):
            words = [w for w in self._pre_tokenize_line(para) if w]  # pretok≥2 空段返回 ['']
            if words:
                if out:
                    out.append('\n')
                out.extend(words)
        return out

    def _pre_tokenize_line(self, text: str) -> List[str]:
        if self.pretok < 2:
            return self._bpe_pre_tokenize(text)
        words = [w for w in (''.join(c for c in w if self._is_valid_char(c))
                             for w in text.translate(self._FULLWIDTH_ALNUM).split()) if w]
        if self.pretok == 2:
            return [' '.join(words)]
        parts = words[:1]
        for prev, w in zip(words, words[1:]):
            if prev[-1].isascii() and w[0].isascii():
                parts.append(' ')
            parts.append(w)
        return [''.join(parts)]

    def train(self, texts: List[str], min_freq: int = 1) -> None:
        # 1) 统计字符频次（CJK 逐字 + 非 CJK 按空格切分后的字符/词字符）
        counter: Counter = Counter()
        for text in texts:
            for w in self._pre_tokenize(text):
                for ch in w:
                    if self._is_valid_char(ch):
                        counter[ch] += 1
        # 2) 取最高频单字填满 symbol 额度（special + 256 byte 已占，其余给单字）
        if self.newline and '\n' not in self.word2idx:
            self.word2idx['\n'] = len(self.word2idx)
        letters = [w for w, c in counter.most_common() if c >= min_freq]
        for ch in letters:
            if ch not in self.word2idx:
                self.word2idx[ch] = len(self.word2idx)
            if len(self.word2idx) >= self.vocab_size:
                break
        self.idx2word = {i: w for w, i in self.word2idx.items()}

    def tokenize(self, text: str) -> List[str]:
        # 字符级：每个合法字符单独成 token（未知字符走 byte fallback 由 encode 处理）
        out = []
        for w in self._pre_tokenize(text):
            out.extend(list(w))
        return out

    def save(self, path: str) -> None:
        import json
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'word2idx': self.word2idx,
                'idx2word': {str(k): v for k, v in self.idx2word.items()},
                'merges': [],
                'special_tokens': self.special_tokens,
                'bpe': True,
                'char': True,
                'pretok': self.pretok,
                'newline': self.newline,
            }, f, ensure_ascii=False, indent=2)