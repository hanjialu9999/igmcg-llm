# -*- coding: utf-8 -*-
"""块摘要注意力旁路（Block-Summary Attention，架构候选 A，2026-11-30）。

动机：主干 attn_window=32 的软窗只让每个 token 看最近 ~32 个位置，上下文 256 里
87% 的历史只能通过 4 个控制器记忆槽间接获得；控制器开/关实测只差 0.0082 loss，
说明这条长程通道基本空转。这里给每层加一条**独立的粗粒度长程通道**：

- 按绝对位置每 B 个 token 分一块（默认 8），块内 hidden 取均值，经 K/V 投影成摘要；
- 当前 token 作为 query 只对"已经结束"的块做单头注意力（块结束位置 ≤ 当前位，严格因果）；
- 按块距离做线性衰减（近块优先），输出投影后加回层输出。

为什么是"旁路"而不是塞进 KV 列：现网 VRC 沿时间对 V 做递推编码，前插列会被当成序列
早期位置污染语义；塞列还要同时改 alibi_mem_offset / 软窗 / KV 裁剪 / present 剥离
四处。旁路与这些机制完全解耦。

参数：4 × dim × sum_dim（默认 4×256×64 ≈ 65K，约 +1%）；算力：每 token 多看
≤ ceil(T/B) 个 sum_dim 维摘要，+2% 量级。输出投影零初始化 → 起步恒等、不扰动原模型。

推理一致性：训练按绝对块边界算；增量解码用块内累加 buffer，块**结束后**才入缓存，
所以生成第 t 个 token 时可见的块与训练完全一致（块结束 ≤ t）。start_pos==0 时清空。
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9


class BlockSummaryAttention(nn.Module):
    def __init__(self, dim: int, block_size: int = 8, sum_dim: int = 64,
                 decay: float = 0.5, max_blocks: int = 128):
        super().__init__()
        if block_size < 2:
            raise ValueError("block_summary_size 须 ≥ 2")
        if sum_dim < 8:
            raise ValueError("block_summary_dim 须 ≥ 8")
        self.dim = int(dim)
        self.block_size = int(block_size)
        self.sum_dim = int(sum_dim)
        self.decay = float(decay)
        self.max_blocks = int(max_blocks)
        self.q = nn.Linear(dim, sum_dim, bias=False)
        self.k = nn.Linear(dim, sum_dim, bias=False)
        self.v = nn.Linear(dim, sum_dim, bias=False)
        self.out = nn.Linear(sum_dim, dim, bias=False)
        nn.init.zeros_(self.out.weight)  # 起步恒等：不扰动既有权重
        # 训练/全量路径的可见性掩码缓存（只依赖 T/n，不依赖数据）
        self._mask_cache = {}
        # 增量解码状态
        self._ck: Optional[torch.Tensor] = None   # (B, n, sum_dim) 已完成块的 K
        self._cv: Optional[torch.Tensor] = None
        self._tail_sum: Optional[torch.Tensor] = None  # (B, dim) 本块已累加部分
        self._tail_cnt: int = 0

    # ---------------- 全量路径（训练 / prefix） ----------------
    def _full(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        B, T, _ = x.shape
        n = T // self.block_size
        if n == 0:
            return torch.zeros(B, T, self.dim, device=x.device, dtype=x.dtype)
        core = x[:, :n * self.block_size].reshape(B, n, self.block_size, self.dim).mean(dim=2)
        k = self.k(core)  # (B,n,ds)
        v = self.v(core)
        q = self.q(x)     # (B,T,ds)
        scores = torch.matmul(q, k.transpose(1, 2)) / (self.sum_dim ** 0.5)  # (B,T,n)

        tpos = torch.arange(offset, offset + T, device=x.device).unsqueeze(1)  # (T,1)
        b_end = ((torch.arange(n, device=x.device) + 1) * self.block_size).unsqueeze(0)  # (1,n)
        visible = b_end <= tpos  # 块必须整体在查询之前结束（严格因果）
        dist = (tpos // self.block_size - torch.arange(n, device=x.device).unsqueeze(0)).clamp_min(0)
        scores = scores - self.decay * dist.to(scores.dtype)
        scores = scores.masked_fill(~visible.unsqueeze(0), NEG)
        attn = F.softmax(scores, dim=-1) * visible.to(scores.dtype).unsqueeze(0)
        return self.out(torch.matmul(attn, v))

    # ---------------- 增量路径 ----------------
    def _reset(self, B: int, device: torch.device, dtype: torch.dtype):
        self._ck = torch.zeros(B, 0, self.sum_dim, device=device, dtype=dtype)
        self._cv = torch.zeros(B, 0, self.sum_dim, device=device, dtype=dtype)
        self._tail_sum = torch.zeros(B, self.dim, device=device, dtype=dtype)
        self._tail_cnt = 0

    def _incremental(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        B, Tq, _ = x.shape
        if self._ck is None or self._ck.size(0) != B:
            self._reset(B, x.device, x.dtype)
        outs = []
        for i in range(Tq):
            pos = start_pos + i
            xi = x[:, i:i + 1]  # (B,1,D)
            n = self._ck.size(1)
            if n > 0:
                q = self.q(xi)  # (B,1,ds)
                scores = torch.matmul(q, self._ck.transpose(1, 2)) / (self.sum_dim ** 0.5)
                bdx = torch.arange(n, device=x.device)
                dist = (pos // self.block_size - bdx).clamp_min(0).to(scores.dtype)
                attn = F.softmax(scores - self.decay * dist.view(1, 1, n), dim=-1)
                outs.append(self.out(torch.matmul(attn, self._cv)))
            else:
                outs.append(torch.zeros(B, 1, self.dim, device=x.device, dtype=x.dtype))
            # 累计本块；块满后入缓存（保证当前 token 看不到自己所在块的摘要）
            self._tail_sum = self._tail_sum + xi[:, 0]
            self._tail_cnt += 1
            if self._tail_cnt == self.block_size:
                mean = (self._tail_sum / self.block_size).unsqueeze(1)  # (B,1,D)
                self._ck = torch.cat([self._ck, self.k(mean)], dim=1)
                self._cv = torch.cat([self._cv, self.v(mean)], dim=1)
                self._tail_sum = torch.zeros(B, self.dim, device=x.device, dtype=x.dtype)
                self._tail_cnt = 0
        return torch.cat(outs, dim=1)

    def forward(self, x: torch.Tensor, start_pos: int = 0, use_cache: bool = False) -> torch.Tensor:
        if not use_cache:
            return self._full(x, offset=start_pos)
        if start_pos == 0:
            # 一次喂整段 prompt：向量化算完，再把已结束块播种进缓存、尾块放进累加器
            B, T, _ = x.shape
            out = self._full(x, offset=0)
            self._reset(B, x.device, x.dtype)
            n = T // self.block_size
            if n > 0:
                core = x[:, :n * self.block_size].reshape(B, n, self.block_size, self.dim).mean(dim=2)
                self._ck = self.k(core)
                self._cv = self.v(core)
            self._tail_sum = x[:, n * self.block_size:].sum(dim=1)
            self._tail_cnt = T - n * self.block_size
            return out
        return self._incremental(x, start_pos)
