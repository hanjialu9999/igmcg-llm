from __future__ import annotations

import torch
import torch.nn as nn
import math
import warnings
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.nn.functional import scaled_dot_product_attention
from typing import Optional, List, Tuple, Any, Dict, Callable
from collections import Counter

from models.constants import MASK_FILL_VALUE, ROPE_BASE, BOS_IDX, PAD_IDX


from models.norms import RMSNorm, GPASNorm
from models.rope import RotaryEmbedding
from models.memory import MemoryBank
from models.mixers import (SlidingWindowCausalSelfAttention, LinearAttention,
                           AxialLinearAttention, DifferentialAttention, MambaSSM,
                           MambaSSMWithCAST, SwiGLU, apply_qk_norm_and_temp,
                           GatedDeltaNet)
from models.moe import MoELayer
from models.sampling import (apply_repetition_penalty, sample_next_token,
                             _decode_one_step)
from models.layers import CharMergeLayer
from models.state import BlockState
from models.gates import (GateConfig, apply_direct, apply_sigmoid_scalar,
                          apply_linear_gate, convex_combine_scalar,
                          convex_combine_linear, apply_correction)
from models.controller import ControllerModel, ControllerOutput
from models.hard_gate import check_force, hard_gate, softplus_safe

# 向后兼容：保留原模块级符号的外部可见性（其它模块仍从 models.transformer 导入）
__all__ = [
    "RMSNorm", "RotaryEmbedding", "MemoryBank",
    "SlidingWindowCausalSelfAttention", "LinearAttention", "MambaSSM", "SwiGLU",
    "apply_qk_norm_and_temp", "apply_repetition_penalty", "sample_next_token",
    "_decode_one_step", "CharMergeLayer", "BlockState",
    "TransformerBlock", "_parse_layer_plan", "TransformerModel",
    "GatedDeltaNet", "MoELayer", "ControllerModel", "ControllerOutput",
]


def _cat_mem(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """沿槽维拼两段记忆 K 或 V。一段逐位置 (B,T,M,D)（H2 causal_memory）、一段共享 (B,M,D) 时，
    共享段沿 T 广播成逐位置再拼；两段同为共享时与原 cat(dim=1) 相同。"""
    if a.dim() != b.dim():
        T = (a if a.dim() == 4 else b).size(1)
        a, b = (t if t.dim() == 4 else t.unsqueeze(1).expand(-1, T, -1, -1) for t in (a, b))
    return torch.cat([a, b], dim=-2)


def _dml_nan_to_num(x: torch.Tensor, nan: float = 0.0, posinf: float = 0.0,
                    neginf: float = 0.0) -> torch.Tensor:
    """与 torch.nan_to_num 逐位等价，但用 DML 原生算子（aten::nan_to_num.out 在 DML 回退 CPU）。"""
    pos = torch.isinf(x) & (x > 0)
    neg = torch.isinf(x) & (x < 0)
    return torch.where(torch.isnan(x), x.new_full(x.shape, nan),
                       torch.where(pos, x.new_full(x.shape, posinf),
                                   torch.where(neg, x.new_full(x.shape, neginf), x)))


class TransformerBlock(nn.Module):
    """可配置混合块：attn / ssm / hybrid(attn+ssm 并行)。Pre-LN。"""
    def __init__(self, dim: int, num_heads: int, hidden_dim: int, block_type: str = 'attn',
                 dropout: float = 0.0, max_seq_length: int = 64,
                 ssm_kwargs: Optional[Dict[str, Any]] = None, attn_kwargs: Optional[Dict[str, Any]] = None,
                 gate_cfg: Optional[GateConfig] = None,
                 gradient_checkpointing: bool = True, mixer: str = 'attn',
                 shared_qkv: Optional[nn.Linear] = None,
                 shared_proj: Optional[nn.Linear] = None,
                 shared_ffn: Optional[SwiGLU] = None,
                 shared_lns: Optional[Tuple[RMSNorm, RMSNorm]] = None,
                 ssm_as_memory: bool = False,
                 zero_centered_norm: bool = False,
                 fuse_swiglu: bool = False,
                 gpas: bool = False,
                 gpas_alpha_init: float = 0.5,
                 # R36-6: MoE FFN——本层启用时 self.ffn 替换为 MoELayer（路由多专家）
                 moe: bool = False,
                 moe_num_experts: int = 8,
                 moe_top_k: int = 2,
                 moe_router_noise: float = 0.0):
        super().__init__()
        self.block_type = block_type
        self.drop = nn.Dropout(dropout)
        ssm_kwargs = ssm_kwargs or {}
        attn_kwargs = attn_kwargs or {}
        # 第十六轮：门控配置统一收口为 GateConfig（替代 6 个散落 bool 参数）
        gate_cfg = gate_cfg or GateConfig()
        self.residual_gate_enabled = gate_cfg.residual_gate
        self.hybrid_gate_enabled = gate_cfg.hybrid_gate
        self.highway_gate_enabled = gate_cfg.highway_gate and gate_cfg.residual_gate
        self.linear_correction_enabled = gate_cfg.linear_correction
        self.skip_enabled = gate_cfg.skip
        # 运行时增强开关（按开关粒度，用于"交替/分段增强"训练）：默认全开
        self._rt: Dict[str, bool] = {"residual_gate": True, "hybrid_gate": True,
                                     "highway_gate": True, "layer_film": True}
        self.gradient_checkpointing = gradient_checkpointing
        if self.linear_correction_enabled and mixer == 'attn_linear':
            # init -1.0（sigmoid≈0.27）使初始修正行为接近原凸组合默认（mixer_gate init 1.0
            # → sigmoid≈0.73 → 0.73h+0.27lh），开启时平滑过渡，训练中自决修正强度。
            self.correction_gate = nn.Parameter(torch.tensor(-1.0))
        # 第十一轮：SSM 输出作隐式记忆——hybrid 块中先算 SSM，把 ssm_h 投影为
        # 单个"SSM 摘要"记忆槽注入注意力 mem_kv，让注意力能查到 SSM 的序列理解。
        # 仅 hybrid 块生效；head_dim 与 MemoryBank 一致（dim // num_heads）。
        self.ssm_as_memory_enabled = ssm_as_memory and block_type == 'hybrid'
        if self.ssm_as_memory_enabled:
            _head_dim = dim // num_heads
            self.ssm_kv_proj = nn.Linear(dim, 2 * _head_dim, bias=False)
        # Both attn and ssm blocks need a pre-norm layer
        if shared_lns is not None:
            self.ln1, self.ln2 = shared_lns
        else:
            self.ln1 = RMSNorm(dim, zero_centered=zero_centered_norm)
        if block_type in ('attn', 'hybrid'):
            # 阶段7 token mixer 选择：attn(默认) / linear(纯线性注意力) /
            # linear2d(2D 轴向线性注意力, O(T·√T)) /
            # attn_linear(attn+线性注意力 两路并行，可学 mixer_gate 自选择比例)。
            # hybrid_linear2d(hybrid块用 linear2d 做 token mixer + SSM 并行，全链路 O(T·√T))。
            # 旧配置字符串 'hybrid' 等价于 'attn_linear'（向后兼容）。
            if mixer == 'hybrid':
                mixer = 'attn_linear'
            self.mixer = mixer
            if mixer == 'hybrid_linear2d':
                # hybrid 块 token mixer 用 linear2d（替代标准 attn），与 SSM 并行
                self.attn, self.linear_attn, self.mixer_gate = self._build_attn_mixer(
                    'linear2d', dim, num_heads, max_seq_length, attn_kwargs,
                    shared_qkv=shared_qkv, shared_proj=shared_proj)
            else:
                self.attn, self.linear_attn, self.mixer_gate = self._build_attn_mixer(
                    mixer, dim, num_heads, max_seq_length, attn_kwargs,
                    shared_qkv=shared_qkv, shared_proj=shared_proj)
        if block_type in ('ssm', 'hybrid'):
            # R37: ssm_kwargs 由 TransformerModel 构造一次共享给所有块，pop 会变异共享
            # dict 致后续块 ssm_type 静默回落 'standard'（cast 只对第 0 块生效的 bug）。
            ssm_kwargs = dict(ssm_kwargs or {})
            _ssm_type = ssm_kwargs.pop('ssm_type', 'standard')
            if _ssm_type == 'cast':
                self.ssm = MambaSSMWithCAST(dim, **ssm_kwargs)
            else:
                self.ssm = MambaSSM(dim, **ssm_kwargs)
        self.ln2 = shared_lns[1] if shared_lns is not None else RMSNorm(dim, zero_centered=zero_centered_norm)
        # 第二十三轮：GPAS 梯度保留激活缩放——在 LN 输出后、子层前用可学标量 α 缩放激活，
        # 缓解 Pre-LN 跨层方差增长（深层残差通路淹没子层贡献）。init α=0.5（中等缩放）。
        # 默认关（gpas=False），config 显式开启。灵感：arXiv:2506.22049。
        self.gpas_enabled = gpas
        if gpas:
            self.gpas1 = GPASNorm(gpas_alpha_init)
            self.gpas2 = GPASNorm(gpas_alpha_init)
        # R36-6: MoE FFN——本层启用 MoE 时 self.ffn 替换为 MoELayer（top-k 路由多专家）。
        # MoE 与 shared_ffn 互斥（共享会破坏负载均衡语义，TransformerModel 层级已校验），
        # 双重保险：moe=True 且 shared_ffn 非空时报错。
        if moe:
            if shared_ffn is not None:
                raise ValueError("moe=True 与 share_ffn 不兼容（共享 FFN 破坏 MoE 负载均衡语义）")
            self.ffn = MoELayer(dim, hidden_dim, num_experts=moe_num_experts,
                                top_k=moe_top_k, fuse_swiglu=fuse_swiglu,
                                router_noise=moe_router_noise)
        else:
            self.ffn = shared_ffn if shared_ffn is not None else SwiGLU(dim, hidden_dim, fuse_swiglu=fuse_swiglu)
        # ②/⑥ 每层可学习残差门控：x = x + gate * f(x)（init 1.0，默认行为不变）
        # 第十三轮：highway_gate 与静态 residual_gate 互斥——highway_gate=True 时不创建
        # sub1_gate/ffn_gate（避免 dead params：highway 路径从不读取静态门）。
        if self.residual_gate_enabled and not self.highway_gate_enabled:
            # hybrid 块的第一子层用 hybrid_attn_gate/hybrid_ssm_gate，sub1_gate 无用，跳过分配
            if block_type != 'hybrid':
                self.sub1_gate = nn.Parameter(torch.ones(1))   # 第一子层残差（attn 或 ssm）
            self.ffn_gate = nn.Parameter(torch.ones(1))    # FFN 子层残差
        # 第十三轮：动态残差门控（highway_gate）——input-dependent gate 替代静态标量
        # residual_gate。gate = sigmoid(W·x + b)，x_out = x + gate·f(x)。
        # init: W=0, b=3.0 → sigmoid(3)≈0.95 → x + 0.95·f(x) ≈ 原 residual_gate=1.0 行为，
        # 平滑过渡；训练中模型逐 token 自决残差强度（不确定时 gate↓ 保留输入，有把握时 gate↑ 强变换）。
        # R32 合并：非 hybrid 块合并 sub1_highway + ffn_highway 为 highway_gates（同 x 输入单 GEMM），
        # 省 1 次 GEMM 启动税 ~50μs/调用（与 R31 alpha_beta_proj / R32-1 qkv12 同模式）。
        # hybrid 块只有 ffn_highway（第一子层用 hybrid_attn_gate/hybrid_ssm_gate），保持原结构。
        if self.highway_gate_enabled:
            if block_type != 'hybrid':
                # 合并：highway_gates 输出 2 维（gate1, gate2），chunk 拆分
                self.highway_gates = nn.Linear(dim, 2)
            else:
                self.ffn_highway = nn.Linear(dim, 1)
        # ⭐A 混合块内 attn/ssm 两路可学习门控（init 1.0）
        if self.hybrid_gate_enabled and block_type == 'hybrid':
            self.hybrid_attn_gate = nn.Parameter(torch.ones(1))
            self.hybrid_ssm_gate = nn.Parameter(torch.ones(1))
        # 阶段8.4：单动态门控 g_t（默认关，向后兼容）。用 g_t=sigmoid(W_g·ln1(x)) 逐位置混合
        # attn 与 ssm（g_t·attn_h + (1-g_t)·ssm_h），替代原两独立标量门控相加（双残差、非真融合）。
        # 单门控是凸组合、逐位置动态、参数更少，架构更干净（见 §8 推进顺序 #4）。
        self.hybrid_single_gate = gate_cfg.hybrid_single_gate and block_type == 'hybrid'
        if self.hybrid_single_gate:
            self.hybrid_mix = nn.Linear(dim, 1)
        # 阶段6：可学习跳过层（skip gate）——sigmoid 门控，模型自决本层是否跳过。
        # skip≈1 走残差（等效跳过该块计算），推理时可按阈值静态剪枝省算力。
        if self.skip_enabled:
            self.skip_gate = nn.Parameter(torch.ones(1))  # init 1.0 = 不跳过（默认保留全部层）
        self._skip_active = True

    @staticmethod
    def _build_attn_mixer(mixer: str, dim: int, num_heads: int, max_seq_length: int,
                           attn_kwargs: Dict[str, Any],
                           shared_qkv: Optional[nn.Linear] = None,
                           shared_proj: Optional[nn.Linear] = None
                           ) -> Tuple[nn.Module, Optional[nn.Module], Optional[nn.Parameter]]:
        """构造 attn 系 token mixer（A 项归一点，消除 attn/hybrid 块中的重复构建逻辑）。

        shared_qkv/shared_proj：层间共享投影（share_attn_proj=True 时由 TransformerModel
        创建并传入，各层复用同一组 QKV/Output 投影参数，减少 ~40% 参数量）。

        Returns:
            attn: 主注意力模块（SlidingWindowCausalSelfAttention 或 LinearAttention）
            linear_attn: 并行线性注意力分支（仅 mixer='attn_linear' 时非 None）
            mixer_gate: attn/linear 两路混合门控（仅 mixer='attn_linear' 时非 None）
        """
        if mixer == 'linear':
            attn = LinearAttention(dim, num_heads, max_seq_length=max_seq_length,
                                   qk_norm=attn_kwargs.get('qk_norm', True),
                                   attn_temp=attn_kwargs.get('attn_temp', True),
                                   feature=attn_kwargs.get('linear_attn_feature', 'relu'),
                                   rope_dim_fraction=attn_kwargs.get('rope_dim_fraction', 1.0),
                                   shared_qkv=shared_qkv, shared_proj=shared_proj,
                                   dim_wise_rope=attn_kwargs.get('dim_wise_rope', False))
            return attn, None, None
        if mixer == 'gated_delta':
            # 第十五轮：Gated DeltaNet——delta rule + α/β 门控，长程检索更精确
            # 第十九轮：KDA 逐通道衰减（channel_wise=True 时 α/β 从标量升级为 per-channel 向量）
            # 第二十一轮：RWKV-7 广义 Delta Rule（rwkv7=True 时新增 rank-1 状态扰动项）
            attn = GatedDeltaNet(dim, num_heads, max_seq_length=max_seq_length,
                                 qk_norm=attn_kwargs.get('qk_norm', True),
                                 attn_temp=attn_kwargs.get('attn_temp', True),
                                 feature=attn_kwargs.get('linear_attn_feature', 'relu'),
                                 rope_dim_fraction=attn_kwargs.get('rope_dim_fraction', 1.0),
                                 alpha_init=attn_kwargs.get('delta_alpha_init', -2.0),
                                 beta_init=attn_kwargs.get('delta_beta_init', 2.0),
                                 shared_qkv=shared_qkv, shared_proj=shared_proj,
                                 channel_wise=attn_kwargs.get('gated_delta_channel_wise', False),
                                 yarn_scale=attn_kwargs.get('yarn_scale', 1.0),
                                 yarn_beta=attn_kwargs.get('yarn_beta', 0.1),
                                 yarn_orig_max_seq_length=attn_kwargs.get('yarn_orig_max_seq_length', 0),
                                 dim_wise_rope=attn_kwargs.get('dim_wise_rope', False),
                                 rwkv7=attn_kwargs.get('rwkv7', False),
                                 chunk_scan=attn_kwargs.get('gated_delta_chunk_scan', False),
                                 chunk_size=attn_kwargs.get('gated_delta_chunk_size', 16))
            return attn, None, None
        if mixer == 'linear2d':
            # 2D 轴向线性注意力：O(T·√T)，适合序列长度为完全平方数或接近的场景
            attn = AxialLinearAttention(dim, num_heads, max_seq_length=max_seq_length,
                                        qk_norm=attn_kwargs.get('qk_norm', True),
                                        attn_temp=attn_kwargs.get('attn_temp', True),
                                        feature=attn_kwargs.get('linear_attn_feature', 'relu'),
                                        shared_qkv=shared_qkv, shared_proj=shared_proj)
            return attn, None, None
        if mixer == 'diff':
            # 差分注意力：两组注意力差值消除噪声，增强关键特征
            attn = DifferentialAttention(dim, num_heads, max_seq_length=max_seq_length,
                                         qk_norm=attn_kwargs.get('qk_norm', True),
                                         attn_temp=attn_kwargs.get('attn_temp', True),
                                         shared_qkv=shared_qkv, shared_proj=shared_proj)
            return attn, None, None
        if mixer == 'attn_linear':
            attn_only = {k: v for k, v in attn_kwargs.items()
                         if k not in ('linear_attn_feature', 'linear_attn_head_dim',
                                      'delta_alpha_init', 'delta_beta_init',
                                      'gated_delta_channel_wise', 'rwkv7',
                                      'gated_delta_chunk_scan', 'gated_delta_chunk_size')}
            attn = SlidingWindowCausalSelfAttention(dim, num_heads, max_seq_length=max_seq_length,
                                                     shared_qkv=shared_qkv, shared_proj=shared_proj,
                                                     **attn_only)
            linear_attn = LinearAttention(dim, num_heads, max_seq_length=max_seq_length,
                                          qk_norm=attn_kwargs.get('qk_norm', True),
                                          attn_temp=attn_kwargs.get('attn_temp', True),
                                          feature=attn_kwargs.get('linear_attn_feature', 'relu'),
                                          head_dim=attn_kwargs.get('linear_attn_head_dim', None),
                                          rope_learnable=attn_kwargs.get('rope_learnable', False),
                                          rope_dim_fraction=attn_kwargs.get('rope_dim_fraction', 1.0),
                                          shared_qkv=shared_qkv, shared_proj=shared_proj,
                                          dim_wise_rope=attn_kwargs.get('dim_wise_rope', False))
            mixer_gate = nn.Parameter(torch.ones(1))
            return attn, linear_attn, mixer_gate
        # 默认：标准滑动窗口因果注意力
        attn_only = {k: v for k, v in attn_kwargs.items()
                     if k not in ('linear_attn_feature', 'linear_attn_head_dim',
                                  'delta_alpha_init', 'delta_beta_init',
                                  'gated_delta_channel_wise', 'rwkv7',
                                      'gated_delta_chunk_scan', 'gated_delta_chunk_size')}
        attn = SlidingWindowCausalSelfAttention(dim, num_heads, max_seq_length=max_seq_length,
                                                 shared_qkv=shared_qkv, shared_proj=shared_proj,
                                                 **attn_only)
        return attn, None, None

    def _run_attn_mixer(self, xn: torch.Tensor, attn_past_kv, use_cache: bool, start_pos: int,
                         mem_kv, ckpt: bool) -> Tuple[torch.Tensor, Any]:
        """统一运行 attn 系 token mixer（A 项归一点），返回 (h, present)。

        attn 块与 hybrid 块内部的 attn 部分共用此入口，消除各自重复的
        project_and_norm/attend/linear_attn 混合逻辑。present 在 mixer='attn_linear'
        时已是 (k, v, linear_S, z) 四元组，供块级 (attn_kv, ssm_state, ssm_conv_state) 包裹。
        """
        if ckpt and hasattr(self.attn, 'attend'):
            # SlidingWindowCausalSelfAttention：拆分 project_and_norm / attend 以缩小检查点重算区
            # 第十七轮 MLA：project_and_norm 返回 (q, k, v, c_kv) 四元组，c_kv 传给 attend
            q, k, v, c_kv = self.attn.project_and_norm(xn, start_pos)
            h, present = checkpoint(self.attn.attend, q, k, v, attn_past_kv, use_cache, start_pos, mem_kv, c_kv, use_reentrant=False)
            # 第十八轮：Gated Attention——门源从 out 升级为 query（NeurIPS 2025）。
            # ckpt 路径绕过 forward，须在此补应用，否则 output_gate 参数无梯度。
            if getattr(self.attn, 'output_gate_enabled', False):
                _B, _, _T, _ = q.shape
                _q_flat = q.transpose(1, 2).reshape(_B, _T, -1)
                h = h * torch.sigmoid(self.attn.output_gate(_q_flat))
        else:
            # LinearAttention 等无 attend 接口的 mixer：直接对整层前向做检查点
            if ckpt:
                h, present = checkpoint(self.attn, xn, attn_past_kv, use_cache, start_pos, mem_kv, use_reentrant=False)
            else:
                h, present = self.attn(xn, attn_past_kv, use_cache, start_pos, memory_kv=mem_kv)
        # 2026-11-30 候选 A：块摘要注意力旁路。必须放在这里而不是 mixer.forward：
        # ckpt 路径拆成 project_and_norm + attend，绕过 forward，放 forward 会在训练时静默失效。
        if getattr(self.attn, 'block_summary_enabled', False):
            h = h + self.attn.block_summary(xn, start_pos=start_pos, use_cache=use_cache)
        if self.linear_attn is not None:
            # 阶段7：混合 mixer（attn + 线性注意力并行）
            lh, lpresent = self.linear_attn(xn, attn_past_kv, use_cache, start_pos, memory_kv=mem_kv)
            if self.linear_correction_enabled:
                # 第十一轮：线性注意力修正模式——主注意力 h 为基础，线性注意力 lh 提供
                # "修正项"（lh - h 是线性注意力捕捉到、主注意力遗漏的部分）。correction_gate
                # init 0（sigmoid≈0.5 但 gate=0 时 h 不变，向后兼容）；训练中自决修正强度。
                # 相比原凸组合（mg·h+(1-mg)·lh），修正模式保留主注意力的主体地位，线性注意力
                # 仅补充差异，避免线性注意力噪声主导。
                h = apply_correction(self.correction_gate, h, lh)
            else:
                # 原凸组合：mixer_gate 自选择 attn/linear 比例
                h = convex_combine_scalar(self.mixer_gate, h, lh)
            if use_cache and lpresent is not None:
                # 两路 KV 缓存合并：把线性注意力状态 S 和分母累积 z 塞进 attn_kv 元组
                # (k, v, linear_S, z_final)。block forward 会自行包装为
                # (attn_kv, ssm_state, ssm_conv_state) 三元组，此处只返回 attn_kv 部分。
                present = (present[0], present[1], lpresent[2], lpresent[3] if len(lpresent) > 3 else None)
        return h, present

    def _run_ssm(self, xn: torch.Tensor, ssm_past_state, ssm_past_conv_state,
                 use_cache: bool, ckpt: bool):
        """统一运行 SSM（ckpt/non-ckpt 分支归一点），返回 (h, state, conv_state)。

        消除 ssm 块 / hybrid+ssm_as_memory / hybrid 并行三处重复的 if-ckpt 分支。
        """
        if ckpt:
            return checkpoint(self.ssm, xn, ssm_past_state, ssm_past_conv_state,
                              use_cache, use_reentrant=False)
        return self.ssm(xn, past_state=ssm_past_state,
                        past_conv_state=ssm_past_conv_state, use_cache=use_cache)

    def forward(self, x: torch.Tensor, past_kv: Optional[Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor], Optional[torch.Tensor]]] = None, use_cache: bool = False, start_pos: int = 0, ssm_past_state: Optional[torch.Tensor] = None, ssm_past_conv_state: Optional[torch.Tensor] = None,
                memory: Optional['MemoryBank'] = None,
                controller_mem_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Optional[Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor], Optional[torch.Tensor]]]]:
        present: Optional[Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor], Optional[torch.Tensor]]] = None
        ssm_present_state: Optional[torch.Tensor] = None
        ssm_present_conv_state: Optional[torch.Tensor] = None
        # Extract attention KV from past_kv tuple (attn_kv, ssm_state, ssm_conv_state)
        attn_past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if past_kv is not None:
            attn_past_kv = past_kv[0]
        mem_kv = memory.get_kv() if memory is not None else None
        # R42: 合并 Controller 压缩记忆 mem_kv（只读，无 write）到 MemoryBank 的 mem_kv
        # 拼到末尾（记忆段在前 + Controller 段在后），attention 一次检索两源。
        # controller_mem_kv = (mk, mv) 各 (B, M_ctrl, head_dim)；meta 沿用 MemoryBank 的。
        if controller_mem_kv is not None:
            mk_c, mv_c = controller_mem_kv[0], controller_mem_kv[1]
            # R59 门控：可选第 3 项 = 记忆列 logits 偏置 log g (B,T,1)（模型构造时已禁止与 MemoryBank 同用）
            lg_c = controller_mem_kv[2] if len(controller_mem_kv) > 2 else None
            if mem_kv is not None:
                mk, mv, meta = mem_kv
                # DML 约束：cat 空 tensor dim=0 报错；此处 mk/mv 非空（MemoryBank 有槽），安全
                mem_kv = (_cat_mem(mk, mk_c), _cat_mem(mv, mv_c), meta)
            else:
                mem_kv = (mk_c, mv_c, None if lg_c is None else {'mem_logit_bias': lg_c})
        ckpt = self.training and self.gradient_checkpointing
        # 第十三轮：动态残差门控 highway_gate 优先于静态 residual_gate
        # highway_gate: gate = sigmoid(W·x + b)，逐 token 动态（init b=3 → sigmoid≈0.95）
        # residual_gate: 静态标量 gate（init 1.0），整个层共享
        # SEL 交替训练：_rt["highway_gate"]=False 时回退到静态 residual_gate 行为
        # R32 合并：非 hybrid 块用 highway_gates 单 GEMM（2 维输出 chunk 拆分），hybrid 块保持 ffn_highway
        if self.highway_gate_enabled and self._rt.get("highway_gate", True):
            if self.block_type != 'hybrid' and hasattr(self, 'highway_gates'):
                # 合并路径（R32）：单 GEMM 输出 2 维，chunk 拆分
                # 数学等价：cat([sub1_highway(x), ffn_highway(x)], dim=-1) == highway_gates(x)
                # R35 优化：sigmoid 逐元素，先 sigmoid 整体再切片 == 先切片再 sigmoid，
                # 省 1 次 sigmoid 算子（DML ~50μs dispatch tax）
                gates = torch.sigmoid(self.highway_gates(x))  # (B, T, 2)
                gate1 = gates[..., 0:1]  # (B, T, 1)
                gate2 = gates[..., 1:2]  # (B, T, 1)
            else:
                # hybrid 块只有 ffn_highway（第一子层用 hybrid_attn_gate/hybrid_ssm_gate）
                gate1 = None
                gate2 = torch.sigmoid(self.ffn_highway(x))  # (B,T,1)
        else:
            gate1 = (getattr(self, 'sub1_gate', None) if (self.residual_gate_enabled and self._rt["residual_gate"]) else None)
            gate2 = (getattr(self, 'ffn_gate', None) if (self.residual_gate_enabled and self._rt["residual_gate"]) else None)
        # 阶段6：跳过层门控（skip_gate 经 sigmoid 映射到 (0,1)；_skip_active=False 时跳过失效恒为 1）
        sk = torch.sigmoid(self.skip_gate) if (self.skip_enabled and getattr(self, '_skip_active', True)) else None

        if self.block_type == 'attn':
            # 阶段7 token mixer（attn / linear / attn_linear），统一经 _run_attn_mixer 运行，
            # 两者共享同一 ln1(x) 避免重复 RMSNorm。
            xn = self.ln1(x)
            if self.gpas_enabled: xn = self.gpas1(xn)
            h, present = self._run_attn_mixer(xn, attn_past_kv, use_cache, start_pos, mem_kv, ckpt)
            h_eff = apply_direct(sk, h)
            x = x + self.drop(apply_direct(gate1, h_eff))
        elif self.block_type == 'ssm':
            xn = self.ln1(x)
            if self.gpas_enabled: xn = self.gpas1(xn)
            h, ssm_present_state, ssm_present_conv_state = self._run_ssm(
                xn, ssm_past_state, ssm_past_conv_state, use_cache, ckpt)
            h_eff = apply_direct(sk, h)
            x = x + self.drop(apply_direct(gate1, h_eff))
        elif self.block_type == 'hybrid':
            xn = self.ln1(x)
            if self.gpas_enabled: xn = self.gpas1(xn)
            if self.ssm_as_memory_enabled:
                # 第十一轮：SSM 作隐式记忆——先算 SSM，把 ssm_h mean-pool 投影为
                # 单个记忆槽注入 mem_kv，让注意力能"查到"SSM 的序列理解。
                ssm_h, ssm_present_state, ssm_present_conv_state = self._run_ssm(
                    xn, ssm_past_state, ssm_past_conv_state, use_cache, ckpt)
                # ssm_h: (B,T,D) → mean-pool (B,1,D) → 投影 (B,1,head_dim)
                ssm_pool = ssm_h.mean(dim=1, keepdim=True)
                ssm_kv = self.ssm_kv_proj(ssm_pool)  # (B,1,2*head_dim)
                ssm_k, ssm_v = ssm_kv.chunk(2, dim=-1)  # 各 (B,1,head_dim)
                # 合并到 mem_kv（无 MemoryBank 时直接创建）
                if mem_kv is not None:
                    mk, mv, meta = mem_kv
                    mem_kv = (_cat_mem(mk, ssm_k), _cat_mem(mv, ssm_v), meta)
                else:
                    mem_kv = (ssm_k, ssm_v, None)
                h, attn_present = self._run_attn_mixer(xn, attn_past_kv, use_cache, start_pos, mem_kv, ckpt)
            else:
                # 原始并行：attn 与 ssm 同时算（不互相依赖）
                h, attn_present = self._run_attn_mixer(xn, attn_past_kv, use_cache, start_pos, mem_kv, ckpt)
                ssm_h, ssm_present_state, ssm_present_conv_state = self._run_ssm(
                    xn, ssm_past_state, ssm_past_conv_state, use_cache, ckpt)
            h_eff = apply_direct(sk, h)
            ssm_eff = apply_direct(sk, ssm_h)
            if self.hybrid_single_gate and self._rt.get("hybrid_gate", True):
                # 阶段8.4：单动态门控 —— g_t 逐位置混合 attn/ssm 两路（凸组合）。
                # g_t=sigmoid(W_g·ln1(x)) ∈(0,1)，out = g_t·attn_h + (1-g_t)·ssm_h。
                mixed = convex_combine_linear(self.hybrid_mix, xn, h_eff, ssm_eff)
                x = x + self.drop(mixed)
            elif self.hybrid_gate_enabled and self._rt["hybrid_gate"]:
                # ⭐A 混合块：attn 与 ssm 两路各自可学习门控，让模型自决每层偏重
                x = x + self.drop(apply_direct(self.hybrid_attn_gate, h_eff)) \
                      + self.drop(apply_direct(self.hybrid_ssm_gate, ssm_eff))
            else:
                x = x + self.drop(h_eff) + self.drop(ssm_eff)
            # present 在块外统一组装（L391-401），此处无需提前设置
        # 块输出后写入可学习压缩记忆（记忆存压缩表示，由 LM loss 监督）
        if memory is not None:
            memory.write(x)
        # FFN 子层：重算力部分（SwiGLU）放入检查点，轻量 ln2 与门控在区外
        xn2 = self.ln2(x)
        if self.gpas_enabled: xn2 = self.gpas2(xn2)
        if ckpt:
            f = checkpoint(self.ffn, xn2, use_reentrant=False)
        else:
            f = self.ffn(xn2)
        x = x + self.drop(apply_direct(gate2, f))
        # Combine attn KV cache and SSM state
        if use_cache:
            if self.block_type == 'attn':
                # present 来自 _run_attn_mixer：(k,v) 二元组或 (k,v,linear_S,z) 四元组
                # 统一包装为块级 (attn_kv, ssm_state, ssm_conv_state) 三元组
                present = (present, None, None)
            elif self.block_type == 'ssm':
                present = (None, ssm_present_state, ssm_present_conv_state)
            elif self.block_type == 'hybrid':
                present = (attn_present, ssm_present_state, ssm_present_conv_state)
        return x, present

    def set_enhancements_active(self, spec):
        """运行时开关（按开关粒度）：`spec=True/False` 全开/全关；`spec=dict` 按键更新。
        用于“交替/分段增强”训练，关闭时跳过对应残差门控/混合门控（恒等）。"""
        if isinstance(spec, bool):
            on = spec
            self._rt = {"residual_gate": on, "hybrid_gate": on,
                        "highway_gate": on, "layer_film": on}
        elif isinstance(spec, dict):
            for k, v in spec.items():
                if k in self._rt:
                    self._rt[k] = bool(v)
        else:
            raise TypeError(f"set_enhancements_active 期望 bool 或 dict，收到 {type(spec)}")
        if hasattr(self, 'attn'):
            self.attn.set_enhancements_active(spec)

    def set_skip_active(self, active: bool = True):
        """运行时开关跳过层门控（推理剪枝时关闭则所有层恒保留）。"""
        self._skip_active = bool(active)

    @staticmethod
    def convert_legacy_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """将旧格式 state_dict（sub1_highway + ffn_highway 分离）转换为新格式（highway_gates 合并）。

        供 R32+ 模型加载旧 checkpoint（含 sub1_highway.weight/bias 和 ffn_highway.weight/bias）
        时使用：
            highway_gates.weight = cat([sub1_highway.weight, ffn_highway.weight], dim=0)
            highway_gates.bias   = cat([sub1_highway.bias,   ffn_highway.bias],   dim=0)
        与 R31 GatedDeltaNet.convert_legacy_state_dict / R32-1 DifferentialAttention.convert_legacy_state_dict 同模式。
        hybrid 块的 ffn_highway 保持原结构不转换（仅非 hybrid 块的 sub1_highway+ffn_highway 合并）。
        """
        new_sd: Dict[str, torch.Tensor] = {}
        skip = set()
        # 先标记 ffn_highway 要跳过（仅当同 prefix 下 sub1_highway 也存在时；非 hybrid 块）
        for k in state_dict:
            parts = k.split('.')
            if len(parts) >= 2 and parts[-2] == 'sub1_highway' and parts[-1] in ('weight', 'bias'):
                prefix = '.'.join(parts[:-2])
                ffn_key = f'{prefix}.ffn_highway.{parts[-1]}' if prefix else f'ffn_highway.{parts[-1]}'
                if ffn_key in state_dict:
                    skip.add(ffn_key)
        for k, v in state_dict.items():
            if k in skip:
                continue
            parts = k.split('.')
            if len(parts) >= 2 and parts[-2] == 'sub1_highway' and parts[-1] in ('weight', 'bias'):
                prefix = '.'.join(parts[:-2])
                ffn_key = f'{prefix}.ffn_highway.{parts[-1]}' if prefix else f'ffn_highway.{parts[-1]}'
                hg_key = f'{prefix}.highway_gates.{parts[-1]}' if prefix else f'highway_gates.{parts[-1]}'
                if ffn_key in state_dict:
                    # 合并：cat([sub1_highway.X, ffn_highway.X], dim=0) → highway_gates.X
                    new_sd[hg_key] = torch.cat([v, state_dict[ffn_key]], dim=0)
                    continue
            new_sd[k] = v
        return new_sd


def _parse_layer_plan(layer_plan: Optional[List[str] | str], num_layers: int) -> List[str]:
    """layer_plan: None / 'attn' / 'attn,ssm,attn,ssm' / list。
     返回长度为 num_layers 的 block 类型列表。"""
    if layer_plan is None:
        return ['attn'] * num_layers
    if isinstance(layer_plan, str):
        if ',' not in layer_plan:
            return [layer_plan.strip()] * num_layers
        parts = [p.strip() for p in layer_plan.split(',') if p.strip()]
    else:
        parts = list(layer_plan)
    if len(parts) != num_layers:
        raise ValueError(f"layer_plan 长度 {len(parts)} 与 num_layers {num_layers} 不一致")
    valid = {'attn', 'ssm', 'hybrid'}
    for p in parts:
        if p not in valid:
            raise ValueError(f"未知 block 类型: {p}（可选 {valid}）")
    return parts


class CrossLayerRouter(nn.Module):
    """跨层稀疏路由信息流动（DenseNet 风格 top-k 跳跃连接 + 输入相关门控）。

    每层 j 拥有路由器 W_j: Linear(D, 1)，对前 j 层的输出 h_i 打分（基于 h_i 的
    token-mean），选 top-k 个最高分前层，按 sigmoid(score) 加权累加注入当前层输入 x。

    特性（用户要求）：
      - 稀疏：top-k 选择（k < num_layers），仅 k 个前层参与（非全连接 DenseNet）
      - 残差：routed 加到 x 上（x + routed/k），保留原信息流，不替换
      - 选择性：sigmoid 门控，模型自决每层多借前层信息（gate∈(0,1)）
      - 输入相关：路由分数依赖前层输出 h_i（不同输入不同路由路径）

    参数量：每层 D+1 个（router weight + bias），共 O(L*D)。
    init: weight=0, bias=-3 → sigmoid(-3)≈0.05，弱初始注入（不破坏预训练行为），
    训练中 router 自决是否增大门控（拉高 bias 或调 weight）。
    """

    def __init__(self, dim: int, num_layers: int, topk: int = 2):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers
        self.topk = max(1, min(topk, num_layers - 1))
        # 每层一个路由器；第 0 层无前层，用 Identity 占位保持索引对齐
        self.routers = nn.ModuleList([
            nn.Linear(dim, 1, bias=True) if i > 0 else nn.Identity()
            for i in range(num_layers)
        ])
        # init: weight=0 + bias=-3 → score=-3 → sigmoid≈0.05（弱初始注入）
        for r in self.routers:
            if isinstance(r, nn.Linear):
                nn.init.zeros_(r.weight)
                nn.init.constant_(r.bias, -3.0)

    def route(self, layer_idx: int, x: torch.Tensor,
              prev_outputs: List[torch.Tensor]) -> torch.Tensor:
        """对当前层输入 x 注入跨层路由残差（稀疏 top-k + sigmoid 门控 + 残差加法）。

        Args:
            layer_idx: 当前层索引（0-indexed；0 层无前层直接返回 x）
            x: (B, T, D) 当前层输入
            prev_outputs: 之前所有层的输出列表（长度 = layer_idx）

        Returns:
            (B, T, D) 注入路由残差后的新 x（x + mean(gates * selected) / k）
        """
        if layer_idx == 0 or not prev_outputs:
            return x
        router = self.routers[layer_idx]
        # 批量堆叠前层输出：(B, num_prev, T, D)
        prev_stack = torch.stack(prev_outputs, dim=1)
        B, num_prev, T, D = prev_stack.shape
        # token-mean 表示每层输出特征：(B, num_prev, D)
        prev_mean = prev_stack.mean(dim=2)
        # 路由打分：(B, num_prev, D) -> (B, num_prev, 1) -> (B, num_prev)
        scores = router(prev_mean).squeeze(-1)
        # top-k 稀疏选择——用广播比较构建掩码（DML 原生，无 scatter/one_hot）
        # F.one_hot 在 DML 上也触发 scatter 错误（"partially modified dimensions"），
        # torch.eye 高级索引同样回退 CPU。改用 (B,k,1)==(1,1,num_prev) 广播比较 + any。
        # 历史 Bug（已修）：曾用 `mask = (scores >= threshold).float()`，但 init 时
        # 所有 router weight=0/bias=-3 导致 scores 全并列（=-3），>= 阈值会选中所有
        # num_prev 项而非 k 项，造成 num_prev/k 倍过注入（layer 11,topk=2 时 5.5x），
        # 直接破坏"弱注入"设计意图。torch.topk 按索引序打破并列，精确选 k 个。
        k = min(self.topk, num_prev)
        topk_vals, topk_idx = torch.topk(scores, k, dim=-1)  # (B, k)
        # 广播比较构建 one-hot 掩码：(B,k,1)==(1,1,num_prev) → (B,k,num_prev) → any → (B,num_prev)
        pos = torch.arange(num_prev, device=scores.device)
        mask = (topk_idx.unsqueeze(-1) == pos.view(1, 1, -1)).any(dim=1).to(dtype=scores.dtype)
        # sigmoid 选择性门控（对所有前层算，mask 清零非 top-k）
        gates = torch.sigmoid(scores) * mask  # (B, num_prev)
        # 加权求和：einsum 避免 gather/scatter，DML 原生支持
        routed = torch.einsum('bn,bntd->btd', gates, prev_stack)  # (B, T, D)
        # R34 优化：除法→乘法（预计算倒数），DML 上乘法比除法快 ~2x
        routed = routed * (1.0 / k)  # 归一化（保持 magnitude 不随 k 爆炸）
        return x + routed


class TransformerModel(nn.Module):
    """现代 decoder-only 语言模型（Pre-LN + RMSNorm + RoPE + SwiGLU + 权重共享）。

     支持混合架构：通过 layer_plan 指定每层为 attn / ssm / hybrid。
     默认 layer_plan=None 时全为 attn，与旧权重完全兼容。
    """

    # INT-3：增强开关键名单一事实来源（attn 层 qk_norm/attn_temp + block 层
    # residual_gate/hybrid_gate + 第十三轮 layer_film/highway_gate 的并集中所有
    # 可分段 SEL 交替的开关），供 train.py 的 enhancement_schedule 与测试派生，
    # 避免键名清单散落多处漂移。
    ENHANCEMENT_KEYS = ("qk_norm", "attn_temp", "residual_gate", "hybrid_gate",
                        "layer_film", "highway_gate", "input_highway", "controller",
                        "value_relative_coding", "char_merge", "controller_film")

    # 10-20 KV 裁窗口（set_kv_window_trim）：开着时增量解码的绝对位置由 _kv_abs_pos 计数
    _kv_window_trim = False
    _kv_abs_pos = 0

    def __init__(self, vocab_size: int, embedding_dim: int, num_heads: int, num_layers: int,
                 hidden_dim: int, max_seq_length: int, dropout: float = 0.0, tie_weights: bool = True,
                 gradient_checkpointing: bool = True,
                 grad_ckpt_auto: bool = False,
                 layer_plan: Optional[List[str] | str] = None,
                 ssm_d_state: int = 16, ssm_d_inner_factor: int = 1, ssm_dt_rank: Optional[int] = None,
                 ssm_conv_kernel: int = 3, ssm_dt_proj_bias_init: float = 0.1,
                 ssm_a_log_init_range: List[float] = [-1, 1],
                 ssm_D_init: float = 1.0,
                  attn_window: int = 0, attn_rel_bias: bool = False,
                  rope_base: float = ROPE_BASE, rope_max_len: int = 4096,
                  # 注意两个"长度"语义不同、勿混（额外7 澄清）：
                  #   max_seq_length —— 本模型训练/生成的上下文窗口上限（用于生成截断、复杂度归一）；
                  #   rope_max_len     —— RoPE/注意力缓冲区的位置编码容量，向下传给各 block/attn 作其
                  #                       max_seq_length。默认与前者一致；显式配置时才单独覆盖。
                  #   两者经 config_loader 默认对齐（rope_max_len 缺省回退到 max_seq_length）。
                 mask_fill_value: float = MASK_FILL_VALUE,
                  qk_norm: bool = True, attn_temp: bool = True,
                    residual_gate: bool = True, hybrid_gate: bool = True,
                    hybrid_single_gate: bool = False,
                    char_merge: bool = False, char_merge_kernel: int = 3,
                    char_merge_dropout: float = 0.0,
                    char_merge_incremental_buffer: bool = False,
                    memory_size: int = 0, memory_comp_dim: int = 32,
                    memory_retrieval: bool = False, memory_sparse_topk: int = 0,
                    memory_forget: bool = False, memory_product_key: bool = False,
                    memory_retrieval_full: bool = False, memory_retrieval_topk: int = 32,
                    rope_learnable: bool = False, alibi: bool = False,
                   layer_skip: bool = False, learn_window: bool = False, window_base: int = 64,
                   mixer: str = 'attn',
                   linear_attn_feature: str = 'relu',
                   linear_attn_head_dim: Optional[int] = None,
                   pe_gate: bool = False,
                   rope_dim_fraction: float = 1.0,
                   output_gate: bool = False,
                   zero_centered_norm: bool = False,
                   delta_alpha_init: float = -2.0,
                   delta_beta_init: float = 2.0,
                   use_mla_kv: bool = False,
                   kv_latent_dim: Optional[int] = None,
                   fuse_swiglu: bool = False,
                  nope_layers: Optional[List[int]] = None,
                  ngram_fusion: bool = False, ngram_model=None,
                   ngram_gate_scale: float = 1.0, igmcg: bool = False,
                   share_attn_proj: bool = False,
                   share_ffn: bool = False,
                   share_norm: bool = False,
                   ssm_type: str = 'standard',
                   linear_correction: bool = False,
                   cross_layer_routing: bool = False,
                   cross_layer_topk: int = 2,
                   ssm_as_memory: bool = False,
                   cross_ssm_transfer: bool = False,
                   progressive_residual: bool = False,
                   layer_film: bool = False,
                   highway_gate: bool = False,
                   input_highway: bool = False,
                   layer_contrastive: bool = False,
                   shared_alibi: bool = False,
                   yarn_scale: float = 1.0, yarn_beta: float = 0.1,
                   yarn_orig_max_seq_length: int = 0,
                   gated_delta_channel_wise: bool = False,
                   aligned_training: bool = False,
                   dim_wise_rope: bool = False,
                   head_temp: bool = False,
                   value_relative_coding: bool = False,
                   value_relative_safe_pow: bool = False,
                   value_relative_matmul: bool = False,
                   rwkv7: bool = False,
                   intra_hybrid_rope: bool = False,
                   intra_hybrid_ratio: float = 0.5,
                   gpas: bool = False,
                   gpas_alpha_init: float = 0.5,
                   alibi_learnable: bool = False,
                   alibi_mem_offset: bool = False,
                   kv_cache_int8: bool = False,
                   gated_delta_chunk_scan: bool = False,
                   gated_delta_chunk_size: int = 16,
                   # R36-5: 提前退出（出口层辅助 CE 损失 + 推理时置信度阈值提前返回）
                   early_exit: bool = False,
                   early_exit_layers: Optional[List[int]] = None,
                   early_exit_threshold: float = 0.9,
                   early_exit_loss_weight: float = 0.5,
                   # R36-6: Mixture of Experts FFN
                   moe: bool = False,
                   moe_num_experts: int = 8,
                   moe_top_k: int = 2,
                   moe_load_balance_weight: float = 0.01,
                   moe_router_z_loss_weight: float = 0.001,
                   moe_router_noise: float = 0.0,
                   moe_layers: Optional[List[int]] = None,
                   # R42: Controller/Generator 双模型编排
                   controller: bool = False,
                   controller_dim: int = 0,
                   controller_heads: int = 0,
                   controller_layers: int = 2,
                   controller_mem_slots: int = 4,
                   controller_direction: bool = True,
                   controller_film: bool = True,
                   controller_memory_compress: bool = True,
                   controller_direction_causal: bool = False,
                   controller_chunk_scan: bool = False,
                   controller_chunk_size: int = 16,
                   controller_input_source: str = 'embedding',
                   controller_pos_period: int = 0,
                   controller_causal_memory: bool = False,
                   controller_gate: bool = False,
                   controller_gate_cost: float = 0.37,
                   controller_gate_hard: bool = False,
                   controller_gate_force_open: float = 0.0,
                   controller_gate_force_close: float = 0.0,
                   controller_gate_norm: bool = False,
                   controller_gate_zcap: float = 0.0,
                   controller_gate_bias_init: float = 0.0,
                   controller_update_gate: bool = False,
                   controller_update_cost: float = 0.3,
                   controller_update_force_open: float = 0.0,
                   controller_update_force_close: float = 0.0,
                   controller_signal_norm: bool = False,
                   attn_soft_window: bool = False,
                   attn_soft_window_tau: float = 4.0,
                   attn_soft_window_jitter: float = 0.0,
                   attn_window_cost: float = 0.1,
                   block_summary: bool = False,
                   block_summary_size: int = 8,
                   block_summary_dim: int = 64,
                   block_summary_decay: float = 0.5,
                   block_summary_max_blocks: int = 128,
                   layer_skip_gate: bool = False,
                   layer_skip_cost: float = 0.12,
                   layer_skip_force_open: float = 0.0,
                   layer_skip_force_close: float = 0.0,
                   attn_head_gate: bool = False,
                   attn_head_gate_cost: float = 0.04,
                   attn_head_force_open: float = 0.0,
                   attn_head_force_close: float = 0.0,
                   vrc_gate: bool = False,
                   vrc_gate_cost: float = 0.01,
                   vrc_force_open: float = 0.0,
                   vrc_force_close: float = 0.0):
        super(TransformerModel, self).__init__()

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.max_seq_length = max_seq_length
        self.attn_window = attn_window
        self.gradient_checkpointing = gradient_checkpointing
        # R36-1: 自动禁用 gradient_checkpointing（小模型重算纯浪费）
        self.grad_ckpt_auto = grad_ckpt_auto
        # 阶段8.1：n-gram 神经融合——把统计 n-gram 先验经可学习门控 g_t=sigmoid(h_t·W_g)
        # 逐位置加回 logits（z_neural + g_t·ngram_vec.detach()）。主干 z_neural 仍吃完整
        # CE 梯度（gate 只缩放外部统计向量、不缩放主干），故不会塌缩、主干始终是独立 LM。
        # 模型于每步自决多信 n-gram：自身不确定时 g_t↑（靠统计兜底），有把握时 g_t↓。
        # 默认关（向后兼容、不增参数、不构建统计表）；开启时由调用方传入已构建的 ngram_model。
        self.ngram_fusion_enabled = bool(ngram_fusion) and (ngram_model is not None)
        # M10: 配置开了 ngram_fusion 但调用方没给出统计表 → 真实生效状态是 False，
        # 这是"配置与运行时不一致"，静默关会让排查者以为融合在跑。
        if ngram_fusion and ngram_model is None:
            warnings.warn(
                "ngram_fusion=true 但未提供 ngram_model，融合已静默关闭"
                "（igmcg 依赖融合，一并失效）", RuntimeWarning, stacklevel=2)
        self.ngram_model = ngram_model if self.ngram_fusion_enabled else None
        self.ngram_gate_scale = ngram_gate_scale
        # 阶段8.7 IGMCG 2.0：IGMCG（直觉引导）与 n-gram 融合训练，且由模型自决：
        #  - 是否使用 IGMCG（igmcg_use_gate 逐位置 sigmoid，可归零 → 模型自选"用不用"）；
        #  - 各阶 n-gram 占比（ngram_order_logits 可学 softmax → 模型自选"用几个/哪种 n"）。
        # 二者均仅在 ngram_fusion 开启时构建（IGMCG 依赖 n-gram 统计缓冲）。
        # 默认关、向后兼容、旧权重无这些参数（strict=False 安全）。
        self.igmcg_enabled = bool(igmcg) and self.ngram_fusion_enabled
        if self.ngram_fusion_enabled:
            self.ngram_gate = nn.Linear(embedding_dim, 1)
            # 可学 n-gram 阶混合权重（替代固定 l1/l2/l3）：softmax 后逐阶加权混合 logprob。
            _K = getattr(self.ngram_model, 'max_order', 3) if self.ngram_model is not None else 3
            self.ngram_order_logits = nn.Parameter(torch.zeros(_K))
            if self.igmcg_enabled:
                # 逐位置"是否启用 IGMCG 引导"门控 + 直觉条件投影（7 维直觉→标量偏置，按序列）。
                self.igmcg_use_gate = nn.Linear(embedding_dim, 1)
                self.intuition_proj = nn.Linear(7, 1)
        # 增量解码 n-gram 上下文滚动缓冲（末 ctx_len token），由 forward 维护；全量/训练时为 None。
        self._ngram_last_ids = None
        # 阶段8.2：推理期静态剪枝标记（prune_layers 填充；默认空=不剪）
        self._pruned_layers = set()
        self.layer_plan = _parse_layer_plan(layer_plan, num_layers)
        self.rope_base = rope_base
        self.rope_max_len = rope_max_len
        # 阶段2：可学习压缩记忆（memory_size>0 时启用），存压缩表示 + 可学门控选槽
        self.memory_enabled = memory_size > 0
        self.memory_size = memory_size
        self.memory_comp_dim = memory_comp_dim
        self.memory_retrieval = memory_retrieval
        self.memory_sparse_topk = memory_sparse_topk
        self.memory_forget = memory_forget

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.drop = nn.Dropout(dropout)
        # 轻量学习型分词层：字符级输入时启用，把相邻字符融合为词表示
        self.char_merge_enabled = char_merge
        # 10-19：运行时开关（enhancement_schedule 交替）；关 = 整层旁路（连末尾 RMSNorm 一起跳过），
        # 增量缓冲也不更新——只在训练按步切，生成全程开
        self._rt_char_merge = bool(char_merge)
        if char_merge:
            self.char_merge = CharMergeLayer(
                embedding_dim, kernel_size=char_merge_kernel,
                dropout=char_merge_dropout,
                incremental_buffer=char_merge_incremental_buffer)
        ssm_kwargs = dict(
            d_state=ssm_d_state,
            d_inner_factor=ssm_d_inner_factor,
            dt_rank=ssm_dt_rank,
            conv_kernel=ssm_conv_kernel,
            dt_proj_bias_init=ssm_dt_proj_bias_init,
            a_log_init_range=ssm_a_log_init_range,
            D_init=ssm_D_init,
            ssm_type=ssm_type,
        )
        attn_kwargs = dict(window=attn_window, rel_bias=attn_rel_bias,
                           qk_norm=qk_norm, attn_temp=attn_temp,
                           rope_learnable=rope_learnable, alibi=alibi,
                           retrieval_full=memory_retrieval_full,
                           retrieval_topk=memory_retrieval_topk,
                           learn_window=learn_window, window_base=window_base,
                           linear_attn_feature=linear_attn_feature,
                           linear_attn_head_dim=linear_attn_head_dim,
                           pe_gate=pe_gate,
                           rope_dim_fraction=rope_dim_fraction,
                           output_gate=output_gate,
                           delta_alpha_init=delta_alpha_init,
                           delta_beta_init=delta_beta_init,
                           use_mla_kv=use_mla_kv,
                           kv_latent_dim=kv_latent_dim,
                           yarn_scale=yarn_scale, yarn_beta=yarn_beta,
                           yarn_orig_max_seq_length=yarn_orig_max_seq_length,
                           gated_delta_channel_wise=gated_delta_channel_wise,
                           dim_wise_rope=dim_wise_rope,
                           head_temp=head_temp,
                           value_relative_coding=value_relative_coding,
                           value_relative_safe_pow=value_relative_safe_pow,
                           value_relative_matmul=value_relative_matmul,
                           rwkv7=rwkv7,
                           intra_hybrid_rope=intra_hybrid_rope,
                           intra_hybrid_ratio=intra_hybrid_ratio,
                           alibi_learnable=alibi_learnable,
                           alibi_mem_offset=alibi_mem_offset,
                           kv_cache_int8=kv_cache_int8,
                           gated_delta_chunk_scan=gated_delta_chunk_scan,
                           gated_delta_chunk_size=gated_delta_chunk_size)
        # 第十八轮：iRoPE 交错 NoPE 层——nope_layers 中的层关闭 RoPE，强制 alibi 提供位置信号
        self.nope_layers_set = set(nope_layers or [])
        # 防护：nope_layers 索引越界校验（审查 Finding 3 LOW）
        if self.nope_layers_set:
            _n_layers = len(self.layer_plan)
            _invalid = {i for i in self.nope_layers_set if i < 0 or i >= _n_layers}
            if _invalid:
                raise ValueError(f"nope_layers 索引越界: {sorted(_invalid)}，有效范围 [0, {_n_layers})")
        # 第十五轮：保存 GatedDeltaNet 专用初始化参数，供 _apply_specialized_inits 重置
        # （_init_weights 通用 N(0,0.02) 会覆盖 alpha_beta_proj 的 zero weight + 专用 bias）
        self._delta_alpha_init = float(delta_alpha_init)
        self._delta_beta_init = float(delta_beta_init)
        # 层间共享 attention projection（share_attn_proj=True）：
        # 各层复用同一组 QKV + Output 投影参数，减少 ~40% 参数量并起正则化作用。
        # 仅影响 attn/linear 混合器（SSM/FFN/Memory 参数保持独立）。
        self.share_attn_proj = share_attn_proj
        _shared_qkv = nn.Linear(embedding_dim, 3 * embedding_dim, bias=False) if share_attn_proj else None
        _shared_proj = nn.Linear(embedding_dim, embedding_dim, bias=False) if share_attn_proj else None
        if share_attn_proj:
            self.shared_qkv = _shared_qkv
            self.shared_proj = _shared_proj
        # 层间共享 FFN（share_ffn=True）：各层复用同一组 SwiGLU 参数
        # R36-6: MoE 与 share_ffn 互斥（共享 FFN 破坏 MoE 负载均衡语义——各层专家
        # 路由独立，共享专家参数会让所有层路由同一组权重，失去 MoE 意义）。
        if moe and share_ffn:
            raise ValueError("moe=True 与 share_ffn=True 不兼容（共享 FFN 破坏 MoE 负载均衡语义）")
        _shared_ffn = SwiGLU(embedding_dim, hidden_dim, fuse_swiglu=fuse_swiglu) if share_ffn else None
        if share_ffn:
            self.shared_ffn = _shared_ffn
        # R36-6: MoE FFN——确定哪些层启用 MoE。
        # moe_layers=None → 全部层；list → 指定索引集（校验越界）。
        # MoE 层的 self.ffn 替换为 MoELayer（top-k 路由多专家），其余层保持 SwiGLU。
        self.moe_enabled = bool(moe)
        if self.moe_enabled:
            if moe_layers is not None:
                _moe_set = set(int(i) for i in moe_layers)
                _n_layers = len(self.layer_plan)
                _invalid = {i for i in _moe_set if i < 0 or i >= _n_layers}
                if _invalid:
                    raise ValueError(f"moe_layers 索引越界: {sorted(_invalid)}，有效范围 [0, {_n_layers})")
                self.moe_layer_set = _moe_set
            else:
                self.moe_layer_set = set(range(len(self.layer_plan)))
        else:
            self.moe_layer_set = set()
        self.moe_load_balance_weight = float(moe_load_balance_weight)
        self.moe_router_z_loss_weight = float(moe_router_z_loss_weight)
        # 训练期累积的 MoE 辅助损失（forward 中重置；None 表示不计算/未启用）
        self._moe_load_balance_loss: Optional[torch.Tensor] = None
        self._moe_z_loss: Optional[torch.Tensor] = None
        # 层间共享 LayerNorm（share_norm=True）：各层复用同一组 RMSNorm 参数
        _shared_lns = (RMSNorm(embedding_dim, zero_centered=zero_centered_norm),
                       RMSNorm(embedding_dim, zero_centered=zero_centered_norm)) if share_norm else None
        if share_norm:
            self.shared_lns = nn.ModuleList(_shared_lns)
        self.blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, hidden_dim, block_type=bt,
                             dropout=dropout, max_seq_length=rope_max_len,
                             ssm_kwargs=ssm_kwargs,
                             attn_kwargs={**attn_kwargs,
                                          'use_rope': i not in self.nope_layers_set,
                                          'alibi': alibi or (i in self.nope_layers_set)},
                             gate_cfg=GateConfig(
                                 residual_gate=residual_gate,
                                 hybrid_gate=hybrid_gate,
                                 hybrid_single_gate=hybrid_single_gate,
                                 skip=layer_skip,
                                 linear_correction=linear_correction,
                                 highway_gate=highway_gate,
                             ),
                             gradient_checkpointing=gradient_checkpointing,
                             mixer=mixer,
                             shared_qkv=_shared_qkv, shared_proj=_shared_proj,
                             shared_ffn=_shared_ffn, shared_lns=_shared_lns,
                             ssm_as_memory=ssm_as_memory,
                             zero_centered_norm=zero_centered_norm,
                             fuse_swiglu=fuse_swiglu,
                             gpas=gpas,
                             gpas_alpha_init=gpas_alpha_init,
                             moe=(i in self.moe_layer_set),
                             moe_num_experts=moe_num_experts,
                             moe_top_k=moe_top_k,
                             moe_router_noise=moe_router_noise)
            for i, bt in enumerate(self.layer_plan)
        ])
        # 第十四轮：ALiBi 跨层共享——所有注意力层共用第一层的 alibi_slopes buffer
        # 减参（num_layers→1 组斜率）+ 确保跨层位置建模一致
        if shared_alibi and (alibi or self.nope_layers_set):
            _shared_slopes = None
            for blk in self.blocks:
                if hasattr(blk, 'attn') and hasattr(blk.attn, 'alibi_slopes'):
                    if _shared_slopes is None:
                        _shared_slopes = blk.attn.alibi_slopes
                    else:
                        blk.attn.alibi_slopes = _shared_slopes
        self.ln_f = RMSNorm(embedding_dim, zero_centered=zero_centered_norm)
        self.output_head = nn.Linear(embedding_dim, vocab_size, bias=False)
        self._tie_weights = tie_weights
        if tie_weights:
            self.output_head.weight = self.embedding.weight
        # 可学习压缩记忆：固定槽，压缩矩阵 + 写入门控均参与 LM loss 监督
        if self.memory_enabled:
            self.memory_bank = MemoryBank(
                embedding_dim, num_slots=memory_size, comp_dim=memory_comp_dim,
                head_dim=embedding_dim // num_heads, dropout=dropout,
                retrieval=memory_retrieval, sparse_topk=memory_sparse_topk,
                forget=memory_forget, product_key=memory_product_key)
        # 第十一轮：跨层稀疏路由信息流动（DenseNet 风格 top-k 跳跃连接）
        self.cross_layer_routing = cross_layer_routing
        self.cross_layer_topk = cross_layer_topk
        if cross_layer_routing and num_layers > 1:
            self.cross_router = CrossLayerRouter(embedding_dim, num_layers,
                                                 topk=min(cross_layer_topk, num_layers - 1))
        # 第十二轮：层间 SSM 状态传递——hybrid 块间传递 SSM 信息
        # 前一个 hybrid 块的输出经 cross_ssm_proj 投影后加到下一个 hybrid 块的输入，
        # 让深层 SSM 能接收到浅层 SSM 的序列理解（跨层 SSM 信息流）。
        # 与 ssm_as_memory（SSM→Attention）互补：ssm_as_memory 是块内 SSM→Attn，
        # cross_ssm_transfer 是块间 SSM→SSM（经投影残差注入）。
        self.cross_ssm_transfer = cross_ssm_transfer
        if cross_ssm_transfer and any(bt == 'hybrid' for bt in self.layer_plan):
            self.cross_ssm_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)
        # 第十二轮：渐进式残差——浅层残差大（保留信息），深层残差小（激进变换）
        # 通过缩放残差门控的 init 值实现：layer 0 不变（1.0），后续层按 1/sqrt(depth) 衰减
        self.progressive_residual = progressive_residual
        # 第十三轮：跨层 FiLM 调制——浅层输出经线性投影产生 (γ, β)，调制深层 input：
        #   x_out = x * (1 + γ) + β（init γ=0, β=0 → 恒等，向后兼容）
        # 与 cross_layer_routing（top-k 残差注入）/ cross_ssm_transfer（SSM 传递）正交：
        #   layer_film 是仿射调制（multiplicative + additive），更细粒度的跨层信息流。
        # 每层一个 Linear(D → 2D)（layer 0 用 Identity 占位保持索引对齐）。
        self.layer_film_enabled = layer_film and num_layers > 1
        if self.layer_film_enabled:
            self.layer_film_projs = nn.ModuleList([
                nn.Linear(embedding_dim, 2 * embedding_dim) if i > 0 else nn.Identity()
                for i in range(num_layers)
            ])
        # 第十三轮：动态残差门控已透传到 TransformerBlock（highway_gate 参数）
        self.highway_gate = highway_gate
        # SEL 交替训练：layer_film 模型级开关（默认 True，由 set_enhancements_active 切换）
        self._rt_layer_film = self.layer_film_enabled
        # 第十四轮：输入全局高速公路——embedding 输出 x0 经门控注入每层
        # input_highway_proj: Linear(D, D) 投影 x0；input_highway_gates[i]: Linear(D, 1) 逐层门控
        # init: proj weight=0（弱注入），gate bias=-3（sigmoid≈0.05，开始几乎不影响）
        self.input_highway_enabled = input_highway and num_layers > 1
        self._rt_input_highway = self.input_highway_enabled
        if self.input_highway_enabled:
            self.input_highway_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)
            self.input_highway_gates = nn.ModuleList([
                nn.Linear(embedding_dim, 1) if i > 0 else nn.Identity()
                for i in range(num_layers)
            ])
        # 第十四轮：层间对比绑定——训练期计算相邻层余弦相似度损失，防深层遗忘浅层特征
        # 损失存入 self._contrastive_loss（训练循环可加到主 loss）；eval 时不计算
        self.layer_contrastive_enabled = layer_contrastive and num_layers > 1
        self._contrastive_loss = None
        # 第二十轮：DALA（Depth-Aware Layer Alignment）——层间对齐升级
        # 浅层对齐到 x0（embedding 输出，保原始信号），深层对齐到前层（语义演化平滑）
        # 对齐目标 = α_i * x_{i-1} + (1-α_i) * x0，α_i = i/(N-1)
        # 与 input_highway 对称：highway 注入 x0 到每层前向，DALA 让浅层 loss 对齐到 x0
        # 与 layer_contrastive 兼容：aligned_training=True 时替换 layer_contrastive 的对齐目标
        self.aligned_training_enabled = aligned_training and num_layers > 1
        # 第十四轮：ALiBi 跨层共享——所有注意力层共用同一组 alibi_slopes（减参+一致位置建模）
        # 在 block 创建后统一绑定（见下方 blocks 构建完毕后的 shared_alibi 处理）
        self.shared_alibi_enabled = shared_alibi and (alibi or bool(self.nope_layers_set))
        # R36-5: 提前退出（Early Exit）——出口层辅助 CE 损失 + 推理时置信度阈值提前返回
        # opt-in 默认关（early_exit=False），开启时构建共享 early_exit_head（RMSNorm + Linear）。
        # 出口层索引：用户指定或默认 [N-2, N-1]（倒数 2、1 层）；至少需 2 层才启用。
        # early_exit_head 共享于所有出口层（参数量 = D×V，与 output_head 相同，不随出口数增加）。
        # RMSNorm 用与 ln_f 相同的 zero_centered 设置（保持 norm 一致性）。
        # Linear 权重由 _init_weights 初始化为 N(0,0.02)（与 output_head 一致）。
        self.early_exit_enabled = bool(early_exit) and num_layers >= 2
        self.early_exit_threshold = float(early_exit_threshold)
        self.early_exit_loss_weight = float(early_exit_loss_weight)
        if self.early_exit_enabled:
            # 解析出口层索引：用户指定 → 排序去重；None → 默认倒数 2 层
            if early_exit_layers is not None:
                _layers = sorted(set(int(i) for i in early_exit_layers))
                for i in _layers:
                    if not (0 <= i < num_layers):
                        raise ValueError(
                            f"early_exit_layers 索引 {i} 越界（num_layers={num_layers}）")
                self.early_exit_layers = _layers
            else:
                # 默认倒数 2 层（N>=2 保证至少有 1 个出口；N>=3 时取 [N-2, N-1]）
                self.early_exit_layers = [num_layers - 2, num_layers - 1] if num_layers >= 2 else [num_layers - 1]
            # 共享 early_exit_head：RMSNorm（与 ln_f 同 zero_centered）+ Linear(D, V, bias=False)
            self.early_exit_head = nn.Sequential(
                RMSNorm(embedding_dim, zero_centered=zero_centered_norm),
                nn.Linear(embedding_dim, vocab_size, bias=False))
        else:
            self.early_exit_layers = []
        # 训练时辅助损失占位（forward 中重置；None 表示不计算/未启用）
        self._early_exit_aux_loss = None
        # R42: Controller/Generator 双模型编排——独立 Controller 模型收口决策类功能。
        # Controller 共享 Generator embedding（省词表参数），用 GatedDeltaNet（线性复杂度
        # 看全上下文，S 矩阵=压缩记忆）产出 3 类控制信号条件化 Generator：
        #   ① mem_kv 注入 attention；② FiLM 调制各层输入；③ direction 加到 embedding 输出。
        # 所有信号投影零初始化 → 中性起步（不干预 Generator，向后兼容）。
        # opt-in 默认关（controller=False）；启用时 ctrl_dim/heads 默认回退到 gen 值。
        self.controller_enabled = bool(controller)
        self.controller_input_source = str(controller_input_source)
        if self.controller_input_source not in ('embedding', 'block0'):
            raise ValueError(f"controller_input_source 只能是 'embedding' 或 'block0'，got {self.controller_input_source}")
        if self.controller_input_source == 'block0' and not self.controller_enabled:
            raise ValueError("controller_input_source='block0' 需要 controller=True")
        if self.controller_input_source == 'block0' and num_layers < 2:
            raise ValueError("controller_input_source='block0' 需要 num_layers >= 2")
        self._rt_controller = self.controller_enabled  # SEL 交替训练运行时开关
        # 10-19：只管 Controller 的 FiLM 一路（r52 交替用）；direction / mem_kv 不受影响
        self.controller_film_enabled = self.controller_enabled and bool(controller_film)
        self._rt_controller_film = self.controller_film_enabled
        # Controller past_kv 缓存（增量解码用；forward 中按 is_fresh 重置）
        self._controller_past: Optional[List] = None
        if self.controller_enabled:
            _ctrl_dim = controller_dim if controller_dim > 0 else embedding_dim
            _ctrl_heads = controller_heads if controller_heads > 0 else num_heads
            assert _ctrl_dim % _ctrl_heads == 0, (
                f"controller_dim ({_ctrl_dim}) must be divisible by controller_heads ({_ctrl_heads})")
            # 共享 embedding 层引用（在 self.embedding 创建之后；此处 embedding 已存在）
            self.controller = ControllerModel(
                gen_dim=embedding_dim, gen_heads=num_heads, gen_layers=num_layers,
                ctrl_dim=_ctrl_dim, ctrl_heads=_ctrl_heads, ctrl_layers=controller_layers,
                mem_slots=controller_mem_slots, max_seq_length=rope_max_len,
                embedding_layer=self.embedding,
                use_direction=controller_direction, use_film=controller_film,
                use_memory_compress=controller_memory_compress,
                direction_causal=controller_direction_causal,
                chunk_scan=controller_chunk_scan,
                causal_memory=controller_causal_memory,
                update_gate=controller_update_gate,
                update_force_open=controller_update_force_open,
                update_force_close=controller_update_force_close,
                chunk_size=controller_chunk_size)
        elif controller_update_gate:
            raise ValueError("controller_update_gate 需要 controller=True")
        # 10-20 TBPTT：训练每段控制器 start_pos=0、状态跨段携带，推理增量路径位置取 %period 对齐训练分布
        # （_feat 在 RoPE 之后施加，状态内容依赖绝对位置，不能靠旋转对齐）。
        # _controller_state_out：最近一次 forward(return_controller_state=True) 的控制器末状态。
        self.controller_pos_period = int(controller_pos_period)
        self._controller_state_out = None
        # 10-20 R59：Controller 门控——主干第 0 层输出逐位置算一个总门 g∈(0,1)，三路信号共用：
        # direction 改加在第 1 层输入（×g）、FiLM（i>0）γ/β ×g、mem_kv（i>0）记忆列 logits + log g。
        # 第 0 层的记忆列不受门控（门还没算出来）。init w=0、b=0 → g=0.5。
        # _ctrl_gate_last 存最近一次门值 (B,T,1)（带梯度，成本罚 / 统计用）。
        self.controller_gate_enabled = self.controller_enabled and bool(controller_gate)
        self._ctrl_gate_last: Optional[torch.Tensor] = None
        if self.controller_gate_enabled:
            if num_layers < 2:
                raise ValueError("controller_gate 需要 num_layers ≥ 2（门由第 0 层输出算，作用于第 1 层起）")
            if self.memory_enabled or any(getattr(b, 'ssm_as_memory_enabled', False) for b in self.blocks):
                raise ValueError("controller_gate 暂不支持与 MemoryBank / ssm_as_memory 同用（记忆列偏置会盖到别的记忆）")
            self.controller_gate_proj = nn.Linear(embedding_dim, 1)
        # 10-20 R61：硬开关（前向 0/1，训练 Gumbel-sigmoid 直通，评测 z>0）；成本仍按概率 p=sigmoid(z) 罚
        self.controller_gate_hard = self.controller_gate_enabled and bool(controller_gate_hard)
        if bool(controller_gate_hard) and not self.controller_gate_enabled:
            raise ValueError("controller_gate_hard 需要 controller_gate=True")
        # 10-20 R64：训练时随机强制开 / 关门（逐位置），评测不生效
        self.controller_gate_force_open = float(controller_gate_force_open)
        self.controller_gate_force_close = float(controller_gate_force_close)
        if self.controller_gate_force_open + self.controller_gate_force_close > 0:
            if not self.controller_gate_enabled:
                raise ValueError("controller_gate_force_open/close 需要 controller_gate=True")
            if (min(self.controller_gate_force_open, self.controller_gate_force_close) < 0
                    or self.controller_gate_force_open + self.controller_gate_force_close > 1):
                raise ValueError("controller_gate_force_open/close 须 ≥0 且和 ≤1")
        # 10-21 R70：门输入 RMS 归一 + logit 软上限（r64 直通梯度把 z 推到 ±数千、第 0 层输出炸）；
        # bias 初值；_ctrl_gate_bypass 由训练循环按进度置位（先学会再学省：常开期门恒开、不罚）
        self.controller_gate_norm = bool(controller_gate_norm)
        self.controller_gate_zcap = float(controller_gate_zcap)
        self.controller_gate_bias_init = float(controller_gate_bias_init)
        if (self.controller_gate_norm or self.controller_gate_zcap != 0
                or self.controller_gate_bias_init != 0) and not self.controller_gate_enabled:
            raise ValueError("controller_gate_norm/zcap/bias_init 需要 controller_gate=True")
        if self.controller_gate_zcap < 0:
            raise ValueError("controller_gate_zcap 须 ≥0")
        self._ctrl_gate_bypass = False
        self._gate_diag = False  # 训练循环置位时本步记门诊断（z 范围、门输入 RMS）到 _gate_diag_vals
        self._gate_diag_vals = None
        # 10-20 R61：信号定模长——direction、FiLM γ/β 逐位置 RMS 归一后乘 exp(可学对数标量)，init 0.1；
        # 每位置的强弱只能靠门调，不能靠缩放信号（r59 门 0.017 × 信号 ×13 的尺度简并）
        self.controller_signal_norm = self.controller_enabled and bool(controller_signal_norm)
        if self.controller_signal_norm:
            self.ctrl_dir_log_scale = nn.Parameter(torch.tensor(math.log(0.1)))
            self.ctrl_film_log_scale = nn.Parameter(torch.full((num_layers, 2), math.log(0.1)))
        # 10-20 R60：门成本登记表——gate_costs[名]=单价（占整步算力比），前向时各门把门值写进
        # _gate_values[名]，gate_cost_loss() 求 Σ 单价·mean(g)。新门只需在这两处登记。
        self.gate_costs: Dict[str, float] = {}
        if self.controller_gate_enabled:
            self.gate_costs['controller'] = float(controller_gate_cost)
        if self.controller_enabled and controller_update_gate:
            self.gate_costs['ctrl_update'] = float(controller_update_cost)  # R66：控制器每位置更新的算力
        self._gate_values: Dict[str, torch.Tensor] = {}
        # 权重初始化（_init_weights 遍历所有 Linear 用 N(0,0.02)，再对 SSM 调 proper_init 覆盖）
        self._init_weights()
        # 专用初始化必须在 _init_weights 之后重新应用（否则被通用 N(0,0.02)/zeros 覆盖）：
        #   - cross_ssm_proj.weight=0（弱注入，开始时不影响模型）
        #   - cross_router.routers: weight=0, bias=-3（sigmoid≈0.05 弱注入）
        #   - progressive_residual: 残差门控按 1/sqrt(depth) 衰减
        #   - layer_film_projs: weight=0, bias=0 → γ=β=0 → 恒等
        #   - highway_gate (sub1_highway/ffn_highway): weight=0, bias=3.0 → sigmoid≈0.95
        # 与 SSM proper_init 同理（也在 _init_weights 后调用）。
        self._apply_specialized_inits()
        # 10-20 R65：滑窗层（window>0）换成可学软边窗口，初值 = 原窗口；全局层不动。
        # 成本 attn_window_cost = 全部软窗口层都开满 max_seq_length 时的单价（占整步算力比），进 gate_cost_loss
        self.attn_window_cost = float(attn_window_cost)
        self._soft_window_layers: List[SlidingWindowCausalSelfAttention] = []
        if attn_soft_window:
            if not 0 <= float(attn_soft_window_jitter) < 1:
                raise ValueError("attn_soft_window_jitter 须在 [0, 1)")
            for m in self.modules():
                if isinstance(m, SlidingWindowCausalSelfAttention) and m.window > 0:
                    m.enable_soft_window(m.window, attn_soft_window_tau, attn_soft_window_jitter)
                    self._soft_window_layers.append(m)
            if not self._soft_window_layers:
                raise ValueError("attn_soft_window 需要 attn_window>0 的滑窗注意力层")
        # 2026-11-30 候选 A：块摘要注意力旁路（每 B 个 token 一个均值摘要，独立长程通道）
        self._block_summary_layers: List[SlidingWindowCausalSelfAttention] = []
        if block_summary:
            if int(block_summary_size) < 2:
                raise ValueError("block_summary_size 须 ≥ 2")
            for m in self.modules():
                if isinstance(m, SlidingWindowCausalSelfAttention):
                    m.enable_block_summary(int(block_summary_size), int(block_summary_dim),
                                           float(block_summary_decay), int(block_summary_max_blocks))
                    self._block_summary_layers.append(m)
            if not self._block_summary_layers:
                raise ValueError("block_summary 需要 SlidingWindowCausalSelfAttention 层")
        # 10-20 R67 逐 token 跳层：第 0 层以外每块一个 router Linear(D,1)（w=0、b=+3 ≈ 全跑），硬开关 g (B,T)，
        # 块输出 x_in + g·(block(x_in) − x_in)。跳过的 token 本层 K/V 照算给别的 token 用（缓存格式不变，
        # 生成时还不省算力）。成本 layer_skip_cost = 每层单价（占整步算力比）。
        self.layer_skip_force = (float(layer_skip_force_open), float(layer_skip_force_close))
        self.layer_skip_routers: Optional[nn.ModuleList] = None
        if layer_skip_gate:
            if num_layers < 2:
                raise ValueError("layer_skip_gate 需要 num_layers ≥ 2（第 0 层不跳）")
            check_force('layer_skip', *self.layer_skip_force)
            self.layer_skip_routers = nn.ModuleList([nn.Linear(embedding_dim, 1) for _ in range(num_layers - 1)])
            for r in self.layer_skip_routers:
                nn.init.zeros_(r.weight)
                nn.init.constant_(r.bias, 3.0)
            self.gate_costs['layer_skip'] = float(layer_skip_cost) * (num_layers - 1)
        # R68 注意力头开关 / R69 VRC 本层开关：静态 z，见 mixers.enable_head_gate / enable_vrc_gate；
        # 成本 attn_head_gate_cost / vrc_gate_cost 均为每层单价（头开关在本层各头间平分）
        attn_mods = [m for m in self.modules() if isinstance(m, SlidingWindowCausalSelfAttention)]
        self._head_gate_layers: List[SlidingWindowCausalSelfAttention] = []
        self._vrc_gate_layers: List[SlidingWindowCausalSelfAttention] = []
        if attn_head_gate:
            for m in attn_mods:
                m.enable_head_gate(attn_head_force_open, attn_head_force_close)
                self._head_gate_layers.append(m)
            if not self._head_gate_layers:
                raise ValueError("attn_head_gate 需要 SlidingWindowCausalSelfAttention 层")
            self.gate_costs['head'] = float(attn_head_gate_cost) * len(self._head_gate_layers)
        if vrc_gate:
            for m in attn_mods:
                if m.value_relative_coding_enabled:
                    m.enable_vrc_gate(vrc_force_open, vrc_force_close)
                    self._vrc_gate_layers.append(m)
            if not self._vrc_gate_layers:
                raise ValueError("vrc_gate 需要 value_relative_coding=True")
            self.gate_costs['vrc'] = float(vrc_gate_cost) * len(self._vrc_gate_layers)

        # R36-1: grad_ckpt_auto 启发式——小模型激活内存低，重算纯浪费计算
        if self.grad_ckpt_auto and self.gradient_checkpointing:
            if self._should_disable_ckpt():
                self.set_gradient_checkpointing(False)
                # 仅提示（不修改 config 原值，运行时覆盖）
                import sys
                print(f"[grad_ckpt_auto] 模型规模小（num_layers={num_layers}, "
                      f"max_seq_length={max_seq_length}, dim={embedding_dim}, "
                      f"hidden_dim={hidden_dim}），自动关闭 gradient_checkpointing "
                      f"以加速训练（依据：激活内存估算 < 512MB）", file=sys.stderr)

    def _should_disable_ckpt(self) -> bool:
        """R36-1: 启发式判断是否应自动关闭 gradient_checkpointing。

        依据：激活内存估算 < 512MB（fp32, batch_size=32 保守上界）时，
        反向重算的算力浪费超过省下的显存收益（CHANGELOG 记录 +47% 加速）。

        估算公式（Pre-LN transformer 单层激活，保守上界）：
          - attn QKV+proj: 4 * B * T * D
          - attn scores: B * H * T * T
          - ffn SwiGLU: 3 * B * T * hidden_dim
        总激活 = num_layers * B * T * (4D + H*T + 3*hidden_dim) * 4 bytes (fp32)

        阈值 512MB：DML 780M 共享显存 ~2GB，512MB 激活远低于 OOM 风险。
        """
        B = 32  # 保守 batch_size 上界（典型训练 bs<=32）
        T = self.max_seq_length
        D = self.embedding_dim
        H = self.num_heads
        L = len(self.blocks)
        HD = self.hidden_dim
        # 单层激活（保守上界）
        per_layer = B * T * (4 * D + H * T + 3 * HD)
        total_bytes = L * per_layer * 4  # fp32
        return total_bytes < 512 * 1024 * 1024  # 512MB

    @classmethod
    def from_config(cls, cfg: 'ModelConfig', ngram_model=None) -> TransformerModel:
        """从 ModelConfig dataclass 构建（替代 config_loader 中 42 个 mc.get()）。"""
        return cls(
            vocab_size=cfg.vocab_size,
            embedding_dim=cfg.embedding_dim,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            hidden_dim=cfg.hidden_dim,
            max_seq_length=cfg.max_seq_length,
            dropout=cfg.dropout,
            tie_weights=cfg.tie_weights,
            gradient_checkpointing=cfg.gradient_checkpointing,
            grad_ckpt_auto=cfg.grad_ckpt_auto,
            layer_plan=cfg.layer_plan,
            ssm_d_state=cfg.ssm.d_state,
            ssm_d_inner_factor=cfg.ssm.d_inner_factor,
            ssm_dt_rank=cfg.ssm.dt_rank,
            ssm_conv_kernel=cfg.ssm.conv_kernel,
            ssm_dt_proj_bias_init=cfg.ssm.dt_proj_bias_init,
            ssm_a_log_init_range=cfg.ssm.a_log_init_range,
            ssm_D_init=cfg.ssm.D_init,
            attn_window=cfg.attn.window,
            attn_rel_bias=cfg.attn.rel_bias,
            rope_base=cfg.rope_base,
            rope_max_len=cfg.rope_max_len,
            mask_fill_value=cfg.mask_fill_value,
            qk_norm=cfg.attn.qk_norm,
            attn_temp=cfg.attn.attn_temp,
            residual_gate=cfg.residual_gate,
            hybrid_gate=cfg.hybrid_gate,
            hybrid_single_gate=cfg.hybrid_single_gate,
            char_merge=cfg.char_merge,
            char_merge_kernel=cfg.char_merge_kernel,
            char_merge_dropout=cfg.char_merge_dropout,
            char_merge_incremental_buffer=cfg.char_merge_incremental_buffer,
            memory_size=cfg.memory.size,
            memory_comp_dim=cfg.memory.comp_dim,
            memory_retrieval=cfg.memory.retrieval,
            memory_sparse_topk=cfg.memory.sparse_topk,
            memory_forget=cfg.memory.forget,
            memory_product_key=cfg.memory.product_key,
            memory_retrieval_full=cfg.memory.retrieval_full,
            memory_retrieval_topk=cfg.memory.retrieval_topk,
            rope_learnable=cfg.attn.rope_learnable,
            alibi=cfg.attn.alibi,
            layer_skip=cfg.layer_skip,
            learn_window=cfg.attn.learn_window,
            window_base=cfg.attn.window_base,
            mixer=cfg.attn.mixer,
            linear_attn_feature=cfg.attn.linear_attn_feature,
            linear_attn_head_dim=cfg.attn.linear_attn_head_dim,
            pe_gate=cfg.attn.pe_gate,
            rope_dim_fraction=cfg.attn.rope_dim_fraction,
            output_gate=cfg.attn.output_gate,
            zero_centered_norm=cfg.attn.zero_centered_norm,
            delta_alpha_init=cfg.attn.delta_alpha_init,
            delta_beta_init=cfg.attn.delta_beta_init,
            use_mla_kv=cfg.attn.use_mla_kv,
            kv_latent_dim=cfg.attn.kv_latent_dim,
            fuse_swiglu=cfg.fuse_swiglu,
            nope_layers=cfg.nope_layers,
            ngram_fusion=cfg.ngram_fusion,
            ngram_model=ngram_model,
            ngram_gate_scale=cfg.ngram_gate_scale,
            igmcg=cfg.igmcg,
            share_attn_proj=cfg.share_attn_proj,
            share_ffn=cfg.share_ffn,
            share_norm=cfg.share_norm,
            ssm_type=cfg.ssm.ssm_type,
            linear_correction=cfg.attn.linear_correction,
            cross_layer_routing=cfg.cross_layer_routing,
            cross_layer_topk=cfg.cross_layer_topk,
            ssm_as_memory=cfg.ssm_as_memory,
            cross_ssm_transfer=cfg.cross_ssm_transfer,
            progressive_residual=cfg.progressive_residual,
            layer_film=cfg.layer_film,
            highway_gate=cfg.highway_gate,
            input_highway=cfg.input_highway,
            layer_contrastive=cfg.layer_contrastive,
            shared_alibi=cfg.shared_alibi,
            yarn_scale=cfg.yarn_scale,
            yarn_beta=cfg.yarn_beta,
            yarn_orig_max_seq_length=cfg.yarn_orig_max_seq_length,
            gated_delta_channel_wise=cfg.attn.gated_delta_channel_wise,
            aligned_training=cfg.aligned_training,
            dim_wise_rope=cfg.dim_wise_rope,
            head_temp=cfg.attn.head_temp,
            value_relative_coding=cfg.attn.value_relative_coding,
            value_relative_safe_pow=cfg.attn.value_relative_safe_pow,
            value_relative_matmul=cfg.attn.value_relative_matmul,
            rwkv7=cfg.attn.rwkv7,
            intra_hybrid_rope=cfg.attn.intra_hybrid_rope,
            intra_hybrid_ratio=cfg.attn.intra_hybrid_ratio,
            gpas=cfg.attn.gpas,
            gpas_alpha_init=cfg.attn.gpas_alpha_init,
            alibi_learnable=cfg.attn.alibi_learnable,
            alibi_mem_offset=cfg.attn.alibi_mem_offset,
            kv_cache_int8=cfg.attn.kv_cache_int8,
            gated_delta_chunk_scan=cfg.attn.gated_delta_chunk_scan,
            gated_delta_chunk_size=cfg.attn.gated_delta_chunk_size,
            early_exit=cfg.early_exit,
            early_exit_layers=cfg.early_exit_layers,
            early_exit_threshold=cfg.early_exit_threshold,
            early_exit_loss_weight=cfg.early_exit_loss_weight,
            moe=cfg.moe,
            moe_num_experts=cfg.moe_num_experts,
            moe_top_k=cfg.moe_top_k,
            moe_load_balance_weight=cfg.moe_load_balance_weight,
            moe_router_z_loss_weight=cfg.moe_router_z_loss_weight,
            moe_router_noise=cfg.moe_router_noise,
            moe_layers=cfg.moe_layers,
            controller=cfg.controller,
            controller_dim=cfg.controller_dim,
            controller_heads=cfg.controller_heads,
            controller_layers=cfg.controller_layers,
            controller_mem_slots=cfg.controller_mem_slots,
            controller_direction=cfg.controller_direction,
            controller_film=cfg.controller_film,
            controller_memory_compress=cfg.controller_memory_compress,
            controller_direction_causal=cfg.controller_direction_causal,
            controller_chunk_scan=cfg.controller_chunk_scan,
            controller_chunk_size=cfg.controller_chunk_size,
            controller_input_source=cfg.controller_input_source,
            controller_pos_period=cfg.controller_pos_period,
            controller_causal_memory=cfg.controller_causal_memory,
            controller_gate=cfg.controller_gate,
            controller_gate_cost=cfg.controller_gate_cost,
            controller_gate_hard=cfg.controller_gate_hard,
            controller_gate_force_open=cfg.controller_gate_force_open,
            controller_gate_force_close=cfg.controller_gate_force_close,
            controller_gate_norm=cfg.controller_gate_norm,
            controller_gate_zcap=cfg.controller_gate_zcap,
            controller_gate_bias_init=cfg.controller_gate_bias_init,
            controller_update_gate=cfg.controller_update_gate,
            controller_update_cost=cfg.controller_update_cost,
            controller_update_force_open=cfg.controller_update_force_open,
            controller_update_force_close=cfg.controller_update_force_close,
            controller_signal_norm=cfg.controller_signal_norm,
            attn_soft_window=cfg.attn_soft_window,
            attn_soft_window_tau=cfg.attn_soft_window_tau,
            attn_soft_window_jitter=cfg.attn_soft_window_jitter,
            attn_window_cost=cfg.attn_window_cost,
            block_summary=cfg.block_summary,
            block_summary_size=cfg.block_summary_size,
            block_summary_dim=cfg.block_summary_dim,
            block_summary_decay=cfg.block_summary_decay,
            block_summary_max_blocks=cfg.block_summary_max_blocks,
            layer_skip_gate=cfg.layer_skip_gate,
            layer_skip_cost=cfg.layer_skip_cost,
            layer_skip_force_open=cfg.layer_skip_force_open,
            layer_skip_force_close=cfg.layer_skip_force_close,
            attn_head_gate=cfg.attn_head_gate,
            attn_head_gate_cost=cfg.attn_head_gate_cost,
            attn_head_force_open=cfg.attn_head_force_open,
            attn_head_force_close=cfg.attn_head_force_close,
            vrc_gate=cfg.vrc_gate,
            vrc_gate_cost=cfg.vrc_gate_cost,
            vrc_force_open=cfg.vrc_force_open,
            vrc_force_close=cfg.vrc_force_close,
        )

    def set_enhancements_active(self, spec):
        """运行时开关（按开关粒度）：`spec=True/False` 全开/全关；`spec=dict` 按键更新。
        用于"交替/分段增强"训练（关闭则跳过对应增强，恒等）。"""
        # 模型级特性（layer_film / input_highway / controller / char_merge / controller_film）开关
        if isinstance(spec, bool):
            self._rt_layer_film = spec and self.layer_film_enabled
            self._rt_input_highway = spec and self.input_highway_enabled
            self._rt_controller = spec and self.controller_enabled
            self._rt_char_merge = spec and self.char_merge_enabled
            self._rt_controller_film = spec and self.controller_film_enabled
        elif isinstance(spec, dict):
            if 'controller_film' in spec:
                self._rt_controller_film = bool(spec['controller_film']) and self.controller_film_enabled
            if 'char_merge' in spec:
                self._rt_char_merge = bool(spec['char_merge']) and self.char_merge_enabled
            if 'layer_film' in spec:
                self._rt_layer_film = bool(spec['layer_film']) and self.layer_film_enabled
            if 'input_highway' in spec:
                self._rt_input_highway = bool(spec['input_highway']) and self.input_highway_enabled
            if 'controller' in spec:
                self._rt_controller = bool(spec['controller']) and self.controller_enabled
        # 块级特性（residual_gate/hybrid_gate/highway_gate/qk_norm/attn_temp）开关
        for blk in self.blocks:
            blk.set_enhancements_active(spec)

    def set_gradient_checkpointing(self, enabled: bool):
        """统一开关梯度检查点（同步到各 block；torch.compile 路径应设为 False）。"""
        self.gradient_checkpointing = enabled
        for blk in self.blocks:
            blk.gradient_checkpointing = enabled

    def set_skip_active(self, active: bool = True):
        """统一开关跳过层门控（同步到各 block）。"""
        for blk in self.blocks:
            blk.set_skip_active(active)

    def set_ngram_fusion_active(self, active: bool = True):
        """运行时开关 n-gram 神经融合（训练全开、推理可按需关）。"""
        self._ngram_fusion_active = bool(active) and self.ngram_fusion_enabled

    @property
    def temperature_applied(self) -> bool:
        """单一事实来源：forward 是否已对主干 logits 应用过温度（采样端据此不再除 τ）。

        此前 generate.py:189 用 `enabled and _ngram_fusion_active`、transformer.py:1830/1856
        只用 `ngram_fusion_enabled`——两式不一致，set_ngram_fusion_active(False) 时
        model.generate 会错误地认为温度未应用。统一为本属性（与 forward 实际分支
        `:1700` 同式）。"""
        return bool(self.ngram_fusion_enabled) and bool(getattr(self, '_ngram_fusion_active', True))

    def set_ngram_gate_scale(self, scale: float):
        """推理期总闸：用户在 (0, 1+] 间缩放门控输出（1.0=模型自决，0=拔掉 n-gram）。"""
        self.ngram_gate_scale = float(scale)

    def compute_complexity(self) -> torch.Tensor:
        """阶段6/8：计算当前模型结构的"激活复杂度"标量（用于复杂度奖励正则）。

        各激活组件的归一化成本累加：
          - 未跳过的层才计入（skip_gate≈0 则该层成本趋零）；
          - 线性注意力成本低于 softmax 注意力（约 0.3x）；
          - 滑动窗口越小成本越低（window/max_seq_length）；learn_window 时用连续软窗口
            sigmoid(log_window)*window_base 参与成本，使复杂度奖励可经梯度调节可学窗口；
          - 记忆槽越多成本越高（memory_size/max_seq_length）。
        返回值随可学参数（skip_gate / mixer_gate / log_window）变化，可导。
        """
        total = torch.tensor(0.0, device=self.embedding.weight.device)
        for blk in self.blocks:
            # 跳过层：skip_gate→(0,1)，≈0 则该层不计入
            if getattr(blk, 'skip_enabled', False):
                keep = torch.sigmoid(blk.skip_gate).sum()
            else:
                keep = torch.ones(1, device=total.device).sum()
            layer_cost = keep
            # mixer：线性注意力更省（约 0.3x）。hybrid 按 mixer_gate 比例插值；
            # 纯 linear mixer（self.attn 即 LinearAttention、linear_attn 为 None）直接 0.3x 折扣。
            if getattr(blk, 'linear_attn', None) is not None:
                mg = torch.sigmoid(blk.mixer_gate).sum()
                # R33 常量折叠：mg*1 + (1-mg)*0.3 = 0.3 + 0.7*mg，5→2 算子（省 3）
                attn_cost = 0.3 + 0.7 * mg
                layer_cost = layer_cost * attn_cost
            elif hasattr(blk, 'attn') and isinstance(blk.attn, LinearAttention):
                layer_cost = layer_cost * 0.3
            # 窗口成本：相对 max_seq_length。learn_window 时用连续软窗口
            # (sigmoid(log_window)*window_base) 参与成本计算，使复杂度奖励能经梯度
            # 调节可学窗口（离散 window 经 round(exp) 不可导，故走软代理）。
            eff_window = 0
            if hasattr(blk, 'attn') and getattr(blk.attn, 'learn_window', False):
                eff_window = (torch.sigmoid(blk.attn.log_window) * blk.attn.window_base)
            elif hasattr(blk, 'attn') and getattr(blk.attn, 'window', 0) > 0:
                eff_window = min(blk.attn.window, self.max_seq_length)
            elif hasattr(blk, 'attn') and isinstance(blk.attn, LinearAttention) and getattr(self, 'attn_window', 0) > 0:
                # 线性注意力同样处理窗口内 token，按模型配置窗口计成本（再乘 0.3x 折扣）
                eff_window = min(self.attn_window, self.max_seq_length)
            if isinstance(eff_window, torch.Tensor) or (isinstance(eff_window, int) and eff_window > 0):
                wcost = eff_window / max(self.max_seq_length, 1)
                layer_cost = layer_cost * wcost
            total = total + layer_cost
        # 记忆预算：记忆槽数相对序列长度
        if self.memory_enabled and self.memory_size > 0:
            total = total + torch.tensor(self.memory_size / max(self.max_seq_length, 1),
                                         device=total.device)
        return total

    def gate_cost_loss(self) -> Optional[torch.Tensor]:
        """10-20 R60：门成本罚 Σ_名 gate_costs[名]·mean(g)，g 为本次前向登记的门值（带梯度）。

        与 compute_complexity（结构成本，和输入无关）分开：这里随输入变，只罚本步真正跑了的门；
        本步没有门登记（门控关 / 交替训练的 Controller 关步）返回 None。
        R65 软窗口另加 Σ_层 attn_window_cost/层数·mean_h(w_h)/max_seq_length（不含训练抖动）。
        """
        total: Optional[torch.Tensor] = None
        for name, g in self._gate_values.items():
            cost = self.gate_costs.get(name, 0.0)
            if cost > 0:
                term = cost * g.float().mean()
                total = term if total is None else total + term
        if self._soft_window_layers and self.attn_window_cost > 0:
            per = self.attn_window_cost / (len(self._soft_window_layers) * max(self.max_seq_length, 1))
            term = per * sum(m.soft_window_widths().mean() for m in self._soft_window_layers)
            total = term if total is None else total + term
        return total

    def soft_window_mean(self) -> Optional[float]:
        """R65：各软窗口层各头窗口宽的平均（日志用，会同步）；没开软窗口返回 None。"""
        if not self._soft_window_layers:
            return None
        with torch.no_grad():
            return float(torch.stack([m.soft_window_widths().mean() for m in self._soft_window_layers]).mean())

    @staticmethod
    def _ctrl_sig_norm(t: torch.Tensor, log_scale: torch.Tensor) -> torch.Tensor:
        """R61 信号定模长：末维 RMS 归一后乘 exp(log_scale)。"""
        inv = torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(t.dtype)
        return t * inv * log_scale.exp().to(t.dtype)

    def gate_means(self) -> Dict[str, torch.Tensor]:
        """本次前向各门的平均门值（detach，0 维张量；取数时才同步）。"""
        return {k: v.detach().float().mean() for k, v in self._gate_values.items()}

    def set_kv_window_trim(self, on: bool = True) -> int:
        """10-20：增量解码时滑窗注意力层的 KV cache 只留最近 window 个 token（输出不变，省内存和掩码 /
        ALiBi 计算）。缓存长度不再等于已处理 token 数，RoPE / Controller 的绝对位置改由 _kv_abs_pos 计数。
        返回实际会裁的层数（全局层、MLA、rel_bias、retrieval_full 层不裁）。"""
        on = bool(on)
        n = 0
        for m in self.modules():
            if isinstance(m, SlidingWindowCausalSelfAttention):
                m.kv_window_trim = on
                n += int(on and (m.window > 0 or m.soft_window) and not m.retrieval_full
                         and not m.rel_bias and not m.mla_kv_enabled)
        self._kv_window_trim = on
        return n

    def max_complexity(self) -> float:
        """阶段8.2：结构复杂度的理论上限（所有层全保留、窗口取最大、含记忆），用作
        hinge 预算约束的归一化分母。纯 Python 标量，无张量、不参与反向。"""
        full = float(len(self.blocks))
        if self.memory_enabled and self.memory_size > 0:
            full += self.memory_size / max(self.max_seq_length, 1)
        return full

    def prune_layers(self, threshold: float = 0.5):
        """阶段8.2：推理期静态剪枝——跳过 skip_gate 概率 > threshold 的层（sigmoid 直阈）。

        skip_gate 经 straight-through 训练后，推理时把"几乎必跳过"的层直接移除，
        实现真实的推理提速（不止是软正则）。置 threshold<=0 取消剪枝（全保留）。

        实现契约（M2，与代码一致）：本方法**不删除任何参数**，只把命中层的索引记进
        ``self._pruned_layers``；由 forward 里 `not training and i in _pruned_layers`
        走 continue 短路（该层不前向、输出=输入）。因此：
          - 推理确实省算力，但显存/权重体积不变（参数仍在 state_dict 里）；
          - 被剪层既不写 MemoryBank 也不消费（跳过发生在 block 调用前），
            与训练期"每层都写"的记忆流水线不对称，改此阈值须回归记忆相关测试。

        返回被剪掉的层索引列表。
        """
        self._prune_threshold = float(threshold)
        # threshold<=0 = 取消剪枝（见 docstring）。sigmoid 恒 >0，原实现会把所有
        # skip 层记进返回值、却把 _pruned_layers 置空 → 返回值与实际剪枝状态自相矛盾，
        # 上层据返回值打印的"已跳过 N 层"是误报。提前返回使两者一致（M2）。
        if threshold <= 0:
            self._pruned_layers = set()
            return []
        pruned = []
        for i, blk in enumerate(self.blocks):
            if getattr(blk, 'skip_enabled', False):
                p = float(torch.sigmoid(blk.skip_gate).item())
                if p > threshold:
                    pruned.append(i)
        self._pruned_layers = set(pruned)
        return pruned

    def _init_weights(self):
        # R42: embedding 先于 Linear 循环初始化——Controller 共享 embedding 且其额外
        # Linear 层会在 modules() 遍历时消耗 RNG，先初始化 embedding 保证 controller=True
        # 与 controller=False 时 Generator 权重逐位一致（中性起步 parity 可测）。
        nn.init.normal_(self.embedding.weight, 0, 0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.02)
                if m.bias is not None:
                    # CharMergeLayer 的 gate.bias 有专用初始化（-1.0 → sigmoid≈0.27，初期少融合），
                    # 跳过通用零初始化以保留该设计意图。
                    if not (hasattr(self, 'char_merge') and m is getattr(self.char_merge, 'gate', None)):
                        nn.init.zeros_(m.bias)
        # SSM 模块用更专业的初始化覆盖通用初始化
        # R37: isinstance 而非 type(m) is——MambaSSMWithCAST 是子类，type 精确匹配会漏掉，
        # 其 dt_proj.bias=0（非 0.1）且 cast_delta_proj 零初始化设计意图被通用 N(0,0.02) 覆盖。
        for m in self.modules():
            if isinstance(m, MambaSSM):
                m.proper_init()

    def _apply_specialized_inits(self):
        """重新应用被 _init_weights 通用 N(0,0.02)/zeros 覆盖的专用初始化。

        历史 bug：cross_ssm_proj / cross_router.routers 在 __init__ 中先做专用初始化
        （zero weight / bias=-3），随后 _init_weights 遍历所有 nn.Linear 用通用分布
        覆盖，导致弱注入设计意图失效（cross_router.bias 由 -3→0，sigmoid 由 0.05→0.5）。
        此方法在 _init_weights 之后调用，恢复专用初始化。
        """
        # R59 controller_gate_proj: weight=0, bias=0 → g=0.5
        if getattr(self, 'controller_gate_enabled', False):
            nn.init.zeros_(self.controller_gate_proj.weight)
            nn.init.constant_(self.controller_gate_proj.bias, self.controller_gate_bias_init)
        # cross_ssm_proj.weight=0（弱注入，开始时不影响模型）
        if self.cross_ssm_transfer and hasattr(self, 'cross_ssm_proj'):
            nn.init.zeros_(self.cross_ssm_proj.weight)
        # cross_router.routers: weight=0, bias=-3（sigmoid≈0.05 弱注入）
        if hasattr(self, 'cross_router'):
            for r in self.cross_router.routers:
                if isinstance(r, nn.Linear):
                    nn.init.zeros_(r.weight)
                    nn.init.constant_(r.bias, -3.0)
        # progressive_residual: 残差门控按 1/sqrt(depth) 衰减
        # - 静态 residual_gate 模式：缩放 sub1_gate/ffn_gate（乘性门）
        # - highway_gate 模式：缩放 sub1_highway/ffn_highway 的 bias（sigmoid 前缩放，
        #   bias=3/sqrt(d) → sigmoid 衰减，等效深层残差更小）
        # 注意：highway bias 缩放必须在 highway_gate init 之后执行（否则被覆盖）
        if self.progressive_residual:
            for i, blk in enumerate(self.blocks):
                if i > 0:
                    g = 1.0 / math.sqrt(i + 1)
                    with torch.no_grad():
                        if hasattr(blk, 'sub1_gate'):
                            blk.sub1_gate.fill_(g)
                        if hasattr(blk, 'ffn_gate'):
                            blk.ffn_gate.fill_(g)
        # layer_film_projs: weight=0, bias=0 → γ=β=0 → 恒等（向后兼容）
        if self.layer_film_enabled:
            for proj in self.layer_film_projs:
                if isinstance(proj, nn.Linear):
                    nn.init.zeros_(proj.weight)
                    nn.init.zeros_(proj.bias)
        # highway_gate: highway_gates/ffn_highway weight=0, bias=3.0
        # → sigmoid(3)≈0.95 → x + 0.95·f(x) ≈ 原 residual_gate=1.0 行为
        # progressive_residual + highway_gate 组合：bias=3.0/sqrt(depth)（深层衰减）
        # R32 合并：非 hybrid 块用 highway_gates（2 维输出），hybrid 块用 ffn_highway（1 维）
        for i, blk in enumerate(self.blocks):
            if getattr(blk, 'highway_gate_enabled', False):
                # layer 0 不衰减（bias=3.0），layer i>0 按 1/sqrt(depth) 衰减
                bias_val = 3.0 if i == 0 or not self.progressive_residual else 3.0 / math.sqrt(i + 1)
                if hasattr(blk, 'highway_gates'):
                    # 合并的 highway_gates：weight=0, bias=[bias_val, bias_val]
                    # nn.init.constant_ 把 (2,) bias 两维都设为 bias_val
                    nn.init.zeros_(blk.highway_gates.weight)
                    nn.init.constant_(blk.highway_gates.bias, bias_val)
                if hasattr(blk, 'ffn_highway'):
                    nn.init.zeros_(blk.ffn_highway.weight)
                    nn.init.constant_(blk.ffn_highway.bias, bias_val)
        # 第十四轮：input_highway 专用初始化
        # proj weight=0（弱注入，开始时 proj(x0)=0 不影响模型）
        # gate bias=-3（sigmoid≈0.05，逐层逐渐学习该注入多少原始信号）
        if self.input_highway_enabled:
            nn.init.zeros_(self.input_highway_proj.weight)
            for gate in self.input_highway_gates:
                if isinstance(gate, nn.Linear):
                    nn.init.zeros_(gate.weight)
                    nn.init.constant_(gate.bias, -3.0)
        # 第十五轮：GatedDeltaNet 专用初始化重置
        # alpha_beta_proj（R31 合并自 alpha_proj/beta_proj）在 __init__ 中已做 zero weight +
        # 专用 bias（前 _gate_out 维 alpha_init，后 _gate_out 维 beta_init），但 _init_weights
        # 遍历 nn.Linear 时用 N(0,0.02) 覆盖了 weight，用 zeros 覆盖了 bias。
        # 此处按 GatedDeltaNet 设计意图恢复：weight=0（弱门控，逐 token 由模型自决），
        # bias 前 _gate_out 维 alpha_init（sigmoid≈0.12 弱遗忘起步）/ 后 _gate_out 维 beta_init
        # （sigmoid≈0.88 强写入起步）。
        # 同时重置 SlidingWindowCausalSelfAttention.output_gate（weight=0, bias=0 → sigmoid=0.5 半通起步）。
        for blk in self.blocks:
            attn = getattr(blk, 'attn', None)
            if attn is None:
                continue
            if hasattr(attn, 'alpha_beta_proj'):
                nn.init.zeros_(attn.alpha_beta_proj.weight)
                _g = getattr(attn, '_gate_out', None)
                if _g is not None:
                    _bias = torch.empty(2 * _g, dtype=attn.alpha_beta_proj.bias.dtype,
                                         device=attn.alpha_beta_proj.bias.device)
                    _bias[:_g].fill_(self._delta_alpha_init)
                    _bias[_g:].fill_(self._delta_beta_init)
                    with torch.no_grad():
                        attn.alpha_beta_proj.bias.copy_(_bias)
            if getattr(attn, 'output_gate_enabled', False) and hasattr(attn, 'output_gate'):
                nn.init.zeros_(attn.output_gate.weight)
                nn.init.zeros_(attn.output_gate.bias)
            # 第二十一轮：RWKV-7 z_proj 专用初始化重置
            # z_proj: weight=0, bias=-3（sigmoid≈0.05 弱扰动起步）
            # b_proj 不归零：b=0→bTS=0→rank-1=0→梯度=0 数学死锁，用通用 N(0,0.02) 即可
            if getattr(attn, 'rwkv7_enabled', False):
                nn.init.zeros_(attn.z_proj.weight)
                nn.init.constant_(attn.z_proj.bias, -3.0)
        # R42: Controller 控制信号投影零初始化（中性起步，Controller 不干预 Generator）
        # 必须在 _init_weights 之后调用（Controller 子模块也已被通用 N(0,0.02) 覆盖）
        if self.controller_enabled:
            self.controller._apply_neutral_inits()
            # R61 定模长：零初始化的信号归一后梯度 ~1/√eps 会吃满梯度裁剪，改回 N(0,0.02)；起步强度由 log_scale 定
            if getattr(self, 'controller_signal_norm', False):
                c = self.controller
                projs = [p for p in getattr(c, 'film_projs', []) if isinstance(p, nn.Linear)]
                if getattr(c, 'use_direction', False):
                    projs.append(c.direction_proj)
                for p in projs:
                    nn.init.normal_(p.weight, std=0.02)

    def tie_weights(self):
        """重新绑定 output_head 和 embedding 的权重（在 .to(device) 后调用以确保共享生效）。"""
        if self._tie_weights:
            self.output_head.weight = self.embedding.weight

    def to(self, *args: Any, **kwargs: Any):
        """重写 to() 方法，在设备迁移后自动重新绑定权重共享。"""
        module = super().to(*args, **kwargs)
        if self._tie_weights:
            self.output_head.weight = self.embedding.weight
        # 第十四轮：shared_alibi 在 .to(device) 后重新绑定共享
        # PyTorch _apply 遍历每个 module 独立处理 buffer，会打破 alibi_slopes 的对象共享
        # （数值仍正确，但失去减参优势）。重新绑定恢复共享关系。
        if self.shared_alibi_enabled:
            _shared = None
            for blk in self.blocks:
                if hasattr(blk, 'attn') and hasattr(blk.attn, 'alibi_slopes'):
                    if _shared is None:
                        _shared = blk.attn.alibi_slopes
                    else:
                        blk.attn.alibi_slopes = _shared
        return module

    def forward(self, src: torch.Tensor, past_key_values: Optional[List[Optional[Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor], Optional[torch.Tensor]]]]] = None, use_cache: bool = False, intuition: Optional[torch.Tensor] = None, igmcg_force_off: bool = False, temperature: float = 1.0, targets: Optional[torch.Tensor] = None, controller_state: Optional[List] = None, return_controller_state: bool = False) -> Tuple[torch.Tensor, Optional[List[Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor], Optional[torch.Tensor]]]]]:
        # src: (batch, seq_len)；RoPE 在注意力内部按位置旋转，无需外部 PE
        # 阶段8.7 IGMCG 2.0：intuition 为 (B,7) 连续直觉向量（训练期可作为条件输入，推理期可选）；
        # igmcg_force_off 用于训练期 IGMCG-SEL（随机整批关闭 IGMCG 引导，让模型学"何时用"）。
        # R36-5: targets (B,T) 仅训练期用于出口层辅助 CE 损失；None 时不计算 aux loss（向后兼容）。
        # 早退（推理 eval+use_cache=False）不需要 targets，仅检查置信度阈值。
        x = self.embedding(src) * math.sqrt(self.embedding_dim)
        x = self.drop(x)
        if past_key_values is None:
            past_key_values = [None] * len(self.blocks)
        # 将旧元组包装为 BlockState（向后兼容：from_tuple 处理 None 和旧格式）
        block_states = [BlockState.from_tuple(pk) for pk in past_key_values]
        presents: List[Optional[BlockState]] = []
        start_pos = 0
        if use_cache:
            for bs in block_states:
                if bs is not None and bs.attn_kv is not None:
                    start_pos = bs.start_pos
                    break
            if self._kv_window_trim:
                # KV 裁窗口后缓存长度 ≠ 已处理 token 数：新序列从 0 计，之后每步累加本步长度
                if all(bs is None for bs in block_states):
                    self._kv_abs_pos = 0
                start_pos = self._kv_abs_pos
                self._kv_abs_pos = start_pos + src.size(1)
        ssm_states: List[Optional[torch.Tensor]] = []
        ssm_conv_states: List[Optional[torch.Tensor]] = []
        if use_cache:
            for bs in block_states:
                ssm_states.append(bs.ssm_hidden if bs is not None else None)
                ssm_conv_states.append(bs.ssm_conv if bs is not None else None)
        else:
            ssm_states = [None] * len(self.blocks)
            ssm_conv_states = [None] * len(self.blocks)

        # 可学习压缩记忆：每个样本独立槽。重置时机：
        #  - 训练/全量前向（use_cache=False）：每 batch 独立，首步重建；
        #  - 增量解码首步（use_cache=True 且 past_key_values 为空）：新序列起点，重建；
        #  - 增量解码后续步（use_cache=True 且已有 past）：保留记忆并持续累积，
        #    否则生成期每步 reset 会让记忆只剩当前 token，与训练行为（整条序列累积）脱节。
        memory = None
        # 新序列起点判定：非缓存全量前向，或缓存解码且尚无任何 past（即首个生成步）。
        # 注意 past_key_values 是空列表 [None]*N 而非 None，故需逐个判空；否则训练后
        # 同一实例直接 generate 会沿用训练期的 batch 大小槽，导致形状不匹配。
        is_fresh = (not use_cache) or all(pk is None for pk in past_key_values)
        if self.memory_enabled:
            memory = self.memory_bank
            if is_fresh or memory.slots.shape[0] != x.size(0):
                # 首步重建记忆槽：用记忆库权重所在设备（DML 别名 privateuseone:0 的权威设备），
                # 避免后续热路径每步因 x.device 被剥索引而触发 .to() 拷贝。
                memory.reset(x.size(0), self.memory_bank.compress.weight.device, x.dtype)
        # 回审修复：新序列首步清理所有跨序列缓存（无论 memory 是否启用）：
        # - 注意力掩码缓存（_bias_cache/_mask 按大 T 构建，解码首步 T 不同）
        # - ALiBi 距离缓存（增量解码期每步 start_pos/Tkv 唯一，无限增长致 OOM）
        # - input_highway x0_proj 缓存（上次 generate() 残留，batch_size 相同则误复用）
        if is_fresh:
            for blk in self.blocks:
                if hasattr(blk, 'attn'):
                    blk.attn._bias_key = None
                    blk.attn._cached_T = -1
                    if hasattr(blk.attn, '_alibi_dist_cache'):
                        blk.attn._alibi_dist_cache.clear()
            self._cached_x0_proj = None
            # R42 + M9: 新序列首步复位全部跨序列状态（n-gram 滚动缓冲 + Controller
            # past_kv），统一走 reset_ngram_state()——它就是为"集中管理"而存在的。
            # 此前 is_fresh 只复位 _controller_past：绕过 generate() 的显式
            # reset_ngram_state() 直接调 forward(use_cache=True) 的代码，新序列首步
            # 会把上一序列的 token 尾巴喂进 logprob_orders_incremental（跨序列串扰）。
            self.reset_ngram_state()
        # 学习型分词：字符级序列融合为词表示（门控卷积，受 LM loss 监督）。
        # 位置刻意放在上面 is_fresh 块**之后**：CharMerge 开启增量滚动缓冲时持有
        # 跨步状态，必须先由 reset_ngram_state() 清空（新序列起点），再吃本步输入。
        # 若像旧码那样排在 embedding 之后立刻调用，is_fresh 里那次复位会把刚积累
        # 的前 pad 个历史抹掉 → 第 1、2 个 token 的卷积窗口退回 [0,0,x_t]
        # （实测 logits max diff ≈ 4e-2，且只在前 pad 步出现，kernel=3 → pad=2）。
        # 关掉缓冲时该层无状态，此调用前后移对结果**逐位无影响**。
        # 前后两处之间只有 memory.reset / attn 缓存清理 / reset_ngram_state()，
        # 三者都只读 x 的 shape、dtype、device，不改 x 的值，故等价。
        if self.char_merge_enabled and self._rt_char_merge:
            x = self.char_merge(x)
        # R42: Controller/Generator 双模型——跑 Controller 产出控制信号条件化 Generator。
        # _rt_controller=False 时跳过（SEL 交替训练恒等），信号全 None。
        # Controller 共享 Generator embedding，自己跑 token_ids → 控制信号。
        # 增量解码：_controller_past 跨步保留（与 block past_key_values 同生命周期）。
        ctrl_mem_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        ctrl_film: Optional[List] = None
        ctrl_direction: Optional[torch.Tensor] = None
        # 10-20 TBPTT：controller_state = 上一段控制器末状态（训练全量前向，段内 start_pos=0）；
        # return_controller_state=True 时末状态存 self._controller_state_out，控制器关的步也在
        # no_grad 下推进状态（让下一段接得上）。
        self._controller_state_out = None
        self._ctrl_gate_last = None
        self._gate_values = {}

        def _run_controller(ctrl_input: Optional[torch.Tensor] = None):
            nonlocal ctrl_mem_kv, ctrl_film, ctrl_direction, x
            if self._rt_controller:
                ctrl_pos = start_pos
                if self.controller_pos_period > 0 and self._controller_past is not None:
                    ctrl_pos = start_pos % self.controller_pos_period
                ctrl_signals, ctrl_presents = self.controller(
                    src, past_kv=self._controller_past, use_cache=use_cache, start_pos=ctrl_pos,
                    init_state=controller_state, external_input=ctrl_input)
                if return_controller_state:
                    self._controller_state_out = ctrl_signals.state
                if use_cache:
                    self._controller_past = ctrl_presents
                ctrl_mem_kv = ctrl_signals.mem_kv
                ctrl_film = ctrl_signals.film_per_layer if self._rt_controller_film else None
                ctrl_direction = ctrl_signals.direction
                # ③ 生成方向偏置（init=0 中性）：旧版 (B,D) broadcast over T；
                # controller_direction_causal 下已是逐位置 (B,T,D)
                if ctrl_direction is not None and ctrl_direction.dim() == 2:
                    ctrl_direction = ctrl_direction.unsqueeze(1)
                if ctrl_direction is not None and self.controller_signal_norm:
                    ctrl_direction = self._ctrl_sig_norm(ctrl_direction, self.ctrl_dir_log_scale)
                # R59 门控：direction 推迟到第 0 层之后（×g）加，见下方循环
                if ctrl_direction is not None and not self.controller_gate_enabled:
                    x = x + ctrl_direction
                if ctrl_signals.update_prob is not None:
                    self._gate_values['ctrl_update'] = ctrl_signals.update_prob  # R66 成本按更新概率罚
            elif return_controller_state:
                with torch.no_grad():
                    self._controller_state_out = self.controller(
                        src, init_state=controller_state, external_input=ctrl_input)[0].state

        # 默认 'embedding'：与旧版逐位一致（层循环前跑控制器）。
        # 'block0'：推迟到层循环 i==1 处，读主干第 0 层上下文输出（见下）。
        if self.controller_enabled and self.controller_input_source == 'embedding':
            _run_controller()
        ctrl_gate_pending = self.controller_gate_enabled and self.controller_enabled and self._rt_controller
        if self._head_gate_layers:
            self._gate_values['head'] = torch.sigmoid(torch.stack([m.head_gate_z for m in self._head_gate_layers]))
        if self._vrc_gate_layers:
            self._gate_values['vrc'] = torch.sigmoid(torch.cat([m.vrc_gate_z for m in self._vrc_gate_layers]))
        layer_skip_p: List[torch.Tensor] = []

        # 第十一轮：跨层稀疏路由——收集每层输出供后续层 top-k 路由（残差注入）。
        # 仅 cross_layer_routing=True 且 num_layers>1 时启用（cross_router 已在 __init__ 创建）。
        prev_outputs: List[torch.Tensor] = []
        # 第十二轮：层间 SSM 状态传递——跟踪前一个 hybrid 块的输出
        prev_hybrid_x: Optional[torch.Tensor] = None
        # 第十四轮：输入全局高速公路——每层注入当前位置的 embedding 输出 x0。
        # 【11-29 修正】原实现在增量解码后续步用首步 prompt 的 mean-pool 作为 x0，
        # 与训练期逐 token x0 注入语义不一致（r83a 生成乱码、loss 反而更低即是该 train/infer mismatch）。
        # 现在无论全量/增量，x0 恒为当前步 x（形状天然 [B,T,D]，T=1 时无需广播），与训练完全对齐。
        x0 = x if self.input_highway_enabled else None
        # input_highway_proj(x0) 在层循环外算一次，避免每层重复 GEMM。
        x0_proj = self.input_highway_proj(x0) if x0 is not None else None
        # 第十四轮：层间对比绑定——训练期累积相邻层余弦相似度损失
        # 第二十轮：DALA 升级——aligned_training=True 时对齐目标从 x_{i-1} 改为
        # α_i*x_{i-1} + (1-α_i)*x0（浅层对齐 x0 保原始信号，深层对齐前层促平滑演化）
        _dala_active = self.training and (self.layer_contrastive_enabled or self.aligned_training_enabled)
        if _dala_active:
            self._contrastive_loss = x.new_zeros(())
            _prev_layer_out = x.detach()
            _dala_x0 = x.detach() if self.aligned_training_enabled else None  # embedding 输出
        else:
            self._contrastive_loss = None
            _prev_layer_out = None
            _dala_x0 = None
        # R36-5: 重置提前退出辅助损失——仅训练期 + targets 提供时计算（eval/use_cache 不计算）
        if self.early_exit_enabled and self.training and targets is not None:
            self._early_exit_aux_loss = x.new_zeros(())
        else:
            self._early_exit_aux_loss = None
        # R36-6: 重置 MoE 辅助损失——仅训练期 + MoE 启用时累积（MoELayer 仅训练期计算）
        # eval/推理 MoELayer.last_*_loss 为 None，此处置 None 与之对齐，省算力。
        if self.moe_enabled and self.training and self.moe_layer_set:
            self._moe_load_balance_loss = x.new_zeros(())
            self._moe_z_loss = x.new_zeros(())
        else:
            self._moe_load_balance_loss = None
            self._moe_z_loss = None
        ctrl_g: Optional[torch.Tensor] = None
        for i, block in enumerate(self.blocks):
            # 12-23 能力候选：block0 源——第 0 层已跑完，此刻把其上下文输出喂给控制器
            if self.controller_enabled and self.controller_input_source == 'block0' and i == 1:
                _run_controller(x)
                # 'embedding' 源在层循环前把 direction 加到 x（也进入 x0 / _dala_x0）；
                # 'block0' 源在 i==1 才加，需把同一增量补过去，保持两源除控制器输入外口径一致。
                if not self.controller_gate_enabled and ctrl_direction is not None:
                    if x0 is not None:
                        x0 = x0 + ctrl_direction
                        x0_proj = self.input_highway_proj(x0)
                    if _dala_x0 is not None:
                        _dala_x0 = _dala_x0 + ctrl_direction.detach()
            # R59：第 0 层输出算总门 g (B,T,1)；direction ×g 加到第 1 层输入，之后各层 FiLM / mem_kv 共用 g
            if ctrl_gate_pending and i == 1:
                ctrl_gate_pending = False
                gin = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) if self.controller_gate_norm else x
                z = self.controller_gate_proj(gin)
                if self.controller_gate_zcap > 0:  # R70：|z|→c 时梯度→0，直通梯度不能再把 z 推到无界
                    z = self.controller_gate_zcap * torch.tanh(z / self.controller_gate_zcap)
                if self._gate_diag:
                    # 区间累计（训练循环打印后清空）：z 取最小 / 最大，门输入 RMS 取最大；只存张量不同步
                    zd = z.detach()
                    cur = (zd.min(), zd.max(), x.detach().pow(2).mean().sqrt())
                    prev = self._gate_diag_vals
                    self._gate_diag_vals = cur if prev is None else (
                        torch.minimum(prev[0], cur[0]), torch.maximum(prev[1], cur[1]),
                        torch.maximum(prev[2], cur[2]))
                p_gate = torch.sigmoid(z)
                # = logsigmoid(z)；softplus_safe：DML softplus 反向在输入 >88 出 nan（r64 z 到 −91.8）
                log_g = -softplus_safe(-z)
                if self.controller_gate_hard:
                    # R61：训练 Gumbel-sigmoid 采样，评测确定性 z>0；前向 0/1，反向走 sigmoid 梯度（直通）
                    if self.training:
                        u = torch.rand_like(z).clamp_(1e-6, 1.0 - 1e-6)
                        s = torch.sigmoid(z + torch.log(u) - torch.log1p(-u))
                    else:
                        s = p_gate
                    h = (s > 0.5).to(z.dtype)
                    ctrl_g = h + (s - s.detach())  # 括号保证前向严格 0/1
                    log_g = (h - 1.0) * 30.0 + (log_g - log_g.detach())  # 开 0 / 关 −30，梯度同软门
                else:
                    ctrl_g = p_gate
                fo, fc = self.controller_gate_force_open, self.controller_gate_force_close
                if self.training and fo + fc > 0:
                    # R64：逐位置 fo 概率强制开、fc 概率强制关；前向改成 1/0（记忆列 0/−30），反向梯度不变
                    r = torch.rand_like(z)
                    force = (r < fo + fc).to(z.dtype)
                    tgt = (r < fo).to(z.dtype)
                    ctrl_g = ctrl_g + force * (tgt - ctrl_g.detach())
                    log_g = log_g + force * ((tgt - 1.0) * 30.0 - log_g.detach())
                if self._ctrl_gate_bypass:
                    # R70 先学会再学省：常开期门前向恒开（= r58 常开）、门参数无梯度、不罚成本
                    ctrl_g = torch.ones_like(ctrl_g)
                    log_g = torch.zeros_like(log_g)
                self._ctrl_gate_last = ctrl_g
                if not self._ctrl_gate_bypass:
                    self._gate_values['controller'] = p_gate  # 成本按开门概率罚（硬开关时也是）
                if ctrl_direction is not None:
                    x = x + ctrl_g * ctrl_direction
                if ctrl_mem_kv is not None:
                    # 第 3 项 = 记忆列 logits 偏置 log g（MemoryBank.inject_memory 的 mem_logit_bias）
                    ctrl_mem_kv = (ctrl_mem_kv[0], ctrl_mem_kv[1], log_g)
            if (not self.training) and getattr(self, '_pruned_layers', None) and i in self._pruned_layers:
                presents.append(block_states[i])
                # pruned 层输出 = 输入（x 不变），作为下一层路由候选保留
                if self.cross_layer_routing:
                    prev_outputs.append(x)
                continue
            # 第十三轮：跨层 FiLM 调制——用前一层输出 x（此时 x 即 layer i-1 的输出）
            # 经 layer_film_projs[i] 产生 (γ, β)，仿射调制当前层输入：x = x*(1+γ) + β
            # init γ=β=0 → 恒等，向后兼容；逐 token 调制（非标量），比 cross_layer_routing
            # 的 top-k 残差注入更细粒度（multiplicative + additive）。
            # SEL 交替训练：_rt["layer_film"]=False 时跳过（恒等）
            if (self.layer_film_enabled and i > 0
                    and getattr(self, '_rt_layer_film', True)):
                gamma_beta = self.layer_film_projs[i](x)  # (B, T, 2D)
                gamma, beta = gamma_beta.chunk(2, dim=-1)  # each (B, T, D)
                # tanh 限制 gamma∈(-1,1) → x*(1+γ)∈(0, 2x)，防止深层堆叠数值爆炸
                gamma = torch.tanh(gamma)
                x = x * (1.0 + gamma) + beta
            # R42: Controller FiLM 调制——Controller 末层输出经 film_projs[i] 产生 (γ, β)，
            # 仿射调制 Generator 当前层输入。与 layer_film 独立（来源不同：Controller vs 前层），
            # 串联叠加（先 layer_film 再 controller_film）。init γ=β=0 → 恒等（中性起步）。
            # ctrl_film[i] 为 (gamma, beta) 元组或 None（layer 0 / 未启用）。
            if ctrl_film is not None and i > 0 and ctrl_film[i] is not None:
                gamma_c, beta_c = ctrl_film[i]  # 各 (B, T, D)
                if self.controller_signal_norm:  # R61 定模长
                    gamma_c = self._ctrl_sig_norm(gamma_c, self.ctrl_film_log_scale[i, 0])
                    beta_c = self._ctrl_sig_norm(beta_c, self.ctrl_film_log_scale[i, 1])
                gamma_c = torch.tanh(gamma_c)
                if ctrl_g is not None:  # R59 门控
                    gamma_c, beta_c = ctrl_g * gamma_c, ctrl_g * beta_c
                x = x * (1.0 + gamma_c) + beta_c
            # 第十四轮：输入全局高速公路——embedding 输出 x0 经门控注入当前层
            # gate=sigmoid(W·x+b)，init b=-3 → sigmoid≈0.05（弱注入，训练中自决）
            # SEL 交替训练：_rt_input_highway=False 时跳过
            # 性能优化：input_highway_proj(x0) 在循环外计算一次（x0 不变），避免每层重复 Linear
            if (self.input_highway_enabled and i > 0
                    and self._rt_input_highway):
                gate = torch.sigmoid(self.input_highway_gates[i](x))  # (B, T, 1)
                x = x + gate * x0_proj
            # 跨层路由：在 block 处理前注入前层 top-k 加权残差到 x（稀疏+残差+选择性）
            if self.cross_layer_routing and i > 0 and prev_outputs:
                x = self.cross_router.route(i, x, prev_outputs)
            # 第十二轮：层间 SSM 状态传递——hybrid 块间传递 SSM 信息
            # 前一个 hybrid 块的输出经 cross_ssm_proj 投影后加到当前 hybrid 块的输入
            if (self.cross_ssm_transfer and i > 0 and prev_hybrid_x is not None
                    and self.layer_plan[i] == 'hybrid'):
                x = x + self.cross_ssm_proj(prev_hybrid_x)
            ssm_past_state = ssm_states[i] if use_cache else None
            ssm_past_conv_state = ssm_conv_states[i] if use_cache else None
            # block 内部仍用旧元组接口（TransformerBlock.forward 未改），传入 block_states[i].to_tuple()
            # R42: ctrl_mem_kv 注入 block（合并到 MemoryBank mem_kv 或单独使用）
            x_in = x
            x, present = block(x, block_states[i].to_tuple() if block_states[i] is not None else None,
                               use_cache, start_pos, ssm_past_state, ssm_past_conv_state, memory,
                               controller_mem_kv=ctrl_mem_kv)
            if self.layer_skip_routers is not None and i > 0:  # R67 逐 token 跳层
                g_ls, p_ls = hard_gate(self.layer_skip_routers[i - 1](x_in).squeeze(-1), self.training,
                                       *self.layer_skip_force)
                layer_skip_p.append(p_ls)
                x = x_in + g_ls.unsqueeze(-1).to(x.dtype) * (x - x_in)
            presents.append(BlockState.from_tuple(present))
            # R36-6: 累积 MoE 辅助损失（仅 MoE 层 + 训练期；MoELayer.forward 已计算 last_*_loss）
            if (self.moe_enabled and self.training and i in self.moe_layer_set
                    and self._moe_load_balance_loss is not None):
                _lb = getattr(block.ffn, 'last_load_balance_loss', None)
                if _lb is not None:
                    self._moe_load_balance_loss = self._moe_load_balance_loss + _lb
                _zl = getattr(block.ffn, 'last_z_loss', None)
                if _zl is not None:
                    self._moe_z_loss = self._moe_z_loss + _zl
            # 第十四轮：层间对比绑定——累积相邻层 (1 - cos_sim) 损失
            # 第二十轮：DALA 升级——aligned_training 时对齐目标为 geodesic 路径插值
            # target_i = α_i * x_{i-1} + (1-α_i) * x0，α_i = i/(N-1)
            # 浅层（i 小）→ α_i 小 → 目标偏向 x0（保原始信号）
            # 深层（i 大）→ α_i 大 → 目标偏向 x_{i-1}（促语义平滑演化）
            # detach _prev_layer_out / _dala_x0 使梯度只回流到当前层
            if _prev_layer_out is not None:
                if _dala_x0 is not None:
                    _alpha_i = i / max(len(self.blocks) - 1, 1)
                    # R33 convex_combine：α*prev + (1-α)*x0 → x0 + α*(prev-x0)，5→4 算子
                    # R35 续：改用 torch.lerp（支持标量 weight），4→1 算子。
                    # R39 回退：DML 不支持 aten::lerp.Tensor_out，CPU 回退；4 算子等价式。
                    _target = _dala_x0 + _alpha_i * (_prev_layer_out - _dala_x0)
                else:
                    _target = _prev_layer_out
                cos_sim = F.cosine_similarity(x, _target, dim=-1).mean()
                self._contrastive_loss = self._contrastive_loss + (1.0 - cos_sim)
                _prev_layer_out = x.detach()
            if self.cross_layer_routing:
                prev_outputs.append(x)
            # 记录 hybrid 块输出供下一个 hybrid 块使用
            if self.cross_ssm_transfer and self.layer_plan[i] == 'hybrid':
                prev_hybrid_x = x
            # R36-5: 提前退出（Early Exit）——出口层后计算辅助损失/检查置信度
            # 训练期：计算 aux CE 损失（加权 w_k=1/(rank+1)），累积到 _early_exit_aux_loss
            # 推理期（eval + use_cache=False）：检查置信度，超阈值则提前返回 exit logits
            # use_cache=True：跳过（KV cache 一致性要求每层每 token 完整）
            if self.early_exit_enabled and i in self.early_exit_layers:
                if self.training:
                    if self._early_exit_aux_loss is not None and targets is not None:
                        exit_logits = self.early_exit_head(x)  # (B, T, V)
                        # 权重 w_k = 1/(rank+1)：浅出口（rank 小）权重大，鼓励浅层学到判别性
                        rank_k = self.early_exit_layers.index(i)
                        w_k = 1.0 / (rank_k + 1)
                        # 与主 loss（scripts/train.py criterion）一致忽略 pad；pack 模式无 pad，不受影响。
                        # sum / 非 pad 数（至少 1）：整批全是 pad 时得 0 而不是 NaN
                        _t = targets.reshape(-1)
                        ce_k = F.cross_entropy(
                            exit_logits.view(-1, self.vocab_size), _t,
                            ignore_index=PAD_IDX, reduction='sum') / (_t != PAD_IDX).sum().clamp_min(1)
                        self._early_exit_aux_loss = self._early_exit_aux_loss + w_k * ce_k
                elif not use_cache:
                    # 推理 eval 全量前向：检查批次+序列均值置信度
                    with torch.no_grad():
                        exit_logits = self.early_exit_head(x)  # (B, T, V)
                        # softmax max prob 的批次+序列均值（标量）——DML 友好（无 gather/scatter）
                        confidence = F.softmax(exit_logits, dim=-1).max(dim=-1).values.mean()
                    if confidence.item() > self.early_exit_threshold:
                        # 提前返回 exit logits（不经过 ln_f/output_head/ngram_fusion，raw 早退 logits）
                        # presents 仅含已处理层（0..i），use_cache=False 不返回 presents
                        return exit_logits
        if layer_skip_p:
            self._gate_values['layer_skip'] = torch.stack(layer_skip_p)
        x = self.ln_f(x)
        # 阶段8.1：n-gram 神经融合——z_neural + g_t·ngram_vec。ngram_vec 是固定统计缓冲
        # （.detach() 不引梯度，主干 z_neural 仍吃完整 CE 梯度、不被缩放 → 不塌缩）。
        # g_t=sigmoid(h_t·W_g) 逐位置自决多信 n-gram，且随 use_cache 增量解码逐 token 计算也一致
        # （前向每步传入当前序列，logprob_orders_* 按位置上下文查表，与全量路径共享同一张表）。
        if self.ngram_fusion_enabled and getattr(self, '_ngram_fusion_active', True):
            fused = self._apply_ngram_fusion(
                x, src, use_cache, past_key_values,
                temperature, igmcg_force_off, intuition)
            if use_cache:
                return fused, [bs.to_tuple() if bs is not None else None for bs in presents]
            return fused
        if use_cache:
            return self.output_head(x), [bs.to_tuple() if bs is not None else None for bs in presents]
        return self.output_head(x)

    def reset_ngram_state(self) -> None:
        """集中管理增量解码跨序列状态的重置（n-gram 滚动缓冲 + Controller past_kv）。

        避免调用方（generate.py / model.generate）直接戳实例变量，统一由模型拥有者
        管理状态（INT 后续整合：消除跨模块直接改模型内部状态的隐患）。"""
        self._ngram_last_ids = None
        # R42: Controller past_kv 跨序列重置（与 n-gram 滚动缓冲同生命周期）
        self._controller_past = None
        # 第四批: CharMerge 增量滚动缓冲同生命周期复位——新一次生成开头（generate()
        # 开头的这行调用）与 n-gram/Controller 状态一起丢掉上一序列尾巴。
        if self.char_merge_enabled:
            self.char_merge.reset_buffer()

    def _apply_ngram_fusion(
        self, x: torch.Tensor, src: torch.Tensor,
        use_cache: bool, past_key_values: Optional[List],
        temperature: float, igmcg_force_off: bool,
        intuition: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """将 n-gram 统计先验融合到主干 logits，返回 (B, T, V) 对数概率。

        逻辑从 forward 内联提取（原 L742-801），保持前向路径关注点分离。
        """
        ctx_len = max(1, getattr(self.ngram_model, 'max_order', 10) - 1)
        with torch.no_grad():
            if use_cache and past_key_values is not None:
                if getattr(self, '_ngram_last_ids', None) is None or \
                        self._ngram_last_ids.shape[0] != src.shape[0]:
                    pad = self.ngram_model.vocab.pad_idx \
                        if hasattr(self.ngram_model.vocab, 'pad_idx') else 0
                    self._ngram_last_ids = src.new_full((src.shape[0], ctx_len), pad)
                ngram_ord = self.ngram_model.logprob_orders_incremental(
                    self._ngram_last_ids, src, x.device)
                self._ngram_last_ids = torch.cat([self._ngram_last_ids, src], dim=1)[:, -ctx_len:]
            else:
                ngram_ord = self.ngram_model.logprob_orders_matrix(src, x.device)
        # 爆炸防护 0：ngram_ord 可能含 -inf（log(0)）或 NaN（空上下文除零），
        # 在加权混合前先兜底，防 -inf * weight 传播到 ngram_vec。
        ngram_ord = _dml_nan_to_num(ngram_ord, nan=0.0, posinf=0.0, neginf=-30.0)
        # 爆炸防护 0b：ngram_order_logits clamp 到 [-10, 10]——防 softmax 饱和
        # （极端 logits 使某阶权重→1，其他→0，失去多阶混合意义；softmax 本身
        # 数值稳定但失去多阶信息）。init=0 → softmax 均匀，clamp 不影响初始行为。
        _ow = torch.softmax(self.ngram_order_logits.clamp(-10.0, 10.0), dim=0)
        ngram_vec = (ngram_ord * _ow.view(1, 1, 1, -1)).sum(-1)
        # 爆炸防护 1：n-gram log 概率理论上 ≤ 0，但数值噪声可能略正；极罕见 token
        # 的 log prob 可达 -50+，经 gate 放大后使 logits 爆炸。clamp 到 [-30, 0]
        # （exp(-30)≈1e-13，已远低于 softmax 有效阈值，不影响采样分布）。
        ngram_vec = ngram_vec.clamp(-30.0, 0.0)
        z = self.output_head(x)
        # 爆炸防护 2：温度 clamp 到 [0.01, 10]——过小 z/_t 爆炸到 ±inf，过大退化为均匀。
        # 支持标量与 (N,) 张量温度（IGMCG 批量候选路径传 (N,) 张量）。
        if isinstance(temperature, torch.Tensor) and temperature.numel() > 1:
            _t = temperature.clamp(0.01, 10.0).view(-1, 1, 1).to(dtype=z.dtype, device=z.device)
        else:
            _t = torch.as_tensor(max(0.01, min(10.0, float(temperature))),
                                 dtype=z.dtype, device=z.device).view(-1, 1, 1)
        logp = F.log_softmax(z / _t, dim=-1)
        g_strength = torch.sigmoid(self.ngram_gate(x))
        # 爆炸防护 3：ngram_gate_scale clamp 到 [0, 10]——用户可经 set_ngram_gate_scale
        # 设大值（如 100），此时 gate·ngram_vec 可使 logits 极端化致采样塌缩。
        _scale = max(0.0, min(10.0, float(self.ngram_gate_scale)))
        if self.igmcg_enabled and not igmcg_force_off:
            _shift = 0.0
            if intuition is not None:
                _shift = self.intuition_proj(intuition).unsqueeze(1)
            p_use = torch.sigmoid(self.igmcg_use_gate(x) + _shift)
            gate = p_use * g_strength * _scale
        else:
            gate = g_strength * _scale
        # 爆炸防护 3b：gate clamp 到 [0, 10]——g_strength∈(0,1) * _scale∈[0,10] ≤10，
        # 但浮点误差可能略超；clamp 确保 gate·ngram_vec 的 magnitude 有界。
        gate = gate.clamp(0.0, 10.0)
        fused = logp + gate * ngram_vec
        # 爆炸防护 4：NaN/Inf 兜底——用 _dml_nan_to_num（torch.where 等价式，无 .any() 同步税，
        # 且避开 aten::nan_to_num.out 在 DML 上的 CPU 回退）。
        fused = _dml_nan_to_num(fused, nan=0.0, posinf=0.0, neginf=-30.0)
        # 爆炸防护 5：最终 logits clamp 到 [-100, 100]——防 exp() 溢出，softmax 后不影响排名。
        return fused.clamp(-100.0, 100.0)

    def generate(self, token_ids: List[int], max_length: int = 50, temperature: float = 1.0, top_k: int = 50,
                  device: Optional[str] = None, repetition_penalty: float = 2.0,
                  ngram_fn: Optional[Callable[[List[int], str], torch.Tensor]] = None, ngram_weight: float = 0.0,
                  eos_id: int = 3, pad_id: int = 0, sep_id: int = 4,
                  min_length: int = 3, eos_penalty: float = 0.0, top_p: float = 1.0,
                  min_p: float = 0.0, kv_window_trim: Optional[bool] = None) -> List[int]:
        """生成文本（自回归解码）。

        Args:
            token_ids: 初始 token id 列表
            max_length: 最大生成长度
            temperature: 采样温度
            top_k: top-k 采样，<=0 禁用，>=vocab_size 视为全词表
            device: 设备；None（默认）时跟随 self.embedding.weight.device，
                避免模型在 DML/GPU 上而调用方忘传 device 时输入落 CPU 导致设备不匹配。
            repetition_penalty: 重复惩罚系数
            ngram_fn: n-gram 先验函数
            ngram_weight: n-gram 权重
            eos_id: EOS token id
            pad_id: PAD token id
            sep_id: SEP token id
            min_length: 最小生成长度（不含 prompt），默认 3（避免过短生成）
            eos_penalty: EOS 惩罚值，默认 0.0（10-19 由 -5.0 改，r47 盲评 -5.0 压住自然结尾；负值抑制 EOS，正值鼓励 EOS）
            top_p: nucleus 截断阈值，默认 1.0 不截断（见 models/sampling.py:sample_next_token）
            min_p: min-p 截断阈值（2026-11-30 新增），阈值=min_p×最大概率；默认 0.0 不截断
            kv_window_trim: 12-23 默认 None=开启裁剪——增量解码时滑窗层 KV 只留最近
                window / max_width+10τ 个 token（软窗口尾权重 < e^-10，数值等价），避免
                每步复制、量化不断增长的整段历史；仅影响缓存长度，不改变生成长度上限。
                传 False 可关闭（即使调用方此前显式开启过）以复现旧行为；调用前已显式
                set_kv_window_trim(True) 的模型仍允许生成超过 max_seq_length（保持 10-20
                设计语义）。
        """
        self.eval()
        # 增量解码 n-gram 滚动缓冲在每次新序列开头清空，避免跨序列串味。
        self.reset_ngram_state()
        if device is None:
            device = str(self.embedding.weight.device)
        # 12-23 KV 缓存复用：仅在本次 generate 内打开裁剪，结束后恢复原状态，避免污染
        # 后续直接调用 forward(use_cache=True) 的调用方；超长生成仍只在调用方此前显式
        # set_kv_window_trim(True) 时放开（与 10-20 原语义一致）。
        prev_trim = bool(getattr(self, '_kv_window_trim', False))
        allow_overlength = prev_trim
        trim_on = prev_trim if kv_window_trim is None else bool(kv_window_trim)
        if trim_on != prev_trim:
            self.set_kv_window_trim(trim_on)
        max_seq_length = self.max_seq_length
        # 10-20：提示过长时左截断，给生成留 min(max_length, max_seq_length//2) 个位置（此前提示
        # 占满窗口时一个 token 也不生成）；开头的 BOS 保留。返回值仍以完整原提示开头，调用方
        # 按 len(token_ids) 切片不受影响。
        generated = list(token_ids)
        keep = max_seq_length - min(max_length, max_seq_length // 2)
        if len(generated) > keep:
            head = generated[:1] if generated[0] == BOS_IDX else []
            generated = head + generated[len(generated) - keep + len(head):]
        n_prompt = len(generated)
        # 12-23：增量词频计数，避免 sample_next_token 每步 O(T) 重建 Counter；
        # 与 Counter(generated) 逐位等价（每个 append 同步 +1）。
        freq = Counter(generated)
        eos_token_id = eos_id
        pad_token_id = pad_id
        sep_token_id = sep_id
        # 现在支持混合架构的增量解码（SSM 也有增量状态）
        use_cache = True

        def sample_step(logits_t: torch.Tensor) -> Optional[int]:
            # INT-2：单步采样统一走 sample_next_token（与 IGMCG 批量解码共用单一事实来源）
            # 阶段8.9：n-gram 融合路径下，温度已在 forward 内作用于主干 logits，
            # 此处标记 temperature_applied 避免对整体（含 n-gram 先验）再除以 τ。
            return sample_next_token(
                logits_t, temperature=temperature, repetition_penalty=repetition_penalty,
                generated_ids=generated, ngram_fn=ngram_fn, ngram_weight=ngram_weight,
                device=device, pad_id=pad_token_id, sep_id=sep_token_id, eos_id=eos_token_id,
                generated_len=len(generated) - n_prompt, min_length=min_length,
                eos_penalty=eos_penalty, top_k=top_k, vocab_size=logits_t.shape[0],
                raw_logits=logits_t,
                temperature_applied=self.temperature_applied,
                bos_id=BOS_IDX, top_p=top_p, min_p=min_p, freq=freq,
            )

        try:
            with torch.no_grad():
                past = None
                cur_pos = 0
                # use_cache 固定为 True（增量解码），无 cache 的每步全量重算分支已删除（死代码、
                # 且极慢易错）；如未来需要无缓存生成，应单独实现而非复用此循环。
                input_ids = torch.tensor([generated], dtype=torch.long, device=device)
                logits, past = self.forward(input_ids, past_key_values=None, use_cache=True,
                                            temperature=temperature)
                cur_pos = input_ids.size(1)

                for _ in range(max_length):
                    # 仅调用方此前显式开启裁窗口才允许超过 max_seq_length；generate 自带裁剪
                    # 只省缓存，不改变生成长度上限。
                    if cur_pos >= max_seq_length and not allow_overlength:
                        break
                    next_token = sample_step(logits[0, -1, :])
                    if next_token is None:
                        break
                    generated.append(next_token)
                    freq[next_token] += 1
                    if next_token == eos_token_id and len(generated) - n_prompt >= min_length:
                        break
                    past, logits, cur_pos = _decode_one_step(
                        self, next_token, past, cur_pos, device=device, use_cache=True,
                        temperature=temperature,
                        temperature_applied=self.temperature_applied)
        finally:
            if trim_on != prev_trim:
                self.set_kv_window_trim(prev_trim)
        return list(token_ids) + generated[n_prompt:]
