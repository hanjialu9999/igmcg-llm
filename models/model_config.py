from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, List, Any, Dict
from models.constants import MASK_FILL_VALUE, ROPE_BASE


@dataclass
class SSMConfig:
    """SSM 参数组。"""
    d_state: int = 16
    d_inner_factor: int = 1
    dt_rank: Optional[int] = None
    conv_kernel: int = 3
    dt_proj_bias_init: float = 0.1
    a_log_init_range: List[float] = field(default_factory=lambda: [-1, 1])
    D_init: float = 1.0
    ssm_type: str = 'standard'

    def __post_init__(self):
        assert self.d_state > 0, f"ssm_d_state must be > 0, got {self.d_state}"
        assert self.d_inner_factor > 0, f"ssm_d_inner_factor must be > 0, got {self.d_inner_factor}"
        assert self.conv_kernel >= 1, f"ssm_conv_kernel must be >= 1, got {self.conv_kernel}"
        assert self.ssm_type in ('standard', 'cast'), f"ssm_type must be 'standard' or 'cast', got '{self.ssm_type}'"
        assert len(self.a_log_init_range) == 2, f"a_log_init_range must have 2 elements"


@dataclass
class AttnConfig:
    """注意力参数组。"""
    window: int = 0
    rel_bias: bool = False
    qk_norm: bool = True
    attn_temp: bool = True
    rope_learnable: bool = False
    alibi: bool = False
    learn_window: bool = False
    window_base: int = 64
    mixer: str = 'attn'
    linear_attn_feature: str = 'relu'
    linear_attn_head_dim: Optional[int] = None
    # 第十一轮新特性
    linear_correction: bool = False  # 线性注意力作"修正项"补主注意力（而非凸组合替代）
    pe_gate: bool = False            # 位置编码选择性门控（per-head 可学强度）
    # 第十五轮新特性
    rope_dim_fraction: float = 1.0   # Partial RoPE：仅前 dim*fraction 维度加 RoPE（1.0=全维，向后兼容）
    output_gate: bool = False        # 注意力输出门控（消除 Attention Sink）
    zero_centered_norm: bool = False # Zero-Centered RMSNorm（先去均值再归一化，防 Massive Activation）
    delta_alpha_init: float = -2.0   # GatedDeltaNet 衰减门偏置初值（sigmoid≈0.12，弱遗忘起步）
    delta_beta_init: float = 2.0     # GatedDeltaNet 输入门偏置初值（sigmoid≈0.88，强写入起步）
    # 第十七轮新特性
    use_mla_kv: bool = False         # MLA 风格 KV 潜空间压缩（cache 只存潜向量，长序列内存降 2*dim/kv_latent_dim 倍）
    kv_latent_dim: Optional[int] = None  # MLA 潜空间维度（None=默认 dim，压缩 2x；更小值压缩更多）
    # 第十九轮新特性
    gated_delta_channel_wise: bool = False  # KDA 逐通道衰减（alpha/beta 从标量升级为 per-channel 向量）
    # 第二十一轮新特性
    head_temp: bool = False            # per-head 可学注意力温度（升级全局标量 log_temp 为 per-head 向量，NoPE 层长度外推增强）
    value_relative_coding: bool = False  # value-side 相对编码（v+=tanh(λ)·v_{t-1}，轻量相对位置信号，NoPE 层外推增强）
    value_relative_safe_pow: bool = False  # R40：VRC 卷积核改纯连乘构造，修 DirectML `base**exp` broadcast bug；默认关保 r42 旧行为字节不变
    value_relative_matmul: bool = False  # 10-05：VRC 因果卷积改下三角 Toeplitz matmul（同一个核，免重训；DML T=64 fwd+bwd 10.3→4.0ms）；默认关保 r42 旧路径
    rwkv7: bool = False                # RWKV-7 广义 Delta Rule（GatedDeltaNet 新增 rank-1 状态扰动项）
    # 第二十二轮新特性
    intra_hybrid_rope: bool = False    # 层内 head 拆半 RoPE/NoPE（前半 head 用 RoPE，后半用 NoPE 靠 ALiBi 获位置）
    intra_hybrid_ratio: float = 0.5    # NoPE head 占比（0.5=一半一半；0.0=全 RoPE 退化为现状）
    # 第二十三轮新特性
    gpas: bool = False                 # GPAS 梯度保留激活缩放（LN 输出后用可学标量 α 缩放，缓解 Pre-LN 跨层方差增长）
    gpas_alpha_init: float = 0.5       # GPAS α 初始值（0.5=中等缩放；1.0≈行为不变）
    # 第二十五轮新特性
    alibi_learnable: bool = False      # ALiBi 斜率可学（buffer→Parameter，per-head 自由学习位置衰减模式）
    alibi_mem_offset: bool = False     # H3（10-06）：ALiBi 距离扣掉记忆列偏移（同窗口掩码）；需重训，默认关保 r42/r43 旧行为
    # R36-3 新特性
    kv_cache_int8: bool = False        # KV cache int8 量化（增量解码 cache 存 int8+scale，内存减 4x；仅标准 attn 路径生效，MLA 已压缩不复用）
    # R36-4b 新特性
    gated_delta_chunk_scan: bool = False  # GatedDeltaNet S 更新 chunk-wise 矩阵前缀扫描（O(T log T) 替代 O(T²)，opt-in 默认关）
    gated_delta_chunk_size: int = 16       # chunk-wise 扫描的 chunk 大小（T=64 → 4 chunks，log(4)=2 轮扫描）

    def __post_init__(self):
        _VALID = {'attn', 'linear', 'linear2d', 'attn_linear', 'hybrid_linear2d', 'diff', 'gated_delta'}
        if self.mixer == 'hybrid':
            self.mixer = 'attn_linear'
        if self.mixer not in _VALID:
            raise ValueError(f"未知 mixer='{self.mixer}'，可选 {_VALID}")
        # MLA 仅支持标准 attn 系 mixer：DifferentialAttention 和 AxialLinearAttention
        # （hybrid_linear2d）不接受 use_mla_kv 参数，传入会静默忽略 MLA 配置
        if self.use_mla_kv and self.mixer not in {'attn', 'attn_linear'}:
            raise ValueError(
                f"use_mla_kv=True 仅支持 mixer in {{'attn','attn_linear'}}，"
                f"当前 mixer='{self.mixer}' 不支持 MLA KV 压缩")
        # 第二十二轮：intra_hybrid_rope 配置校验
        if self.intra_hybrid_rope:
            # MLA 路径 k 的 RoPE 在 attend 内部解压后应用，head 拆半需同时改 project_and_norm 和 attend 两处
            if self.use_mla_kv:
                raise ValueError(
                    "intra_hybrid_rope=True 与 use_mla_kv=True 不兼容"
                    "（MLA 路径 k 的 RoPE 在 attend 内部应用，head 拆半需两处改动）")
            # NoPE half 靠 ALiBi 获位置信号，alibi=False 时 NoPE head 无位置编码
            if not self.alibi:
                raise ValueError(
                    "intra_hybrid_rope=True 须与 alibi=True 组合"
                    "（NoPE half 靠 ALiBi 获位置信号，否则无位置编码）")
            # intra_hybrid_rope 仅支持标准 attn 系 mixer（linear/diff/gated_delta 分支不传递此参数）
            if self.mixer not in {'attn', 'attn_linear'}:
                raise ValueError(
                    f"intra_hybrid_rope=True 仅支持 mixer in {{'attn','attn_linear'}}，"
                    f"当前 mixer='{self.mixer}' 不支持层内 head 拆半")
            if not 0.0 < self.intra_hybrid_ratio < 1.0:
                raise ValueError(
                    f"intra_hybrid_ratio 须在 (0,1) 开区间，当前 {self.intra_hybrid_ratio}")
        # 第二十五轮：alibi_learnable 配置校验
        if self.alibi_learnable and not self.alibi:
            raise ValueError(
                "alibi_learnable=True 须与 alibi=True 组合"
                "（alibi=False 时无 alibi_slopes 可学）")


@dataclass
class MemoryConfig:
    """记忆参数组。"""
    size: int = 0
    comp_dim: int = 32
    retrieval: bool = False
    sparse_topk: int = 0
    forget: bool = False
    product_key: bool = False
    retrieval_full: bool = False
    retrieval_topk: int = 32

    def __post_init__(self):
        if self.size > 0:
            assert self.comp_dim > 0, f"memory_comp_dim must be > 0 when memory_size > 0"
        # M3: 记忆参数组的静默死配置。memory_size=0 时 TransformerModel.memory_enabled=False
        # （transformer.py:755），连 MemoryBank 都不构建——下列开关在配置里看着生效、
        # 实际一行代码都不会执行。仅 warn 不 raise（保持旧配置可加载）。
        if self.size <= 0:
            _dead = [name for name, on in (
                ('memory_retrieval', self.retrieval),
                ('memory_sparse_topk', self.sparse_topk > 0),
                ('memory_forget', self.forget),
                ('memory_product_key', self.product_key),
                ('memory_retrieval_full', self.retrieval_full),
            ) if on]
            if _dead:
                warnings.warn(
                    f"memory_size=0 时记忆模块不构建，以下配置为死配置（静默无效）：{_dead}",
                    RuntimeWarning, stacklevel=2)
        elif self.sparse_topk > 0 and self.sparse_topk >= self.size:
            # 生效条件是 0 < sparse_topk < mem_cols(=size)（memory.py:249）；
            # 边界取等/更大时分支不进 → 全槽位保留，与"top-k 稀疏召回"意图相反。
            warnings.warn(
                f"memory_sparse_topk={self.sparse_topk} >= memory_size={self.size}，"
                f"不满足 0 < sparse_topk < mem_cols → 稀疏召回未启用（退化为全槽位稠密）",
                RuntimeWarning, stacklevel=2)


@dataclass
class ModelConfig:
    """模型配置 schema（替代 42 个 mc.get() 散参数）。

    用法：
        cfg = ModelConfig.from_dict(config['model'])
        model = TransformerModel.from_config(cfg)

    或直接构造：
        cfg = ModelConfig(vocab_size=200, embedding_dim=64, ...)
        model = TransformerModel.from_config(cfg)
    """
    # 必填
    vocab_size: int = 0
    embedding_dim: int = 0
    num_heads: int = 0
    num_layers: int = 0
    hidden_dim: int = 0
    max_seq_length: int = 0

    # 通用
    dropout: float = 0.0
    tie_weights: bool = True
    gradient_checkpointing: bool = True
    # R36-1: 自动禁用 gradient_checkpointing（小模型重算纯浪费，已知 +47% 加速）。
    # opt-in 默认关；开启时根据激活内存启发式判断是否自动关闭 gradient_checkpointing。
    grad_ckpt_auto: bool = False
    layer_plan: Optional[str] = None
    rope_base: float = ROPE_BASE
    rope_max_len: Optional[int] = None  # None → 用 max_seq_length
    mask_fill_value: float = MASK_FILL_VALUE

    # 架构增强
    layer_skip: bool = False
    hybrid_single_gate: bool = False
    residual_gate: bool = True
    hybrid_gate: bool = True

    # 字符合并
    char_merge: bool = False
    char_merge_kernel: int = 3
    char_merge_dropout: float = 0.0
    # 第二处训推不一致的修复开关：开启 CharMergeLayer 跨步滚动缓冲，
    # 逐 token 用最近 pad 个真实输入替代 F.pad 零填充。默认关 = 旧码逐位一致
    # （r42 config 不动）。只改读取路径，**不需要重训**。
    char_merge_incremental_buffer: bool = False

    # 共享
    share_attn_proj: bool = False
    share_ffn: bool = False
    share_norm: bool = False

    # 第十一轮新特性
    cross_layer_routing: bool = False  # 跨层稀疏路由信息流动（DenseNet 风格 top-k 跳跃连接）
    cross_layer_topk: int = 2          # 跨层路由每层检索的前层数量
    # 注：qat_bits 由 train.py 直接从 config['model']['qat_bits'] 读取（QAT 在模型构建前启用），
    # 不经过 ModelConfig，故此处不设字段。config key: qat_bits（0=关闭，8=int8）
    ssm_as_memory: bool = False        # SSM 输出作隐式记忆注入 hybrid 块注意力（需 hybrid 层）
    # 第十二轮新特性
    cross_ssm_transfer: bool = False   # 层间 SSM 状态传递（hybrid 块间传递 SSM 信息，需 hybrid 层）
    progressive_residual: bool = False # 渐进式残差（浅层残差大保留信息，深层残差小激进变换）
    # 第十三轮新特性：跨层协作深化
    layer_film: bool = False           # 跨层 FiLM 调制（浅层输出→γ,β 调制深层 input，init 恒等）
    highway_gate: bool = False         # 动态残差门控（input-dependent gate 替代静态 residual_gate）
    # 第十四轮新特性：跨层协作再深化
    input_highway: bool = False        # 输入全局高速公路（embedding 输出经门控注入每层，init 弱注入）
    layer_contrastive: bool = False    # 层间对比绑定（相邻层余弦相似度损失，防深层遗忘浅层特征）
    shared_alibi: bool = False         # ALiBi 跨层共享（所有层共用同一组斜率，减参+一致位置建模）
    # 第十七轮新特性
    fuse_swiglu: bool = False          # SwiGLU w1/w3 合并为 w13（减少 GEMM 调用，默认关向后兼容）
    # 第十八轮新特性
    nope_layers: List[int] = field(default_factory=list)  # iRoPE 交错 NoPE 层索引（这些层关闭 RoPE，位置信号由 ALiBi 提供）
    # 第十九轮新特性
    yarn_scale: float = 1.0              # YaRN 长度外推倍数（1.0=不外推，向后兼容；>1.0 启用非均匀频率缩放）
    yarn_beta: float = 0.1               # YaRN attentive factor 范围参数（0.1=默认，控制外推区注意力衰减强度）
    yarn_orig_max_seq_length: int = 0    # YaRN 原始训练长度（0=用 max_seq_length，YaRN 三段式缩放的基准长度）
    # 第二十轮新特性
    aligned_training: bool = False       # 深度感知层间对齐（DALA：浅层对齐 x0，深层对齐前层，与 input_highway 对称）
    dim_wise_rope: bool = False          # 维度级 RoPE 动态分配（逐维度对选择旋转/不旋转，升级 Partial RoPE 的前缀切分）
    # R36-5 新特性：动态深度/提前退出
    early_exit: bool = False             # 提前退出（出口层添加辅助 CE 损失 + 推理时置信度阈值提前返回；opt-in 默认关）
    early_exit_layers: Optional[List[int]] = None  # 出口层索引列表；None → 默认 [N-2, N-1]（倒数 2、1 层）
    early_exit_threshold: float = 0.9    # 推理时退出的置信度阈值（softmax max prob 的批次+序列均值）
    early_exit_loss_weight: float = 0.5  # 训练时辅助损失的总权重（L_total = L_main + λ * Σ_k w_k * CE_k）
    # R36-6 新特性：Mixture of Experts FFN
    moe: bool = False                     # 启用 MoE FFN（替换 SwiGLU 为 top-k 路由的多专家；opt-in 默认关）
    moe_num_experts: int = 8             # 每个 MoE 层的专家数量
    moe_top_k: int = 2                   # 每 token 激活的专家数（top-k 路由；须 ≤ moe_num_experts）
    moe_load_balance_weight: float = 0.01  # 负载均衡辅助损失权重（Switch Transformer: L_bal = E·Σ f_i·p_i）
    moe_router_z_loss_weight: float = 0.001  # Router z-loss 权重（ST-MoE: L_z = (1/N)·Σ(logsumexp)²，防 logits 爆炸）
    moe_router_noise: float = 0.0        # 训练期路由噪声标准差（noisy top-k gating，鼓励探索；0=关）
    moe_layers: Optional[List[int]] = None  # MoE 层索引；None → 全部层

    # R42 新特性：Controller/Generator 双模型编排
    # 独立 Controller 模型（GatedDeltaNet mixer，线性复杂度看全上下文）产出 3 类控制信号
    # 条件化 Generator：①压缩记忆 mem_kv 注入 attention；②FiLM 调制各层输入；③生成方向偏置。
    # 所有控制信号投影零初始化 → 默认不干预（向后兼容），训练中渐进学习。
    # 详见 AGENT_MEMORY.md §10 / CHANGELOG.md R42 条目。
    controller: bool = False              # 启用 Controller（opt-in 默认关）
    controller_dim: int = 0               # Controller 隐藏维；0 → 用 embedding_dim（共享投影更省）
    controller_heads: int = 0             # Controller 注意力头数；0 → 用 num_heads
    controller_layers: int = 2            # Controller 层数（轻量决策器，2-3 层足够）
    controller_mem_slots: int = 4         # 压缩记忆槽数 M（注入 Generator attention 的 mem_kv 行数）
    controller_direction: bool = True     # 输出③生成方向偏置 (B, D) 加到 embedding 输出
    controller_film: bool = True          # 输出②FiLM 调制 (γ, β) per-layer 调制 Generator 各层输入
    controller_memory_compress: bool = True  # 输出①压缩记忆 mem_kv 注入 Generator attention
    controller_direction_causal: bool = False  # H1 修复（10-05）：direction 改逐位置前缀均值 (B,T,D)；False=旧整段均值
    controller_pos_period: int = 0  # 10-20 TBPTT：推理时控制器 RoPE 位置取 %period（=训练段长）；0=不取模
    controller_causal_memory: bool = False  # H2 修复（10-05）：Controller mem_kv 逐位置读 S_t (B,T,M,·)；False=旧整段末态
    controller_chunk_scan: bool = False  # ④（10-05）：Controller GDN 改教科书 delta rule + C=16 分块（GatedDeltaNet chunk_wy）；False=旧 for-loop
    controller_chunk_size: int = 16      # 12-22 提速：Controller chunk_wy 块长（默认 16=旧行为；32 在 DML 实测数值等价且更快）
    controller_input_source: str = 'embedding'  # 12-23 能力候选：'embedding'=旧行为；'block0'=读主干第 0 层上下文输出
    controller_gate: bool = False  # 10-20 R59：每位置一个总门 g=sigmoid(w·第0层输出+b)，乘到三路信号；direction 改加在第 1 层输入
    controller_gate_cost: float = 0.37  # 10-20 R60：门成本罚里 Controller 的单价（占整步算力比，实测 r58 交替 265ms/步 vs 无控制器 205ms → 0.37）；λ 在 training.gate_cost_lambda
    controller_gate_hard: bool = False  # 10-20 R61：门改硬开关（前向 0/1；训练 Gumbel-sigmoid 采样 + 直通梯度，评测 z>0 定开关；关时记忆列 logits −30）；须 controller_gate
    controller_gate_force_open: float = 0.0  # 10-20 R64：训练时每位置以此概率强制门开（前向 1，梯度照旧走门的直通），给门和控制器探索信号
    controller_gate_force_close: float = 0.0  # 10-20 R64：训练时每位置以此概率强制门关（前向 0）；两者之和 ≤1，评测不生效
    controller_gate_norm: bool = False  # 10-21 R70：门输入先逐位置 RMS 归一（r64 第 0 层输出 RMS 2.4→45.6，z 到 ±数千）
    controller_gate_zcap: float = 0.0  # 10-21 R70：门 logit 软上限 z=c·tanh(z/c)（0=关）；饱和后梯度消失，直通梯度推不爆 z
    controller_gate_bias_init: float = 0.0  # 10-21 R70：门 bias 初值（先学会再学省：常开期门不参与，结束时从 sigmoid(b) 起步）
    controller_update_gate: bool = False  # 10-20 R66：控制器可学降频——逐位置硬开关，关的位置控制器不吃该 token、三路信号保持上一个更新位置的值（需 controller_chunk_scan）
    controller_update_cost: float = 0.3  # 10-20 R66：更新概率的成本单价（控制器每位置更新占整步算力比）
    controller_update_force_open: float = 0.0  # 10-20 R66：训练时每位置以此概率强制更新
    controller_update_force_close: float = 0.0  # 10-20 R66：训练时每位置以此概率强制不更新；两者之和 ≤1，评测不生效
    controller_signal_norm: bool = False  # 10-20 R61：信号定模长——direction、FiLM γ/β 逐位置 RMS 归一后乘可学标量（init 0.1），堵住 r59「门调小、信号放大」的尺度简并
    attn_soft_window: bool = False  # 10-20 R65：滑窗层改可学软边窗口（每头 w=exp(log_soft_w)，logits 加 logsigmoid((w−d)/τ)，初值 attn_window）
    attn_soft_window_tau: float = 4.0  # R65：软边宽 τ（token）
    attn_soft_window_jitter: float = 0.0  # R65：训练时每层每次前向 w 乘 U(1−j, 1+j)，评测不抖
    attn_window_cost: float = 0.1  # R65：软窗口成本单价（全部滑窗层开满 max_seq_length 时占整步算力比），进 gate_cost_loss、乘 gate_cost_lambda
    block_summary: bool = False  # 11-30 候选 A：块摘要注意力旁路（models/block_summary.py），每 B 个 token 一个均值摘要，当前 token 只对已结束块做单头注意力
    block_summary_size: int = 8  # 每块 token 数
    block_summary_dim: int = 64  # 摘要 K/V 维度（4×dim×该值 参数）
    block_summary_decay: float = 0.5  # 块距离线性衰减系数（每远一块，logits 减该值）
    block_summary_max_blocks: int = 128  # 允许的最大块数（仅校验用）
    layer_skip_gate: bool = False  # 10-20 R67：逐 token 跳层——第 0 层以外每块一个 router（init 偏置 +3≈全跑），硬开关 g，块输出 x+g·(block(x)−x)
    layer_skip_cost: float = 0.12  # R67：每层跳层门的成本单价（占整步算力比）
    layer_skip_force_open: float = 0.0  # R67：训练时每位置每层以此概率强制跑
    layer_skip_force_close: float = 0.0  # R67：训练时每位置每层以此概率强制跳；两者之和 ≤1，评测不生效
    attn_head_gate: bool = False  # 10-20 R68：注意力头开关——每层每头一个静态可学 z（init +3），训练按 (样本,头) 采样 0/1 乘在头输出上
    attn_head_gate_cost: float = 0.04  # R68：每层注意力的成本单价（各头平分）
    attn_head_force_open: float = 0.0  # R68：训练时强制开头的概率
    attn_head_force_close: float = 0.0  # R68：训练时强制关头的概率；两者之和 ≤1
    vrc_gate: bool = False  # 10-20 R69：VRC 每层开关——每层一个静态可学 z（init +3），λ_eff=g·tanh(λ)
    vrc_gate_cost: float = 0.01  # R69：每层 VRC 的成本单价
    vrc_force_open: float = 0.0  # R69：训练时强制开的概率
    vrc_force_close: float = 0.0  # R69：训练时强制关的概率；两者之和 ≤1

    # n-gram
    ngram_fusion: bool = False
    ngram_gate_scale: float = 1.0
    igmcg: bool = False

    # 子配置
    ssm: SSMConfig = field(default_factory=SSMConfig)
    attn: AttnConfig = field(default_factory=AttnConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)

    def __post_init__(self):
        assert self.vocab_size > 0, f"vocab_size must be > 0"
        assert self.embedding_dim > 0, f"embedding_dim must be > 0"
        assert self.num_heads > 0, f"num_heads must be > 0"
        assert self.num_layers > 0, f"num_layers must be > 0"
        assert self.hidden_dim > 0, f"hidden_dim must be > 0"
        assert self.max_seq_length > 0, f"max_seq_length must be > 0"
        assert self.embedding_dim % self.num_heads == 0, \
            f"embedding_dim ({self.embedding_dim}) must be divisible by num_heads ({self.num_heads})"
        if self.rope_max_len is None:
            self.rope_max_len = self.max_seq_length
        # R36-6: MoE 配置校验
        if self.moe:
            assert self.moe_num_experts >= 1, f"moe_num_experts must be >= 1, got {self.moe_num_experts}"
            assert 1 <= self.moe_top_k <= self.moe_num_experts, (
                f"moe_top_k must be in [1, moe_num_experts={self.moe_num_experts}], got {self.moe_top_k}")
            assert self.moe_router_noise >= 0.0, f"moe_router_noise must be >= 0, got {self.moe_router_noise}"
            assert self.moe_load_balance_weight >= 0.0, f"moe_load_balance_weight must be >= 0"
            assert self.moe_router_z_loss_weight >= 0.0, f"moe_router_z_loss_weight must be >= 0"
        # R42: Controller 配置校验
        if self.controller:
            assert self.controller_layers >= 1, f"controller_layers must be >= 1, got {self.controller_layers}"
            assert self.controller_mem_slots >= 1, f"controller_mem_slots must be >= 1, got {self.controller_mem_slots}"
            assert self.controller_chunk_size >= 1, f"controller_chunk_size must be >= 1, got {self.controller_chunk_size}"
            assert self.controller_input_source in ('embedding', 'block0'), (
                f"controller_input_source must be 'embedding' or 'block0', got {self.controller_input_source}")
            if self.controller_input_source == 'block0':
                assert self.num_layers >= 2, "controller_input_source='block0' 需要 num_layers >= 2"
            _cdim = self.controller_dim if self.controller_dim > 0 else self.embedding_dim
            _cheads = self.controller_heads if self.controller_heads > 0 else self.num_heads
            assert _cdim % _cheads == 0, (
                f"controller_dim ({_cdim}) must be divisible by controller_heads ({_cheads})")
            # Controller 至少启用一种控制信号（否则空跑浪费算力）
            assert (self.controller_direction or self.controller_film
                    or self.controller_memory_compress), (
                "controller=True 须至少启用一种控制信号（direction/film/memory_compress）")
        # M3: 跨子配置的静默死配置/已知缺陷提示（只 warn 不 raise，旧配置保持可加载）。
        if 0 < self.memory.size and self.num_layers <= 1:
            # 读-写流水线在 TransformerBlock.forward 内：每块先 memory.get_kv() 读
            # （transformer.py:337，消费上一层写入），走完注意力后再 memory.write(x)
            # （:429）。单层时本块读到的只有 reset() 后的空槽、自己写的那一轮无人消费
            # → 记忆既不参与前向也不回传梯度，memory_* 全为死参数。
            warnings.warn(
                f"memory_size={self.memory.size} 但 num_layers={self.num_layers}："
                f"记忆按块顺序读-写，单层下写入无下一层消费 → 记忆参数不参与梯度（死参数）",
                RuntimeWarning, stacklevel=2)
        if self.attn.alibi and not self.attn.alibi_mem_offset:
            # ALiBi 距离未做 mem_cols 还原（AGENT_MEMORY §11.1 H3）：mixers.py _alibi_bias
            # 的 dist=(qpos-kpos).abs() 中真实 token j 的 kpos=mem_cols+j，导致距离零点
            # 前移 mem_cols 个 token。parity 测不出（全量/增量同公式）；新 config 开 alibi_mem_offset 修正（需重训）。
            _mem_cols = (self.memory.size if self.memory.size > 0 else 0) + (
                self.controller_mem_slots
                if (self.controller and self.controller_memory_compress) else 0)
            if _mem_cols > 0:
                warnings.warn(
                    f"alibi=True 且 mem_cols={_mem_cols}>0：ALiBi 距离未做 mem_cols 还原"
                    f"（已知缺陷 H3，位置先验平移 mem_cols），修正须开 alibi_mem_offset 并重训",
                    RuntimeWarning, stacklevel=2)

    @classmethod
    def from_dict(cls, mc: Dict[str, Any]) -> ModelConfig:
        """从 config['model'] 字典构建 ModelConfig（替代 42 个 mc.get()）。"""
        ssm = SSMConfig(
            d_state=mc.get('ssm_d_state', 16),
            d_inner_factor=mc.get('ssm_d_inner_factor', 1),
            dt_rank=mc.get('ssm_dt_rank', None),
            conv_kernel=mc.get('ssm_conv_kernel', 3),
            dt_proj_bias_init=mc.get('ssm_dt_proj_bias_init', 0.1),
            a_log_init_range=mc.get('ssm_a_log_init_range', [-1, 1]),
            D_init=mc.get('ssm_D_init', 1.0),
            ssm_type=mc.get('ssm_type', 'standard'),
        )
        attn = AttnConfig(
            window=mc.get('attn_window', 0),
            rel_bias=mc.get('attn_rel_bias', False),
            qk_norm=mc.get('qk_norm', True),
            attn_temp=mc.get('attn_temp', True),
            rope_learnable=mc.get('rope_learnable', False),
            alibi=mc.get('alibi', False),
            learn_window=mc.get('learn_window', False),
            window_base=mc.get('window_base', 64),
            mixer=mc.get('mixer', 'attn'),
            linear_attn_feature=mc.get('linear_attn_feature', 'relu'),
            linear_attn_head_dim=mc.get('linear_attn_head_dim', None),
            linear_correction=mc.get('linear_correction', False),
            pe_gate=mc.get('pe_gate', False),
            rope_dim_fraction=mc.get('rope_dim_fraction', 1.0),
            output_gate=mc.get('output_gate', False),
            zero_centered_norm=mc.get('zero_centered_norm', False),
            delta_alpha_init=mc.get('delta_alpha_init', -2.0),
            delta_beta_init=mc.get('delta_beta_init', 2.0),
            use_mla_kv=mc.get('use_mla_kv', False),
            kv_latent_dim=mc.get('kv_latent_dim', None),
            head_temp=bool(mc.get('head_temp', False)),
            value_relative_coding=bool(mc.get('value_relative_coding', False)),
            value_relative_safe_pow=bool(mc.get('value_relative_safe_pow', False)),
            value_relative_matmul=bool(mc.get('value_relative_matmul', False)),
            rwkv7=bool(mc.get('rwkv7', False)),
            intra_hybrid_rope=bool(mc.get('intra_hybrid_rope', False)),
            intra_hybrid_ratio=float(mc.get('intra_hybrid_ratio', 0.5)),
            gpas=bool(mc.get('gpas', False)),
            gpas_alpha_init=float(mc.get('gpas_alpha_init', 0.5)),
            alibi_learnable=bool(mc.get('alibi_learnable', False)),
            alibi_mem_offset=bool(mc.get('alibi_mem_offset', False)),
            kv_cache_int8=bool(mc.get('kv_cache_int8', False)),
            gated_delta_chunk_scan=bool(mc.get('gated_delta_chunk_scan', False)),
            gated_delta_chunk_size=int(mc.get('gated_delta_chunk_size', 16)),
        )
        memory = MemoryConfig(
            size=mc.get('memory_size', 0),
            comp_dim=mc.get('memory_comp_dim', 32),
            retrieval=mc.get('memory_retrieval', False),
            sparse_topk=mc.get('memory_sparse_topk', 0),
            forget=mc.get('memory_forget', False),
            product_key=mc.get('memory_product_key', False),
            retrieval_full=mc.get('memory_retrieval_full', False),
            retrieval_topk=mc.get('memory_retrieval_topk', 32),
        )
        return cls(
            vocab_size=mc['vocab_size'],
            embedding_dim=mc['embedding_dim'],
            num_heads=mc['num_heads'],
            num_layers=mc['num_layers'],
            hidden_dim=mc['hidden_dim'],
            max_seq_length=mc['max_seq_length'],
            dropout=mc.get('dropout', 0.0),
            tie_weights=mc.get('tie_weights', True),
            gradient_checkpointing=mc.get('gradient_checkpointing', True),
            grad_ckpt_auto=bool(mc.get('grad_ckpt_auto', False)),
            layer_plan=mc.get('layer_plan', None),
            rope_base=mc.get('rope_base', ROPE_BASE),
            rope_max_len=mc.get('rope_max_len', None),
            mask_fill_value=mc.get('mask_fill_value', MASK_FILL_VALUE),
            layer_skip=mc.get('layer_skip', False),
            hybrid_single_gate=mc.get('hybrid_single_gate', False),
            residual_gate=mc.get('residual_gate', True),
            hybrid_gate=mc.get('hybrid_gate', True),
            char_merge=mc.get('char_merge', False),
            char_merge_kernel=mc.get('char_merge_kernel', 3),
            char_merge_dropout=mc.get('char_merge_dropout', 0.0),
            char_merge_incremental_buffer=bool(mc.get('char_merge_incremental_buffer', False)),
            share_attn_proj=mc.get('share_attn_proj', False),
            share_ffn=mc.get('share_ffn', False),
            share_norm=mc.get('share_norm', False),
            cross_layer_routing=mc.get('cross_layer_routing', False),
            cross_layer_topk=int(mc.get('cross_layer_topk', 2)),
            # qat_bits 不经 ModelConfig（train.py 直接读 config['model']['qat_bits']）
            ssm_as_memory=bool(mc.get('ssm_as_memory', False)),
            cross_ssm_transfer=bool(mc.get('cross_ssm_transfer', False)),
            progressive_residual=bool(mc.get('progressive_residual', False)),
            layer_film=bool(mc.get('layer_film', False)),
            highway_gate=bool(mc.get('highway_gate', False)),
            input_highway=bool(mc.get('input_highway', False)),
            layer_contrastive=bool(mc.get('layer_contrastive', False)),
            shared_alibi=bool(mc.get('shared_alibi', False)),
            fuse_swiglu=bool(mc.get('fuse_swiglu', False)),
            nope_layers=list(mc.get('nope_layers', [])),
            yarn_scale=float(mc.get('yarn_scale', 1.0)),
            yarn_beta=float(mc.get('yarn_beta', 0.1)),
            yarn_orig_max_seq_length=int(mc.get('yarn_orig_max_seq_length', 0)),
            aligned_training=bool(mc.get('aligned_training', False)),
            dim_wise_rope=bool(mc.get('dim_wise_rope', False)),
            early_exit=bool(mc.get('early_exit', False)),
            early_exit_layers=(list(mc.get('early_exit_layers')) if mc.get('early_exit_layers') is not None else None),
            early_exit_threshold=float(mc.get('early_exit_threshold', 0.9)),
            early_exit_loss_weight=float(mc.get('early_exit_loss_weight', 0.5)),
            moe=bool(mc.get('moe', False)),
            moe_num_experts=int(mc.get('moe_num_experts', 8)),
            moe_top_k=int(mc.get('moe_top_k', 2)),
            moe_load_balance_weight=float(mc.get('moe_load_balance_weight', 0.01)),
            moe_router_z_loss_weight=float(mc.get('moe_router_z_loss_weight', 0.001)),
            moe_router_noise=float(mc.get('moe_router_noise', 0.0)),
            moe_layers=(list(mc.get('moe_layers')) if mc.get('moe_layers') is not None else None),
            controller=bool(mc.get('controller', False)),
            controller_dim=int(mc.get('controller_dim', 0)),
            controller_heads=int(mc.get('controller_heads', 0)),
            controller_layers=int(mc.get('controller_layers', 2)),
            controller_mem_slots=int(mc.get('controller_mem_slots', 4)),
            controller_direction=bool(mc.get('controller_direction', True)),
            controller_film=bool(mc.get('controller_film', True)),
            controller_memory_compress=bool(mc.get('controller_memory_compress', True)),
            controller_direction_causal=bool(mc.get('controller_direction_causal', False)),
            controller_chunk_scan=bool(mc.get('controller_chunk_scan', False)),
            controller_chunk_size=int(mc.get('controller_chunk_size', 16)),
            controller_input_source=str(mc.get('controller_input_source', 'embedding')),
            controller_pos_period=int(mc.get('controller_pos_period', 0)),
            controller_causal_memory=bool(mc.get('controller_causal_memory', False)),
            controller_gate=bool(mc.get('controller_gate', False)),
            controller_gate_cost=float(mc.get('controller_gate_cost', 0.37)),
            controller_gate_hard=bool(mc.get('controller_gate_hard', False)),
            controller_gate_force_open=float(mc.get('controller_gate_force_open', 0.0)),
            controller_gate_force_close=float(mc.get('controller_gate_force_close', 0.0)),
            controller_gate_norm=bool(mc.get('controller_gate_norm', False)),
            controller_gate_zcap=float(mc.get('controller_gate_zcap', 0.0)),
            controller_gate_bias_init=float(mc.get('controller_gate_bias_init', 0.0)),
            controller_update_gate=bool(mc.get('controller_update_gate', False)),
            controller_update_cost=float(mc.get('controller_update_cost', 0.3)),
            controller_update_force_open=float(mc.get('controller_update_force_open', 0.0)),
            controller_update_force_close=float(mc.get('controller_update_force_close', 0.0)),
            controller_signal_norm=bool(mc.get('controller_signal_norm', False)),
            attn_soft_window=bool(mc.get('attn_soft_window', False)),
            attn_soft_window_tau=float(mc.get('attn_soft_window_tau', 4.0)),
            attn_soft_window_jitter=float(mc.get('attn_soft_window_jitter', 0.0)),
            attn_window_cost=float(mc.get('attn_window_cost', 0.1)),
            block_summary=bool(mc.get('block_summary', False)),
            block_summary_size=int(mc.get('block_summary_size', 8)),
            block_summary_dim=int(mc.get('block_summary_dim', 64)),
            block_summary_decay=float(mc.get('block_summary_decay', 0.5)),
            block_summary_max_blocks=int(mc.get('block_summary_max_blocks', 128)),
            layer_skip_gate=bool(mc.get('layer_skip_gate', False)),
            layer_skip_cost=float(mc.get('layer_skip_cost', 0.12)),
            layer_skip_force_open=float(mc.get('layer_skip_force_open', 0.0)),
            layer_skip_force_close=float(mc.get('layer_skip_force_close', 0.0)),
            attn_head_gate=bool(mc.get('attn_head_gate', False)),
            attn_head_gate_cost=float(mc.get('attn_head_gate_cost', 0.04)),
            attn_head_force_open=float(mc.get('attn_head_force_open', 0.0)),
            attn_head_force_close=float(mc.get('attn_head_force_close', 0.0)),
            vrc_gate=bool(mc.get('vrc_gate', False)),
            vrc_gate_cost=float(mc.get('vrc_gate_cost', 0.01)),
            vrc_force_open=float(mc.get('vrc_force_open', 0.0)),
            vrc_force_close=float(mc.get('vrc_force_close', 0.0)),
            ngram_fusion=mc.get('ngram_fusion', False),
            ngram_gate_scale=float(mc.get('ngram_gate_scale', 1.0)),
            igmcg=bool(mc.get('igmcg', False)),
            ssm=ssm,
            attn=attn,
            memory=memory,
        )
