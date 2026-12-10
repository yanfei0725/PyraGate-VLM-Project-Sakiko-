"""
PyraGate-VLM v2.0 — 当前 3D 主干骨架（HELIOS-X / SDS 双链）
============================================================
本文件是活跃主干实现。历史文件名 `uvit3d.py` 与类名 `UViT3D` 仅为兼容
既有 checkpoint / config / import 而保留；它们**不代表**当前模型仍是
U-ViT，也不代表当前模型还是早期白皮书 v2.0 §3 的纯单分辨率 U-DiT。

当前架构以实际训练入口 `--model 4b5sds` 为准：
- 外层保留 U 形 encoder/decoder 外壳；纯 U-DiT（无 SDS、无 helios_full）
  只在 `sds_enabled=False` 且 `helios_full=False` 的回退配置中出现。
- SDS 路径：共享前段(8) -> 非对称窄双链核心(12, S=0.5D / R=0.75D)
  -> 共享后段(8) -> full_head 统一 x0；双链间低秩通信 r256。
  中段由 SDS 双链替换原 bottleneck + 部分 enc/dec，不再是纯单分辨率主干。
- `helios_full=True` 时走完整双螺旋（两条等地位链 + 双向耦合 +
  CrossStrandInterface + UnifiedX0Head），与 SDS 路径互斥。
- `PatchMerge3D` / `PatchUnmerge3D` 仍用于 SDS coarse 分支及金字塔兼容，
  所以「空间/时间 token 不做金字塔下采样」只适用于旧 U-DiT 基线描述。

设计要点（仍适用于未开启 SDS / helios_full 的外壳与回退路径）：
  §3.2  条件注入 = AdaLN-Zero（时间步 + 文本 emb，移除 token 拼接）
  §3.3  skip = 可学习门控 α（初始 0.1）+ 谱约束（spectral norm），可置 0 退化
  §3.4  注意力 = 2+1D 分解（空间 Attn + 时序 Attn 交替），时序头可选因果掩码
        瓶颈层保留完整 3D 联合注意力（JointAttention）
  §3.5  FFN = SwiGLU 或可选 HG-ConvGLU
  §3.6  输出头 = 速度场主头 + 轻量时序辅助头（帧间相似度残差）

条件与控制信号契约（2026-12-01 补齐，改这些地方前先读）：
  1. text_emb 必须是"逐样本文本加载 + dropout 之后"的版本。P1-self 阶段
     make_batch 返回时文本还是零占位，条件必须在更晚才绑定（wired_runtime.
     set_batch_condition），否则 219M 的 causal FFN 全程吃零条件。
  2. PAU 的 intent 输入层按 vlm_dim=4096 建（ckpt 形状），实际拿到的是
     NorthBridge 的 3072 维；补零适配在 SyntaxCompiler.forward 内部完成，
     调用方传原始宽度，不要在这里 pad 或截断。
  3. PAU 的 ffn_mod / tier_mod 必须显式传进 SDS 双链核心（sds_core 循环），
     只接 stem/tail 等于没接——双链才是 SDS 的中段主体。
  4. crossmodal_budget：本文件只在它为 None 时采用 PAU 的 cross_budget；
     训练循环固定传 0.5，所以 PAU 这一路当前不生效（未决语义，非 bug）。
  5. helios_struct_mem / helios_ebm_gate 只认 cfg 开关。训练/采样必须同源，
     靠 architecture["model_flags"] 传递，否则采样会少建模块并静默丢权重。
  6. SRF / MSP 默认开启（srf_enabled / msp_enabled 默认 True），只对
     sds_enabled=True 生效；非 SDS kind 会打印一行提示后跳过，不改别的 kind。
     两者都靠"末层零初始化"保证 step0 逐 bit 恒等，**门/α 初值刻意非 0**
     （srf_alpha≈0.1），否则 tanh(0) 与零初始化末层互为前提，谁也拿不到梯度。
  7. 开 MSP 必须同时把 dual_sem_head 的 B 路 gate 置零并冻结
     （msp_disable_output_semantic）。否则输出端与双链中段两条语义路径同时
     改结果，等于"语义槽迁移"没发生，只多了一份参数。

注意：此文件只定义"模型长什么样"，不含训练/蒸馏/量化逻辑。
历史文档里的「单分辨率 U 形 DiT / U-DiT 底座」属于旧版描述，不可再当作
当前 4b5sds 架构的事实。
"""

import math
import os
import warnings
from contextlib import nullcontext
from functools import lru_cache
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any

import torch
import torch.nn as nn

# 2026-12-09 统一显存管理策略层（SAC / TapeSAC / SXPL-aware）。
# 默认开、各自独立回滚；不静默跳过 SXPL 梯度路径。
try:
    from activation_policy import (
        get_policy as _get_act_policy, outer_ckpt as _outer_ckpt,
        sxpl_nested_suppressed as _sxpl_nested_suppressed,
    )
except ImportError:
    try:
        from .activation_policy import (
            get_policy as _get_act_policy, outer_ckpt as _outer_ckpt,
            sxpl_nested_suppressed as _sxpl_nested_suppressed,
        )
    except ImportError:
        _get_act_policy = _outer_ckpt = _sxpl_nested_suppressed = None

# 2026-12-10 主干可逆残差（默认关；PYRAGATE_MAIN_REVERSIBLE=1 显式开启）。
# 端到端实测：可逆 ON 比 OFF 慢 23%（bwd 8.38s vs 4.78s）且多吃 250MB，
# 详见 reversible_main.main_reversible_enabled() 的 A/B 表。
# 不改动外部接口，skip/tap/gidx/head 全部保持原样。
try:
    from reversible_main import (
        ReversibleResidual as _ReversibleResidual,
        main_reversible_enabled as _main_reversible_enabled,
        custom_backward_enabled as _custom_bwd_enabled,
        reversible_mode as _rev_mode,
    )
except ImportError:
    try:
        from .reversible_main import (
            ReversibleResidual as _ReversibleResidual,
            main_reversible_enabled as _main_reversible_enabled,
            custom_backward_enabled as _custom_bwd_enabled,
            reversible_mode as _rev_mode,
        )
    except ImportError:
        _ReversibleResidual = None
        _main_reversible_enabled = lambda: False
        _custom_bwd_enabled = lambda: False
        _rev_mode = lambda: "midpoint"
import torch.nn.functional as F
import torch.utils.checkpoint as _ckpt      # 梯度检查点（V2-23）

# 2026-12-02 轻量融合算子（默认关闭；SAKIKO_FUSED_OPS=1 或 --fused-ops 开）。
# 关闭时全部回退 eager，与旧路径逐位一致；开启时 AdaLN/RoPE 前向已验证逐位一致。
try:
    from fused_ops import (
        fused_rmsnorm_modulate as _fused_rmsnorm_modulate,
        fused_residual_gate as _fused_residual_gate,
        fused_rope_apply as _fused_rope_apply,
        local_bias_base as _fused_local_bias_base,
        causal_mask as _fused_causal_mask,
        local_window_bias as _fused_local_window_bias,
        enabled as _fused_enabled,
        set_enabled as set_fused_ops_enabled,
    )
except ImportError:                                  # 作为 package 导入时
    from .fused_ops import (
        fused_rmsnorm_modulate as _fused_rmsnorm_modulate,
        fused_residual_gate as _fused_residual_gate,
        fused_rope_apply as _fused_rope_apply,
        local_bias_base as _fused_local_bias_base,
        causal_mask as _fused_causal_mask,
        local_window_bias as _fused_local_window_bias,
        enabled as _fused_enabled,
        set_enabled as set_fused_ops_enabled,
    )

# RoPE 基频可切换：默认 10000 与原训练/ckpt 完全一致；A/B 时用环境变量
# SAKIKO_ROPE_THETA=1000/100，训练与采样必须在同一进程环境里设置。
ROPE_THETA = float(os.environ.get("SAKIKO_ROPE_THETA", "10000.0"))

# 2026-12-07 隐式同步消除：band_cond 的诊断 norm（仅用于训练日志 bcn=，不参与前向）
# 默认只保留 GPU tensor，不再每步 float() 做 GPU->CPU 同步 / 触发 dynamo graph break。
# 回滚：PYRAGATE_DIAG_NORM_EAGER_SYNC=1 恢复旧的每步 float() 同步行为（对照用）。
_DIAG_NORM_EAGER_SYNC = os.environ.get("PYRAGATE_DIAG_NORM_EAGER_SYNC", "0") == "1"

try:
    from attn_backend import attention as dispatch_attention, backend_diagnose
except ImportError:                                  # 作为 package 导入时
    from .attn_backend import attention as dispatch_attention, backend_diagnose

try:
    from isara.irepa_proj import conv_project as _irepa_conv_project
    from isara.irepa_proj import spatial_zscore as _irepa_zscore
    from isara.sara_router import saliency as _sara_saliency
except ImportError:
    from .isara.irepa_proj import conv_project as _irepa_conv_project
    from .isara.irepa_proj import spatial_zscore as _irepa_zscore
    from .isara.sara_router import saliency as _sara_saliency

# a2_v2 算力层：混合线性注意力（默认关闭，softmax 逐值等价主线）。
try:
    from linear_attn import HybridLinearAttention as _HybridLinearAttention
except ImportError:
    from .linear_attn import HybridLinearAttention as _HybridLinearAttention

# a2_v2 语义层：压缩跨模态 + 非对称特权（默认不实例化）。
try:
    from asymmetric_crossmodal import AsymmetricCrossModal as _AsymmetricCrossModal
except ImportError:
    from .asymmetric_crossmodal import AsymmetricCrossModal as _AsymmetricCrossModal

try:
    from full_gated_head import FullGatedTokenHead
except ImportError:                                  # 作为 package 导入时
    from .full_gated_head import FullGatedTokenHead

# HELIOS-X HG-ConvGLU FFN（2026-11-30）：可选替换主干 SwiGLU。缺文件时降级为 None，
# ffn_type 默认 swiglu 时完全不依赖本导入，旧行为不变。
try:
    from hg_convglu import HGConvGLU as _HGConvGLU
except ImportError:
    try:
        from .hg_convglu import HGConvGLU as _HGConvGLU
    except ImportError:
        _HGConvGLU = None

# 2026-12-09：SXPL 作为主干 FFN 的低秩替换（用户拍板：旁挂学不进主干，
# 改为直接替换 FFN，省参数 + 让 SXPL 真正进主干前向）。缺文件时降级 None。
try:
    from dpl import DPLCore as _DPLCore, DPLConfig as _DPLConfig
except ImportError:
    try:
        from .dpl import DPLCore as _DPLCore, DPLConfig as _DPLConfig
    except ImportError:
        _DPLCore = None
        _DPLConfig = None

# 2026-12-10 多核并行单元（论文口径，用户指定）：
# H' = H + W_o[ αA(H) + βB(H) + γC(H) ]，A=张量交互 / B=谱算子 / C=几何关系。
# 用于 FFN 容量回填；缺文件时降级为原来的门控 SwiGLU 旁路。
try:
    from multi_core import ParallelMultiCore as _ParallelMultiCore
except ImportError:
    try:
        from .multi_core import ParallelMultiCore as _ParallelMultiCore
    except ImportError:
        _ParallelMultiCore = None

# 2026-12-10 PL-X 四组件（多速率状态/跨深度记忆/自适应阻尼/选择性容量）：
# 无状态设计，与 checkpoint 重算兼容；每 N 块注入一个，默认关密度由 env 控制。
try:
    from plx import PLXBlock as _PLXBlock
except ImportError:
    try:
        from .plx import PLXBlock as _PLXBlock
    except ImportError:
        _PLXBlock = None

# 2026-12-10 HELIOS-X HX3 核心接入（C1/C2/C4 残差旁路）：
# 只接能进视频前向的核心；ueir/world/pae/gcf2/projection 不是同构张量模块，
# 不硬接。默认开，回滚 PYRAGATE_HELIOS_X=0 / EVERY=0。
try:
    from helios_x_bridge import (
        HeliosXCoreResidual as _HeliosXCoreResidual,
        helios_x_enabled as _helios_x_enabled,
        helios_x_every as _helios_x_every,
        helios_x_c2_rank as _helios_x_c2_rank,
        helios_x_cond_enabled as _helios_x_cond_enabled,
        parse_cores as _helios_x_parse_cores,
    )
except ImportError:
    try:
        from .helios_x_bridge import (
            HeliosXCoreResidual as _HeliosXCoreResidual,
            helios_x_enabled as _helios_x_enabled,
            helios_x_every as _helios_x_every,
            helios_x_c2_rank as _helios_x_c2_rank,
            helios_x_cond_enabled as _helios_x_cond_enabled,
            parse_cores as _helios_x_parse_cores,
        )
    except ImportError:
        _HeliosXCoreResidual = None
        _helios_x_enabled = lambda: False
        _helios_x_every = lambda: 0
        _helios_x_c2_rank = lambda: 512
        _helios_x_cond_enabled = lambda: False
        _helios_x_parse_cores = lambda: ()

# 2026-12-11 HELIOS-X 扩展子系统（HX1 UEIR / HX5 GCF2 / HX7 Projection 冻结）。
# HX2 WorldState 在 helios_x_bridge 里接 C2 的 M；HX4 PAE 接采样输出侧。
try:
    from helios_x_ext_bridge import (
        HeliosXExtBridge as _HeliosXExtBridge,
        helios_x_ext_enabled as _helios_x_ext_enabled,
    )
except ImportError:
    try:
        from .helios_x_ext_bridge import (
            HeliosXExtBridge as _HeliosXExtBridge,
            helios_x_ext_enabled as _helios_x_ext_enabled,
        )
    except ImportError:
        _HeliosXExtBridge = None
        _helios_x_ext_enabled = lambda: False

# 2026-12-10 随机量化激活压缩（ActNN 思路，ROCm torch2.x 自研）：
# checkpoint 保存的块输入 z 改为 int8 + per-group scale，前向逐位等价、
# 反向无偏重建。实测双重负收益（慢5.4% + 峰值反增0.30GB + b=4 多占678MB），
# 故默认关；PYRAGATE_SQACT=1 实验开启。实现与自测保留作实验资产。
try:
    from stochastic_act import (quant_checkpoint as _quant_checkpoint,
                                sqact_enabled as _sqact_enabled,
                                SQActStats as _SQActStats)
except ImportError:
    try:
        from .stochastic_act import (quant_checkpoint as _quant_checkpoint,
                                     sqact_enabled as _sqact_enabled,
                                     SQActStats as _SQActStats)
    except ImportError:
        _quant_checkpoint = None
        _sqact_enabled = None
        _SQActStats = None

# 2026-12-02 HOM-3：HGM 混合分支的 FFN 构造器。
# 注意用 build_hgm_fused（**构造时**解析基类）而不是直接绑一个类：
# unified_wiring 会把 hg_convglu.HGConvGLU 这个符号替换成
# HGConvGLUWithCausalCond（causal 条件 FFN），提前绑类会让 R 链 FFN
# 逃过那次替换，丢掉 12 个 causal-cond 分支。
try:
    from hgm_ffn import build_hgm_fused as _build_hgm_fused
except ImportError:
    try:
        from .hgm_ffn import build_hgm_fused as _build_hgm_fused
    except ImportError:
        _build_hgm_fused = None

# HELIOS-X 完整双螺旋（2026-11-30）：两条等地位链 + 双向耦合 + C接口 + unified x0。
try:
    from helios_full import (HeliosFullBlock as _HeliosFullBlock,
                             CrossStrandInterface as _CrossStrandInterface,
                             UnifiedX0Head as _UnifiedX0Head)
except ImportError:
    try:
        from .helios_full import (HeliosFullBlock as _HeliosFullBlock,
                                  CrossStrandInterface as _CrossStrandInterface,
                                  UnifiedX0Head as _UnifiedX0Head)
    except ImportError:
        _HeliosFullBlock = _CrossStrandInterface = _UnifiedX0Head = None

# HELIOS-X SDS（Single-Dual-Single，2026-11-30）：共享前后段 + 非对称窄双链。
try:
    from helios_sds import (SDSCoreBlock as _SDSCoreBlock,
                            SDSMerge as _SDSMerge,
                            SDSUnify as _SDSUnify)
except ImportError:
    try:
        from .helios_sds import (SDSCoreBlock as _SDSCoreBlock,
                                 SDSMerge as _SDSMerge,
                                 SDSUnify as _SDSUnify)
    except ImportError:
        _SDSCoreBlock = _SDSMerge = _SDSUnify = None

# AHT-SDS-X 异步异构时钟 / ASC 状态信封（L1 脚手架；None 时基线逐 bit 等价）。
try:
    from aht_clock import strand_sigma as _aht_strand_sigma
except ImportError:
    try:
        from .aht_clock import strand_sigma as _aht_strand_sigma
    except ImportError:
        _aht_strand_sigma = None

# PAU-DiT 语法平面：金字塔抽象语法层（默认不实例化，零门控恒等）。
try:
    from syntax_compiler import SyntaxCompiler as _SyntaxCompiler, tier_index as _tier_index
except ImportError:
    from .syntax_compiler import SyntaxCompiler as _SyntaxCompiler, tier_index as _tier_index

# VSA 块稀疏注意力（默认关闭；纯 torch 实现，ROCm 可跑，不依赖 CUDA kernel）。
try:
    from vsa_attention import vsa_sparse_attention as _vsa_sparse_attention
except ImportError:
    from .vsa_attention import vsa_sparse_attention as _vsa_sparse_attention

# ---------------------------------------------------------------------------
# sakiko_op 门控算子接入（v2.0 挂载点：GatedSkip）
# ---------------------------------------------------------------------------
# 算子包在 pyragate 父目录的 sakiko_op/，从 model/ 直接跑自检时不在 sys.path。
# 这里做路径兜底 + try/except 降级：算子包缺失时主干退回原生加法，绝不因可选算子崩溃。
import os as _os
import sys as _sys
_PYRAGATE_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _PYRAGATE_ROOT not in _sys.path:
    _sys.path.insert(0, _PYRAGATE_ROOT)
try:
    from sakiko_op.switch import gated_residual as _gated_residual_op, \
        use_custom_op as _sakiko_use_custom_op, hits as _sakiko_hits
    _SAKIKO_AVAILABLE = True
except Exception:                                    # 算子包缺失/版本不含 switch → 原生降级
    _SAKIKO_AVAILABLE = False
    def _sakiko_use_custom_op(explicit=None):
        return False
    def _sakiko_hits(reset=False):
        return {}
    def _gated_residual_op(x, branch, gate, tag="default", use_op=None):
        # 兜底路径与 switch.py 的 native 分支语义一致（gate=0 严格返回 x）
        if isinstance(gate, torch.Tensor):
            # 不能用“值为 0 就 return x”短路：零初始化门控会因此丢图、永久拿不到梯度。
            # 与 sakiko_op/switch.py 的 native 分支保持一致：x + 0*branch 数值等价但保留梯度。
            return x + gate.to(x.dtype) * branch
        if float(gate) == 0.0:
            return x
        return x + gate * branch


# 小门控/零起步参数：训练时必须 fp32 + 独立优化器，否则会被 bf16 参数舍入
# 和 Adafactor 的 eps2 尺度下限一起冻死（5044 步 local_conv.gate 卡在 1/512）。
_GATE_NAME_SUFFIXES = ("scale_shift_table", "out_gate", ".gate", ".pool_gate")


def is_gate_param(name: str) -> bool:
    """判断是否属于必须 fp32 / 独立 optimizer 的门控参数。"""
    if any(name.endswith(s) for s in _GATE_NAME_SUFFIXES):
        return True
    # 2026-11-24 低频头新增的极小标量表：bf16 在 -2 / 0.01 量级的量子
    # 会把 Adafactor 的 2e-3 步长直接抹掉，必须 fp32。
    if name.startswith("full_head.high_gate."):
        return True
    # 2026-11-24 内嵌 Dual-Act：Rezero 标量/频带 Norm/Patch Norm 全部 fp32。
    if name.startswith(("full_head.dualact_gate.", "full_head.band_norm.",
                        "full_head.patch_norm.")):
        return True
    if (name.startswith("full_head.channel_gate.") or name.endswith("rpe.gamma")
            or name.endswith("out_gain")):
        return True
    # 2026-12-03：pre_proj_scale 不可加入本函数。它是 1 维 (1536)、前向直接
    # `feat(bf16) * scale.view(1,C,1,1)`，无 .to(x.dtype) 兜底；提升 fp32 会让
    # 乘积升成 fp32，紧接着 final_proj(Conv2d bf16) 报 dtype mismatch。
    # 该参数改用 SR master（fp32 累加 + 随机舍入写回 bf16）保护，参数本体保持 bf16。
    if (name.startswith("skips.") or name.startswith("global_moe.")) and (
            name.endswith(".alpha") or name.endswith(".scale")):
        return True
    return False


def promote_gate_params_fp32(model) -> int:
    """把门控参数提升到 fp32（只改这些标量/小表，不动 4B 主干 bf16）。

    2026-11-26 追加：**所有 0 维参数**也一并升 fp32。
    原因：0 维 fp32 张量在 PyTorch 里按标量参与类型提升（bf16 * 0dim_fp32
    -> bf16，实测），所以升 fp32 不改前向 dtype；但不升的话，`alpha`
    (≈0.98)、`band_head_scale`(0.05)、`low_gate_logit` 这些 0 维量的 bf16
    量子高达 3.8e-3，而 gate/head 组 lr 只有 2.5e-4 → 每步位移不足半个
    量子，被 round-to-nearest 静默吞掉，实测 `alpha=0.00e+00(0.0q)`。
    """
    n = 0
    for name, p in model.named_parameters():
        if (is_gate_param(name) or p.dim() == 0) and p.dtype != torch.float32:
            p.data = p.data.float()
            n += 1
    return n


# ---------------------------------------------------------------------------
# 3D RoPE（对齐教师 Wan2.2，wan22/modules/model.py:31-70）
# ---------------------------------------------------------------------------

def rope_params(max_seq_len: int, dim: int, theta: float = 10000.0) -> torch.Tensor:
    """[兼容/自检保留] 复数相位表 complex128。

    生产前向已改用 rope_cos_sin()（实数 fp32）根治 B1 —— complex buffer 被
    Module.to(bf16) 转换时会静默丢弃虚部，使 RoPE 退化为静态缩放。本函数仅
    保留给 selftest §8f 的「对齐教师 Wan2.2」参考实现使用，不进生产前向。
    """
    assert dim % 2 == 0, "RoPE head_dim 必须偶数"
    freqs = torch.outer(
        torch.arange(max_seq_len, dtype=torch.float64),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float64).div(dim)),
    )
    return torch.polar(torch.ones_like(freqs), freqs)   # [max_seq_len, dim/2] complex


def rope_apply_3d(x: torch.Tensor, grid: Tuple[int, int, int], freqs: torch.Tensor) -> torch.Tensor:
    """[兼容/自检保留] 复数版 3D RoPE，供 selftest 逐值对齐教师用。生产前向不用。"""
    N, n, d = x.shape
    T, H, W = grid
    assert N == T * H * W, f"RoPE token 数 {N} 与 grid {grid} 不符"
    c = d // 2                                  # 每 head 的复数通道数
    f_t, f_h, f_w = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    x_c = torch.view_as_complex(x.to(torch.float64).reshape(N, n, c, 2))
    freqs_i = torch.cat([
        f_t[:T].view(T, 1, 1, -1).expand(T, H, W, -1),
        f_h[:H].view(1, H, 1, -1).expand(T, H, W, -1),
        f_w[:W].view(1, 1, W, -1).expand(T, H, W, -1),
    ], dim=-1).reshape(N, 1, -1)
    y = torch.view_as_real(x_c * freqs_i).flatten(2)   # [N, n, d]
    return y.to(x.dtype)


def rope_cos_sin(max_seq_len: int, dim: int, theta: float = 10000.0
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    """[生产路径] 实数 fp32 cos/sin 表（R1/R9 + 根治 B1）。

    - 实数表被 Module.to(bf16) 转换只降精度、不丢信息（complex 会丢虚部 → B1）。
    - fp32 生成、模型级共享一份（R9：不再每块各存一份 complex 表）。
    - 返回 (cos, sin)，各 [max_seq_len, dim]；两半重复以适配 rotate_half 形式。
    """
    assert dim % 2 == 0, "RoPE head_dim 必须偶数"
    c = dim // 2                                        # 复数通道数
    inv_freq = 1.0 / torch.pow(
        theta, torch.arange(0, dim, 2, dtype=torch.float32).div(dim))
    freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
    # 返回 [L, c]（每个复数通道一个频率），施加时 repeat_interleave 到 [L, dim]。
    # 注意：不是 cat([cos,cos]) —— 那对应 half-split 配对，与复数版 view_as_complex
    # 的相邻配对不等价（实测差 6.89）。
    return freqs.cos(), freqs.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """RoPE 实数旋转：相邻配对 [-x_odd, x_even]，严格匹配 view_as_complex 的
    (x[2j], x[2j+1]) 配对。"""
    x = x.reshape(*x.shape[:-1], -1, 2)
    return torch.stack((-x[..., 1], x[..., 0]), dim=-1).flatten(-2)


@lru_cache(maxsize=32)
def _rope_table_factory(max_seq_len: int, head_dim: int, theta: float
                        ) -> Tuple[torch.Tensor, torch.Tensor]:
    """R9：模型级共享一份实数 cos/sin 表（lru_cache 按 shape 缓存，不随模型 .to()）。
    返回 fp32 CPU 表；施加前按 q.dtype cast（bf16 走快速路径）。
    """
    return rope_cos_sin(max_seq_len, head_dim, theta)


def rope_apply_real(x: torch.Tensor, grid: Tuple[int, int, int],
                    cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """[生产路径] 实数 3D RoPE，batch 广播无 Python loop（R1）。

    x: [B, N, n_heads, head_dim] 或 [N, n_heads, head_dim]（兼容两种调用）；
    cos/sin: [max_seq_len, head_dim] 模型级共享实数表。
    t/h/w 三段分频与复数版完全一致（数值等价，差 ≤1 ULP）。
    """
    squeezed = x.dim() == 3
    if squeezed:
        x = x.unsqueeze(0)
    B, N, n, d = x.shape
    T, H, W = grid
    assert N == T * H * W, f"RoPE token 数 {N} 与 grid {grid} 不符"
    c = d // 2                                          # 复数通道数
    c3 = c // 3
    # cos/sin 是 [L, c]（每复数通道一频），按 t/h/w 分频（与复数版 rope_apply_3d 同）
    split = [c - 2 * c3, c3, c3]
    ct, ch, cw = cos.split(split, dim=-1)
    st, sh, sw = sin.split(split, dim=-1)
    def grid_table(tab_t, tab_h, tab_w):
        g = torch.cat([
            tab_t[:T].view(T, 1, 1, -1).expand(T, H, W, -1),
            tab_h[:H].view(1, H, 1, -1).expand(T, H, W, -1),
            tab_w[:W].view(1, 1, W, -1).expand(T, H, W, -1),
        ], dim=-1).reshape(1, N, 1, c)                  # [1,N,1,c] 复数通道级
        return g.repeat_interleave(2, dim=-1)           # -> [1,N,1,d] 实数配对级
    cos_g, sin_g = grid_table(ct, ch, cw), grid_table(st, sh, sw)
    # 按 x dtype 计算：x 为 bf16 时走 bf16 快速路径（实测 3.6×，见审查报告 R1）
    xf = x.to(cos_g.dtype) if x.dtype in (torch.bfloat16, torch.float16) else x.float()
    y = xf * cos_g + rotate_half(xf) * sin_g
    y = y.to(x.dtype)
    return y.squeeze(0) if squeezed else y


@lru_cache(maxsize=32)
def _rope_grid_table_runtime(max_seq_len: int, head_dim: int, theta: float,
                             grid: Tuple[int, int, int], device_type: str,
                             device_index: int, dtype_name: str):
    """Cache the per-grid, device-resident RoPE tables.

    Before this cache, every attention block rebuilt an [1,N,1,d] cat + a
    repeat_interleave for both cos and sin on every forward step. At N=990,
    30 blocks that is a steady stream of small allocations and copies with no
    numerical effect. The cache is keyed by grid/device/dtype, so switching
    resolution or device cannot silently reuse the wrong table.
    """
    # 2026-11-30 N8：与 DCT 基同理，此表是跨前向/采样复用的全局缓存。
    # 若首次在 inference_mode 下创建，后续训练 backward 会踩
    # "Inference tensors cannot be saved for backward"。强制普通张量上下文。
    with torch.inference_mode(False), torch.no_grad():
        cos_cpu, sin_cpu = _rope_table_factory(max_seq_len, head_dim, theta)
        dtype = getattr(torch, dtype_name)
        device = torch.device(device_type) if device_index < 0 else torch.device(
            device_type, device_index)
        cos = cos_cpu.to(device=device, dtype=dtype)
        sin = sin_cpu.to(device=device, dtype=dtype)
        T, H, W = grid
        N = T * H * W
        c = head_dim // 2
        c3 = c // 3
        ct, ch, cw = cos.split([c - 2 * c3, c3, c3], dim=-1)
        st, sh, sw = sin.split([c - 2 * c3, c3, c3], dim=-1)

        def grid_table(tab_t, tab_h, tab_w):
            out = torch.cat([
                tab_t[:T].view(T, 1, 1, -1).expand(T, H, W, -1),
                tab_h[:H].view(1, H, 1, -1).expand(T, H, W, -1),
                tab_w[:W].view(1, 1, W, -1).expand(T, H, W, -1),
            ], dim=-1).reshape(1, N, 1, c).repeat_interleave(2, dim=-1)
            return out.clone() if out.is_inference() else out

        return grid_table(ct, ch, cw), grid_table(st, sh, sw)


def rope_apply_grid(x: torch.Tensor, cos_g: torch.Tensor, sin_g: torch.Tensor):
    """Apply precomputed grid RoPE tables to [B,N,heads,head_dim]."""
    squeezed = x.dim() == 3
    if squeezed:
        x = x.unsqueeze(0)
    if _fused_enabled():
        y = _fused_rope_apply(x, cos_g, sin_g)
        return y.squeeze(0) if squeezed else y
    xf = x.to(cos_g.dtype) if x.dtype in (torch.bfloat16, torch.float16) else x.float()
    y = (xf * cos_g + rotate_half(xf) * sin_g).to(x.dtype)
    return y.squeeze(0) if squeezed else y


# ---------------------------------------------------------------------------
# 伪世界状态（2026-12-03）
# ---------------------------------------------------------------------------
# 背景：v3.1 的 plan_cond / sds_hwm_bridge 只消费"已编译的计划/场景世界状态"。
# 但训练集只有 latent + text_emb，`semantic_plan` 与 `_last_world_encoding`
# 在训练前向里恒为 None，于是这两个模块虽然被构造、日志也打印 "on"，
# 前向却从不执行 —— 实测 56 个张量从 step2000 起 bit 级不变（Δ 精确 0）。
# 这里提供一个最小只读视图，让两个模块在"只有文本"时也能真正参与前向。

class _PseudoWorldState:
    """最小 world_state 视图：只需 states [B,N,D] 与 mask [B,N]。"""

    __slots__ = ("states", "mask", "relations", "camera", "event", "source")

    def __init__(self, states, mask):
        self.states = states
        self.mask = mask
        self.relations = None
        self.camera = None
        self.event = None
        self.source = "text_state_proj"


class _PseudoPlan:
    """最小计划视图：plan_cond 只读 `world_state`。"""

    __slots__ = ("world_state",)

    def __init__(self, world_state):
        self.world_state = world_state


# ---------------------------------------------------------------------------
# G7 (OP_094–122) 执行层等价优化 helpers（2026-12-10）
# ---------------------------------------------------------------------------
# 约束：只做执行层等价改写；不改构造/forward 签名、参数名、初始化语义、
# state_dict key、默认配置。缓存全部是模块级普通容器，不进 state_dict。
# 权重缓存按 (data_ptr, _version, shape, dtype, device) 失效：optimizer
# 原地更新会递增 _version，.to()/重新赋值会换 data_ptr，因此不会用到陈旧权重。

_G7_W_CACHE: dict = {}
_G7_W_CACHE_MAX = 16


def _g7_wkey(tensors) -> tuple:
    return tuple(
        (t.data_ptr(), getattr(t, "_version", 0), tuple(t.shape),
         str(t.dtype), str(t.device))
        for t in tensors
    )


def _g7_cache_put(key, value):
    if len(_G7_W_CACHE) >= _G7_W_CACHE_MAX:
        # 只保留最近一条；版本键保证旧条目本来也已失效。
        _G7_W_CACHE.clear()
    _G7_W_CACHE[key] = value


def _g7_can_fuse(x: torch.Tensor, weights) -> bool:
    """混合精度/autocast 下回退 eager，避免改变 cast 时点。"""
    if torch.is_autocast_enabled() or torch.is_autocast_cpu_enabled():
        return False
    w0 = weights[0]
    return (x.device == w0.device and x.dtype == w0.dtype
            and all(w.device == w0.device and w.dtype == w0.dtype
                    and w.ndim == 2 for w in weights))


def _g7_make_composed_fn(slices, composed):
    """工厂：闭包携带切片计划与合成权重，apply 只收张量参数。"""
    slices = tuple(slices)

    class _G7ComposedLinear(torch.autograd.Function):
        """单次 GEMM：out = x @ composed.T，梯度按 slices 散射回各参数。"""

        @staticmethod
        def forward(ctx, x, *tensors):
            ctx.save_for_backward(x, composed)
            return F.linear(x, composed)

        @staticmethod
        def backward(ctx, grad_out):
            x, w = ctx.saved_tensors
            grad_x = grad_out.matmul(w)
            go = grad_out.reshape(-1, grad_out.shape[-1])
            xi = x.reshape(-1, x.shape[-1])
            grad_w = go.transpose(0, 1).matmul(xi)
            return (grad_x,) + tuple(grad_w[so, si] for so, si in slices)

    return _G7ComposedLinear


def _g7_composed_linear(x, tensors, slices, key):
    """按 key 缓存合成权重与 Function 类型，单次 GEMM 代替多次 Linear。"""
    cached = _G7_W_CACHE.get(key)
    if cached is None:
        with torch.no_grad():
            out_dim = sum(int(t.shape[0]) for t in tensors)
            # 块对角：in 维是各组切片之和；cat：每组切片是 full slice。
            in_dim = max(int(s[1].stop) if s[1].stop is not None
                         else int(tensors[0].shape[1]) for s in slices)
            composed = x.new_zeros(out_dim, in_dim)   # 非对角块必须为零
            for t, (so, si) in zip(tensors, slices):
                composed[so, si].copy_(t.detach())
        cached = (composed, _g7_make_composed_fn(slices, composed))
        _g7_cache_put(key, cached)
    composed, fn = cached
    return fn.apply(x, *tensors)


def _g7_cat_linear(x, weights, key):
    """同输入多个 Linear -> 一次 GEMM（权重沿 out 维 cat）。"""
    full = slice(None)
    slices = [(slice(i * int(w.shape[0]), (i + 1) * int(w.shape[0])), full)
              for i, w in enumerate(weights)]
    return _g7_composed_linear(x, weights, slices, key)


def _g7_rms_norm(x, weight, eps: float, dim: int) -> torch.Tensor:
    """共享归约入口：F.rms_norm 内部 fp32 累加，weight 需与 x 同 dtype。"""
    return F.rms_norm(x, (dim,), weight, eps=eps)


def _g7_attn_backend(name: str) -> str:
    """默认 math/等价；显式指定的 flash/AITER/新后端原样透传（已是 opt-in）。

    只把默认 "auto" 钉到 math：消除后端选择的不确定性（ROCm 上 flash/
    efficient 内核无效），不改变显式后端请求的语义。
    """
    if str(name).lower() == "auto" and str(
            os.environ.get("SAKIKO_G7_ATTN_OPTIN", "")).lower() not in (
            "1", "true", "yes"):
        return "math"
    return name


@lru_cache(maxsize=128)
def _g7_token_plan(B: int, T: int, H: int, W: int, C: int):
    """纯 Python token reshape 计划缓存（不缓存张量，不进 state_dict）。"""
    N = T * H * W
    return {
        "n": N,
        "spatial_in": (B, T, H * W, C),
        "spatial_out": (B, T, H * W, C),
        "temporal_in": (B, T, H, W, C),
        "temporal_perm": (0, 2, 3, 1, 4),
        "temporal_out": (B, H, W, T, C),
        "temporal_perm_back": (0, 3, 1, 2, 4),
        "out_perm": (0, 7, 1, 4, 2, 5, 3, 6),
    }


# ---------------------------------------------------------------------------
# 基础构件
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Wan 风格 RMSNorm（对齐教师，见 wan22/modules/model.py:82）。"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # L0: F.rms_norm 单融合核替手写 .float() 往返（fp32 diff=0 已验证）。
        # G7: 统一走共享归约 helper（与 QwenRMSNorm 风格同入口），语义不变。
        return _g7_rms_norm(x, self.weight, self.eps, self.dim)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """AdaLN 调制：x * (1+scale) + shift。shape 广播对齐 [B,L,C]。"""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TeacherAdaLN(nn.Module):
    """L1 教师式条件调制（对齐 Wan 的共享 embedder + 每块小表设计）。

    旧版每块一个 Linear(dim,6*dim)=56.6M，26 块 = 1.47B（占全模型 32.5%，
    但只吃池化 cond、算力占比 0.048%，是纯显存死开销）。
    教师做法：共享 embedder MLP (dim->dim) 只算一次，每块一个 (1,6,dim) 小表
    提供逐块独立的 6 段调制偏置 → 参数 1.47B → ~10M，省 ~1.46B / ~2.9GB 权重。

    教师 Wan 的 blocks.N.modulation 形状 (1,6,3072) 与此处逐块表同构 → 热启动可直拷。
    """
    def __init__(self, dim: int, cond_dim: int, eps: float = 1e-6, segments: int = 6):
        super().__init__()
        self.dim = dim
        self.segments = segments
        # R8: 两层 MLP（教师同款；原单层 Linear(t_emb_dim,dim)+SiLU）
        # 2026-11-23 结构对齐：教师是 time_projection.1 = Linear(3072, 18432=6*dim)，
        # 每块再叠加 blocks.N.modulation (1,6,dim)。原来只输出 1 个 dim 向量再广播到
        # 6 段，shift/scale/gate 被迫完全相同（教师实测 6 段近乎正交，cos -0.14~0.83）。
        self.embedder = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, segments * dim),
        )
        nn.init.zeros_(self.embedder[-1].weight)
        nn.init.zeros_(self.embedder[-1].bias)

    def forward(self, cond_raw: torch.Tensor) -> torch.Tensor:
        """cond_raw: [B, cond_dim] -> e: [B, segments*dim]；调用方再 unflatten 成 [B,segments,dim]。"""
        return self.embedder(cond_raw)


MLP_RATIO = 8 / 3   # 用户指定：原生 FFN(mlp_ratio=4, 2 矩阵) -> SwiGLU(8/3, 3 矩阵) 参数持平
                    # 校验：原生 2*d*4d=8d²；SwiGLU 3*d*(8/3 d)=8d² ✓

class SwiGLU(nn.Module):
    """Dual-Act 分段激活 SwiGLU（架构图 Udit 4.5B 主干 FFN，V2-24）。

    原生 SwiGLU: w3(silu(w1(x)) * w2(x))。
    Dual-Act（架构图 §4）：|z| < t 段用 SiLU，|z| >= t 段平滑线性压缩，
    逐 token 阈值 t 可由 VLM Slot 特征经北大桥下发（t_cond，阶段2）；
    阶段1 无 VLM，用可学习标量阈值。分段用 where 实现 → torch.compile 友好。

    参数量：3 个矩阵与原生持平（8d²），额外仅 1 个标量阈值/层，不改变 4.5B 校准。
    dual_act=False 时严格退化为标准 SwiGLU（数值等价、自检兼容）。
    """
    def __init__(self, dim: int, hidden_dim: Optional[int] = None, bias: bool = False,
                 dual_act: bool = False, init_threshold: float = 1.0):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = round(dim * MLP_RATIO)
        # L0: w1/w2 合并为单个 GEMM（2*hidden 输出后 chunk），核数减半。
        self.hidden_dim = hidden_dim
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)  # 输出投影
        self.dual_act = bool(dual_act)
        # F1: 阈值 2.5→1.0（实测 2.5 时 P(|z|>=t)=3e-5 压缩支全死且梯度锁死；
        #     1.0 对应约 8-9% 元素进压缩区，支路存活可学）。
        self.log_threshold = nn.Parameter(torch.tensor(math.log(init_threshold)))
        self.compress_slope = 0.1

    @property
    def w1(self):
        """兼容视图（selftest 直接引用 .w1/.w2）：w12 前半。"""
        return self._w12_view(0)

    @property
    def w2(self):
        return self._w12_view(1)

    def _w12_view(self, idx: int) -> nn.Linear:
        if not hasattr(self, "_w12_views"):
            d, h = self.hidden_dim, self.w12.in_features
            views = []
            for j in range(2):
                sl = nn.Linear(h, d, bias=self.w12.bias is not None)
                sl.weight = torch.nn.Parameter(self.w12.weight[j * d:(j + 1) * d],
                                               requires_grad=False)
                if self.w12.bias is not None:
                    sl.bias = torch.nn.Parameter(self.w12.bias[j * d:(j + 1) * d],
                                                 requires_grad=False)
                views.append(sl)
            self._w12_views = views
        return self._w12_views[idx]

    def forward(self, x: torch.Tensor, t_cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        z, v = self.w12(x).chunk(2, dim=-1)
        if not self.dual_act:
            return self.w3(F.silu(z) * v)
        t = self.log_threshold.exp()
        if t_cond is not None:                       # 阶段2：逐 token 阈值（VLM Slot）
            t = t + t_cond
        # G7: |z| 复用一次；分段逐元素融合，少一个临时张量，数值与旧式一致。
        az = z.abs()
        lo = F.silu(z)
        hi = F.silu(t) + (az - t) * self.compress_slope * torch.sign(z)
        act = torch.where(az < t, lo, hi)
        return self.w3(act * v)


class _SXPLFFN(nn.Module):
    """SXPL(DPLCore) 作为主干 FFN 的低秩替换层（2026-12-09 用户拍板）。

    动机：SXPL shadow 旁挂不进主干，学了不生效；改为主干 FFN 直接替换，
    ①省参数（41M vs HGConvGLU 75.5M，每块省 34.5M）
    ②SXPL 真正进主干前向。
    step0 恒等（out 零初始化 + alpha≈0）→ FFN 输出为 0 → 主干残差 x+0，
    旧 ckpt 权重可安全丢弃，训练逐步学开（实测 it1 起全部参数有梯度）。

    接口与 SwiGLU/HGConvGLU 对齐：needs_grid=True, forward(x, t_cond=None, grid=None)。
    回滚：ffn_type != "sxpl" 即走原路径（默认 hg/swiglu 完全不变）。
    """
    needs_grid = True

    def __init__(self, dim: int, hidden_dim: Optional[int] = None,
                 groups: int = 8, rank: int = 256, depth: int = 1,
                 expand: bool = False, multi_core_on: bool = False,
                 plx_on: bool = False, r2_joint_on: bool = False,
                 helios_x_on: bool = False, **kwargs):
        super().__init__()
        if _DPLCore is None or _DPLConfig is None:
            raise RuntimeError("SXPL FFN 需要 model/dpl.py（DPLCore/DPLConfig）")
        self.dim = int(dim)
        self.groups = int(groups)
        self.rank = int(rank)
        self.depth = int(depth)
        cfg = _DPLConfig.from_env(dim=int(dim), groups=int(groups))
        # 尊重 sem_reread 的 rank 旋钮（同源），默认 256。
        try:
            _r = int(os.environ.get("PYRAGATE_SXPL_FFN_RANK", str(int(rank))))
            if _r > 0:
                cfg.coupling_rank = min(cfg.coupling_rank, _r)
        except Exception:
            pass
        self.core = _DPLCore(cfg)
        # 2026-12-09 显存优化：DPLCore 的四个 [D,D] 全尺寸投影
        # （spatial.out / functional.out / coupling.s_from_f / f_from_s）
        # 每个 9.4M 参数、在 5376 token 上产生大激活。替换为低秩 D->r->D，
        # 第二层零初始化保持 step0 恒等（tanh(0)=0 调制门仍为 1）。
        # 只作用于 FFN 替换路径，不影响 DPL shadow。回滚 PYRAGATE_SXPL_FFN_LR_OUT=0。
        self.lr_out = str(os.environ.get("PYRAGATE_SXPL_FFN_LR_OUT", "1")).strip().lower() \
            not in ("0", "false", "no", "off")
        if self.lr_out:
            _r = int(os.environ.get("PYRAGATE_SXPL_FFN_OUT_RANK", "128"))
            self._out_rank = max(1, min(_r, int(dim) - 1))
            self._make_lowrank_out(self.core.spatial, "out")
            self._make_lowrank_out(self.core.functional, "out")
            self._make_lowrank_out(self.core.coupling, "s_from_f")
            self._make_lowrank_out(self.core.coupling, "f_from_s")
        # ── 2026-12-10 FFN 容量回填（用户亲订："主干的压的太狠了，恢复一点敏感层"）──
        # 证据：model/dpl.py:153 DPLConfig.summary() 明文 "no_ffn_expansion": True，
        # DPL/SXPL 的设计前提就是「同维传播、不做 FFN 扩张」。拿它顶替 4x 扩张
        # FFN 后，单块 FFN 从 75.553M 掉到 6.425M，块内 FFN:attn 由 2:1 反转成
        # 1:6（实测：attn 37.749M 占 83.2%，ffn 6.425M 占 14.2%），每 token 的
        # 前馈容量被结构性抽掉。这里补一条**门控低秩扩张旁路**（SwiGLU 形状），
        # 只加在主干 16 个块上（scope=main），sds_core / helios 的 FFN 不动。
        # 默认 h = hidden_dim * 0.25（dim=3072 时 h=2048，每块 +18.87M）。
        # 回滚：PYRAGATE_SXPL_FFN_EXPAND=0，或 expand=False（scope!=main）。
        self.expand = bool(expand) and str(
            os.environ.get("PYRAGATE_SXPL_FFN_EXPAND", "1")).strip().lower() \
            not in ("0", "false", "no", "off")
        self.expand_h = 0
        self.exp_down = self.exp_gate = self.exp_up = None
        self.multi_core = None
        # 2026-12-10 用户亲订：回填不能用单一 SwiGLU 顶替，要走论文的多核并行单元。
        # 默认 core=multi（H' = H + W_o[αA(H)+βB(H)+γC(H)]）；
        # PYRAGATE_SXPL_FFN_CORE=swiglu 回滚到门控低秩旁路。
        self.expand_core = str(
            os.environ.get("PYRAGATE_SXPL_FFN_CORE", "multi")).strip().lower()
        # ① FFN 容量回填（SwiGLU 门控低秩旁路）：expand=True 的全部 16 块都建。
        # ② 论文三核并行单元：独立旁挂，只按 multi_core_on（每 N 块）建，
        #    两者叠加而非二选一——既补 FFN 容量，又让新计算核真正进前向。
        if self.expand:
            try:
                _ratio = float(os.environ.get("PYRAGATE_SXPL_FFN_EXPAND_RATIO", "0.25"))
            except ValueError:
                _ratio = 0.25
            _full = int(hidden_dim) if hidden_dim else int(dim) * 4
            _h = int(round(max(64.0, _full * max(0.0, _ratio)) / 64.0) * 64)
            self.expand_h = int(_h)
            self.exp_down = nn.Linear(self.dim, _h, bias=False)
            self.exp_gate = nn.Linear(self.dim, _h, bias=False)
            self.exp_up = nn.Linear(_h, self.dim, bias=False)
            # up 不能零初始化：否则 dL/d(down)=up^T·g≡0，down/gate 成死分支。
            nn.init.normal_(self.exp_down.weight, std=0.02)
            nn.init.normal_(self.exp_gate.weight, std=0.02)
            nn.init.normal_(self.exp_up.weight,
                            std=0.02 / max(1.0, (2.0 * _h / self.dim) ** 0.5))

        self.multi_core_on = bool(multi_core_on) and self.expand_core == "multi" \
            and _ParallelMultiCore is not None
        if self.multi_core_on:
            try:
                _rank = int(os.environ.get("PYRAGATE_MULTICORE_RANK", "1024"))
            except ValueError:
                _rank = 1024
            try:
                _orank = int(os.environ.get("PYRAGATE_MULTICORE_OUT_RANK", "768"))
            except ValueError:
                _orank = 768
            try:
                _grp = int(os.environ.get("PYRAGATE_MULTICORE_GROUPS", "32"))
            except ValueError:
                _grp = 32
            try:
                _bnd = int(os.environ.get("PYRAGATE_MULTICORE_BANDS", "8"))
            except ValueError:
                _bnd = 8
            self.multi_core = _ParallelMultiCore(
                self.dim, rank=_rank, out_rank=_orank, groups=_grp, bands=_bnd)

        # PL-X 四组件旁挂（实验开关，默认 every=0 关闭）。两种挂法实测都慢
        # ~21%（FFN 内 14.59s / block 出口 14.39s vs 基线 11.86s，独占实测）。
        # ★ 2026-12-10 分离实验纠正根因：PYRAGATE_PLX_FORWARD=0（只构造参数、
        # 完全不接前向）仍 14.08s —— 开销不在 autograd 节点/嵌套抑制
        # （deny_nested 默认 False，抑制本就没启用），也不在 PL-X 算子
        # （full 仅 1.64ms/块），而在多出的 4.34M 参数进入 optimizer+分组扫描。
        # 保留为可研究资产，默认不接进前向。
        self.plx = None
        if plx_on and _PLXBlock is not None and str(
                os.environ.get("PYRAGATE_PLX", "1")).strip().lower() \
                not in ("0", "false", "no", "off"):
            try:
                _pr = int(os.environ.get("PYRAGATE_PLX_RANK", "128"))
            except ValueError:
                _pr = 128
            self.plx = _PLXBlock(self.dim, rank=_pr)
            # 诊断开关：冻结 PL-X 参数（不进 optimizer），验证开销是否来自优化器分组。
            if str(os.environ.get("PYRAGATE_PLX_FREEZE", "0")).strip().lower() \
                    in ("1", "true", "yes", "on"):
                for _pp in self.plx.parameters():
                    _pp.requires_grad_(False)

        # ── 2026-12-10 R2 联合算子接线（用户亲订"把线接了，J13/J25 不开"）────
        # 接进 SXPL FFN 的残差旁路：J15/18/19/23 全部零初始化起步恒等，
        # 老 ckpt strict=False 可加载；每个类自己的 __init__ 读 PYRAGATE_Jxx。
        # 不接 J14(返回三元组)/J16(block替换)/J17+J20(图像空间算子,签名不符)，
        # 不接 J13(BF16重建误差0.31)/J25(VLM条件分叉)。
        # 总开关 PYRAGATE_R2_JOINT=0 整体回滚；单个 PYRAGATE_Jxx=0 逐个回滚。
        self.r2_joint = None
        _r2_off = ("0", "false", "no", "off")
        _r2_on = (r2_joint_on and
                  str(os.environ.get("PYRAGATE_R2_JOINT", "1")).strip().lower()
                  not in _r2_off)
        if _r2_on:
            _joints = {}
            # J18 的 reshape bug 已修（原 permute(0,3,1,2) 搅乱维度，恒等初始化失效），
            # 修复后 motion=None 也严格恒等（实测 on_change=0），可安全接线。
            for _tag, _cls in (
                ("15", J15UnifiedSpatiotemporalAttention),
                ("18", J18MotionConditionedLocalSpatiotemporal),
                ("19", J19FrequencyAwareDetailReconstruction),
                ("23", J23CoarseToFine),
            ):
                # 默认开：单个 PYRAGATE_Jxx=0 才排除；显式 enabled=True 覆盖类自身的默认关。
                _one = str(os.environ.get(f"PYRAGATE_J{_tag}", "1")).strip().lower()
                if _one not in _r2_off:
                    _joints[_tag] = _cls(self.dim, enabled=True)
            if _joints:
                self.r2_joint = nn.ModuleDict(_joints)
                print(f"[r2-joint] enabled={list(_joints.keys())} "
                      f"(残差旁路 J15/18/19/23；回滚 PYRAGATE_R2_JOINT=0 或单个 PYRAGATE_Jxx=0)",
                      flush=True)

        # ── 2026-12-10 HELIOS-X HX3 核心残差旁路 ────────────────────────────
        # 只接 C1/C2/C4（结构接口 / 高阶 / 多尺度）；C3/C5/C6 默认不接：
        # C3 与主干时空注意力重叠，C5 需要 cond（FFN 内没有），C6 是读出层。
        # 权重零初始化 → step0 恒等；标量 gate=0.01 → 权重第一步就有梯度。
        # 回滚 PYRAGATE_HELIOS_X=0 整体不构造；EVERY=0 不挂载。
        self.helios_x = None
        _hx_on = (helios_x_on and _HeliosXCoreResidual is not None
                  and _helios_x_enabled())
        if _hx_on:
            try:
                _hx_rank = int(os.environ.get("PYRAGATE_HELIOS_X_RANK", "4"))
            except ValueError:
                _hx_rank = 4
            try:
                _hx_gate = float(os.environ.get("PYRAGATE_HELIOS_X_GATE", "0.01"))
            except ValueError:
                _hx_gate = 0.01
            _hx_cores = _helios_x_parse_cores()
            if _hx_cores:
                # C2 投影降秩（默认 512；=0 回滚成 HX3 原样全维 dim×dim）。
                _hx_c2 = _helios_x_c2_rank()
                self.helios_x = _HeliosXCoreResidual(
                    self.dim, cores=_hx_cores, rank=_hx_rank,
                    gate_init=_hx_gate, c2_rank=_hx_c2)
                print(f"[helios-x] cores={list(_hx_cores)} rank={_hx_rank} "
                      f"c2_rank={_hx_c2} "
                      f"cond={'ON(G/M)' if getattr(self.helios_x, 'cond', None) is not None else 'OFF'} "
                      f"gate={_hx_gate} "
                      f"(HX3 残差旁路；回滚 PYRAGATE_HELIOS_X=0)", flush=True)
        elif helios_x_on:
            print("[helios-x] skipped: bridge unavailable or disabled by env "
                  "(PYRAGATE_HELIOS_X=0)", flush=True)

    def _make_lowrank_out(self, module, attr: str):
        """把 module.<attr>: Linear(D,D,zero) 就地换成低秩 Sequential(D->r->D,末层零)。"""
        old = getattr(module, attr, None)
        if not isinstance(old, nn.Linear):
            return
        d = old.in_features
        seq = nn.Sequential(nn.Linear(d, self._out_rank, bias=False),
                            nn.Linear(self._out_rank, d, bias=False))
        nn.init.zeros_(seq[1].weight)  # step0 恒等
        setattr(module, attr, seq)

    def _run(self, x: torch.Tensor, grid) -> torch.Tensor:
        """SXPL 传播 + FFN 容量回填(SwiGLU) + 可选论文三核并行单元。"""
        y = self.core(x, grid=grid)
        if self.exp_up is not None:
            gate_w, down_w = self.exp_gate.weight, self.exp_down.weight
            if _g7_can_fuse(x, (gate_w, down_w)):
                # G7: gate/down 两次 GEMM 合一次；初始化与参数名不变。
                key = ("sxpl", id(self)) + _g7_wkey((gate_w, down_w))
                gz, dv = _g7_cat_linear(x, (gate_w, down_w), key).chunk(2, dim=-1)
            else:
                gz, dv = self.exp_gate(x), self.exp_down(x)
            y = y + self.exp_up(F.silu(gz) * dv)
        if self.multi_core is not None:
            y = y + self.multi_core(x, grid=grid)
        # PYRAGATE_PLX_FORWARD=0：只构造参数/进 optimizer，不接前向（诊断开关）。
        # 用于分离「参数进优化器的开销」vs「前向 autograd 图的开销」。
        if (self.plx is not None and str(
                os.environ.get("PYRAGATE_PLX_FORWARD", "1")).strip().lower()
                not in ("0", "false", "no", "off")):
            y = y + self.plx(x)
        # R2 联合算子残差旁路（J15/18/19/23，零初始化起步恒等）。grid 必须来自主干。
        if self.r2_joint is not None and grid is not None:
            for _tag, _op in self.r2_joint.items():
                try:
                    if _tag == "18":
                        y = y + _op(x, grid=grid, motion=None)
                    else:
                        y = y + _op(x, grid=grid)
                except torch.cuda.OutOfMemoryError as _e:
                    # ★ 2026-12-11：OOM 绝不能当"边界错误"跳过。前向跳过、重算不跳过
                    # 会让 checkpoint 保存张量数不一致（实测 198 vs 177），报出误导性
                    # 的 CheckpointError。显存不足必须显式失败，便于定位真正算子。
                    raise RuntimeError(
                        f"[r2-joint] J{_tag} OOM（不要用边界跳过掩盖；"
                        f"可先降 PYRAGATE_J19_FFT_CHUNK 或检查 micro_batch）"
                    ) from _e
                except (ValueError, RuntimeError) as _e:
                    # grid 与 N 不符（如 H/W 奇数）等边界：跳过该算子，不让整训崩。
                    if not getattr(self, "_r2_joint_warned", False):
                        print(f"[r2-joint] J{_tag} skipped: {str(_e)[:80]} grid={grid} n={x.shape[1]}", flush=True)
                        self._r2_joint_warned = True
        # HELIOS-X HX3 核心残差旁路（C1/C2/C4，零权重恒等 + gate 非零保梯度）。
        # grid 必须传下去：C2 的结构关系门控 G 是在 (H,W) 上做 3×3 卷积得到的。
        if self.helios_x is not None:
            y = y + self.helios_x(x, grid=grid)
        return y

    def forward(self, x: torch.Tensor, t_cond: Optional[torch.Tensor] = None,
                grid: Optional[Tuple[int, int, int]] = None) -> torch.Tensor:
        if grid is None:
            # flat token 无 grid 时按正方形退化（主干总传 grid，此处仅兜底）
            n = x.shape[1]
            h = int(max(1, round(n ** 0.5)))
            grid = (1, h, max(1, n // h))
        # 2026-12-09：SXPL 的 3D 空间涟漪 + functional ripple 在 5376 token 上
        # 激活约 2.5GB（实测 baseline 16.4GB→18.9GB OOM）。step0 恒等，
        # 用梯度检查点重算激活（只保留输入/输出），数值不变、显存大降。
        # 回滚：PYRAGATE_SXPL_FFN_CKPT=0。
        _sxpl_ckpt_on = (self.training and torch.is_grad_enabled()
                and str(os.environ.get("PYRAGATE_SXPL_FFN_CKPT", "1")).strip().lower()
                not in ("0", "false", "no", "off"))
        # 2026-12-09 统一策略层：SXPL 传播状态 PROTECTED（强制重算保梯度路径），
        # 但外层 block 已在 checkpoint 中时跳过自身嵌套重算（纯提速，数值等价）。
        # 回滚 PYRAGATE_SXPL_DENY_NESTED=0 恢复旧的双重 checkpoint 行为。
        if _get_act_policy is not None and _sxpl_nested_suppressed("sxpl_ffn"):
            return self._run(x, grid=grid)
        if _sxpl_ckpt_on:
            return _ckpt.checkpoint(self._run, x, grid=grid, use_reentrant=False)
        return self._run(x, grid=grid)


class GlobalConditionalMoE(nn.Module):
    """全局条件空间 MoE 三专家（anime / photo / 3d）——speedrun 定版形态（V2-27）。

    ⚠ 与已废弃的「按块 FFN 替件版」根本不同：
      - 旧版：每个 UViTBlock 内建 3 专家、吃 token 流 [B,N,C] 替换 FFN →
        26 块 × 226.5M = 5.89B + 1.96B 死 ffn，算力 3×FFN/块（均属误装）。
      - 本版：**全模型仅一套**，吃条件向量 e [B,dim]（不是 token），产出同维
        c_expert [B,dim]，再以 α 门控加法注入指定 block（默认 7–12）。
        条件向量长度 dim=3072 ≪ 990 token，算力开销 ≈ 0。

    - 参数预算锁死 ≈1B：3 专家 × n_layers(4) × 2·dim·(hidden_mult·dim)
      = 3 × 4 × 2 × 3072 × 13440 ≈ 991M（+ router/α，可忽略）。
    - Top1 硬路由（argmax one-hot + straight-through 梯度，router 可训）。
    - α 标量零初始化 → c_expert ≡ 0 → 注入后 cond 逐 bit 恒等（α=0 回退红线）。
    - 专家输出经 tanh 有界 → 即便 α=0 也不会因 inf 产生 0×inf=NaN。
    """
    def __init__(self, dim: int, num_experts: int = 3, hidden_mult: float = 4.375,
                 n_layers: int = 4, inject_start: int = 7, inject_end: int = 12):
        super().__init__()
        self.dim = dim
        self.num_experts = int(num_experts)
        self.n_layers = int(n_layers)
        self.hidden = max(32, int(dim * hidden_mult))
        self.inject_start = int(inject_start)
        self.inject_end = int(inject_end)
        self.last_route = None                        # [B] 记录本步 top1 专家（观测用）

        def make_expert():
            layers = []
            for _ in range(self.n_layers):
                layers += [nn.Linear(dim, self.hidden), nn.SiLU(),
                           nn.Linear(self.hidden, dim)]
            return nn.Sequential(*layers)

        self.experts = nn.ModuleList([make_expert() for _ in range(self.num_experts)])
        self.router = nn.Linear(dim, self.num_experts, bias=False)
        nn.init.zeros_(self.router.weight)            # 初始路由 logits 全 0 → 均匀、稳定
        # 2026-12-01 1.3 修复：alpha=0 时 c_expert 恒 0，router/experts 首步
        # 拿不到任何梯度，形成零门锁。改成小正值：起步近似恒等（输出量级 1%），
        # 但 router/experts 从第一步就有梯度。use_moe=False 时不影响当前主线。
        self.alpha = nn.Parameter(torch.tensor(0.01))

    def forward(self, cond: torch.Tensor,
                style_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        """cond: [B,dim] 共享条件 e → c_expert: [B,dim]（α=0 时严格 0）。"""
        logits = style_logits if style_logits is not None else self.router(cond)
        top1 = logits.argmax(dim=-1)                                  # [B] 硬路由
        hard = F.one_hot(top1, self.num_experts).to(cond.dtype)       # [B,E]
        soft = torch.softmax(logits.float(), dim=-1).to(cond.dtype)
        w = hard - soft.detach() + soft                               # STE：前向 top1，梯度走 soft
        # G7: 不再先 stack [E,B,dim] 再 einsum；按 e 顺序累加，省一个 E×B×dim
        # 临时张量，STE 梯度（soft）与前向（top1）语义完全不变。
        c = None
        for e, expert in enumerate(self.experts):
            term = w[:, e:e + 1] * torch.tanh(expert(cond))
            c = term if c is None else c + term
        self.last_route = top1.detach()
        return self.alpha.to(cond.dtype) * c                                         # α=0 → 严格 0 向量

    def freeze(self) -> "GlobalConditionalMoE":
        """冻结三专家权重，仅保留 router / α 可训（专家热启动后固定）。"""
        for p in self.experts.parameters():
            p.requires_grad_(False)
        return self


# ---------------------------------------------------------------------------
# 注意力：2+1D 分解（§3.4）
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 2026-11-27 v3.3：分组块对角投影（G=2/4）。输入/输出按组切分，组内全秩，
# 组间零交互；用于替代“全局低秩”作为注意力主路的压缩底座。
# ---------------------------------------------------------------------------
class BlockDiagLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, groups: int):
        super().__init__()
        if groups <= 0 or in_features % groups or out_features % groups:
            raise ValueError(f"BlockDiagLinear: dim {in_features}->{out_features} "
                             f"not divisible by groups={groups}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.groups = int(groups)
        self.blocks = nn.ModuleList([
            nn.Linear(in_features // groups, out_features // groups, bias=False)
            for _ in range(groups)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = [b.weight for b in self.blocks]
        if _g7_can_fuse(x, weights):
            # G7: 预合成块对角权重（仅非对角块为零），一次 GEMM；grad 散射
            # 回各 block.weight。参数名/初始化/state_dict key 均不变。
            ig, og, G = self.in_features // self.groups, self.out_features // self.groups, self.groups
            slices = [(slice(g * og, (g + 1) * og), slice(g * ig, (g + 1) * ig))
                      for g in range(G)]
            key = ("bdiag", id(self), self.in_features, self.out_features, G) + _g7_wkey(weights)
            return _g7_composed_linear(x, weights, slices, key)
        chunks = x.chunk(self.groups, dim=-1)
        return torch.cat([blk(ch) for blk, ch in zip(self.blocks, chunks)],
                         dim=-1)


class GroupedQKVLinear(nn.Module):
    """Q/K/V 各自分组块对角，输出顺序仍为 [Q,K,V]。"""

    def __init__(self, dim: int, groups: int = 2):
        super().__init__()
        self.q_proj = BlockDiagLinear(dim, dim, groups)
        self.k_proj = BlockDiagLinear(dim, dim, groups)
        self.v_proj = BlockDiagLinear(dim, dim, groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projs = (self.q_proj, self.k_proj, self.v_proj)
        weights = [b.weight for p in projs for b in p.blocks]
        if _g7_can_fuse(x, weights):
            # G7: Q/K/V 三组块对角拼成一次 GEMM，输出顺序仍 [Q,K,V]。
            dim = self.q_proj.in_features
            G = self.q_proj.groups
            ig = og = dim // G
            slices = []
            for pi, p in enumerate(projs):
                for g in range(G):
                    slices.append((slice(pi * dim + g * og, pi * dim + (g + 1) * og),
                                   slice(g * ig, (g + 1) * ig)))
            key = ("gqkv", id(self), dim, G) + _g7_wkey(weights)
            return _g7_composed_linear(x, weights, slices, key)
        return torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x),),
                         dim=-1)


class SplitQKVLinear(nn.Module):
    def __init__(self, dim: int, q_rank: int = 0, k_rank: int = 0,
                 v_rank: int = 0):
        super().__init__()
        from text_cross_attn import LowRankLinear

        def _make(rank: int) -> nn.Module:
            if rank > 0:
                return LowRankLinear(dim, dim, min(rank, dim), bias=False)
            return nn.Linear(dim, dim, bias=False)

        self.q_proj = _make(int(q_rank))
        self.k_proj = _make(int(k_rank))
        self.v_proj = _make(int(v_rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projs = (self.q_proj, self.k_proj, self.v_proj)
        if all(isinstance(p, nn.Linear) and p.bias is None for p in projs):
            weights = [p.weight for p in projs]
            if _g7_can_fuse(x, weights):
                # G7: 三路 dense 投影合成一次 GEMM；LowRankLinear/opt-in 分支
                # 保持原样（其前向不是单 GEMM，不强行合并）。
                key = ("sqkv", id(self)) + _g7_wkey(weights)
                return _g7_cat_linear(x, weights, key)
        return torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x),),
                         dim=-1)


class SelfAttention(nn.Module):
    """通用多头自注意力（纯 torch SDPA，CPU 可跑），带可选 3D RoPE。
    输入 x: [B, N, C]，其中 N 为该注意力域内的 token 数。
    rope_grid 给定时，对 q/k 施加 t/h/w 分频 RoPE。
    """
    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True, eps: float = 1e-6,
                 causal: bool = False, use_rope: bool = True, rope_max_len: int = 2048,
                 attn_backend: str = "auto",
                 attn_mode: str = "softmax", hybrid_chunk: int = 132,
                 hybrid_fmap: str = "elu", vsa_keep_ratio: float = 0.25):
        super().__init__()
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"
        # attn_mode ∈ {softmax, linear, hybrid, vsa}，默认 softmax 逐值等价主线。
        assert attn_mode in ("softmax", "linear", "hybrid", "vsa"), f"未知 attn_mode: {attn_mode}"
        self.vsa_keep_ratio = float(vsa_keep_ratio)
        self.attn_mode = attn_mode
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.causal = causal
        # "flash2" = 真 FA2 优先（flash_attn 包 / SDPA FLASH backend），
        # CPU 或 fp32 自动降级 math（不伪装成 FA2）。详见 attn_backend.py。
        self.attn_backend = attn_backend
        self.use_rope = use_rope and (self.head_dim % 2 == 0)
        self.rope_max_len = rope_max_len
        # 固定 2D 局部注意力先验（非参数、不改变 ckpt）：仅由 UViT3D 在最后
        # 2~3 个 decoder block 上打开。softmax 前减去 s*(Δh²+Δw²)，让邻居 token
        # 在 attention 内部真正互相写入，而不是输出端低通。
        self.local_bias_strength = 0.0
        # v3 可选局部窗口：仅 spatial 头设置；0=关。加性 mask，不省 FLOPs，
        # 只改变可见范围（anchor token 仍全局），用于质量消融。
        self.local_window = 0
        # 2026-11-29 显存栈：时间注意力低秩（q/k 投到 r 维降低 N×N 中间矩阵）。
        # 0=关（前向逐位等价）；>0 时由 sigma 自适应门控，仅高σ启用。
        self.lowrank_r = 0
        self.lowrank_sigma_hi = 0.7
        # freqformer：外部挂载的 FreqRouter（None=关闭，前向与基线逐位等价）。
        self.router: Optional[nn.Module] = None
        # L0: qkv 合并成单个 GEMM（核数 3->1，权重排布变化）；
        # 保留 self.q/self.k/self.v 属性名指向视图切片以兼容 selftest §2 直接引用。
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.norm_q = RMSNorm(self.head_dim, eps) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(self.head_dim, eps) if qk_norm else nn.Identity()
        # B1 根治：不再注册 complex buffer（.to(bf16) 会静默丢虚部）。
        # 实数 cos/sin 表由 _rope_table_factory 模型级共享（R9），施加前按 q.dtype cast。
        # a2_v2：复用同一组 qkv 投影，只换聚合方式；softmax 模式不实例化 → 参数零增量。
        self.hybrid = (_HybridLinearAttention(num_heads, chunk_size=hybrid_chunk,
                                              feature_map_kind=hybrid_fmap,
                                              causal=causal, gate_init=0.0)
                       if attn_mode in ("linear", "hybrid") else None)

    @property
    def q(self):
        """兼容视图：qkv 前三之一（仅供 selftest/外部读取，不用于前向）。"""
        return self._qkv_slice(0)

    @property
    def k(self):
        return self._qkv_slice(1)

    @property
    def v(self):
        return self._qkv_slice(2)

    def _qkv_slice(self, idx: int) -> nn.Linear:
        if isinstance(self.qkv, (SplitQKVLinear, GroupedQKVLinear)):
            return (self.qkv.q_proj, self.qkv.k_proj, self.qkv.v_proj)[idx]
        if not hasattr(self, "_qkv_views"):
            d = self.dim
            w = self.qkv.weight
            views = []
            for j in range(3):
                sl = nn.Linear(d, d, bias=False)
                sl.weight = torch.nn.Parameter(w[j * d:(j + 1) * d], requires_grad=False)
                views.append(sl)
            self._qkv_views = views
        return self._qkv_views[idx]

    def forward(self, x: torch.Tensor, rope_grid: Optional[Tuple[int, int, int]] = None,
                sigma: Optional[torch.Tensor] = None,
                cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)   # [B,nh,N,hd]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = self.norm_q(q)
        k = self.norm_k(k)
        # 3D RoPE：缓存后的实表直接驻留 device/dtype，避免每块每步重复 cat+repeat。
        if self.use_rope and rope_grid is not None:
            cos_g, sin_g = _rope_grid_table_runtime(
                self.rope_max_len, self.head_dim, ROPE_THETA, tuple(rope_grid),
                q.device.type, q.device.index if q.device.index is not None else -1,
                str(q.dtype).replace("torch.", ""))
            q = rope_apply_grid(q.transpose(1, 2), cos_g, sin_g).transpose(1, 2)
            k = rope_apply_grid(k.transpose(1, 2), cos_g, sin_g).transpose(1, 2)
        # 融合版跨模态：压缩摘要 K/V 拼到自注意力 key/value 尾部，让跨模态
        # 信息在每层注意力场内流动（Q 长度不变，KV 长度 N+M）。
        # cross_kv=None 时整段不进图，逐 bit 等价主线。
        cross_len = 0
        ck = cv = None
        k_self, v_self = k, v          # 供 VSA/hybrid 单独走稀疏/线性分支
        if cross_kv is not None:
            ck, cv = cross_kv
            M = ck.shape[1]
            cross_len = M
            ck = ck.view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
            cv = cv.view(B, M, self.num_heads, self.head_dim).transpose(1, 2)
            ck = self.norm_k(ck)
            k = torch.cat([k, ck], dim=2)
            v = torch.cat([v, cv], dim=2)
        # freqformer：K 频域路由乘子 -> logits 加性 bias（None=关闭，不进图）。
        router_bias = None
        if self.router is not None:
            # FreqRouter 只接受 self 的 N=T*H*W token；cross_kv 拼接后长度变 N+M，
            # 直接喂 k 会触发 freq_router.py 的 N!=T*H*W 检查并静默退回恒等路由。
            # 路由乘子只作用于 self 部分，cross 段在后面用 pad(0) 补齐。
            _gates, _a_k = self.router(k_self, rope_grid, sigma)
            router_bias = torch.log(_a_k.clamp_min(1e-6)).to(q.dtype).view(
                B, self.num_heads, 1, N)
            if cross_len:
                router_bias = F.pad(router_bias, (0, cross_len), value=0.0)
        # v3 optional spatial window: anchor every `win` tokens is global;
        # all other queries see only the win x win neighbourhood.  Additive
        # mask only; it does not reduce SDPA FLOPs on ROCm.
        if (self.local_window and rope_grid is not None
                and len(rope_grid) == 3):
            tv_, th_, tw_ = rope_grid
            win = int(self.local_window)
            if th_ > 1 and tw_ > 1 and win > 0:
                if tv_ == 1:
                    # 纯静态先验：按 (grid, win, dtype, device) 缓存，避免每块每步重建。
                    wb = _fused_local_window_bias(tv_, th_, tw_, win, q)
                else:
                    ph = torch.arange(th_, device=x.device)
                    pw = torch.arange(tw_, device=x.device)
                    dh = (ph[:, None] - ph[None, :]).abs()
                    dw = (pw[:, None] - pw[None, :]).abs()
                    # anchor every win-th token on both axes
                    ah = (ph % max(win, 1) == 0)
                    aw = (pw % max(win, 1) == 0)
                    anchor = ah[:, None] & aw[None, :]           # [H,W]
                    anchor_flat = anchor.reshape(-1)
                    # Build [N,N] directly: local in h and w independently.
                    allowed = (dh[:, None, :, None] <= win // 2) & \
                              (dw[None, :, None, :] <= win // 2)
                    allowed = allowed.reshape(th_ * tw_, th_ * tw_)
                    allowed = allowed | anchor_flat[:, None]
                    # repeat over T if joint grid; spatial head has T=1.
                    allowed_t = allowed.unsqueeze(0).expand(tv_, -1, -1).reshape(
                        tv_ * th_ * tw_, tv_ * th_ * tw_)
                    wb = torch.where(allowed_t, q.new_zeros(()),
                                     torch.full((), -1e9, device=x.device, dtype=q.dtype))
                    wb = wb.view(1, 1, wb.shape[0], wb.shape[1])
                if cross_len:
                    wb = F.pad(wb, (0, cross_len), value=0.0)
                router_bias = wb if router_bias is None else router_bias + wb
        # 2026-12-04 修复（关键）：BSA 必须在 router_bias / local_bias 分支**之前**接管。
        # 原先 dispatch_attention 是最后一条 else 分支，而 freqformer 路由器让
        # `router_bias is not None` 恒成立（实测 4/4 个 bsa_enabled 层全中），
        # 于是 `elif router_bias is not None` 提前 return 显式 SDPA，
        # bsa_enabled 形同死开关 —— 端到端测出来的「1.004x」其实是稠密对稠密。
        # 这里把加性 bias（router_bias / local_bias / causal）显式折进稀疏路径。
        _bsa_takeover = (bool(getattr(self, "bsa_enabled", False))
                         and str(os.environ.get("PYRAGATE_ATTN_BACKEND", "")).lower()
                         in ("bsa", "vsa2", "bsa_sparse"))
        # 2026-12-05：cross_kv 会把 k/v cat 成 N+M。bsa_sparse 内部已改用
        # k.shape[2] 做块基数（Nk），原生支持不等长 KV，这里不再需要拦。
        # 但 causal 语义在不等长下无定义（cross 段对全部 query 可见），
        # 这种情况退回显式 SDPA；非 causal（推理时的 spatial 层）正常走稀疏。
        if _bsa_takeover and k.shape[2] != q.shape[2] and self.causal:
            _bsa_takeover = False
            if not globals().get("_BSA_LENMISMATCH_LOGGED"):
                globals()["_BSA_LENMISMATCH_LOGGED"] = True
                print(f"[bsa] 跳过该层：q_len={q.shape[2]} != kv_len={k.shape[2]}"
                      f" 且 causal=True（cross 段语义不明确），退回显式 SDPA",
                      flush=True)
        if _bsa_takeover:
            _add_bias = None
            if router_bias is not None:
                _add_bias = router_bias
            if self.local_bias_strength and rope_grid is not None:
                _lb = _fused_local_bias_base(*rope_grid,
                                            float(self.local_bias_strength), q)
                if cross_len:
                    _lb = F.pad(_lb, (0, cross_len, 0, 0), value=0.0)
                _add_bias = _lb if _add_bias is None else _add_bias + _lb
            try:
                y, _bsa_info = dispatch_attention(
                    q, k, v, is_causal=self.causal,
                    backend=_g7_attn_backend(self.attn_backend),
                    bsa_enabled=True, rope_grid=rope_grid,
                    with_info=True, attn_bias=_add_bias)
                # 首次命中打印一次即可：每步 4 层 × 2 micro × 3 次，全打会刷屏。
                # 静默的后果很严重（此前 BSA 根本没执行却没人发现），
                # 所以保留一条「已接管」的证据行。
                if not globals().get("_BSA_HIT_LOGGED"):
                    globals()["_BSA_HIT_LOGGED"] = True
                    _actual = str(_bsa_info.get("actual", "unknown"))
                    _label = ("真稀疏跳过QK/AV" if _actual == "bsa_sparse"
                              else ("稠密+软mask未跳算" if _actual in ("bsa", "vsa2")
                                    else _actual))
                    print(f"[bsa-hit] 后端已接管({_label}) actual={_actual} "
                          f"info={_bsa_info} "
                          f"bias={'有' if _add_bias is not None else '无'}", flush=True)
            except TypeError:
                # 旧版 attn_backend 没有 attn_bias 参数：退回不带 bias 的调用，
                # 但至少让稀疏路径真正跑起来（bias 缺失会改变数值，故打警告）。
                y = dispatch_attention(q, k, v, is_causal=self.causal,
                                       backend=_g7_attn_backend(self.attn_backend),
                                       bsa_enabled=True, rope_grid=rope_grid)
                if _add_bias is not None:
                    print("[bsa][warn] attn_bias 无法折入稀疏路径，数值与稠密基线不等价",
                          flush=True)
            y = y.transpose(1, 2).reshape(B, N, C)
            return self.o(y)
        if self.local_bias_strength and rope_grid is not None:
            # 固定 2D 相对位置先验：s>0 时邻居 logits 更高。显式 matmul 是因为
            # flash_attn 不支持任意 attn_bias；只开在最后 3 个 decoder，N=990 可控。
            tv_, th_, tw_ = rope_grid
            s_bias = float(self.local_bias_strength)
            # 纯静态先验：按 (grid, s_bias, dtype, device) 缓存；每块每步复用。
            b = _fused_local_bias_base(tv_, th_, tw_, s_bias, q)
            if cross_len:
                # Q 长度仍是 N，只有 K/V 拼成 N+M；mask 只扩 key 轴。
                b = F.pad(b, (0, cross_len, 0, 0), value=0.0)
            if self.causal:
                # 因果 + 加性 bias：self 上三角用 -inf 屏蔽。
                cm = _fused_causal_mask(N, q)
                if cross_len:
                    # cross KV 是全局摘要，attend 值填 0（可见），不能用 -inf。
                    cm = F.pad(cm, (0, cross_len, 0, 0), value=0.0)
                b = b + cm
            if router_bias is not None:
                b = b + router_bias
            # bias 已在 b 内折入因果掩码；统一走后端链（flash/fa2 内核吃不下
            # 加性 bias 时由 wrapper 回落 mem-efficient/math，bias 不丢失）。
            # SAKIKO_ATTN_MATH 强制 math 后端，与旧口径一致。
            _be = "math" if os.environ.get("SAKIKO_ATTN_MATH") else self.attn_backend
            y = dispatch_attention(q, k, v, is_causal=False, backend=_be,
                                   softmax_scale=self.head_dim ** -0.5, attn_bias=b)
        elif router_bias is not None:
            # 路由 bias：接入统一后端链，不再裸调 SDPA 绕过刚修好的 flash 选择。
            y = dispatch_attention(q, k, v, is_causal=False,
                                    backend=_g7_attn_backend(self.attn_backend),
                                    softmax_scale=self.head_dim ** -0.5,
                                    attn_bias=router_bias)
        elif cross_kv is not None and self.attn_mode == "vsa":
            # 全栈启用修复：VSA 稀疏自注意力 + 摘要 KV 交叉注意力同时进图，
            # 不再因 cross_kv 短路而让加速模块变成死开关。
            if rope_grid is not None and len(rope_grid) == 3:
                y = _vsa_sparse_attention(q, k_self, v_self, tuple(rope_grid),
                                          topk_ratio=self.vsa_keep_ratio)
            else:
                y = _vsa_sparse_attention(q, k_self, v_self, (N, 1, 1),
                                          topk_ratio=self.vsa_keep_ratio)
            y = y + F.scaled_dot_product_attention(
                q, ck, cv, scale=self.head_dim ** -0.5)
        elif cross_kv is not None and self.attn_mode in ("linear", "hybrid"):
            y = self.hybrid(q, k_self, v_self,
                            use_softmax=(self.attn_mode == "hybrid"))
            y = y + F.scaled_dot_product_attention(
                q, ck, cv, scale=self.head_dim ** -0.5)
        elif cross_kv is not None:
            # softmax 模式：Q=N、KV=N+M，显式 SDPA 保证不等长支持。
            attn_mask = None
            if self.causal:
                # self KV 保持因果；cross KV 是全局摘要，对全部 query 可见。
                attn_mask = torch.triu(
                    torch.full((N, N), float("-inf"), device=q.device, dtype=q.dtype),
                    diagonal=1)
                attn_mask = F.pad(attn_mask, (0, cross_len, 0, 0), value=0.0)
                attn_mask = attn_mask.view(1, 1, N, N + cross_len)
            y = dispatch_attention(
                q, k, v, is_causal=False, backend=_g7_attn_backend(self.attn_backend),
                softmax_scale=self.head_dim ** -0.5, attn_bias=attn_mask)
        elif self.attn_mode == "vsa":
            # VSA 块稀疏注意力：q/k/v 已是 [B,nh,N,hd]；用 RoPE 网格做 3D tile 切分。
            # 无 grid 时退化为 1D tile（topk_ratio=1.0 时严格等价稠密 SDPA）。
            if rope_grid is not None and len(rope_grid) == 3:
                y = _vsa_sparse_attention(q, k, v, tuple(rope_grid),
                                          topk_ratio=self.vsa_keep_ratio)
            else:
                y = _vsa_sparse_attention(q, k, v, (N, 1, 1),
                                          topk_ratio=self.vsa_keep_ratio)
        elif self.attn_mode != "softmax":
            # a2_v2 算力层：非 softmax 模式直接走 hybrid 并 return，绝不再预 dispatch
            # （BUG-1：先算全量 softmax 再覆盖 = 负优化）。local_bias/router_bias 已折进
            # 块内 softmax；这里把 residual bias 作为 attn_bias 传给 hybrid（可选）。
            y = self.hybrid(q, k, v, use_softmax=(self.attn_mode == "hybrid"))
        else:
            y = dispatch_attention(q, k, v, is_causal=self.causal,
                                   backend=_g7_attn_backend(self.attn_backend),
                                   bsa_enabled=bool(getattr(self, "bsa_enabled", False)),
                                   rope_grid=rope_grid)
        y = y.transpose(1, 2).reshape(B, N, C)
        return self.o(y)


class SpatialAttention(nn.Module):
    """空间头：单帧画面构图/纹理。x [B, T*H*W, C], grid=(T,H,W)。
    把 token 重排为 [B*T, H*W, C]，在每帧内部做自注意力。"""
    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True,
                 attn_backend: str = "auto", attn_core: str = "softmax",
                 hybrid_chunk: int = 132, hybrid_fmap: str = "elu"):
        super().__init__()
        self.attn = SelfAttention(dim, num_heads, qk_norm, causal=False,
                                  attn_backend=attn_backend, attn_mode=attn_core,
                                  hybrid_chunk=hybrid_chunk, hybrid_fmap=hybrid_fmap)

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int],
                sigma: Optional[torch.Tensor] = None,
                cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        B, N, C = x.shape
        T, H, W = grid
        assert N == T * H * W, f"token 数 {N} 与 grid {grid} 不符"
        plan = _g7_token_plan(B, T, H, W, C)   # G7: reshape 计划缓存
        if cross_kv is not None:
            ck, cv = cross_kv
            M = ck.shape[1]
            # 全局摘要 [B,M,C] 复制到每个帧域 [B*T,M,C]
            ck = ck.unsqueeze(1).expand(B, T, M, C).reshape(B * T, M, C)
            cv = cv.unsqueeze(1).expand(B, T, M, C).reshape(B * T, M, C)
            cross_kv = (ck, cv)
        y = x.view(plan["spatial_in"]).reshape(B * T, H * W, C)
        # 空间域：每帧内 (1,H,W)；RoPE 的 T 维取 1（帧内只用 h/w 分频）
        y = self.attn(y, rope_grid=(1, H, W), sigma=sigma, cross_kv=cross_kv)
        return y.view(plan["spatial_in"]).reshape(B, plan["n"], C)


class TemporalAttention(nn.Module):
    """时序头：帧间运动/连续性。x [B, T*H*W, C], grid=(T,H,W)。
    把 token 重排为 [B*H*W, T, C]，在每个空间位置跨帧做注意力。
    causal=True 时加因果掩码（§3.4，抑制长序列跨帧乱跳）。"""
    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True,
                 causal: bool = False, attn_backend: str = "auto",
                 attn_core: str = "softmax", hybrid_chunk: int = 132,
                 hybrid_fmap: str = "elu"):
        super().__init__()
        self.attn = SelfAttention(dim, num_heads, qk_norm, causal=causal,
                                  attn_backend=attn_backend, attn_mode=attn_core,
                                  hybrid_chunk=hybrid_chunk, hybrid_fmap=hybrid_fmap)

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int],
                sigma: Optional[torch.Tensor] = None,
                cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        B, N, C = x.shape
        T, H, W = grid
        assert N == T * H * W
        plan = _g7_token_plan(B, T, H, W, C)   # G7: reshape 计划缓存
        if cross_kv is not None:
            ck, cv = cross_kv
            M = ck.shape[1]
            # 全局摘要 [B,M,C] 复制到每个空间位置域 [B*H*W,M,C]
            ck = ck.unsqueeze(1).expand(B, H * W, M, C).reshape(B * H * W, M, C)
            cv = cv.unsqueeze(1).expand(B, H * W, M, C).reshape(B * H * W, M, C)
            cross_kv = (ck, cv)
        # [B, T*H*W, C] -> [B, T, H, W, C] -> [B, H, W, T, C] -> [B*H*W, T, C]
        y = x.view(plan["temporal_in"]).permute(plan["temporal_perm"]).reshape(
            B * H * W, T, C)
        # 时序域：每个空间位置 (T,1,1)；RoPE 只用 t 分频
        y = self.attn(y, rope_grid=(T, 1, 1), sigma=sigma, cross_kv=cross_kv)
        return y.view(plan["temporal_out"]).permute(
            plan["temporal_perm_back"]).reshape(B, plan["n"], C)


class JointAttention(nn.Module):
    """完整 3D 联合注意力：瓶颈层保留，学全局运动（§3.4）。
    更接近教师 Wan 的 Full Attention 范式。"""
    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True,
                 attn_backend: str = "auto", attn_core: str = "softmax",
                 hybrid_chunk: int = 132, hybrid_fmap: str = "elu"):
        super().__init__()
        self.attn = SelfAttention(dim, num_heads, qk_norm, causal=False,
                                  attn_backend=attn_backend, attn_mode=attn_core,
                                  hybrid_chunk=hybrid_chunk, hybrid_fmap=hybrid_fmap)

    def forward(self, x: torch.Tensor, grid: Optional[Tuple[int, int, int]] = None,
                sigma: Optional[torch.Tensor] = None,
                cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        # 瓶颈层完整 3D：用 (T,H,W) 全分频 RoPE，最贴近教师
        return self.attn(x, rope_grid=grid, sigma=sigma, cross_kv=cross_kv)


class GSA(nn.Module):
    """Gated Spatial Attention（用户指定，另一条成熟路线）。
    ---------------------------------------------------------------
    门控混合时空注意力：空间头与时序头并行计算，用可学习门控逐 token 混合，
    而不同于 §3.4 的"空间/时序交替 Block"。门控由输入自身 + 条件参与，
    让模型自适应决定每个位置偏重"画面构图"还是"帧间运动"。

    混合公式：
        y_s = SpatialAttn(norm(x))
        y_t = TemporalAttn(norm(x))
        g   = sigmoid(gate_proj(cond))          # [B,N,1] 逐 token 门控
        y   = g * y_s + (1 - g) * y_t
        out = x + gate_out * o_proj(y)

    设计参考：GSA 常见于视频扩散/视频理解的门控时空混合（如 Gated Spatio-
    temporal Attention 一族）；本实现为最小可跑骨架，门控条件可换 per-token
    特征。因果性由时序头内部的 causal 开关控制。
    """
    def __init__(self, dim: int, num_heads: int, qk_norm: bool = True,
                 causal_temporal: bool = False, cond_dim: Optional[int] = None,
                 attn_backend: str = "auto", attn_core: str = "softmax",
                 hybrid_chunk: int = 132, hybrid_fmap: str = "elu"):
        super().__init__()
        self.spatial = SpatialAttention(dim, num_heads, qk_norm,
                                        attn_backend=attn_backend, attn_core=attn_core,
                                        hybrid_chunk=hybrid_chunk, hybrid_fmap=hybrid_fmap)
        self.temporal = TemporalAttention(dim, num_heads, qk_norm,
                                          causal_temporal,
                                          attn_backend=attn_backend, attn_core=attn_core,
                                          hybrid_chunk=hybrid_chunk, hybrid_fmap=hybrid_fmap)
        self.norm = RMSNorm(dim)
        # 逐 token 门控：由 dim 维条件向量投影到 1（可换成 per-token 特征）
        self.gate_proj = nn.Linear(cond_dim or dim, 1)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.out_gate = nn.Parameter(torch.zeros(1))  # 零初始化：初始近似恒等

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int],
                cond: Optional[torch.Tensor] = None,
                cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        B, N, C = x.shape
        h = self.norm(x)
        y_s = self.spatial(h, grid, cross_kv=cross_kv)
        y_t = self.temporal(h, grid, cross_kv=cross_kv)
        # 门控源：优先用 cond（[B,C]，或教师式逐块 6 段调制 [B,6,C]→取均值），
        # 否则用输入池化。2026-11-23：原实现遇到 3D cond 会在 .view(B,1,1) 处崩。
        if cond is None:
            src = h.mean(dim=1)
        else:
            src = cond.mean(dim=1) if cond.dim() == 3 else cond
        g = torch.sigmoid(self.gate_proj(src)).view(B, 1, 1)
        y = g * y_s + (1 - g) * y_t
        # 2026-12-01 1.3 修复：GSA 是 UViTBlock 的注意力子层，外层已经做
        # x = x + attn(...)。这里只能返回 delta，不能自己再加一次 x，
        # 否则 out_gate=0 时仍会输出 x + 0，残差契约被破坏。
        return torch.tanh(self.out_gate).to(x.dtype) * self.o_proj(y)


# ---------------------------------------------------------------------------
# FFN 子层检查点包装（ckpt_scope="ffn_only" 用）：只重算 FFN，SelfAttn 不重算。
# ---------------------------------------------------------------------------
class _FFNCheckpoint(nn.Module):
    """包住 FFN，前向时对 FFN 单独套 checkpoint（use_reentrant=False）。
    通过 module 级 flag 由 UViT3D 统一开关，推理/grad 关闭时透明直通。"""
    def __init__(self, ffn: nn.Module):
        super().__init__()
        self.ffn = ffn
        self.enabled = False

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if not (self.enabled and self.training and torch.is_grad_enabled()):
            return self.ffn(x, *args, **kwargs)
        return _ckpt.checkpoint(self.ffn, x, *args,
                                use_reentrant=False, preserve_rng_state=True, **kwargs)


# ---------------------------------------------------------------------------
# U-ViT Block：AdaLN-Zero + 6 段调制（对齐 Wan 的 6 段范式）
# ---------------------------------------------------------------------------

class UViTBlock(nn.Module):
    """单个 Transformer Block。
    - cond_mode='adaln'：6 段调制（shift/scale/gate × 2），§3.2
    - attn_mode：'spatial' / 'temporal' / 'joint'，§3.4 的 2+1D 交替
    - ffn = SwiGLU，§3.5
    """
    def __init__(self, dim: int, num_heads: int, attn_mode: str,
                 ffn_ratio: float = 4.0, causal_temporal: bool = False,
                 cond_mode: str = "adaln", qk_norm: bool = True,
                 attn_backend: str = "auto",
                 dual_act: bool = False, dual_branch_adaln: bool = False,
                 adaln_rank: int = 0,
                 attn_core: str = "softmax", hybrid_chunk: int = 132,
                 hybrid_fmap: str = "elu", hybrid_layers: str = "all",
                 ffn_type: str = "swiglu", ffn_layer_idx: int = 0,
                 ffn_total_layers: int = 30):
        super().__init__()
        assert attn_mode in ("spatial", "temporal", "joint", "gsa")
        assert cond_mode == "adaln", "V1 只用 AdaLN-Zero（§3.2，移除 token 拼接）"
        self.dim = dim
        self.attn_mode = attn_mode
        # a2_v2：attn_core=softmax/linear/hybrid 作用于注意力聚合；本块是否启用
        # 由 hybrid_layers 按块序号决定（'all' 或逗号分隔的 gidx）。默认 softmax。
        _core = attn_core if (hybrid_layers == "all" or
                              attn_mode in hybrid_layers.split(",")) else "softmax"
        _hk = dict(attn_core=_core, hybrid_chunk=hybrid_chunk, hybrid_fmap=hybrid_fmap)

        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        # 2026-12-10 异构四区标记（策略层查询用，不是孤儿：_blk_call 读它决定
        # checkpoint 粒度）。B 区=保留激活(SAVE)，D 区=精确锚点(RECOMPUTE)。
        # A/C 因实测负收益默认降级为 D/B（PYRAGATE_HETERO_AC=1 实验开启）。
        try:
            from hetero_reversible import zone_of as _zone_of
            self.hetero_zone = _zone_of(int(ffn_layer_idx))
        except ImportError:
            self.hetero_zone = "D_anchor"
        if attn_mode == "spatial":
            self.attn = SpatialAttention(dim, num_heads, qk_norm,
                                         attn_backend=attn_backend, **_hk)
        elif attn_mode == "temporal":
            self.attn = TemporalAttention(dim, num_heads, qk_norm, causal_temporal,
                                          attn_backend=attn_backend, **_hk)
        elif attn_mode == "gsa":
            self.attn = GSA(dim, num_heads, qk_norm, causal_temporal, cond_dim=dim,
                            attn_backend=attn_backend, **_hk)
        else:
            self.attn = JointAttention(dim, num_heads, qk_norm,
                                       attn_backend=attn_backend, **_hk)

        hidden = int(dim * ffn_ratio * 2 / 3)
        self.dual_act = bool(dual_act)
        # V2-27：FFN 默认是主干 FFN（Dual-Act SwiGLU）。MoE 已改为全局条件空间
        # 专家（GlobalConditionalMoE，在 UViT3D 主层实例化），不再按块替换 FFN。
        # HELIOS-X（2026-11-30）：ffn_type∈{swiglu,hg,st,adapter} 可选替换，
        # 默认 swiglu → 旧行为完全不变；hg/st/adapter 走新 HG-ConvGLU，需新训练。
        self.ffn_type = str(ffn_type).lower()
        if self.ffn_type == "sxpl":
            # 2026-12-09：SXPL 低秩替换 FFN（默认开；回滚 ffn_type=hg/swiglu）。
            # step0 恒等 → 主干残差不变，旧 ckpt FFN 权重可安全丢弃。
            _sxg = int(os.environ.get("PYRAGATE_SXPL_FFN_GROUPS", "8"))
            _sxr = int(os.environ.get("PYRAGATE_SXPL_FFN_RANK", "256"))
            _sxd = int(os.environ.get("PYRAGATE_SXPL_FFN_DEPTH", "1"))
            # 论文三核并行单元默认只在 1/every 的块上挂（每 4 块 1 个），
            # 控制速度/显存：实测单块 fwd+bwd≈19ms(x5376 token)，16 块全开会
            # 额外 ~2s/step。every=1 全开，0=关。回滚 PYRAGATE_MULTICORE_EVERY=0。
            try:
                _mc_every = int(os.environ.get("PYRAGATE_MULTICORE_EVERY", "4"))
            except ValueError:
                _mc_every = 4
            _mc_on = bool(_mc_every > 0 and ffn_layer_idx % _mc_every == 0)
            if ffn_layer_idx == 0:
                print(f"[multi-core] every={_mc_every} core={self.expand_core if hasattr(self, 'expand_core') else os.environ.get('PYRAGATE_SXPL_FFN_CORE','multi')} "
                      f"first_block_on={_mc_on} "
                      "(回滚 PYRAGATE_MULTICORE_EVERY=0 / PYRAGATE_SXPL_FFN_CORE=swiglu)",
                      flush=True)
            # PL-X 四组件：2026-12-11 用户亲订接入。
            # 默认 every=8（每 8 块 1 个，16 块共 2 个）——与 plx.py docstring
            # "默认开 + EVERY 默认 8" 声明对齐（此前 sakiko 默认 0 与之矛盾，
            # 导致模块建了却从未挂载）。实测慢 21%（4.34M 参数/块进 optimizer
            # + 分组扫描，非算子本身 1.64ms/块），这是接入的已知代价。
            # 回滚：PYRAGATE_PLX_EVERY=0（不挂载）或 PYRAGATE_PLX=0（总关）。
            try:
                _plx_every = int(os.environ.get("PYRAGATE_PLX_EVERY", "8"))
            except ValueError:
                _plx_every = 8
            _plx_on = bool(_plx_every > 0 and ffn_layer_idx % _plx_every == 0)
            if ffn_layer_idx == 0:
                _plx_zs = str(os.environ.get("PYRAGATE_PLX_ZEROSTART", "1")).strip().lower() \
                    not in ("0", "false", "no", "off")
                print(f"[plx] every={_plx_every} first_block_on={_plx_on} "
                      f"zerostart={_plx_zs} "
                      "(默认开 every=8 零起步恒等；慢21%是已知代价；"
                      "回滚 PYRAGATE_PLX_EVERY=0 / PYRAGATE_PLX=0)", flush=True)
            # R2 联合算子接线：与 multi_core 同款 every 稀疏，默认每 4 块接一次
            # （16 块全接实测 step1 OOM——J15 注意力在 5376 token 上激活暴涨）。
            # 回滚 PYRAGATE_R2_JOINT_EVERY=0；=1 全开（显存不够）。
            try:
                _r2e = int(os.environ.get("PYRAGATE_R2_JOINT_EVERY", "4"))
            except ValueError:
                _r2e = 4
            _r2_on = bool(_r2e > 0 and ffn_layer_idx % _r2e == 0)
            if ffn_layer_idx == 0:
                print(f"[r2-joint] every={_r2e} first_block_on={_r2_on} "
                      "(J15/18/19/23 稀疏接线；回滚 PYRAGATE_R2_JOINT_EVERY=0)", flush=True)
            # HELIOS-X HX3：与 multi_core/R2 同款 every 稀疏，默认每 4 块接一次。
            # 回滚 PYRAGATE_HELIOS_X=0（整体）或 PYRAGATE_HELIOS_X_EVERY=0（不挂载）。
            _hxe = _helios_x_every()
            _hx_on = bool(_helios_x_enabled() and _hxe > 0
                          and ffn_layer_idx % _hxe == 0)
            if ffn_layer_idx == 0:
                print(f"[helios-x] every={_hxe} first_block_on={_hx_on} "
                      f"cores={list(_helios_x_parse_cores())} "
                      "(HX3 C1/C2/C4 稀疏接线；回滚 PYRAGATE_HELIOS_X=0 / EVERY=0)",
                      flush=True)
            self.ffn = _SXPLFFN(dim, hidden_dim=hidden, groups=_sxg,
                                rank=_sxr, depth=_sxd, expand=True,
                                multi_core_on=_mc_on, plx_on=_plx_on,
                                r2_joint_on=_r2_on, helios_x_on=_hx_on)
        elif self.ffn_type in ("hg", "st", "adapter", "hgs", "hgconvglu") and _HGConvGLU is not None:
            _temporal = self.ffn_type in ("st", "adapter")
            self.ffn = _HGConvGLU(dim, hidden_dim=hidden,
                                  spatial=True, temporal=_temporal,
                                  dual_act=dual_act)
        elif self.ffn_type == "hg_a" and _HGConvGLU is not None:
            self.ffn = _HGConvGLU(dim, hidden_dim=hidden,
                                  spatial=True, temporal=True, adaptive=True,
                                  layer_idx=ffn_layer_idx,
                                  total_layers=ffn_total_layers, dual_act=dual_act)
        else:
            if self.ffn_type not in ("swiglu", "native"):
                print(f"[warn] ffn_type={ffn_type} 未识别或依赖缺失，回退 SwiGLU", flush=True)
            self.ffn = SwiGLU(dim, hidden_dim=hidden, dual_act=dual_act)

        # L1 教师式 AdaLN：每块只放 (1,6,dim) 小表（18K），共享 embedder 在
        # UViT3D 层只算一次。旧版 Linear(dim,6*dim)=56.6M/块 是纯显存死开销。
        # 教师 Wan 的 scale_shift_table 形状 (1,6,3072) 与本表同构 → 热启动直拷。
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 6, dim))
        # 可选：AdaLN 双分支调制（独立 scale/shift 小 MLP，解耦均值/方差控制）。
        # 默认关（用户"轻量叠加只选一个"，本轮选 SNR 分层；保留接口供兜底微调）。
        self.dual_branch_adaln = bool(dual_branch_adaln)
        self.adaln_rank = int(adaln_rank)
        if self.dual_branch_adaln:
            if self.adaln_rank > 0 and self.adaln_rank < dim:
                # 低秩双分支：dim->r->3dim，参数从 2×3dim² 降到 2×(dim·r+r·3dim)
                self.scale_mlp = nn.Sequential(
                    nn.Linear(dim, self.adaln_rank), nn.SiLU(),
                    nn.Linear(self.adaln_rank, dim))
                self.shift_mlp = nn.Sequential(
                    nn.Linear(dim, self.adaln_rank), nn.SiLU(),
                    nn.Linear(self.adaln_rank, dim))
                for seq in (self.scale_mlp, self.shift_mlp):
                    nn.init.zeros_(seq[-1].weight); nn.init.zeros_(seq[-1].bias)
            else:
                self.scale_mlp = nn.Linear(dim, dim)
                self.shift_mlp = nn.Linear(dim, dim)
                nn.init.zeros_(self.scale_mlp.weight); nn.init.zeros_(self.scale_mlp.bias)
                nn.init.zeros_(self.shift_mlp.weight); nn.init.zeros_(self.shift_mlp.bias)

        # 2026-12-10 主干可逆耦合：默认关、PYRAGATE_MAIN_REVERSIBLE=1 开启。
        # dim 为奇数/无可逆依赖时 self.rev=None -> 逐位等价旧残差路径。
        self.rev = None
        if (_ReversibleResidual is not None and _main_reversible_enabled()
                and dim % 2 == 0):
            self.rev = _ReversibleResidual(dim, mode=_rev_mode())

    def forward(self, x: torch.Tensor, cond: torch.Tensor,
                grid: Tuple[int, int, int],
                t_cond: Optional[torch.Tensor] = None,
                style_logits: Optional[torch.Tensor] = None,
        sigma: Optional[torch.Tensor] = None,
        ffn_modulation: Optional[torch.Tensor] = None,
        tier_mod: Optional[torch.Tensor] = None,
        cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        text_tokens: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        text_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: [B, N, C]
        cond: [B, C] 时间步 emb + 文本 emb 的融合向量
        grid: (T, H, W)
        t_cond: 阶段2 VLM Slot 下发的逐 token Dual-Act 阈值（阶段1 None）
        style_logits: 阶段2 VLM 风格头下发的 MoE 路由信号（阶段1 None）
        ffn_modulation: a2_v2 语义层下发的 FFN 调制 [B,1,C] 或 [B,N,C]；None 恒等
        tier_mod: PAU 金字塔层级 AdaLN 增量 [B,C]；None 恒等（零初始化起步）
        """
        # 2026-12-10 可逆耦合：外部接口/形状完全不变；self.rev=None 时走原路径。
        if self.rev is not None:
            return self._rev_forward(x, cond, grid, t_cond, style_logits,
                                     sigma, ffn_modulation, tier_mod,
                                     cross_kv, text_tokens, text_mask, text_valid)
        if tier_mod is not None:
            tm = tier_mod.to(cond.dtype)
            cond = cond + (tm.unsqueeze(1) if cond.dim() == 3 else tm)
            # AST tier strength: scene/actor tiers get a stronger text AdaLN
            # than part/pixel; zero tier_mod -> exactly 1.0 (identity).
            _tier_scale = 1.0 + torch.tanh(
                tier_mod.float().mean(dim=-1, keepdim=True)).to(x.dtype)
        else:
            _tier_scale = None
        # L1 教师式：cond 现在是共享 embedder 输出 e [B,C]（旧）或 [B,6,C]（教师同构）。
        # 每块加 (1,6,C) 小表得到本块独立的 6 段调制。初始表为 0 且 e=0 → gate=0 → 恒等。
        mods = self.scale_shift_table + (cond.unsqueeze(1) if cond.dim() == 2 else cond)
        if self.dual_branch_adaln:
            # 修复：教师式 mods 是 [B,6,dim] 六段（shift1/scale1/gate1/shift2/scale2/gate2）。
            # 原实现把 3*dim 输出与 dim 的 zeros 直接 stack → 形状不一致，从未启用故未暴露。
            # 现在独立 scale/shift 网络各输出 [B,dim]，分别加到两段 scale/shift。
            _c = cond if cond.dim() == 2 else cond.mean(dim=1)
            _sa = self.scale_mlp(_c).to(x.dtype)
            _sh = self.shift_mlp(_c).to(x.dtype)
            _z = torch.zeros_like(_sa)
            mods = mods + torch.stack([_sh, _sa, _z, _sh, _sa, _z], dim=1)
        # 表参数用 fp32 存/更新，进前向时统一 cast 回激活 dtype；避免 fp32 全链路。
        mods = mods.to(x.dtype)
        shift1, scale1, gate1, shift2, scale2, gate2 = mods.unbind(dim=1)

        # 注意力子层（AdaLN 调制）；GSA 额外吃条件向量做门控
        # 融合：RMSNorm + (1+scale)*x + shift 一次 kernel；门控残差再一次。
        h = _fused_rmsnorm_modulate(x, self.norm1.weight, shift1, scale1,
                                    self.norm1.eps)
        if self.attn_mode == "gsa":
            y = self.attn(h, grid, cond=cond, cross_kv=cross_kv)
        else:
            y = self.attn(h, grid, sigma=sigma, cross_kv=cross_kv)
        x = _fused_residual_gate(x, y, gate1)

        # v3 text cross-attn：bottleneck 6 层默认全有；v3.1 可扩到
        # dec_blocks[:text_cross_decoder_layers]（decoder 最深层）。
        # 位置严格按方案：self-attn 之后、FFN 之前；中高频/输出头完全不动。
        _tc = getattr(self, "text_cross", None)
        if _tc is not None and text_tokens is not None:
            x = _tc(x, text_tokens, text_mask=text_mask, sigma=sigma,
                    text_valid=text_valid)
        # AdaLN-Zero 全局文本注入：并行 residual，零初始化恒等起步。
        _ta = getattr(self, "text_adaln", None)
        if _ta is not None and text_tokens is not None:
            x = _ta(x, text_tokens, text_mask=text_mask, sigma=sigma,
                    tier_scale=_tier_scale, text_valid=text_valid)
        # v3 bottleneck global modulation：cross-attn 之后、FFN 之前。
        _gm = getattr(self, "bottleneck_global_mlp", None)
        if _gm is not None:
            x = _gm(x)

        # FFN 子层（AdaLN 调制）：主干恒为 Dual-Act SwiGLU。
        # 全局条件 MoE 不在这里替换 FFN，而是在 UViT3D.forward 里加法注入 cond。
        z2 = _fused_rmsnorm_modulate(x, self.norm2.weight, shift2, scale2,
                                     self.norm2.eps)
        # HELIOS-X：HG-ConvGLU 需要 grid 还原 token->空间做 DWConv；SwiGLU 忽略。
        _ffn_needs_grid = bool(getattr(self.ffn, "needs_grid", False))
        if _ffn_needs_grid:
            y = self.ffn(z2, t_cond=t_cond, grid=grid)
        elif self.dual_act:
            y = self.ffn(z2, t_cond=t_cond)
        else:
            y = self.ffn(z2)
        # a2_v2 语义层：VLM→VLM→FFN 调制，按 (1+mod) 缩放 FFN 输出；None 严格恒等。
        if ffn_modulation is not None:
            m = ffn_modulation.to(x.dtype)
            if m.dim() == 2:
                m = m.unsqueeze(1)
            y = y * (1.0 + m)
        x = _fused_residual_gate(x, y, gate2)
        # σ 连续滑动 adapter：高σ才开，低σ g=0。
        # ffn_mod 已在上面作用于 FFN 输出；这里不再重复乘一次，避免同一信号
        # 同时控 FFN 和 adapter 造成双重门控。
        _sa = getattr(self, "sigma_adapter", None)
        if _sa is not None:
            x = _sa(x, sigma=sigma)
        return x

    def _rev_forward(self, x: torch.Tensor, cond: torch.Tensor,
                     grid: Tuple[int, int, int],
                     t_cond=None, style_logits=None,
                     sigma=None, ffn_modulation=None, tier_mod=None,
                     cross_kv=None, text_tokens=None,
                     text_mask=None, text_valid=None) -> torch.Tensor:
        """可逆耦合路径：外部形状与残差语义与标准 forward 对齐。

        F = attention 子层（含 text_cross / text_adaln / bottleneck_global_mlp）
        G = FFN 子层（含 ffn_modulation / sigma_adapter）
        低秩投影在 ReversibleResidual 内部完成，出口零初始化 -> step0 恒等。
        注意：F/G 输出的是"更新后的全维张量"，被当作耦合增量；
        这是合法的可逆耦合（任意 F/G 均可），但不是普通残差的逐位等价实现。
        """
        if tier_mod is not None:
            tm = tier_mod.to(cond.dtype)
            cond = cond + (tm.unsqueeze(1) if cond.dim() == 3 else tm)
            _tier_scale = 1.0 + torch.tanh(
                tier_mod.float().mean(dim=-1, keepdim=True)).to(x.dtype)
        else:
            _tier_scale = None
        mods = self.scale_shift_table + (cond.unsqueeze(1) if cond.dim() == 2 else cond)
        if self.dual_branch_adaln:
            _c = cond if cond.dim() == 2 else cond.mean(dim=1)
            _sa = self.scale_mlp(_c).to(x.dtype)
            _sh = self.shift_mlp(_c).to(x.dtype)
            _z = torch.zeros_like(_sa)
            mods = mods + torch.stack([_sh, _sa, _z, _sh, _sa, _z], dim=1)
        mods = mods.to(x.dtype)
        shift1, scale1, gate1, shift2, scale2, gate2 = mods.unbind(dim=1)

        def f_branch(xf):
            h = _fused_rmsnorm_modulate(
                xf, self.norm1.weight, shift1, scale1, self.norm1.eps)
            if self.attn_mode == "gsa":
                y = self.attn(h, grid, cond=cond, cross_kv=cross_kv)
            else:
                y = self.attn(h, grid, sigma=sigma, cross_kv=cross_kv)
            xf = _fused_residual_gate(xf, y, gate1)
            _tc = getattr(self, "text_cross", None)
            if _tc is not None and text_tokens is not None:
                xf = _tc(xf, text_tokens, text_mask=text_mask, sigma=sigma,
                         text_valid=text_valid)
            _ta = getattr(self, "text_adaln", None)
            if _ta is not None and text_tokens is not None:
                xf = _ta(xf, text_tokens, text_mask=text_mask, sigma=sigma,
                         tier_scale=_tier_scale, text_valid=text_valid)
            _gm = getattr(self, "bottleneck_global_mlp", None)
            if _gm is not None:
                xf = _gm(xf)
            return xf

        def g_branch(xg):
            z2 = _fused_rmsnorm_modulate(
                xg, self.norm2.weight, shift2, scale2, self.norm2.eps)
            _ffn_needs_grid = bool(getattr(self.ffn, "needs_grid", False))
            if _ffn_needs_grid:
                y = self.ffn(z2, t_cond=t_cond, grid=grid)
            elif self.dual_act:
                y = self.ffn(z2, t_cond=t_cond)
            else:
                y = self.ffn(z2)
            if ffn_modulation is not None:
                m = ffn_modulation.to(xg.dtype)
                if m.dim() == 2:
                    m = m.unsqueeze(1)
                y = y * (1.0 + m)
            xg = _fused_residual_gate(xg, y, gate2)
            _sa = getattr(self, "sigma_adapter", None)
            if _sa is not None:
                xg = _sa(xg, sigma=sigma)
            return xg

        # custom backward 需要知道 F/G 内部、不属于 rev 的可训参数
        # （attn / norm / ffn / text_* 等）。每次前向刷新，避免后挂模块遗漏。
        _rev_ids = {id(p) for p in self.rev.parameters()}
        self.rev.extra_params = tuple(
            p for p in self.parameters() if id(p) not in _rev_ids)
        return self.rev(x, f_branch, g_branch)


class SpecializedBlock(nn.Module):
    """V2-29 专项注意力 Block：只保留单一注意力域的轻量块。

    - mode='temporal'：只做帧间时间注意力（治频闪/角色抖动/动作跳变），插主干中段
    - mode='space'    ：只做单帧空间注意力（磨五官/线条），插深层
    - 外层零输出门控 gate=0 → 严格恒等（初始不扰动已训主干，训练中逐步学开）
    - 内部复用 UViTBlock（单注意力 + 标准 FFN），参数 ~113M/块

    为何用标准 FFN 而非缩小：用户要求「参数控制 300M 内」而非「尽量小」；
    两块标准容量 ~227M < 300M，既守住预算又不牺牲容量。
    """
    def __init__(self, dim: int, num_heads: int, mode: str,
                 attn_backend: str = "auto", causal_temporal: bool = False,
                 attn_core: str = "softmax", hybrid_chunk: int = 132,
                 hybrid_fmap: str = "elu", shared_ffn: Optional[nn.Module] = None):
        super().__init__()
        assert mode in ("temporal", "spatial"), f"专项块只支持 temporal/spatial，收到 {mode}"
        self.mode = mode
        self.block = UViTBlock(dim, num_heads, mode,
                               attn_backend=attn_backend,
                               causal_temporal=causal_temporal,
                               attn_core=attn_core,
                               hybrid_chunk=hybrid_chunk,
                               hybrid_fmap=hybrid_fmap)
        if shared_ffn is not None:
            # 全栈启用：专项块只保留自己的注意力，FFN 复用主干相邻块。
            # 释放 2×75.5M 参数（≈151M）；零输出门控起步仍严格恒等。
            # （2026-11-26 曾加过 blend 可选模式保留本块 FFN，用户拍板不要，已撤。）
            self.block.ffn = shared_ffn
        self.out_gate = nn.Parameter(torch.zeros(1))     # 零起步：严格恒等

    def forward(self, x: torch.Tensor, cond: torch.Tensor,
                grid: Tuple[int, int, int],
                sigma: Optional[torch.Tensor] = None,
                ffn_modulation: Optional[torch.Tensor] = None,
                tier_mod: Optional[torch.Tensor] = None,
                cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                text_tokens: Optional[torch.Tensor] = None,
                text_mask: Optional[torch.Tensor] = None,
                text_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        y = self.block(x, cond, grid, sigma=sigma,
                       ffn_modulation=ffn_modulation, tier_mod=tier_mod,
                       cross_kv=cross_kv, text_tokens=text_tokens,
                       text_mask=text_mask, text_valid=text_valid)
        return x + torch.tanh(self.out_gate).to(x.dtype) * (y - x)  # gate=0 → 逐 bit 恒等

    def disable(self):
        with torch.no_grad():
            self.out_gate.zero_()


# ---------------------------------------------------------------------------
# Skip：可学习门控 + 谱约束（§3.3）
# ---------------------------------------------------------------------------

class GatedSkip(nn.Module):
    """x_deep = x_deep + alpha * Norm(skip_feat)
    - alpha：可学习门控，初始 0.1（白皮书标注为【工程推断】，可调）
    - 谱约束：对 skip 支路 Linear 做 spectral_norm，抑制高频噪声传递
    - 消融：把 alpha 置 0 → 退化为无 skip 直筒 DiT（§1.3 红线 8）
    """
    def __init__(self, dim: int, alpha_init: float = 0.1, spectral: bool = True):
        super().__init__()
        self.norm = RMSNorm(dim)
        proj = nn.Linear(dim, dim, bias=False)
        if spectral:
            proj = nn.utils.parametrizations.spectral_norm(proj)
        self.proj = proj
        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        # 2026-11-23：skip 支路先做固定 3×3 可分离高斯低通，再乘可学习 scale。
        # 目的：抹平 token 网格上 32px patch 边界的高频跳变，避免 skip 直接把
        # encoder 的块状高频灌进 decoder；scale 初始 1，不破坏原起点。
        self.scale = nn.Parameter(torch.ones(1))
        kh = torch.tensor([1.0, 2.0, 1.0]) / 4.0
        kw = torch.tensor([1.0, 2.0, 1.0]) / 4.0
        self.register_buffer("_lp_h", kh.view(1, 1, 1, 3, 1).repeat(dim, 1, 1, 1, 1))
        self.register_buffer("_lp_w", kw.view(1, 1, 1, 1, 3).repeat(dim, 1, 1, 1, 1))

    def _lowpass(self, z: torch.Tensor, grid) -> torch.Tensor:
        B, N, C = z.shape
        T, H, W = grid
        # G7: 去掉无用的 T=1 维度，改用 2D depthwise stencil；H/W 两次可分离
        # 卷积的顺序、padding、dtype 与旧 conv3d 完全一致（逐位等价）。
        zz = z.view(B, T, H, W, C).permute(0, 1, 4, 2, 3).reshape(B * T, C, H, W)
        kh = self._lp_h[:, :, 0, :, 0].unsqueeze(-1)   # [C,1,3,1] 沿 H
        kw = self._lp_w[:, :, 0, 0, :].unsqueeze(1)     # [C,1,1,3] 沿 W
        zz = F.conv2d(zz, kh.to(zz.dtype), None, stride=1, padding=(1, 0), groups=C)
        zz = F.conv2d(zz, kw.to(zz.dtype), None, stride=1, padding=(0, 1), groups=C)
        return zz.view(B, T, C, H, W).permute(0, 1, 3, 4, 2).reshape(B, N, C)

    def forward(self, x_deep: torch.Tensor, skip_feat: torch.Tensor, grid=None) -> torch.Tensor:
        branch = self.proj(self.norm(skip_feat))
        if grid is not None:
            branch = self._lowpass(branch, grid)
        # 统一走门控入口：默认 SAKIKO_CUSTOM_OP 未设 → native。
        gate = self.alpha.to(x_deep.dtype) * self.scale.to(x_deep.dtype)
        return _gated_residual_op(x_deep, branch, gate, tag="gated_skip")

    def disable(self):
        """消融开关：门控置 0，等效关闭 skip。"""
        with torch.no_grad():
            self.alpha.zero_()


# ---------------------------------------------------------------------------
# 金字塔：时空 Patch Merge / Unmerge（§4.1）
# ---------------------------------------------------------------------------

_PYRAMID_WARNED: set = set()


@lru_cache(maxsize=128)
def _g7_merge_plan(s: int, t: int, T: int, H: int, W: int, C: int, B: int):
    """G7: 纯 Python reshape/permute 计划缓存（不缓存张量）。"""
    return ((B, T // t, t, H // s, s, W // s, s, C),
            (0, 1, 3, 5, 2, 4, 6, 7),
            (T // t) * (H // s) * (W // s), C * t * s * s)


@lru_cache(maxsize=128)
def _g7_unmerge_plan(s: int, t: int, T: int, H: int, W: int, C: int, B: int):
    return ((B, T, H, W, t, s, s, C),
            (0, 1, 4, 2, 5, 3, 6, 7), (T * t) * (H * s) * (W * s))


def _pyramid_warn_once(stage: str, grid, s: int, t: int) -> None:
    """2-stage 金字塔网格不合法时的一次性告警（按 stage+网格去重，不静默吞错）。"""
    key = f"{stage}:{tuple(grid)}:s{s}:t{t}"
    if key in _PYRAMID_WARNED:
        return
    _PYRAMID_WARNED.add(key)
    warnings.warn(
        f"[pyramid] {stage} 网格 {tuple(grid)} 不满足 patch (s={s}, t={t}) 整除/序列长度要求，"
        f"已跳过该 2-stage 降级路径；cfg.pyramid 默认 False，仅显式开启时触发（每条网格仅告警一次）。",
        RuntimeWarning, stacklevel=2)


class PatchMerge3D(nn.Module):
    """时空块合并：空间缩 s 倍，时间缩 t 倍。
    grid (T,H,W) -> (T/t, H/s, W/s)，token 数缩 s*s*t 倍。
    §4.1 建议：空间每 stage 缩 2，时间保持 1（t=1），避免运动模糊。
    """
    def __init__(self, dim: int, s: int = 2, t: int = 1):
        super().__init__()
        self.s, self.t = s, t
        self.proj = nn.Linear(dim * s * s * t, dim)

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int]):
        B, N, C = x.shape
        T, H, W = grid
        ok = (T % self.t == 0 and H % self.s == 0 and W % self.s == 0
              and N == T * H * W)
        if not ok:
            # 非常规网格（非整除/奇数分辨率/短序列）：降级跳过本 stage，不硬崩；
            # 默认 cfg.pyramid=False，此路径默认不进图，行为不变。
            _pyramid_warn_once("merge", grid, self.s, self.t)
            return x, grid
        shape, perm, n_out, c_out = _g7_merge_plan(
            self.s, self.t, T, H, W, C, B)
        x = x.view(shape)
        # 重排使 t,s,s 三个维度进入通道
        x = x.permute(perm).contiguous()
        x = x.view(B, n_out, c_out)
        x = self.proj(x)
        return x, (T // self.t, H // self.s, W // self.s)


class PatchUnmerge3D(nn.Module):
    """金字塔 decoder 端上采样恢复：token 数放大 s*s*t 倍。"""
    def __init__(self, dim: int, s: int = 2, t: int = 1):
        super().__init__()
        self.s, self.t = s, t
        self.proj = nn.Linear(dim, dim * s * s * t)

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int]):
        B, N, C = x.shape
        T, H, W = grid
        if N != T * H * W:
            # 与 merge 对称的兜底：网格/序列不一致时跳过本 stage，告警一次。
            _pyramid_warn_once("unmerge", grid, self.s, self.t)
            return x, grid
        x = self.proj(x)
        shape, perm, n_out = _g7_unmerge_plan(self.s, self.t, T, H, W, C, B)
        x = x.view(shape)
        x = x.permute(perm).contiguous()
        x = x.view(B, n_out, C)
        return x, (T * self.t, H * self.s, W * self.s)


# ---------------------------------------------------------------------------
# 新增轻量算子（2026-11-22 用户拍板全上）：时序低通 / 运动头 / 频域分支 / 局部卷积
# ---------------------------------------------------------------------------

@lru_cache(maxsize=128)
def _g7_tlp_plan(B: int, T: int, H: int, W: int, C: int):
    """G7: 时序 depthwise 低通的 reshape/permute 计划缓存。"""
    return ((B, T, H * W, C), (0, 2, 3, 1), (B * H * W, C, T),
            (B, H * W, C, T), (0, 3, 1, 2))


class TemporalLowPass(nn.Module):
    """教师 flicker 0.0244 的关键算子：depthwise 时序低通卷积（每通道独立 3 帧滑均）。
    参数 3072*3≈9K，算力可忽略。resolve_depth 从 latent 的 T 维取；初始恒等
    （中心=1）可选。输入 z [B,N,C] + grid，按 (T,H,W) reshape 后沿 T 卷积。
    """
    def __init__(self, dim: int, kernel: int = 3, init_identity: bool = False):
        super().__init__()
        self.dim, self.k = dim, kernel
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel, groups=dim,
                              padding=kernel // 2, bias=False)
        if init_identity:
            with torch.no_grad():
                self.conv.weight.zero_()
                self.conv.weight[:, :, kernel // 2] = 1.0

    def forward(self, z: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        B, N, C = z.shape
        T, H, W = grid
        # [B,T,H*W,C] -> [B*H*W, C, T]：H*W 当 batch，C 当 channel（depthwise groups=C），T 当长度
        shape, perm, cshape, oshape, perm_back = _g7_tlp_plan(B, T, H, W, C)
        y = z.view(shape).permute(perm).reshape(cshape)
        y = self.conv(y).view(oshape).permute(perm_back).reshape(B, N, C)
        # W5 注释修正：默认 init_identity=False，Conv1d 走常规初始化（3-tap 上界
        # 约 0.58），并非"严格恒等起步"；残差形式只保证量级温和。需要严格恒等
        # 时显式传 init_identity=True。
        return z + y


class MotionHead(nn.Module):
    """帧级运动/光流预测辅助头（训练期辅助监督，推理可摘）。
    从 token 特征预测每帧 3 维运动向量。参数 <2M。
    """
    def __init__(self, dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, 3))

    def forward(self, z: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        B, N, C = z.shape
        T, H, W = grid
        per_tok = self.net(z).view(B, T, H * W, 3)
        return per_tok.mean(dim=2)   # [B, T, 3] 每帧平均运动


class FreqBranch(nn.Module):
    """轻量频域分支：对 token 序列做 FFT，取幅度谱经小 MLP 输出全局频率调制。
    参数 <2M；学全局频率分布、抗伪影/彩噪。零门控起步（初始恒等）。
    """
    def __init__(self, dim: int, rank: int = 256):
        super().__init__()
        self.rank = rank
        self.net = nn.Sequential(nn.Linear(dim, rank), nn.SiLU(), nn.Linear(rank, dim))
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # 2026-11-29: 1D 频域描述符改用 DCT-II（纯实数，无复数 backward）。
        # 设 SAKIKO_SPECTRUM_BACKEND=fft 回退旧 rfft 路径。
        if os.environ.get("SAKIKO_SPECTRUM_BACKEND", "wpt").lower() != 'fft':
            from wavelet_loss import dct1_seq
            spec = dct1_seq(z).abs().to(z.dtype).mean(dim=1)  # [B,dim]
        else:
            spec = torch.fft.rfft(z.float(), dim=1).abs().to(z.dtype).mean(dim=1)
        return z + torch.tanh(self.gate).to(z.dtype) * self.net(spec).unsqueeze(1)


@lru_cache(maxsize=128)
def _g7_conv2d_plan(B: int, T: int, H: int, W: int, C: int):
    """G7: token<->[B*T,C,H,W] 的 reshape/permute 计划缓存。"""
    return ((B, T, H, W, C), (0, 1, 4, 2, 3), (B * T, C, H, W),
            (B, T, C, H, W), (0, 1, 3, 4, 2))


class LocalConvFFN(nn.Module):
    """depthwise spatial conv 局部增强（ConvNeXt/HunyuanVideo 验证）：
    在 FFN 前对 token 的 (H,W) 做 3x3 depthwise conv，补 Transformer 缺失的
    局部归纳偏置。参数 3072*9≈28K/块，30 块 <1M。零门控起步。
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        # 2026-11-23 修正：原「中心=1、周围=0」不是低通，是纯恒等，门控打开也只是
        # 把 z 乘 1.02，根本没有邻域混合。改成归一化 3×3 高斯核（和=16），
        # gate 打开时才是真正的温和低通。
        with torch.no_grad():
            k = torch.tensor([[1.0, 2.0, 1.0],
                              [2.0, 4.0, 2.0],
                              [1.0, 2.0, 1.0]]) / 16.0
            self.dw.weight.zero_()
            self.dw.weight[:, 0, :, :] = k
        self.gate = nn.Parameter(torch.tensor([0.02]))

    def forward(self, z: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        B, N, C = z.shape
        T, H, W = grid
        shape, perm, cshape, oshape, perm_back = _g7_conv2d_plan(B, T, H, W, C)
        y = z.view(shape).permute(perm).reshape(cshape)
        y = self.dw(y).view(oshape).permute(perm_back).reshape(B, N, C)
        return z + torch.tanh(self.gate).to(z.dtype) * y

    def smooth(self, z: torch.Tensor, grid: Tuple[int, int, int],
               strength: float) -> torch.Tensor:
        """固定强度的 3×3 高斯邻域混合：z + strength * (Gaussian(z) - z)。

        与 gate 参数无关，不新增参数；用于最终 token 特征输出前的一次性平滑，
        直接压 patch 之间的均值跳变（32px 方块的直接来源），代价只有一次 conv。
        """
        B, N, C = z.shape
        T, H, W = grid
        shape, perm, cshape, oshape, perm_back = _g7_conv2d_plan(B, T, H, W, C)
        y = z.view(shape).permute(perm).reshape(cshape)
        y = self.dw(y).view(oshape).permute(perm_back).reshape(B, N, C)
        return z + float(strength) * (y.to(z.dtype) - z)


class DetailRefineHead(nn.Module):
    """V2-30 DDT 式高频细节残差头（Motif-Video 2B 验证：低/高频分离解码提质量）。

    - 独立于主速度场头：主头管低频语义/构图，本头只补高频细节（五官/线条/纹理）
    - per-token MLP：dim → hidden → out，作用在最终 token 特征上（不进主干 30 块）
    - 残差从严格 0 起步，但梯度可达：down 权重/偏置置零，gate=1（tanh=0.762）
      旧版 gate=0 会让 down/up 梯度≈0，detail 永远学不动；这里只把“输出”置零，
      不把“梯度”置零。
    - 算力：2 个 per-token GEMM，对 990 token ≈ 0.06 TFLOP，占步时 <1%
    - 参数：hidden 可调（默认 19456 → ~63.5M，用于把总量补到 ~4.0B）
    """
    def __init__(self, dim: int, patch_size: Tuple[int, int, int],
                 out_channels: int, hidden: int = 19456, eps: float = 1e-6):
        super().__init__()
        self.out_dim = math.prod(patch_size) * out_channels
        self.norm = RMSNorm(dim, eps)
        self.up = nn.Linear(dim, hidden, bias=True)
        self.down = nn.Linear(hidden, self.out_dim, bias=True)
        # 输出严格 0，但 gate 非零、down 可训练：避免旧版 gate=0 造成的双死梯度。
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)
        self.out_gate = nn.Parameter(torch.ones(1))        # tanh(1)=0.762，残差仍为 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,N,dim] → 细节残差 [B,N,out_dim]（初始化时 down=0，严格 0）。"""
        h = self.norm(x)
        h = F.silu(self.up(h))
        return torch.tanh(self.out_gate).to(h.dtype) * self.down(h)

    def disable(self):
        with torch.no_grad():
            self.out_gate.zero_()


# ---------------------------------------------------------------------------
# 输出头（§3.6）：速度场主头 + 时序辅助头
# ---------------------------------------------------------------------------

class OutputHead(nn.Module):
    """主头：预测速度场 v（流匹配目标）。
    辅助头：输出帧间相似度残差，训练期加 flicker 正则（§3.6，工程推断）。
    """
    def __init__(self, dim: int, patch_size: Tuple[int, int, int],
                 out_channels: int = 16, aux_head: bool = True, head_adaln: bool = False,
                 detail_head: bool = False, detail_hidden: int = 19456,
                 out_lp_init: float = 0.0):
        super().__init__()
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, math.prod(patch_size) * out_channels)
        # 2026-11-24：全局输出低通已移除（收益差、副作用致命：压通道方差/对比度）。
        # out_lp_init 仅保留为旧调用签名兼容，不再创建参数或 buffer。
        self.out_lp_init = 0.0
        # 2026-11-23：主头零初始化（AdaLN-Zero 式「零预测起点」）。
        # 原实现用默认 init，再叠加 F2 的 std=0.02：对 3072→192 的 Linear，
        # 输出 std ≈ 0.02*sqrt(3072) ≈ 1.1，第一步 loss 实测 2.76（零预测仅 1.58）——
        # 模型还没开始学，就先自带一个幅值 ~1 的错误预测。
        # 零初始化后 step1 恒等输出 0，loss 恰等于零预测线，梯度仍能通过
        # dL/dW = dL/dout ⊗ h 更新主头（第二步起 trunk 才有梯度），是标准做法。
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # V2-30 DDT 高频细节残差头（零门控起步；默认关，4b5 开）
        self.detail_head = DetailRefineHead(dim, patch_size, out_channels,
                                            hidden=detail_hidden) if detail_head else None
        # V2-31 显存勘察：此前细节头直接调用、激活全程驻留（实测 45MB）；
        # 由 UViT3D.enable_gradient_checkpointing() 同步打开，走 checkpoint 重算。
        self.detail_ckpt: bool = False
        # 时序辅助头：每 token 一个标量残差，用于 flicker 正则
        self.aux_head = nn.Sequential(nn.Linear(dim, dim // 4), nn.SiLU(),
                                      nn.Linear(dim // 4, 1)) if aux_head else None
        # R7: 输出头 AdaLN 调制（教师 head.modulation 有，学生原来缺）。
        # 零初始化 scale/shift -> 初始恒等。+18K 参数，算力近零。
        self.head_adaln = bool(head_adaln)
        if self.head_adaln:
            self.head_mod = nn.Linear(dim, 2 * dim)
            nn.init.zeros_(self.head_mod.weight)
            nn.init.zeros_(self.head_mod.bias)

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int],
                cond_e: Optional[torch.Tensor] = None):
        B, N, C = x.shape
        T, H, W = grid
        h = self.norm(x)  # R10: norm 只算一次，主头/辅助头复用（原来算两遍）
        if self.head_adaln and cond_e is not None:
            scale, shift = self.head_mod(cond_e).chunk(2, dim=-1)
            h = h * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        v = self.head(h)  # [B,N,prod(p)*out_c]
        if _os.environ.get("SAKIKO_DEBUG_GRAD"):
            print(f"[dbg-head] x_rms={x.float().pow(2).mean().sqrt().item():.3e} "
                  f"h_rms={h.float().pow(2).mean().sqrt().item():.3e} "
                  f"W_max={self.head.weight.abs().max().item():.3e} "
                  f"v_max={v.float().abs().max().item():.3e}", flush=True)
        # V2-30 高频细节残差：gate=0 时严格 0，主头输出逐 bit 不变
        # V2-31：开启 checkpoint 时重算细节头激活（省 ~45MB 峰值，数值等价）
        self._last_detail_v = None
        if self.detail_head is not None:
            if self.detail_ckpt and torch.is_grad_enabled():
                dv = _ckpt.checkpoint(self.detail_head, x,
                                      use_reentrant=False, preserve_rng_state=True)
            else:
                dv = self.detail_head(x)
            v = v + dv
            # 供训练器做 detail 支路独立高频监督；保留计算图，不 detach。
            dv_raw = dv
        # 重排回 [B, out_c, T*p_t, H*p_h, W*p_w]
        # 2026-11-23 修复（实测 0.69% 槽位与原布局一致、且通道不纯）：
        # 旧写法把 pt*ph*pw 合并成一个 pp 轴再 permute 到 C 前面，pp 再也拆不回去，
        # 通道轴与 patch 内空间轴交叉错位 —— view 不报错，所以自检（只查形状）全绿。
        # 与教师 einsum('bfhwpqrc->bcfphqwr') 逐元素对齐的正确顺序：
        pt, ph, pw = self.patch_size
        plan = _g7_token_plan(B, T, H, W, C)   # G7: permute 计划缓存
        v = v.view(B, T, H, W, pt, ph, pw, self.out_channels)
        v = v.permute(plan["out_perm"]).contiguous()
        v = v.reshape(B, self.out_channels, T * pt, H * ph, W * pw)
        if 'dv_raw' in locals():
            dv_raw = dv_raw.view(B, T, H, W, pt, ph, pw, self.out_channels)
            dv_raw = dv_raw.permute(plan["out_perm"]).contiguous()
            self._last_detail_v = dv_raw.reshape(
                B, self.out_channels, T * pt, H * ph, W * pw)
        aux = self.aux_head(h).view(B, T, H, W).squeeze(-1) if self.aux_head else None
        return v, aux


class LatentRefine(nn.Module):
    """unpatchify 后的 latent 空间 3×3 联合卷积残差。

    2026-11-24：不用全局低通。卷积核权重零初始化，残差从 0 起步；
    gate 初始 1（tanh≈0.762），保证 conv 权重第一步就能拿到梯度。
    只做空间 (1,3,3)，不混时间；跨 patch 边界做局部联合，不抹整块 latent。
    """

    def __init__(self, channels: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, kernel_size=(1, kernel, kernel),
                              padding=(0, kernel // 2, kernel // 2), bias=False)
        nn.init.zeros_(self.conv.weight)
        self.gate = nn.Parameter(torch.ones(1))

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        return v + torch.tanh(self.gate).to(v.dtype) * self.conv(v)


def token_gradient_continuity(f: torch.Tensor,
                              channel_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Token-Boundary 梯度连续性损失（一阶差分版，无二阶 autograd）。

    f: [N, H, W, C]，N 为 B*T。约束相邻 token 的差分本身连续：
      diff_h[i] = F[i+1] - F[i]
      diff_w[j] = F[j+1] - F[j]
      loss = mean(||diff_h[i+1]-diff_h[i]||_2) + mean(||diff_w[j+1]-diff_w[j]||_2)

    channel_mask: [N,C,1,1]，只有低频通道参与（高频边缘允许跳变）。
    原始 v_tok 在 step200 的 RMS 只有 ~1e-2，192 维 L2 算出来是 1e-3 量级，
    乘 0.08 等于 1e-4，实际不约束。这里按全图 RMS 归一化并按 sqrt(C) 除一次，
    使权重落在可感知量级，且不改变输出幅度。
    RMS 用 detach 且下限 0.02：避免输出接近 0 时 1/rms 把梯度放大成 NaN。
    """
    f = f.float()
    if channel_mask is not None:
        f = f * channel_mask.permute(0, 2, 3, 1).float()
    H, W = f.shape[1], f.shape[2]
    if H < 3 and W < 3:
        return f.new_zeros(())
    rms = f.pow(2).mean().sqrt().detach().clamp_min(0.02)
    f = f / rms
    inv_c = float(f.shape[-1]) ** -0.5
    if H >= 3:
        dh = f[:, 1:, :, :] - f[:, :-1, :, :]
        dhh = dh[:, 1:, :, :] - dh[:, :-1, :, :]
        lh = dhh.pow(2).sum(dim=-1).add(1e-8).sqrt().mean() * inv_c
    else:
        lh = f.new_zeros(())
    if W >= 3:
        dw = f[:, :, 1:, :] - f[:, :, :-1, :]
        dww = dw[:, :, 1:, :] - dw[:, :, :-1, :]
        lw = dww.pow(2).sum(dim=-1).add(1e-8).sqrt().mean() * inv_c
    else:
        lw = f.new_zeros(())
    return 0.5 * (lh + lw)


# ---------------------------------------------------------------------------
# 主模型：U 形外壳 + 可选 HELIOS-X / SDS 双链（历史类名 UViT3D 保留兼容）
# ---------------------------------------------------------------------------

@dataclass
class UViT3DConfig:
    """模型配置。dim/depth 决定参数量；4.5B 基线给在 v1_baseline() 工厂。"""
    in_channels: int = 16
    out_channels: int = 16
    patch_size: Tuple[int, int, int] = (1, 2, 2)   # (t, h, w)
    aa_patchify: bool = False                      # E1: patchify 前抗混叠低通预滤波（零门控起步）
    # 2026-11-29 MRSE-UDiT：多分辨率空间交换 + 等变 + 塌陷感知（默认关，零门控热启动）
    mrse_enabled: bool = False
    mrse_levels: int = 2                           # 实测 token 14x24 只够 2 级
    mrse_projection_dim: int = 128
    mrse_reliability: bool = True
    mrse_use_timestep: bool = True
    # 2026-11-29 UAAP-UDiT：统一抗混叠金字塔（默认关；与 pyramid/mrse 互斥，零门控热启动）
    # encoder 全在 fine -> analyze 降到 coarse -> bottleneck 在 coarse -> synthesize 抗混叠重建回 fine。
    uaap_enabled: bool = False
    uaap_levels: int = 1                           # 一次 Haar 分解：14x24 -> 7x12（单帧 336->84）
    uaap_projection_dim: int = 128
    uaap_reliability: bool = True
    uaap_reliability_hidden: int = 32
    uaap_use_timestep: bool = True
    uaap_detail_gate_init: float = 0.0             # E6 细节回注门控初值（0=严格 ilwt2 重建）
    dim: int = 3072                                 # 与 Wan teacher hidden 对齐
    num_heads: int = 24
    ffn_ratio: float = 4.0
    # HELIOS-X FFN 类型（2026-11-30）：swiglu=原生（默认）/ hg=HG-ConvGLU-S /
    # st=HG-ConvGLU-ST / hg_a=自适应。默认 swiglu → 旧 ckpt/行为完全不变。
    ffn_type: str = "swiglu"
    # HELIOS-X 双螺旋（2026-11-30）：默认关闭，旧 ckpt/行为零影响。
    # 开启时：encoder 末端分出 Structure 旁路(middle 7x12) -> cross_kv 注入 bottleneck。
    # 实测依据 artifacts/helios_token_alloc_bench.json：双链并行仅 +11.7% 时间/+17.1% 显存。
    helios_dual: bool = False
    helios_struct_depth: int = 2      # Structure 旁路的轻量 block 数
    helios_struct_grid: Tuple[int, int] = (7, 12)  # 实测可行 middle 网格；coarse 不可再降
    # HELIOS-X 完整双螺旋（字面意义，2026-11-30）：helios_dual 的"旁路版"升级为
    # 两条等地位链全程并行 + 双向耦合 + C接口 + 共同约束x0。开启时替代原 enc/enc/dec。
    helios_full: bool = False
    helios_full_rounds: int = 12      # 双链并行总轮数（渲染链深度）
    helios_full_coupling_every: int = 3  # 每 N 轮做一次双向耦合（稀疏）
    helios_full_struct_update_every: int = 2  # 结构链更新频率（低频）
    helios_full_c_slots: int = 8      # 跨链接口 C 的 slot 数
    # U 型：encoder 层数 = decoder 层数，bottleneck 层数
    enc_depth: int = 6
    dec_depth: int = 6
    bottleneck_depth: int = 2
    # 注意力策略：2+1D 交替（spatial/temporal）或 GSA 门控混合，瓶颈用 joint
    # 用户指定：GSA（Gated Spatial Attention）为另一条成熟路线，与 2+1D 并列可选
    attn_pattern: Tuple[str, ...] = ("spatial", "temporal")
    attn_strategy: str = "alternate"     # "alternate"=2+1D 交替 | "gsa"=门控混合
    causal_temporal: bool = False
    # 注意力后端：用户指定 "flash2"（真 FA2 优先），CPU 自动降级 math。
    # 可选 "auto"/"flash2"/"sdpa"/"math"；详见 attn_backend.py。
    attn_backend: str = "flash2"
    # a2_v2 算力层（默认全关，softmax 逐值等价主线；GPU 门禁 ≥1.5x & cos≥0.9 才启用）。
    # attn_core: softmax / linear / hybrid；hybrid_layers: "all" 或逗号分隔 block 序号。
    attn_core: str = "softmax"
    hybrid_layers: str = "none"
    hybrid_chunk: int = 132          # 局部 softmax 块长（≈一块空间 token 邻域量级）
    hybrid_fmap: str = "elu"         # 线性分支特征映射 elu/relu/relu2
    # a2_v2 语义层：压缩跨模态 + 非对称特权（默认不实例化）。
    a2_crossmodal: bool = False
    a2_crossmodal_slots: int = 32
    # True=压缩摘要 K/V 进每层注意力场（融合版）；False=旧一次性 token 融合（向后兼容）
    a2_crossmodal_in_attn: bool = False
    # PAU-DiT 语法平面（默认关，零门控恒等；开时保 step3200 热启动）。
    pau_syntax_enabled: bool = False
    pau_tiers: int = 4            # scene / actor / part / pixel
    pau_rank: int = 64
    pau_gate_init: float = 0.01   # syntax 主 gate 非零，解锁零初始化 heads
    pau_skip_threshold: float = 0.0
    # VSA 块稀疏注意力（默认关；softmax 逐值等价主线）。
    vsa_keep_ratio: float = 0.25      # 保留的 tile 比例（0.25 = 稀疏 75%）
    # 梯度检查点：只砍前向激活显存，不减少权重/梯度/优化器状态（V2-23）。
    # 显存紧张时开启；推理恒关闭（推理无梯度，无收益只增开销）。
    grad_checkpoint: bool = False
    # 检查点粒度（V2-25）："block"=整块重算（默认，GPU 实测省 ~1.1GiB）；
    # "ffn_only"=只重算 FFN/CrossAttn、SelfAttn 不重算（省重算开销，但激活显存收益未实测，
    #   因为 FlashAttn 的 SelfAttn 激活本就小，关掉其重算可能反而增峰——谨慎用）。
    ckpt_scope: str = "block"
    # v3 精细化梯度检查点：bottleneck / 最后 N 个 decoder 可单独关闭。
    # 默认不关（与旧行为逐位一致）；只有显式设置才改变重算范围。
    ckpt_skip_bottleneck: bool = False
    ckpt_last_dec_off: int = 0
    # v3 全主干结构化低秩：0=关闭（逐位等于全秩）。rank>0 时把
    # self-attn 的 qkv/o 与 SwiGLU 的 w12/w3 换成 LowRankLinear。
    # 注意：rank=64/128 会把 4B 主干砍到 ~0.5B；rank=1536 才对应
    # 约 30~40% 的参数下降。仅从零训练使用，旧 ckpt 不可 strict 载入。
    band_lr_rank: int = 0
    band_lr_scope: str = "all"   # all / attn / ffn
    # 分层 rank: 0=沿用 band_lr_rank；>0 覆盖该段。深层语义层通常需要更高秩。
    band_lr_rank_enc: int = 0
    band_lr_rank_bottleneck: int = 0
    band_lr_rank_dec: int = 0
    # 模块级独立 rank：0=沿用上面的段 rank/全局 rank。
    # 典型配置：attn=1536 锚定稳定性，ffn=512；FFN 再按 enc/bn/dec 递减。
    band_lr_rank_attn: int = 0
    band_lr_rank_ffn: int = 0
    band_lr_rank_ffn_enc: int = 0
    band_lr_rank_ffn_bottleneck: int = 0
    band_lr_rank_ffn_dec: int = 0
    # 2026-11-27 v3.2：Q/K 与 V/O 分开低秩；0=该分支保持 dense。
    # 只有 vo>0 且 qk=0 时才是真正“Q/K 全秩 + V/O 压缩”的省参数方案。
    band_lr_qk_rank: int = 0
    band_lr_vo_rank: int = 0
    # 2026-11-27 v3.3：注意力 Q/K/V/O 分组块对角组数；0=关（走 dense/低秩）。
    band_lr_attn_groups: int = 0
    # 模块级开关：可只低秩注意力或只低秩 FFN。
    band_lr_attn: bool = True
    band_lr_ffn: bool = True
    # 架构图主干结构（V2-24）：Dual-Act 分段激活 SwiGLU（可训）+ MoE 三专家（阶段1旁路）
    dual_act: bool = False         # 阶段1从零打底：先关 Dual-Act（负侧阈值处有≈1.0 跳变），
                                   # 主干收敛后再置 True 做消融对照
    # V2-27 全局条件空间 MoE（speedrun 定版）：全模型一套、吃 cond [B,dim]、top1、α 注入
    use_moe: bool = False          # 阶段1 不启用；阶段2 设 True 才有 ~1B 全局专家
    moe_num_experts: int = 3
    moe_hidden_mult: float = 4.375 # 专家 hidden = dim × 该值（dim=3072→13440 → 单专家≈330M）
    moe_n_layers: int = 4          # 单专家 MLP 层数（4 层 → 各 ≈330M）
    moe_inject_start: int = 7      # α 门控注入起始 block（全局序号 0..N-1）
    moe_inject_end: int = 12       # 注入结束 block（含），共 6 块
    moe_style_dim: int = 0         # VLM 风格头维度（0=用内部 router；>0=预留外接风格 logits）
    # VAE：用 AMD 蜂鸟本地轻量版（TurboVAED 同源，14×/4×），保持 fp16 不量化
    vae_path: str = _os.environ.get(
        "PYRAGATE_VAE_PATH", "Hummingbird-Wan2.2-VAE_bf16.safetensors")
    # skip
    skip_alpha_init: float = 0.0   # 从零训练：严格恒等起步（0.1 会往 decoder 混 10% 随机 skip）
    skip_spectral: bool = True
    # 金字塔（V2，默认关；V1 单分辨率）
    pyramid: bool = False
    pyramid_s: int = 2
    pyramid_t: int = 1
    # 2026-11-29 显存栈：AST 时间注意力低秩 + 金字塔跨级特征复用
    # 默认全关，开时逐位改 forward 数值（可在全栈验证后单独开关）。
    ast_temporal_lowrank: int = 0        # >0 = temporal 头 q/k 低秩到 r 维；0=关
    ast_lowrank_sigma_hi: float = 0.7    # 高σ才启用低秩（噪声掩盖精度损失），低σ自动全秩
    pyramid_skip_reuse: bool = False     # encoder i 特征 1×1 降维复用到 decoder i+1
    # VLM 多尺度分层注入（北大桥 4096->3072）
    use_vlm: bool = False
    vlm_dim: int = 4096                             # Qwen3-VL-8B hidden
    vlm_stage_ratio: float = 0.5                    # 前 50% block 用全局 cond，后 50% 用 per-token
    # 输出头
    aux_head: bool = True
    cond_dim: int = 768                             # 文本 emb 维度（投影到 dim）
    t_emb_dim: int = 256
    # L1 教师式 adaLN + 可选调制增强
    dual_branch_adaln: bool = False                 # AdaLN 双分支（独立 scale/shift MLP）
    snr_cond: bool = False                          # SNR 分层条件编码（按噪声级调 VLM 粒度）
    ref_align: bool = False                         # 参考帧残差对齐旁路（ref=None 时恒等）
    vlm_low_rank: int = 512                         # VLM cross-injector 低秩 r（0=全秩）
    head_adaln: bool = False                        # R7 输出头 AdaLN 调制（+18K）
    # 轻量算子（用户拍板全上；tiny 自检默认关以免扰动逐 bit 断言）
    temporal_lowpass: bool = False                  # 时序低通 conv（教师 flicker 关键，~9K）
    motion_head: bool = False                       # 帧级运动辅助头（<2M）
    freq_branch: bool = False                       # 频域分支（<2M）
    local_conv: bool = False                        # depthwise spatial conv 局部增强（<1M）
    local_every_dec_block: bool = False             # 每个 decoder block 后复用 local_conv（无新参数）
    local_out_strength: float = 0.1                 # 最终 token 特征输出前的固定高斯平滑强度（0=关）
    out_lp_init: float = 0.0                        # 已废弃：全局输出低通已移除，仅保留字段兼容旧配置
    latent_refine: bool = False                     # unpatchify 后 3×3 联合卷积残差（零卷积起步）
    # 固定局部注意力先验：最后 N 个 decoder block 的 softmax logits 减 s*(Δh²+Δw²)，
    # 让 attention 本身偏向邻居 token；非参数、不改 ckpt。
    attn_local_bias: float = 0.0
    attn_local_last_n: int = 3
    # V2-28 轻量化条件编码器（6层 r384 低秩，纯 torch SDPA 无 corr kernel）
    style_encoder: bool = False                     # 分层风格条件编码器（≈72M，约束 MoE 画风分区）
    ref_align_encoder: bool = False                 # 参考帧重采样对齐编码器（≈68M，角色保形）
    cond_rank: int = 384                            # 两个编码器的低秩瓶颈 r
    cond_layers: int = 6                            # 两个编码器的层数（与 VLM 减层方案一致）
    # V2-29 专项注意力 Block（纯时序治频闪 / 纯空间磨单帧；各 ~113M，合计 ~227M < 300M）
    temporal_block: bool = False                    # 纯时序块（只时间注意力），插主干中段
    spatial_block: bool = False                     # 纯空间块（只空间注意力），插深层
    # 2026-12-08 死模块清理：四类确认永久死的旧模块默认不构造
    # （旧 OutputHead 三件套 84.8M / ref_proj 9.4M / sds_unify s,r_proj 11.8M /
    #  VLM cross_injectors 6.3M，合计约 112M）。设 True 恢复构造，
    # 用于旧 ckpt 严格对照 / 回滚路径（--restore-dead-modules）。
    legacy_dead_modules: bool = False
    # V2-30 DDT 高频细节残差头（~63.5M，补总量到 ~4.0B；per-token 算力 <1% 步时）
    detail_head: bool = False                       # 输出头高频细节残差（低频语义/高频细节分离）
    detail_hidden: int = 19456                      # 细节头 MLP 隐维（19456 → 63.5M）
    # 2026-11-24 FullGatedHead-RPE-Sobel-AA-Pyramid：新的 token 空间输出头。
    # 与旧 LinearHead 不共享权重；从 step200 起新开完整实验。
    full_gated_head: bool = False
    full_head_groups: int = 4
    full_head_compress: int = 4
    full_head_ctx_dim: int = 128
    full_head_disable: Tuple[str, ...] = ()
    # 2026-11-28 A/B：从零训练用的两个零初始化高频源。
    patch_subpixel: bool = False                    # patchify 旁路 2×2 子像素残差
    hf_raw_hp: bool = False                         # hf_gen 直连 raw xt patch 高通
    # 2026-11-26 freqformer 线：轻量频域路由（默认关；关闭时与基线逐位等价）。
    # 不新增三套 QKV，只在已有 K 上做低秩三频带路由；参数前缀 freqrouter.。
    freq_route: bool = False
    freq_route_rank: int = 8
    freq_route_scale: float = 1.0
    freq_route_topk: int = 0
    # 2026-11-27 v3：bottleneck 文本 cross-attn（仅 6 个 bottleneck block）。
    # 默认全关；开启时旧 ckpt strict=False 直载，新增键前缀 bottleneck.N.text_cross.*。
    text_cross_attn: bool = False
    text_cross_rank: int = 0          # 0=全秩 Q/O；>0=BandLR 式 Q/O 低秩（K/V 仍全秩）
    text_cross_base_gate: float = 0.1 # gate=base_gate*sigma，clamp 0..0.2
    text_cross_text_dim: int = 3072   # 官方 text_embedder 投影后的 UMT5 宽度
    text_cross_scale_alpha: float = 0.0  # 噪声感知文本缩放：token*(1+alpha*sigma)
    text_cross_freeze_kv: bool = True
    text_cross_init_wan: str = ""     # 官方 5B diffusers 目录；空=不自动拷贝
    text_cross_src_blocks: Tuple[int, ...] = (12, 13, 14, 15, 16, 17)
    # 2026-12-08 门控最低限制保护 + 零初始化接入。
    # gate = clamp(base_gate*sigma, gate_floor, 0.2)：floor>0 保证低噪声端
    # 也不会被压到 0（防模块被饿死 / 输出恒为 0）。
    text_cross_gate_floor: float = 0.0
    # zero_init_o=True 时把出口投影置零 → 接入瞬间严格恒等（x+gate*0==x），
    # 梯度仍可进 o，模块自己学起来。中途续训加模块时必须开。
    text_cross_zero_init_o: bool = False
    # 2026-12-08 结构化字段槽：ENTITY/APPEARANCE/SPATIAL/ACTION/ORIGINAL_PROMPT
    # 各自作为一个独立条件槽，拼在 text_cross 的 K/V 序列前面。默认开。
    # 回滚：--no-structured-field-cond（回到"只喂摊平文本"的旧口径）。
    structured_field_cond: bool = True
    structured_field_count: int = 5
    structured_field_dim: int = 3072
    structured_field_type_init: float = 0.0
    adaln_text_layers: Tuple[int, ...] = ()  # decoder 浅层 AdaLN-Zero 文本注入索引
    adaln_text_gate_hidden: int = 256
    # 2026-11-27 v3.1：把 text cross-attn 扩到最靠近 bottleneck 的 N 个 decoder
    # block（dec_blocks[:N]，因 decoder 顺序镜像官方 29..18，故对应官方 29,28,...）。
    # 0=只保留原 6 层 bottleneck。每个 block +37.75M 全秩 Q/K/V/O。
    text_cross_decoder_layers: int = 0
    text_cross_decoder_start: int = 0
    text_cross_decoder_src_blocks: Tuple[int, ...] = ()  # 空=自动 total-1-start..
    # 2026-11-27 v3：bottleneck 全局平均池化 MLP（零初始化，step-0 恒等）。
    bottleneck_global_mlp: bool = False
    bottleneck_global_rank: int = 128
    # 2026-11-27 v3.2 all-in：AST/金字塔与新模块接线开关。
    # 全层低秩 AdaLN 文本调制（替代旧 3 层全秩；rank128，30 层约 35.6M）。
    adaln_text_all: bool = False
    adaln_text_rank: int = 0
    # σ 连续滑动低秩 adapter（共享主干，不做独立 expert；30 blocks rank64）。
    sigma_adapter: bool = False
    sigma_adapter_rank: int = 64
    sigma_adapter_lo: float = 0.78
    sigma_adapter_hi: float = 0.98
    # 4 个 pyramid tier context/register token（scene/actor/part/pixel）。
    context_tokens: bool = False
    context_token_rank: int = 128
    context_token_heads: int = 8
    # text-cross 扩到 encoder 连续区间；start 默认 0，未来挂中/后段时 src 映射
    # 按真实层号偏移，不会把 blocks.0..N-1 错配到 enc_blocks[start:..]。
    text_cross_encoder_start: int = 0
    text_cross_encoder_layers: int = 0
    text_cross_encoder_rank: int = 0
    # REPA 特征 tap（只出 projector，不含 DINOv2 目标；训练侧另算）。
    repa_dim: int = 0
    repa_layer: int = 8
    # 2026-12-08：repa_proj（旧 Linear 投影）默认不再构造——iSARA 模式用
    # isara_proj，repa_proj 只被 legacy REPA loss 分支消费，而该分支在
    # --isara-mode isara 时从不执行，权重长期零更新（实测 11 步 n_diff=0），
    # 白占 1.18M 参数。置 True 可恢复构造（复现老 REPA 分支 / 旧 ckpt 对照）。
    legacy_repa_proj: bool = False
    # 2026-12-07 UMT5-XXL Enhanced：多层融合语义 token -> 低秩双向 Refiner
    # -> latent token 交叉注意力 + AdaLN 条件。零门控起步，默认开。
    semantic_token_enabled: bool = True
    semantic_token_dim: int = 512
    semantic_token_rank: int = 256
    semantic_token_count: int = 64
    semantic_token_layers: int = 2
    semantic_token_heads: int = 8
    semantic_token_gate_init: float = 0.0
    # 2026-12-08 门控最低限制保护：tanh(gate) 的非零下限，防止被压回 0 死锁。
    # 0 = 回滚旧行为（允许完全关闭）。
    semantic_token_gate_floor: float = 0.05
    # 0 参数 coarse x0 头：只做 2×2 avg-pool，监督复用主 x0。
    coarse_x0_head: bool = False
    # 2026-11-27 v3：可选局部窗口注意力（仅 spatial 头；加性 mask，非块稀疏，
    # 不承诺 ROCm 上省 FLOPs，默认关，仅作质量消融）。
    attn_spatial_window: int = 0
    # 2026-11-26 全栈启用（仅备份版）：把原本全秩的旁路压成低秩，
    # 使"全部接线 + 全部启用"后总参数仍可收敛到 ~3.999B。
    a2_crossmodal_rank: int = 0       # >0 时 10 个 dim×dim 投影换 2×dim×rank
    vlm_bridge_rank: int = 0          # >0 时北大桥中间维=4*rank（可低秩）
    adaln_rank: int = 0               # >0 时双分支 AdaLN 用低秩 MLP
    share_special_ffn: bool = False   # 两个专项块 FFN 复用主干相邻块 FFN（省 ~151M）
    freeze_legacy_head: bool = False  # W2：冻结旧 OutputHead（省 ≈342MB 梯度+优化器状态）。
                                      # 默认关：保证本文件作为 drop-in 替换进主线训练流程时
                                      # 与主线逐位同构（优化器参数名不变、可 resume）；
                                      # 开新训练时由 full_stack() 或显式传参打开。
    dual_sem_head: bool = False       # 方块+语义双功能输出头
    dual_sem_ffn_hidden: int = 4096
    dual_sem_rank: int = 768
    dual_sem_slots: int = 16
    # 2026-11-30 HELIOS-X SDS（Single-Dual-Single）：共享前段 -> 非对称窄双链
    # -> 共享后段。用户硬上限 3.999B。双链是计算分工，不是参数翻倍。
    sds_enabled: bool = False         # 注意：不能叫 sds（与 sds() 工厂 classmethod 同名冲突）
    sds_stem_layers: int = 8          # Stage A 共享前段（enc_blocks 前 N 层，全 dim）
    sds_tail_layers: int = 8          # Stage C 共享后段（dec_blocks 后 N 层，全 dim）
    sds_core_rounds: int = 12         # Stage B 双链核心层数
    sds_s_ratio: float = 0.5          # Structure 宽度 = 0.5 * dim
    sds_r_ratio: float = 0.75         # Rendering 宽度 = 0.75 * dim
    sds_comm_rank: int = 256          # 低秩跨链通信 rank（只压通信通道）
    sds_coupling_every: int = 2       # 每隔几轮做一次双向通信（稀疏）
    # 2026-11-30 HSTA-R B 接线：AST 编译产物 + 子系统挂载（全部默认关、零门控热启动）
    ast_scene_inject: bool = False       # CompiledScene object slots -> 主干条件
    ast_scene_feat_dim: int = 10
    ast_scene_max_slots: int = 16
    ast_scene_hidden: int = 128
    ast_scene_gate_init: float = 0.0
    helios_struct_mem: bool = False      # TemporalStateMemory 挂到 SDS Structure 链
    helios_ebm_gate: bool = False        # EBM 一致性 gate 挂到 SDS 双链间
    sds_comm_token_level: bool = True    # N3：跨链通信 token 级；False 回退旧全局摘要
    sds_symmetric_comm: bool = True      # 同一轮用更新前 s/r 做对称双向通信
    # #52-C/D S-Path 残差旁路（默认关；独立实验 ckpt 开启，不污染基线）。
    sds_bypass_enabled: bool = False
    sds_bypass_alpha0: float = 0.10
    sds_bypass_alpha_max: float = 0.5
    sds_bypass_bottleneck: int = 0       # 0 回退 sds_comm_rank
    sds_bypass_use_norm: bool = True
    # 2026-12-06 SDS-X / USCC 重构（默认开启；--no-sdsx 回退旧通信与旧融合）。
    # 规则：新模块必须默认开、必须接线、必须有显式回滚开关。
    sdsx_enabled: bool = True
    sdsx_packet_slots: int = 8
    sdsx_packet_rank: int = 256
    sdsx_packet_heads: int = 4
    sdsx_event_hidden: int = 64
    sdsx_event_threshold: float = 0.35
    sdsx_min_budget: float = 0.15
    sdsx_max_budget: float = 0.60
    sdsx_total_budget: float = 1.00
    sdsx_max_wait: int = 3
    sdsx_cache_enabled: bool = True
    sdsx_cache_state_thresh: float = 0.05
    sdsx_cache_sigma_lo: float = 0.0
    sdsx_cache_sigma_hi: float = 1.0
    sdsx_cache_max_age: int = 2
    sdsx_utility_decay: float = 0.95
    sdsx_utility_cost: float = 0.01
    sdsx_utility_floor: float = 0.0
    sdsx_health_enabled: bool = True
    sdsx_starve_patience: int = 8
    sdsx_waste_peak: float = 0.10
    sdsx_waste_ratio: float = 0.80
    sdsx_collapse_rank_ratio: float = 0.25
    sdsx_dual_prediction: bool = True
    sdsx_dual_joint_rank: int = 128
    sdsx_gate_init: float = 0.05
    uscc_enabled: bool = True
    # USCC 的 updater/transition 需要 AST 才有输入。训练数据是预缓存 latent、
    # 不含场景语义，训练期必然走 neutral -> 这两个子模块既不前向也不产生梯度。
    # 默认冻结，避免「构造了永不学」的孤儿参数进优化器；等有 causal 监督再开。
    uscc_trainable: bool = False
    sdsx_uscc_default_budget: float = 1.0
    sdsx_uscc_min_direction: float = 0.10
    sdsx_uscc_max_direction: float = 0.90
    sdsx_cif_grid: tuple = (4, 7, 12)
    sdsx_cif_sigma: float = 0.18
    sdsx_world_state_dim: int = 16
    sdsx_causal_hidden: int = 128
    sdsx_causal_actions: int = 32
    # HELIOS-full 非结构轮是否截断跨轮 BPTT（detach s 输入）。默认 True 保持
    # 历史语义；设 False 可做「全 BPTT」对照，代价是跨轮激活全留。
    helios_full_struct_detach: bool = True
    # 2026-12-02 SRF / MSP（《思考了 51s》修订版第一、第二优先级）
    # 与旧 CSTP 提案的区别：不新增输出头，SRF 回注现有条件通道、MSP 把语义槽
    # 从输出端移到双链中段。
    # 2026-12-02 用户指示：**默认开启**（原默认关闭）。
    # 注意默认开启的实际影响（已实测，不是推测）：
    #   ① step0 前向逐 bit 不变 —— 所有注入投影末层零初始化；
    #   ② 参数量 +≈96M（SRF 0.9M + MSP 95M），需计入 3.999B 上限；
    #   ③ 新增 state_dict key，旧 ckpt 用 strict=False 加载会 missing 这批；
    #      反过来新 ckpt 拿到旧代码（无此包）会 unexpected。
    #   ④ 未开 sds_enabled 的构型（tiny / v7）会打印"已忽略"并跳过。
    srf_enabled: bool = True             # 语义表征反馈（中间层摘要回注条件）
    srf_rank: int = 64
    srf_alpha_max: float = 0.2           # α(σ) 上限；初始 0.1（非零，避免双零点死锁）
    msp_enabled: bool = True             # 迭代掩码语义规划
    msp_rounds: int = 3                  # 揭示轮数（block-wise，不是 16 步自回归）
    msp_rank: int = 64
    msp_blocks: int = 2                  # 跨轮复用的共享 block 数
    msp_inject_scale: float = 1.0        # 0=A/B 组（可绕过语义），1=D 组（强制注入）
    msp_disable_output_semantic: bool = True   # 开 MSP 时冻结 dual_sem 的 B 路 gate
    msp_aux_weight: float = 0.02         # 掩码建模辅助 loss 权重（文档 §三要求有监督）

    # 2026-12-02 GSP-X v0：全局生成决策与世界状态控制层。默认关，
    # 复用 SDS 双链，不替换主干；高 sigma 主要调 Structure，低 sigma 逐步放开 Rendering。
    gspx_enabled: bool = False
    gspx_sem: int = 256
    gspx_rank: int = 64
    gspx_aux_weight: float = 0.02

    # 2026-12-02 候选架构接线（方案 Step 1）：**全部默认关闭**。
    # 关闭时不构造任何参数、不改 state_dict、不改前向数值 —— 旧 ckpt 与
    # 旧采样命令逐值等价。开启后各模块末层/门控零初始化，step0 仍严格恒等。
    # 注意：这些模块的辅助 loss 只挂在 `_last_*` 属性上，**没有**接入
    # train_staged 的 loss 聚合（train_staged 在冻结清单内，需单独授权）。
    sr_cond_mode: str = "legacy"          # legacy | split
    sr_cond_s_off: Tuple[str, ...] = ()   # split 模式下 S 链关闭的条件类
    sr_cond_r_off: Tuple[str, ...] = ()   # split 模式下 R 链关闭的条件类
    sr_shared_proj_enabled: bool = False  # 共享 trunk + S/R 双出口条件投影
    sr_shared_proj_rank: int = 64
    sds_hwm_direct: bool = False          # 世界状态直连 SDS（绕过 ASTSceneInject 池化）
    nasr_enabled: bool = False            # 噪声自适应语义路由
    nasr_warmup_steps: int = 1000
    nasr_cap_s: float = 0.35              # 方案禁止把上限设为 1
    nasr_cap_r: float = 0.25
    spb_enabled: bool = False             # 语义计划瓶颈（需 spb_targets 才有监督）
    spb_sem: int = 256
    spb_slots: int = 16
    spb_align_weight: float = 0.05
    plan_cond_enabled: bool = False       # SemanticWorldPlan 节点/边投影（零门控）
    plan_cond_rank: int = 64
    plan_cond_max_nodes: int = 32

    # 2026-12-02 HAFB-HG：Rendering 链后段局部空间增强。
    # 零初始化 out_proj -> step0 严格恒等，旧 ckpt 可热启动（新增 key 走 strict=False）。
    # 不替换 HGConvGLU（其 gate_spatial 已训，替换会改形状破坏热启动），
    # 只在 R 链 FFN 之后追加一个残差出口。
    hafb_enabled: bool = True
    hafb_cond_dim: int = 0               # 除 σ 外的条件维度（WPT/HWM 摘要）；0 = 只用 σ

    # 2026-12-02 FSDTCWPT：融合选择性双树实能量小波包（特征分析与路由算子）。
    # 无可学习参数 -> 不进 state_dict，可零风险默认开启；
    # 输出 9 维紧凑统计（方向熵/主方向/集中度/低中高频比/尺度一致性/结构置信度），
    # 与 WPT 的 3 维频带比一起进 HAFB 的条件路由器。
    fsdtcwpt_enabled: bool = True
    fsdtcwpt_levels: int = 3

    # 2026-12-02 HOM-3 Engine A：归一化与 FFN 的现代化替换。
    #
    # 默认开启（可证明无损）：
    #   fused_ln_grn     —— Fused LayerNorm + GRN。
    #       与 nn.LayerNorm 是**同一个算子**（同一 F.layer_norm 内核、同名
    #       weight/bias、同 eps），差异只是不手工拼 mean/var。旧 ckpt 的
    #       <prefix>.weight/.bias 逐键直接继承 -> 严格等价；
    #       新增 grn.gamma/.beta 零初始化 -> step0 逐 bit 恒等。
    #       属"新增残差分支"，不是"改数值口径"，因此可以默认开。
    #   hgm_replace_ffn  —— HGMFused（HGConvGLU 的严格子类）。
    #       w_d/w_e/w_c/w_o/gate_spatial/gate_temporal 键名形状逐一继承，
    #       旧 FFN 权重原样落位（不需要映射表）；新增 mix_* 分支零初始化
    #       -> step0 输出逐 bit 不变。这是"结构映射替换热启动"。
    #
    # 默认关闭（不能证明无损）：
    #   dyt_rendering    —— DyT 与 LayerNorm **不数值等价**（tanh 会饱和），
    #       属改数值口径，必须 calibrate_from_layernorm + 短程适配。
    #   hgm_ffn_enabled  —— 旧的"FFN 后追加 HGM 残差分支"路径，已被
    #       hgm_replace_ffn 取代，保留仅为消融对照。
    fused_ln_grn: bool = True             # Fused LayerNorm + GRN（Rendering 链）
    fused_ln_grn_scope: str = "rendering"  # "rendering" | "both"（both 也覆盖 S 链）
    hgm_replace_ffn: bool = True          # R 链 FFN -> HGMFused（等价替换 + 零初始化增强）
    hgm_mix_rank_ratio: float = 0.0625    # 混合分支瓶颈 / Cb
    hgm_replace_scope: str = "rendering"  # "rendering" | "both"

    dyt_rendering: bool = False           # Rendering 链用 DyT 替代 LayerNorm（不推荐）
    hgm_ffn_enabled: bool = False         # 旧的 FFN 后残差分支（已被 hgm_replace_ffn 取代）
    hgm_rank_ratio: float = 0.125         # 旧残差分支的低秩瓶颈 rank/dim

    @classmethod
    def tiny(cls):
        """CPU 自检用极小配置（不占显存，秒级跑完）。"""
        return cls(dim=64, num_heads=4, enc_depth=2, dec_depth=2,
                   bottleneck_depth=1, cond_dim=32, t_emb_dim=16,
                   patch_size=(1, 2, 2), aux_head=True)

    @classmethod
    def a2_hybrid(cls, attn_core: str = "hybrid", hybrid_layers: str = "all",
                  a2_crossmodal: bool = False):
        """a2_v2 工厂：基于 v1_baseline_4b5（含豆包 v7 full_head 全部默认值），
        只打开 a2 算力层/语义层开关。默认 softmax 走此工厂仍逐值等价主线。
        GPU 门禁（≥1.5x & cos≥0.9）未过前，hybrid_layers 保持 "none"。
        """
        return cls(dim=3072, num_heads=24, enc_depth=12, dec_depth=12,
                   bottleneck_depth=6, pyramid=False,
                   in_channels=48, out_channels=48, cond_dim=4096,
                   dual_branch_adaln=False, snr_cond=False, ref_align=False,
                   vlm_low_rank=512, head_adaln=True,
                   temporal_lowpass=True, motion_head=True, freq_branch=True,
                   local_conv=True, local_every_dec_block=False,
                   local_out_strength=0.0, out_lp_init=0.0, latent_refine=True,
                   style_encoder=False, ref_align_encoder=False,
                   cond_rank=384, cond_layers=6,
                   temporal_block=True, spatial_block=True,
                   detail_head=True, detail_hidden=19456,
                   skip_alpha_init=1.0,
                   attn_core=attn_core, hybrid_layers=hybrid_layers,
                   a2_crossmodal=a2_crossmodal)

    @classmethod
    def pau_syntax(cls, pau_tiers: int = 4, pau_rank: int = 64):
        """PAU-DiT 工厂：继承 v1_baseline_4b5 全部默认值，只打开语法平面。"""
        return cls(dim=3072, num_heads=24, enc_depth=12, dec_depth=12,
                   bottleneck_depth=6, pyramid=False,
                   in_channels=48, out_channels=48, cond_dim=4096,
                   dual_branch_adaln=False, snr_cond=False, ref_align=False,
                   vlm_low_rank=512, head_adaln=True,
                   temporal_lowpass=True, motion_head=True, freq_branch=True,
                   local_conv=True, local_every_dec_block=False,
                   local_out_strength=0.0, out_lp_init=0.0, latent_refine=True,
                   style_encoder=False, ref_align_encoder=False,
                   cond_rank=384, cond_layers=6,
                   temporal_block=True, spatial_block=True,
                   detail_head=True, detail_hidden=19456,
                   skip_alpha_init=1.0,
                   pau_syntax_enabled=True, pau_tiers=pau_tiers, pau_rank=pau_rank)

    @classmethod
    def v1_baseline_4b5(cls):
        """白皮书 V1 基线：4.5B 参数。

        2026-11-21 校准：原 enc/dec=7 实测仅 2.790B（用 meta device 零内存统计），
        与标称 4.5B 差 1.7B。改 enc/dec=12 后实测 4.536B（ffn_ratio=4.0，
        SwiGLU 内部 ×2/3 已体现"8/3 持平"语义，见 §3.5）。selftest 第 9 段有硬断言。
        """
        # 2026-11-22：适配本地蜂鸟轻量 VAE（Hummingbird-Wan2.2-VAE_bf16，
        # TurboVAED 同源）。该 VAE latent 为 48 通道 / 空间 16× 压缩（实测
        # 704×480×9f -> [1,48,3,30,44]），不同于通用 Wan 16 通道。
        # 故 in/out_channels=48；参数量增量 ~1.2M（4.536->~4.537B，断言仍通过）。
        #
        # 2026-11-22 3.5B 改造（用户拍板）：
        # - 教师式 adaLN（共享 embedder + 每块 18K 小表）：省 ~1.46B
        # - bottleneck_depth 2->6（全局 3D 注意力容量 ×3）：+0.45B
        # - cond_dim 768->4096（UMT5-XXL hidden，逐 token 注入前置）
        # - head AdaLN + t_embed 两层 MLP
        # 实测目标 ≈3.52B（meta device 精确统计，selftest §9 硬断言同步）。
        return cls(dim=3072, num_heads=24, enc_depth=12, dec_depth=12,
                   bottleneck_depth=6, pyramid=False,
                   in_channels=48, out_channels=48, cond_dim=4096,
                   dual_branch_adaln=False, snr_cond=False, ref_align=False,
                   vlm_low_rank=512, head_adaln=True,
                   temporal_lowpass=True, motion_head=True, freq_branch=True,
                   local_conv=True, local_every_dec_block=False,
                   local_out_strength=0.0, out_lp_init=0.0, latent_refine=True,
                   style_encoder=False, ref_align_encoder=False,
                   cond_rank=384, cond_layers=6,
                   temporal_block=True, spatial_block=True,
                   detail_head=True, detail_hidden=19456,
                   skip_alpha_init=1.0)

    @classmethod
    def full_stack(cls):
        """全栈启用工厂（仅备份版 model_v7_backup_20261126）。

        所有架构开关 + 全部旁路 + ASTree/TeaCache 由 fullstack_sampler 接线；
        大模块一律低秩化，专项块 FFN 共享主干，双功能头回填，使总参数 ≈3.999B。
        与 v1_baseline_4b5 的旧 ckpt 严格兼容：新键 strict=False 加载，零门控起步。
        """
        return cls(dim=3072, num_heads=24, enc_depth=12, dec_depth=12,
                   bottleneck_depth=6, pyramid=False,
                   in_channels=48, out_channels=48, cond_dim=4096,
                   attn_backend="flash2",
                   # 训练口径继承
                   full_gated_head=True, head_adaln=True,
                   full_head_disable=("patch_norm", "dualact_gate", "bandnorm_res"),
                   freq_route=True, freq_route_rank=8,
                   freq_route_scale=1.0, freq_route_topk=0,
                   skip_alpha_init=1.0,
                   temporal_lowpass=True, motion_head=True, freq_branch=True,
                   local_conv=True, local_every_dec_block=True, latent_refine=True,
                   # a2 算力层。2026-11-26 AutoClaw 实测后改回 softmax：
                   #   linear/hybrid 与 softmax 的输出余弦只有 0.18~0.70（门禁要求 ≥0.9）；
                   #   VSA 在 ROCm 上比稠密 SDPA 慢 2~4 倍（注意力核对 q 长度 64 的形状效率极低）。
                   # 两项都留在代码里默认不用；需要复现旧的全栈行为时显式传 attn_core="vsa"。
                   attn_core="softmax", hybrid_layers="none",
                   # 语义层：压缩跨模态（低秩）+ PAU 语法平面
                   a2_crossmodal=True, a2_crossmodal_in_attn=True,
                   a2_crossmodal_rank=32, a2_crossmodal_slots=32,
                   pau_syntax_enabled=True, pau_tiers=4, pau_rank=24,
                   # 北大桥 + 条件编码器（全低秩）
                   use_vlm=True, vlm_low_rank=32, vlm_bridge_rank=64,
                   vlm_stage_ratio=0.5,
                   ref_align=True, style_encoder=True, ref_align_encoder=True,
                   cond_rank=16, cond_layers=2,
                   dual_branch_adaln=True, adaln_rank=16, snr_cond=True,
                   # 专项块共享 FFN + 双功能头
                   temporal_block=True, spatial_block=True,
                   share_special_ffn=True,
                   freeze_legacy_head=True,
                   detail_head=True, detail_hidden=19456,
                   dual_sem_head=True, dual_sem_ffn_hidden=3484,
                   dual_sem_rank=768, dual_sem_slots=16)

    @classmethod
    def full_stack_v3(cls):
        """2026-11-27 v3：full_stack + bottleneck text cross-attn + global MLP.

        与 full_stack 的唯一结构差异集中在 6 个 bottleneck block：
          * text_cross_attn: 自适应 σ 门控；Q/O 可低秩；K/V 默认冻结。
          * bottleneck_global_mlp: 全局池化调制，零初始化恒等。
        其余 FreqFormer / full_head / band head / special blocks 全部沿用。
        """
        cfg = cls.full_stack()
        cfg.text_cross_attn = True
        cfg.text_cross_rank = 0
        cfg.text_cross_base_gate = 0.1
        cfg.text_cross_text_dim = 3072
        cfg.text_cross_scale_alpha = 0.0
        cfg.text_cross_freeze_kv = True
        cfg.text_cross_init_wan = _os.environ.get(
            "PYRAGATE_WAN_DIFFUSERS", "")
        cfg.text_cross_encoder_layers = 6
        cfg.text_cross_encoder_rank = 256
        cfg.adaln_text_all = True
        cfg.adaln_text_rank = 128
        cfg.adaln_text_layers = ()
        cfg.sigma_adapter = True
        cfg.sigma_adapter_rank = 64
        cfg.context_tokens = True
        cfg.context_token_rank = 128
        cfg.repa_dim = 384
        cfg.repa_layer = 8
        cfg.coarse_x0_head = True
        # context tokens replace the old global-MLP branch; keeping both would
        # add two global residuals on the same bottleneck state.
        cfg.bottleneck_global_mlp = False
        cfg.bottleneck_global_rank = 128
        return cfg

    @classmethod
    def helios(cls):
        """2026-11-30 HELIOS-X 基线：full_stack_v3 + HG-ConvGLU FFN 默认启用。

        用户拍板：默认启用新架构行为、不做零门控恒等、旧 ckpt 训练已脏不继承。
        因此本工厂把 ffn_type 设为 hg（HG-ConvGLU-S），需要**从零训练**。
        回退：用 4b5v3 kind（ffn_type=swiglu）即原生 SwiGLU 主干。
        """
        cfg = cls.full_stack_v3()
        cfg.ffn_type = "hg"
        # 蓝图字面意义的完整双螺旋：两条等地位链全程并行 + 双向耦合 + C接口。
        # 注意：这是从零训练的新主干（与 step600 key 不同），不继承脏 ckpt。
        cfg.helios_full = True
        # 2026-12-01 审计 P0-5：helios_full 的前向分支完全不跑 enc/bn/dec/skips，
        # full_stack_v3 继承来的 30 个单链块（约 3.4B）构造后从不前向。
        # 与 sds() 工厂做同类清理，保留真正活跃的 HeliosFullBlock 与 C 接口。
        cfg.enc_depth = 0
        cfg.bottleneck_depth = 0
        cfg.dec_depth = 0
        cfg.text_cross_attn = False
        cfg.text_cross_encoder_layers = 0
        cfg.text_cross_decoder_layers = 0
        cfg.adaln_text_all = False
        cfg.adaln_text_layers = ()
        cfg.context_tokens = False
        cfg.bottleneck_global_mlp = False
        cfg.temporal_block = False
        cfg.spatial_block = False
        cfg.freq_branch = False
        cfg.temporal_lowpass = False
        cfg.motion_head = False
        cfg.local_conv = False
        cfg.local_every_dec_block = False
        cfg.repa_dim = 0
        return cfg

    @classmethod
    def sds(cls):
        """2026-11-30 HELIOS-X SDS（Single-Dual-Single）工厂。

        共享前段(8) -> 非对称窄双链核心(12, S=0.5D/R=0.75D, 低秩通信 r256)
        -> 共享后段(8) -> 原 full_head 统一 x0。
        用户硬上限 3.999B。2026-12-01 实测（meta device，不计 CUDA 分配）：
          纯工厂                 3,403,917,562 (3.4039B)
          训练 launcher 参数      3,410,470,216 (3.4105B)  # +6.55M：freq_route /
                                 # patch_subpixel / struct_mem / ebm_gate
          WIRED=1 全接线          3,636,739,786 (3.6367B)  # +226.3M：eager
                                 # causal_cond 219.2M + scene_prior 7.0M
        旧文档里的 ~3.58B / 3.6127B 已过期（那两版还没做死参数清理）。
        从零训练，不继承 step600。回退用 4b5v3 / 4b5helios kind。
        """
        cfg = cls.full_stack_v3()
        cfg.sds_enabled = True
        cfg.sds_stem_layers = 8
        cfg.sds_tail_layers = 8
        cfg.sds_core_rounds = 12
        cfg.sds_s_ratio = 0.5
        cfg.sds_r_ratio = 0.75
        cfg.sds_comm_rank = 256
        cfg.sds_coupling_every = 2
        # 双链替代 bottleneck + 部分 enc/dec：共享段只剩前 8 后 8。
        cfg.enc_depth = 8
        cfg.dec_depth = 8
        cfg.bottleneck_depth = 0
        # bottleneck 专属开关全部关闭，避免空 ModuleList 引用。
        # 2026-12-08 L2 修复：SDS 没有 bottleneck（depth=0），token 序列的
        # 交叉注意力挂到共享前段 enc_blocks（Stage A，全 dim，直插空间特征）。
        # 目标架构（用户指定）：
        #   UMT5 ├── pooled embedding → AdaLN            （原样保留：cond_proj/ada_embedder）
        #        └── Token sequence → Cross-Attention → Spatial DiT Features  ← 本次接上
        # 关键点：
        #   * text_cross_encoder_layers=8 → stem 全部 8 层都挂，文本在每个尺度都能读；
        #   * rank=256 → Q/O 低秩（K/V 保持全秩），8 层共 ≈176M，仍低于 3.999B 上限；
        #   * zero_init_o=True → 接入 step0 严格恒等，不破坏已训 2286 步的主干；
        #   * gate_floor=0.03 → σ→0 时也不归零（防饿死/输出恒 0）；
        #   * freeze_kv=False → 随机初始化下没有"官方先验"可保，K/V 必须可训练。
        # 回滚：--no-text-cross-attn（或 cfg.text_cross_attn=False）→ 回到 2286 步原状。
        cfg.text_cross_attn = True
        cfg.text_cross_encoder_layers = 8
        cfg.text_cross_encoder_start = 0
        cfg.text_cross_encoder_rank = 256
        cfg.text_cross_text_dim = 3072
        cfg.text_cross_base_gate = 0.15
        cfg.text_cross_gate_floor = 0.03
        cfg.text_cross_zero_init_o = True
        cfg.text_cross_freeze_kv = False
        cfg.text_cross_init_wan = ""
        cfg.text_cross_decoder_layers = 0
        cfg.adaln_text_all = False
        cfg.adaln_text_layers = ()
        cfg.context_tokens = False
        cfg.bottleneck_global_mlp = False
        # 共享段用 HG-ConvGLU（新训练）；双链核心 FFN 也用 HG。
        cfg.ffn_type = "hg"
        # 这些专项块/轻量头挂在单链前后段，SDS 分支绕开它们的 forward；
        # 构造了也不消费 = 死参数（实测 229.8M），统一关闭。
        cfg.temporal_block = False
        cfg.spatial_block = False
        cfg.freq_branch = False
        cfg.temporal_lowpass = False
        cfg.motion_head = False
        cfg.local_conv = False
        cfg.local_every_dec_block = False
        # 2026-12-04：SDS 分支在共享前段（stem）挂 REPA tap（原审计认为核心
        # 双链不写 tap；这里复用 stem enc_blocks，token 对齐回退全局均值余弦）。
        cfg.repa_dim = 384
        cfg.repa_layer = 4
        # UMT5-XXL Enhanced 默认开；--no-semantic-token 由 train_backbone 透传回滚。
        cfg.semantic_token_enabled = True
        return cfg


class AntiAliasPatchFilter(nn.Module):
    """2026-11-29 E1: patchify 前的抗混叠低通预滤波（GPT AA-MR-UDiT M1）。

    DiT patchify 用 Conv3d(kernel=stride=(1,2,2)) 无重叠采样，输入含高于
    Nyquist 的成分会折叠到低频，形成 16px 量级棋盘格。这里在 patchify 前
    加一个固定可分离 FIR 低通 [1,2,1]/4（H/W 两向），无可训卷积参数；
    用零初始化 gate 混合，起步严格等价旧模型，old ckpt 直接热启动。

    注意：只做温和预滤波，不做"全高频滤掉"——否则纹理和 plaid 一起消失。
    """
    def __init__(self, channels: int):
        super().__init__()
        # depthwise 3x3 = 外积 [1,2,1]/4 ⊗ [1,2,1]/4，固定不训练
        k = torch.tensor([1.0, 2.0, 1.0]) / 4.0
        kern = torch.outer(k, k)[None, None]              # [1,1,3,3]
        self.register_buffer('fir', kern.expand(channels, 1, 3, 3).contiguous(),
                             persistent=False)
        self.gate = nn.Parameter(torch.zeros(1))          # 零起步

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,T,H,W]；depthwise conv 需 [B*T,C,H,W]
        B, C, T, H, W = x.shape
        v = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        dtype = v.dtype
        lp = torch.nn.functional.conv2d(
            v.float(), self.fir.float(), padding=1, groups=C)
        lp = lp.to(dtype).reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)
        g = torch.tanh(self.gate).to(dtype)
        return (1.0 - g) * x + g * lp


@lru_cache(maxsize=128)
def _g7_subpixel_plan(B: int, C: int, T: int, H: int, W: int,
                      ph: int, pw: int):
    """G7: 子像素 reshape 计划缓存（纯 Python）。"""
    return ((B * T, C, H, W),
            (B * T, C, H // ph, ph, W // pw, pw),
            (0, 1, 3, 5, 2, 4),
            (B * T, C * ph * pw, H // ph, W // pw))


class PatchSubpixelResidual(nn.Module):
    """B：patchify 旁的 2×2 子像素残差，保留 patch 内变化。

    当前 patchify 是 kernel=stride=(1,2,2) 的 Conv3d，一个 token 只保留
    2×2 patch 的加权和；纯噪声/高 σ 下很容易退化成 patch 均值。这里把
    每个 patch 的 4 个子像素按通道拼成 4*C，再用零初始化 1×1 投到 dim，
    作为 patchify token 的残差。token 数不变，显存只多一个 1×1 conv。

    默认关闭；`patch_subpixel=True` 时启用。零初始化保证旧 ckpt/旧前向
    逐 bit 不变，梯度在第一步就能进入 proj。
    """

    def __init__(self, in_channels: int, dim: int,
                 patch_size: Tuple[int, int, int] = (1, 2, 2)):
        super().__init__()
        pt, ph, pw = (int(x) for x in patch_size)
        if pt != 1:
            raise ValueError("PatchSubpixelResidual 目前只支持 patch_t=1")
        if ph <= 0 or pw <= 0:
            raise ValueError("patch_size 非法")
        self.ph, self.pw = ph, pw
        self.dim = int(dim)
        self.proj = nn.Conv2d(in_channels * ph * pw, dim, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T, H, W] -> [B, dim, T, H/ph, W/pw]
        B, C, T, H, W = x.shape
        if H % self.ph != 0 or W % self.pw != 0:
            raise RuntimeError(
                f"patch_subpixel 要求 H/W 被 {self.ph}/{self.pw} 整除，收到 {H}x{W}")
        fshape, sshape, sperm, oshape = _g7_subpixel_plan(
            B, C, T, H, W, self.ph, self.pw)
        xf = x.permute(0, 2, 1, 3, 4).reshape(fshape)
        sub = xf.reshape(sshape)
        sub = sub.permute(sperm).contiguous()
        sub = sub.reshape(oshape)
        out = self.proj(sub)
        return out.reshape(B, T, self.dim, H // self.ph, W // self.pw).permute(0, 2, 1, 3, 4)


class UViT3D(nn.Module):
    """当前 3D 主干：U 形外壳 + 可选 HELIOS-X / SDS 双链。

    历史类名 UViT3D 仅为 checkpoint/config/import 兼容保留。
    纯单分辨率 U-DiT 只在 `sds_enabled=False` 且 `helios_full=False`
    的回退路径中成立；活跃 `4b5sds` 配置走 SDS：共享前段 -> 非对称
    窄双链核心 -> 共享后段 -> full_head。`helios_full=True` 时走完整
    双链，与 SDS 路径互斥。

    数据流（回退 U-DiT 路径）：
      latent [B,C,T,H,W] --Conv3d patchify--> tokens [B,N,dim]
      encoder（逐层 2+1D attn）--> 记录每层 skip
      bottleneck（JointAttention，完整 3D）
      decoder（逐层上采样 + GatedSkip 融合对应 encoder skip）
      OutputHead --> 速度场 v [B,C,T',H',W'] + 时序辅助残差
    """
    @classmethod
    def a2_hybrid(cls, attn_core: str = "softmax", hybrid_layers: str = "none",
                  a2_crossmodal: bool = False):
        """a2_v2 模型工厂入口（2026-11-26 补，备份版）。

        主线版由豆包补在模型类上，但默认参数是 hybrid/all，与主线文件里
        “默认 softmax 逐值等价主线”的注释自相矛盾。备份版这里用安全默认值
        （softmax/none），需要 hybrid 时显式传参。
        """
        cfg = UViT3DConfig.a2_hybrid(attn_core=attn_core,
                                     hybrid_layers=hybrid_layers,
                                     a2_crossmodal=a2_crossmodal)
        return cls(cfg)

    def __init__(self, cfg: UViT3DConfig):
        super().__init__()
        self.cfg = cfg
        self.attn_backend_info = backend_diagnose()
        print(f"[rope] theta={ROPE_THETA:g} (SAKIKO_ROPE_THETA)", flush=True)
        # 梯度检查点开关（训练期可 enable/disable；默认跟 cfg）
        self.grad_checkpointing: bool = bool(cfg.grad_checkpoint)
        self.ckpt_scope: str = getattr(cfg, "ckpt_scope", "block")
        # 2026-12-09 SXPL FFN 替换范围：full=所有块；sds=仅 SDS 核心双链
        # （enc/dec 单链块保留 HG，显存更低）。默认 full；回滚 env=sds 或部分块。
        _sxpl_scope = str(os.environ.get("PYRAGATE_SXPL_FFN_SCOPE", "full")).strip().lower()
        self._ffn_type_encdec = ("hg" if (getattr(cfg, "ffn_type", "") == "sxpl"
                                          and _sxpl_scope in ("sds", "core"))
                                 else getattr(cfg, "ffn_type", "swiglu"))
        pt, ph, pw = cfg.patch_size
        self.patchify = nn.Conv3d(cfg.in_channels, cfg.dim,
                                  kernel_size=cfg.patch_size,
                                  stride=cfg.patch_size)
        # 2026-11-29 E1: patchify 前抗混叠低通（默认关，零门控热启动）
        self.aa_filter = (AntiAliasPatchFilter(cfg.in_channels)
                          if getattr(cfg, 'aa_patchify', False) else None)
        if self.aa_filter is not None:
            print("[aa-patchify] enabled: [1,2,1] FIR lowpass before patchify, gate=0",
                  flush=True)
        # 2026-11-29 MRSE-UDiT：encoder 之前插入一次多分辨率空间交换。
        # dim=3072 即 token 通道数；金字塔建在 patchify 后的 [B*T,dim,Ht,Wt]。
        self.mrse = None
        if getattr(cfg, "mrse_enabled", False):
            from mrse import MRSEConfig, MRSEBlock
            _mc = MRSEConfig(
                enabled=True, levels=int(getattr(cfg, "mrse_levels", 2)),
                projection_dim=int(getattr(cfg, "mrse_projection_dim", 128)),
                zero_init_residual=True,
                reliability=bool(getattr(cfg, "mrse_reliability", True)))
            _mc.use_timestep = bool(getattr(cfg, "mrse_use_timestep", True))
            _tdim = cfg.t_emb_dim if _mc.use_timestep else 0
            self.mrse = MRSEBlock(_mc, cfg.dim, t_dim=_tdim)
            print(f"[mrse] enabled: levels={_mc.levels} proj={_mc.projection_dim} "
                  f"reliability={_mc.reliability} (zero-gate start)", flush=True)
        # 2026-11-29 UAAP-UDiT：统一抗混叠金字塔（替代 MRSE 的粗尺度旁路 + 旧 pyramid）。
        # UAAP 内含 E3/E4/E6，开启时禁用独立 MRSE，避免多分辨率旁路重复。
        self.uaap = None
        if getattr(cfg, "uaap_enabled", False):
            from uaap import build_uaap
            _utdim = cfg.t_emb_dim if bool(getattr(cfg, "uaap_use_timestep", True)) else 0
            self.uaap = build_uaap(cfg, cfg.dim, t_dim=_utdim)
            if self.mrse is not None:
                print("[uaap] UAAP enabled -> disabling standalone MRSE "
                      "(E3/E4/E6 subsumed)", flush=True)
                self.mrse = None
            print(f"[uaap] enabled: 14x24->7x12, bottleneck on coarse, ilwt2 rebuild, "
                  f"proj={self.uaap.cfg.projection_dim} (zero-gate detail inject)", flush=True)
        # 2026-11-28 B：可选的 2×2 子像素残差。默认关闭；旧 ckpt 没有
        # patch_sub.* key，也不会进入前向。
        self.patch_sub = (PatchSubpixelResidual(cfg.in_channels, cfg.dim,
                                                cfg.patch_size)
                          if getattr(cfg, "patch_subpixel", False) else None)
        if self.patch_sub is not None:
            print("[patch-subpixel] enabled: 2x2 subpixel residual -> dim",
                  cfg.dim, flush=True)

        # 条件投影：时间步 emb + 文本 emb -> dim（R8: t_embed 已并入 TeacherAdaLN
        # 的两层 embedder，此处保留单层投影把 t_emb/text_emb 投到 dim 作为融合输入）
        self.t_embed = nn.Sequential(nn.Linear(cfg.t_emb_dim, cfg.dim), nn.SiLU())
        self.cond_proj = nn.Linear(cfg.cond_dim, cfg.dim)
        # UMT5-XXL Enhanced 在 __init__ 末尾构造（见文件末），保证新增参数
        # 追加在旧参数之后，旧 ckpt resume 走“纯插入”路径，不打乱优化器顺序。
        self.semantic_token_injector = None
        # L1 共享条件 embedder（教师式；全块共用，产出 6 段调制基 e [B,6,dim]）
        # 2026-11-23：段数 6 与教师 blocks.N.modulation / time_projection(18432=6*3072) 对齐
        self.cond_segments = 6
        self.ada_embedder = TeacherAdaLN(cfg.dim, cfg.dim, segments=self.cond_segments)
        # a2_v2 语义层：压缩跨模态 + 非对称特权（默认不实例化，零参数增量）。
        self.crossmodal = None
        self.crossmodal_budget = None
        if getattr(cfg, "a2_crossmodal", False):
            self.crossmodal = _AsymmetricCrossModal(
                cfg.dim, num_slots=getattr(cfg, "a2_crossmodal_slots", 32),
                rank=getattr(cfg, "a2_crossmodal_rank", 0))
        # PAU-DiT 语法平面：默认不实例化（零参数增量）；开时输出零门控起步。
        # 输入维度契约（2026-12-01 修）：
        #   intent 输入层按 cfg.vlm_dim=4096 建，参数量已进 ckpt，不能改形状；
        #   实际喂进来的是 NorthBridge 输出的 3072 维（vlm_cond.mean）。
        #   SyntaxCompiler.forward 内部把 3072 右补零到 4096 后再进 intent，
        #   后 1024 维恒 0 —— 这是保 ckpt 兼容的权宜，不是真的 4096 维 VLM 意图。
        #   旧实现没有这层适配，维度守卫直接返回全零 ffn_mod/tier_mod 且
        #   aux_loss=None，导致 --syntax-aux-weight 白设、PAU 参数零梯度，全程不报错。
        self.syntax_compiler = None
        self._syn_tier = None
        self._n_blocks = (cfg.enc_depth + cfg.bottleneck_depth + cfg.dec_depth
                          + int(bool(getattr(cfg, "temporal_block", False)))
                          + int(bool(getattr(cfg, "spatial_block", False))))
        # 2026-12-02 PAU 块序号对齐：SDS 的 gidx 在 stem 之后还要过一遍 12 个
        # 双链 core 块，再到 tail。旧 _n_blocks 只算 enc+bottleneck+dec(=16)，
        # 于是 core 块（gidx 8..19）拿到的 per-block 信号来自 tail 的槽位，
        # 且 gidx>=16 时 _ffn_mod_for 越界返回 None —— 一半控制信号错位。
        # 注意：不能直接改 _n_blocks，它同时被 VLMInjector 的块数用着
        # （改了会多建一组永远不会被消费的 per-token injector）。
        self._n_pau_blocks = self._n_blocks
        if getattr(cfg, "sds_enabled", False):
            self._n_pau_blocks += int(getattr(cfg, "sds_core_rounds", 0))
        if getattr(cfg, "pau_syntax_enabled", False):
            self.syntax_compiler = _SyntaxCompiler(
                cfg.dim, self._n_pau_blocks,
                n_tiers=int(getattr(cfg, "pau_tiers", 4)),
                rank=int(getattr(cfg, "pau_rank", 64)),
                # 保持 checkpoint 输入投影维度；SyntaxCompiler 内部适配 NorthBridge 输出。
                vlm_dim=cfg.vlm_dim if getattr(cfg, "use_vlm", False) else 0,
                gate_init=float(getattr(cfg, "pau_gate_init", 0.01) or 0.01))

        # SNR 分层条件编码：按噪声级 sigma∈[0,1] 把条件粒度调制到各块
        # （流匹配 t 天然是噪声水平，无需额外标注；输出 per-block 的门控标量）
        self.snr_cond = bool(cfg.snr_cond)
        if self.snr_cond:
            # 2026-11-23 修复：gidx 还包含 temporal_special / spatial_special 两个槽位，
            # 原输出只到 enc+bottleneck+dec，snr_cond=True 时最后两次 _block_cond 会越界。
            _n_special = int(bool(getattr(cfg, "temporal_block", False))) + \
                         int(bool(getattr(cfg, "spatial_block", False)))
            # 2026-12-02 对齐 PAU 的 _n_pau_blocks：SDS 下 gidx 会走到
            # stem8+core12+tail8=28，旧口径只按 enc/dec(=16) 构造，tail 段
            # _block_cond 取 gidx>=16 时 slice 为空 → e(6段) * g(0) 崩溃。
            _n_snr_slots = self._n_pau_blocks + _n_special
            self.snr_mlp = nn.Sequential(
                nn.Linear(1, cfg.dim // 4), nn.SiLU(),
                nn.Linear(cfg.dim // 4, _n_snr_slots),
            )
        # 参考帧残差对齐旁路：ref latent 与当前 latent 的特征做轻量 cross-correlation，
        # 输出偏移调制送 AdaLN。ref=None 时整条路恒等（不进计算图），不阻断无参考训练。
        self.ref_align = bool(cfg.ref_align)
        if self.ref_align:
            # 2026-12-08：ref_proj(9.4M) 已被 ref_align_encoder 取代，
            # 当前配置走编码器分支，旧旁路恒不执行。默认不构造；
            # --restore-dead-modules 恢复（无新编码器的 tiny/旧配置）。
            self.ref_proj = (nn.Linear(cfg.dim, cfg.dim)
                             if bool(getattr(cfg, "legacy_dead_modules", False))
                             else None)
            self.ref_gate = nn.Parameter(torch.zeros(1))   # 零初始化：初始恒等
            self.ref_norm = RMSNorm(cfg.dim)

        # encoder / decoder blocks
        self.enc_blocks = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        self.skips = nn.ModuleList()

        def pick_mode(i):
            return "gsa" if cfg.attn_strategy == "gsa" else cfg.attn_pattern[i % len(cfg.attn_pattern)]

        for i in range(cfg.enc_depth):
            mode = pick_mode(i)
            self.enc_blocks.append(UViTBlock(cfg.dim, cfg.num_heads, mode,
                                             cfg.ffn_ratio, cfg.causal_temporal,
                                             attn_backend=cfg.attn_backend,
                                             dual_act=cfg.dual_act,
                                             dual_branch_adaln=cfg.dual_branch_adaln,
                                             adaln_rank=getattr(cfg, "adaln_rank", 0),
                                             attn_core=cfg.attn_core,
                                             hybrid_layers=cfg.hybrid_layers,
                                             hybrid_chunk=cfg.hybrid_chunk,
                                             hybrid_fmap=cfg.hybrid_fmap,
                                             ffn_type=self._ffn_type_encdec,
                                             ffn_layer_idx=i,
                                             ffn_total_layers=cfg.enc_depth + cfg.bottleneck_depth + cfg.dec_depth))

        self.bottleneck = nn.ModuleList()
        for i in range(cfg.bottleneck_depth):
            self.bottleneck.append(UViTBlock(cfg.dim, cfg.num_heads, "joint",
                                             cfg.ffn_ratio, cfg.causal_temporal,
                                             attn_backend=cfg.attn_backend,
                                             dual_act=cfg.dual_act,
                                             dual_branch_adaln=cfg.dual_branch_adaln,
                                             adaln_rank=getattr(cfg, "adaln_rank", 0),
                                             attn_core=cfg.attn_core,
                                             hybrid_layers=cfg.hybrid_layers,
                                             hybrid_chunk=cfg.hybrid_chunk,
                                             hybrid_fmap=cfg.hybrid_fmap,
                                             ffn_type=self._ffn_type_encdec,
                                             ffn_layer_idx=cfg.enc_depth + i,
                                             ffn_total_layers=cfg.enc_depth + cfg.bottleneck_depth + cfg.dec_depth))

        # 2026-11-27 v3：bottleneck 文本 cross-attn / 全局池化 MLP。
        # 只挂 bottleneck，enc/dec、FreqFormer、full_head、band head 不动。
        self.text_cross_modules = None
        if getattr(cfg, "text_cross_attn", False):
            from text_cross_attn import TextCrossAttention, BottleneckGlobalMLP
            self.text_cross_modules = []
            for _blk in self.bottleneck:
                _tc = TextCrossAttention(
                    dim=cfg.dim, num_heads=cfg.num_heads,
                    text_dim=int(getattr(cfg, "text_cross_text_dim", 3072)),
                    rank=int(getattr(cfg, "text_cross_rank", 0)),
                    base_gate=float(getattr(cfg, "text_cross_base_gate", 0.1)),
                    text_scale_alpha=float(getattr(cfg, "text_cross_scale_alpha", 0.0)),
                    freeze_kv=bool(getattr(cfg, "text_cross_freeze_kv", True)),
                    gate_floor=float(getattr(cfg, "text_cross_gate_floor", 0.0)),
                    zero_init_o=bool(getattr(cfg, "text_cross_zero_init_o", False)),
                )
                _blk.text_cross = _tc
                self.text_cross_modules.append(_tc)
            _wan_dir = str(getattr(cfg, "text_cross_init_wan", "") or "")
            _skip_tc_init = os.environ.get(
                "SAKIKO_SKIP_TEXT_CROSS_INIT", "").strip().lower() in (
                    "1", "true", "yes")
            if _wan_dir and not _skip_tc_init:
                from text_cross_attn import init_text_cross_from_wan
                _reports = init_text_cross_from_wan(
                    self, _wan_dir,
                    src_blocks=tuple(getattr(cfg, "text_cross_src_blocks",
                                              (12, 13, 14, 15, 16, 17)))
                )
                print(f"[text-cross] init from Wan2.2 attn2: {_reports}", flush=True)
            else:
                if _skip_tc_init:
                    print("[text-cross] skip official init; resume ckpt supplies "
                          "weights", flush=True)
                else:
                    print("[text-cross] enabled but no init checkpoint; random init",
                          flush=True)
            # encoder 连续区间也挂 text-cross；start 允许未来挂到中/后段。
            _enc_tc_n = int(getattr(cfg, "text_cross_encoder_layers", 0) or 0)
            if _enc_tc_n > 0:
                _enc_start = max(0, int(getattr(cfg, "text_cross_encoder_start", 0) or 0))
                _enc_end = min(len(self.enc_blocks), _enc_start + _enc_tc_n)
                _enc_n = _enc_end - _enc_start
                if _enc_n <= 0:
                    raise ValueError(
                        f"text_cross_encoder_start={_enc_start} out of range "
                        f"enc_depth={len(self.enc_blocks)}")
                _enc_rank = int(getattr(cfg, "text_cross_encoder_rank", 0) or 0)
                for _blk in self.enc_blocks[_enc_start:_enc_end]:
                    _tc = TextCrossAttention(
                        dim=cfg.dim, num_heads=cfg.num_heads,
                        text_dim=int(getattr(cfg, "text_cross_text_dim", 3072)),
                        rank=_enc_rank,
                        base_gate=float(getattr(cfg, "text_cross_base_gate", 0.1)),
                        text_scale_alpha=float(getattr(cfg, "text_cross_scale_alpha", 0.0)),
                        freeze_kv=bool(getattr(cfg, "text_cross_freeze_kv", True)),
                        gate_floor=float(getattr(cfg, "text_cross_gate_floor", 0.0)),
                        zero_init_o=bool(getattr(cfg, "text_cross_zero_init_o", False)),
                    )
                    _blk.text_cross = _tc
                    self.text_cross_modules.append(_tc)
                _enc_params = sum(p.numel() for _m in
                                  self.enc_blocks[_enc_start:_enc_end]
                                  for p in _m.text_cross.parameters())
                print(f"[text-cross-enc] ENABLED on enc_blocks "
                      f"{_enc_start}..{_enc_end - 1} ({_enc_n} 层) "
                      f"rank={_enc_rank} text_dim={int(getattr(cfg, 'text_cross_text_dim', 3072))} "
                      f"base_gate={float(getattr(cfg, 'text_cross_base_gate', 0.1))} "
                      f"gate_floor={float(getattr(cfg, 'text_cross_gate_floor', 0.0))} "
                      f"zero_init_o={bool(getattr(cfg, 'text_cross_zero_init_o', False))} "
                      f"freeze_kv={bool(getattr(cfg, 'text_cross_freeze_kv', True))} "
                      f"params={_enc_params / 1e6:.1f}M", flush=True)
                if _wan_dir and not _skip_tc_init:
                    _enc_indices = tuple(range(_enc_start, _enc_end))
                    _reports = init_text_cross_from_wan(
                        self, _wan_dir,
                        src_blocks=_enc_indices,
                        dst_attr="enc_blocks",
                        dst_indices=_enc_indices)
                    print(f"[text-cross-enc] encoder blocks {_enc_start}..{_enc_end-1} "
                          f"init from Wan2.2 attn2 {list(_enc_indices)}: {_reports}",
                          flush=True)
                elif _skip_tc_init:
                    print("[text-cross-enc] skip official init; resume ckpt "
                          "supplies weights", flush=True)
        # 2026-12-08 结构化字段槽：与 text_cross 同源开关（槽是拼进它的 K/V 序列的）。
        # 只要 text_cross 在用、且字段缓存给了数据，就必须构造，否则字段信息无处可去。
        self.structured_field_slots = None
        if (bool(getattr(cfg, "structured_field_cond", True))
                and bool(getattr(cfg, "text_cross_attn", False))):
            from text_cross_attn import StructuredFieldSlots
            self.structured_field_slots = StructuredFieldSlots(
                text_dim=int(getattr(cfg, "structured_field_dim", 3072)),
                n_fields=int(getattr(cfg, "structured_field_count", 5)),
                type_init=float(getattr(cfg, "structured_field_type_init", 0.0)))
            print(f"[struct-field] 独立字段槽 enabled: "
                  f"n={int(getattr(cfg, 'structured_field_count', 5))} "
                  f"dim={int(getattr(cfg, 'structured_field_dim', 3072))} "
                  f"type_init={float(getattr(cfg, 'structured_field_type_init', 0.0))} "
                  f"→ 拼在 text_cross K/V 序列前面", flush=True)
        if getattr(cfg, "bottleneck_global_mlp", False):
            from text_cross_attn import BottleneckGlobalMLP
            for _blk in self.bottleneck:
                _blk.bottleneck_global_mlp = BottleneckGlobalMLP(
                    cfg.dim, rank=int(getattr(cfg, "bottleneck_global_rank", 128)))
            print(f"[bottleneck-mlp] enabled on {len(self.bottleneck)} bottleneck blocks "
                  "(zero-init identity)", flush=True)
        # 4-tier context/register tokens：在 bottleneck 做 read/write，不插序列。
        self.context_tokens = None
        if getattr(cfg, "context_tokens", False):
            from text_cross_attn import TierContextTokens
            self.context_tokens = TierContextTokens(
                cfg.dim, n_tiers=int(getattr(cfg, "pau_tiers", 4)),
                rank=int(getattr(cfg, "context_token_rank", 128)),
                heads=int(getattr(cfg, "context_token_heads", 8)))
            print("[context-tokens] 4 pyramid tiers on bottleneck "
                  "(read/write, no sequence insertion)", flush=True)
        self._ctx_tiers = None

        for i in range(cfg.dec_depth):
            mode = pick_mode(cfg.dec_depth - 1 - i)
            self.dec_blocks.append(UViTBlock(cfg.dim, cfg.num_heads, mode,
                                             cfg.ffn_ratio, cfg.causal_temporal,
                                             attn_backend=cfg.attn_backend,
                                             dual_act=cfg.dual_act,
                                             dual_branch_adaln=cfg.dual_branch_adaln,
                                             adaln_rank=getattr(cfg, "adaln_rank", 0),
                                             attn_core=cfg.attn_core,
                                             hybrid_layers=cfg.hybrid_layers,
                                             hybrid_chunk=cfg.hybrid_chunk,
                                             hybrid_fmap=cfg.hybrid_fmap,
                                             ffn_type=self._ffn_type_encdec,
                                             ffn_layer_idx=cfg.enc_depth + cfg.bottleneck_depth + i,
                                             ffn_total_layers=cfg.enc_depth + cfg.bottleneck_depth + cfg.dec_depth))
            # 2026-11-30 审计 P1：SDS 分支不走 skip_feats/unmerges，构造 GatedSkip
            # 只会得到零梯度死参数（8×9.44M=75.52M）。SDS 时跳过构造。
            if not bool(getattr(cfg, "sds_enabled", False)):
                self.skips.append(GatedSkip(cfg.dim, cfg.skip_alpha_init, cfg.skip_spectral))

        # 2026-12-04 BSA：只在深层 decoder 打开稀疏注意力。
        # SARA 路由在浅层 tap 上计算，避免稀疏化剪掉待监督 token-pair。
        #
        # 2026-12-05 关键修正：decoder 是 Spatial / Temporal **交替**的。
        # 实测 dec_blocks[-4:] 是 [Temporal, Spatial, Temporal, Spatial]，
        # Temporal 的序列长度只有 T=4（q 形状 [B*H*W, H, T, D]），
        # 在上面做 top-k 稀疏不但没有计算量可省（4 个 token 保留 60% = 2.4 个），
        # 还会让 bsa_attention 的 pad/reshape 直接崩（N=4 < block_size=64）。
        # 只对 SpatialAttention（N=H*W=336）启用。
        _bsa_layers = int(os.environ.get("BSA_LATE_LAYERS", "4") or 0)
        if _bsa_layers > 0:
            _bsa_hit = []
            _bsa_skip = []
            for _i, _blk in enumerate(self.dec_blocks[-_bsa_layers:]):
                _outer = getattr(_blk, "attn", None)
                _self_att = getattr(_outer, "attn", None)
                if _self_att is None:
                    continue
                if type(_outer).__name__ == "SpatialAttention":
                    _self_att.bsa_enabled = True
                    _bsa_hit.append(len(self.dec_blocks) - _bsa_layers + _i)
                else:
                    _self_att.bsa_enabled = False
                    _bsa_skip.append(type(_outer).__name__)
            print(f"[bsa] 已启用 SpatialAttention 层 idx={_bsa_hit}"
                  f"（跳过 {len(_bsa_skip)} 个 Temporal/GSA：序列仅 T 长度，稀疏无意义）",
                  flush=True)

        # v3.1：text cross-attn 扩展到 decoder 连续区间（默认最深层）。
        # decoder 是镜像顺序：dec_blocks[0] 对应官方 block 29，故 src 也从 29 递减。
        _dec_tc_n = int(getattr(cfg, "text_cross_decoder_layers", 0) or 0)
        if _dec_tc_n > 0:
            if not bool(getattr(cfg, "text_cross_attn", False)):
                raise ValueError("text_cross_decoder_layers>0 requires text_cross_attn=True")
            _dec_start = max(0, int(getattr(cfg, "text_cross_decoder_start", 0) or 0))
            _dec_end = min(len(self.dec_blocks), _dec_start + _dec_tc_n)
            _dec_n = _dec_end - _dec_start
            if _dec_n <= 0:
                raise ValueError(
                    f"text_cross_decoder_start={_dec_start} out of range "
                    f"dec_depth={len(self.dec_blocks)}")
            from text_cross_attn import TextCrossAttention, init_text_cross_from_wan
            if self.text_cross_modules is None:
                self.text_cross_modules = []
            for _blk in self.dec_blocks[_dec_start:_dec_end]:
                _tc = TextCrossAttention(
                    dim=cfg.dim, num_heads=cfg.num_heads,
                    text_dim=int(getattr(cfg, "text_cross_text_dim", 3072)),
                    rank=int(getattr(cfg, "text_cross_rank", 0)),
                    base_gate=float(getattr(cfg, "text_cross_base_gate", 0.1)),
                    text_scale_alpha=float(getattr(cfg, "text_cross_scale_alpha", 0.0)),
                    freeze_kv=bool(getattr(cfg, "text_cross_freeze_kv", True)),
                    gate_floor=float(getattr(cfg, "text_cross_gate_floor", 0.0)),
                    zero_init_o=bool(getattr(cfg, "text_cross_zero_init_o", False)),
                )
                _blk.text_cross = _tc
                self.text_cross_modules.append(_tc)
            _wan_dir = str(getattr(cfg, "text_cross_init_wan", "") or "")
            if _wan_dir and not _skip_tc_init:
                _total_blocks = cfg.enc_depth + cfg.bottleneck_depth + cfg.dec_depth
                _dec_indices = tuple(range(_dec_start, _dec_end))
                _src = tuple(getattr(cfg, "text_cross_decoder_src_blocks", ()) or ())
                if not _src:
                    _src = tuple(_total_blocks - 1 - i for i in _dec_indices)
                _reports = init_text_cross_from_wan(
                    self, _wan_dir, src_blocks=_src, dst_attr="dec_blocks",
                    dst_indices=_dec_indices)
                print(f"[text-cross-dec] decoder blocks {_dec_start}..{_dec_end-1} "
                      f"init from Wan2.2 attn2 {list(_src)}: {_reports}", flush=True)
            else:
                if _skip_tc_init:
                    print(f"[text-cross-dec] decoder blocks {_dec_start}..{_dec_end-1} "
                          "skip official init; resume ckpt supplies weights",
                          flush=True)
                else:
                    print(f"[text-cross-dec] decoder blocks {_dec_start}..{_dec_end-1} "
                          f"random init", flush=True)

        # 轻量 AdaLN-Zero 全局文本注入：并行 residual，不替换 norm1/norm2。
        # v3.2：adaln_text_all=True 时 30 个主干 block 全挂低秩 AdaLN；
        # 旧 3 层全秩配置仍保留兼容，但新 run 用全层 rank128。
        self.adaln_text_modules = None
        _ada_all = bool(getattr(cfg, "adaln_text_all", False))
        _ada_rank = int(getattr(cfg, "adaln_text_rank", 0) or 0)
        _ada_layers = tuple(int(x) for x in
                            (getattr(cfg, "adaln_text_layers", ()) or ()))
        if _ada_all or _ada_layers:
            if not bool(getattr(cfg, "text_cross_attn", False)):
                raise ValueError("adaln_text_all/layers requires text_cross_attn=True")
            from text_cross_attn import AdaLNZeroText
            self.adaln_text_modules = []
            if _ada_all:
                _targets = (list(self.enc_blocks) + list(self.bottleneck)
                            + list(self.dec_blocks))
                _tag = "all-30"
            else:
                _targets = [self.dec_blocks[_i] for _i in sorted(set(_ada_layers))]
                _tag = f"decoder {list(_ada_layers)}"
            for _blk in _targets:
                _ta = AdaLNZeroText(
                    dim=cfg.dim,
                    text_dim=int(getattr(cfg, "text_cross_text_dim", 3072)),
                    gate_hidden=int(getattr(cfg, "adaln_text_gate_hidden", 256)),
                    rank=_ada_rank,
                )
                _blk.text_adaln = _ta
                self.adaln_text_modules.append(_ta)
            print(f"[adaln-text] {_tag} zero-init parallel injection "
                  f"rank={_ada_rank}", flush=True)

        # σ 连续滑动 adapter：30 个主干 block，共享主干、不做独立 expert。
        self.sigma_adapter_modules = None
        if getattr(cfg, "sigma_adapter", False):
            from text_cross_attn import SigmaSlidingAdapter
            self.sigma_adapter_modules = []
            for _blk in (list(self.enc_blocks) + list(self.bottleneck)
                         + list(self.dec_blocks)):
                _sa = SigmaSlidingAdapter(
                    cfg.dim, rank=int(getattr(cfg, "sigma_adapter_rank", 64)),
                    lo=float(getattr(cfg, "sigma_adapter_lo", 0.78)),
                    hi=float(getattr(cfg, "sigma_adapter_hi", 0.98)))
                _blk.sigma_adapter = _sa
                self.sigma_adapter_modules.append(_sa)
            _sa_params = sum(p.numel() for _m in self.sigma_adapter_modules
                            for p in _m.parameters())
            print(f"[sigma-adapter] {len(self.sigma_adapter_modules)} blocks "
                  f"rank={int(getattr(cfg, 'sigma_adapter_rank', 64))} "
                  f"params={_sa_params/1e6:.2f}M", flush=True)

        # AST skip 保护：文本条件关键块不能被硬跳过，否则高σ文本路径直接死。
        # 真实 gidx：enc 0..11 / temporal_special 12 / bottleneck 13..18 /
        # decoder 19..30 / spatial_special 31。必须把 temporal 槽算进去。
        self._protected_blocks = set()
        _enc_n, _bn_n, _dec_n = (len(self.enc_blocks), len(self.bottleneck),
                                 len(self.dec_blocks))
        _ts = int(bool(getattr(cfg, "temporal_block", False)))
        _enc_tc_n = int(getattr(cfg, "text_cross_encoder_layers", 0) or 0)
        if _enc_tc_n > 0:
            _p_enc_start = max(0, int(getattr(cfg, "text_cross_encoder_start", 0) or 0))
            _p_enc_end = min(_enc_n, _p_enc_start + _enc_tc_n)
            self._protected_blocks.update(range(_p_enc_start, _p_enc_end))
        if bool(getattr(cfg, "text_cross_attn", False)):
            self._protected_blocks.update(
                range(_enc_n + _ts, _enc_n + _ts + _bn_n))
        _dec_tc_n = int(getattr(cfg, "text_cross_decoder_layers", 0) or 0)
        if _dec_tc_n > 0:
            _p_dec_start = max(0, int(getattr(cfg, "text_cross_decoder_start", 0) or 0))
            _p_dec_end = min(_dec_n, _p_dec_start + _dec_tc_n)
            _dec_gidx_start = _enc_n + _ts + _bn_n + _p_dec_start
            self._protected_blocks.update(
                range(_dec_gidx_start, _dec_gidx_start + (_p_dec_end - _p_dec_start)))
        if self._protected_blocks:
            print(f"[ast-skip] protected blocks {sorted(self._protected_blocks)} "
                  f"(text-cross mounted blocks + full bottleneck)", flush=True)

        # REPA: encoder block tap -> projector to DINOv2 dim; target is computed
        # outside the model (training script) so no ViT lives in the graph.
        self._last_repa_feature = None
        # 多 σ 一致性用的 encoder 末端 token 特征；只存引用，不复制张量。
        self._last_enc_feature = None
        # 2026-12-07 CLSC-lite 专用的浅层 tap：必须早于 REPA tap 与 enc 末端，
        # 否则师生特征相同，关系矩阵相减恒 0（实测 REPA tap=stem 最后一层时即如此）。
        self._last_clsc_feature = None
        self._clsc_tap_layer = max(0, int(getattr(cfg, "repa_layer", 4)) // 2)
        self.repa_proj = None
        _repa_dim = int(getattr(cfg, "repa_dim", 0) or 0)
        # 2026-12-08：repa_proj 是 iSARA 取代后的历史死权重（isara_mode=isara 时
        # 老 REPA loss 分支不执行，权重长期零更新，白占 1.18M 参数）。默认不构造；
        # --legacy-repa-proj 恢复（复现老 REPA 分支用）。_last_repa_feature tap
        # 仍保留（见下方 tap 赋值），iSARA 的 _compute_isara_loss 依赖它。
        if _repa_dim > 0 and bool(getattr(cfg, "legacy_repa_proj", False)):
            self.repa_proj = nn.Linear(cfg.dim, _repa_dim, bias=True)
            print(f"[repa] legacy repa_proj 已构造 tap=enc block "
                  f"{int(getattr(cfg, 'repa_layer', 8))} proj dim={_repa_dim}", flush=True)
        elif _repa_dim > 0:
            print(f"[repa] repa_proj 未构造（iSARA 用 isara_proj，省 1.18M 参数；"
                  f"--legacy-repa-proj 可恢复）tap=enc block "
                  f"{int(getattr(cfg, 'repa_layer', 8))}", flush=True)
        print(f"[clsc] tap=enc block {self._clsc_tap_layer} "
              f"(student=enc末端, 默认开)", flush=True)

        # 2026-12-04 iSARA：iREPA + SARA-lite 独立模块。
        # 旧 repa_proj(Linear) 原样保留，仅停用其 loss；新模块用新名字，
        # 这样 step260 ckpt 仍可直接续训，不会因 state_dict shape 不匹配失败。
        # 官方 iREPA：Conv2d 投影在学生侧，空间 z-score 作用在教师 DINOv2 特征。
        self.isara_proj = None
        self.sara_text_align = None
        if _repa_dim > 0:
            self.isara_proj = nn.Conv2d(cfg.dim, _repa_dim,
                                        kernel_size=3, stride=1, padding=1)
            _cdim = int(getattr(cfg, "cond_dim", cfg.dim) or cfg.dim)
            self.sara_text_align = nn.Linear(_cdim, _repa_dim, bias=False)
            print(f"[isara] conv proj {cfg.dim}->{_repa_dim} k=3, "
                  f"text align {_cdim}->{_repa_dim}", flush=True)

        # 0 参数 coarse x0 头：显式结构，预算按 0 trainable 入账。
        self.coarse_x0_head = None
        if getattr(cfg, "coarse_x0_head", False):
            from text_cross_attn import CoarseX0Head
            self.coarse_x0_head = CoarseX0Head()
            print("[coarse-x0] 2×2 avg-pool head, 0 trainable params", flush=True)

        # v3 fine-grained checkpointing: by default every block follows the
        # global switch.  Explicitly disable re-checkpoint for bottleneck / the
        # last N decoder blocks (they are low-resolution and cheap to keep).
        if getattr(cfg, "ckpt_skip_bottleneck", False):
            for _blk in self.bottleneck:
                _blk._ckpt_allowed = False
        _dec_off = int(getattr(cfg, "ckpt_last_dec_off", 0) or 0)
        if _dec_off > 0:
            for _blk in self.dec_blocks[-_dec_off:]:
                _blk._ckpt_allowed = False

        # 固定局部注意力先验：只开最后 N 个 decoder block（默认 3）。
        # 从环境变量读取便于同一 ckpt 零训练扫强度；不新增参数、不改 state_dict。
        s_bias = float(_os.environ.get("SAKIKO_ATTN_LOCAL_BIAS",
                                       getattr(cfg, "attn_local_bias", 0.0)) or 0.0)
        if s_bias > 0:
            last_n = int(getattr(cfg, "attn_local_last_n", 3))
            for blk in self.dec_blocks[-last_n:]:
                for m in blk.modules():
                    if hasattr(m, "local_bias_strength"):
                        m.local_bias_strength = s_bias

        # v3 optional spatial window: only spatial heads; anchors remain global.
        _win = int(getattr(cfg, "attn_spatial_window", 0) or 0)
        if _win > 0:
            for _blk in list(self.enc_blocks) + list(self.dec_blocks):
                if getattr(_blk, "attn_mode", None) == "spatial":
                    if hasattr(_blk.attn, "attn"):
                        _blk.attn.attn.local_window = _win
                elif getattr(_blk, "attn_mode", None) == "gsa":
                    if hasattr(_blk.attn.spatial, "attn"):
                        _blk.attn.spatial.attn.local_window = _win
            print(f"[attn-window] spatial local window={_win}, anchors global",
                  flush=True)

        # 金字塔 merge/unmerge（V2，可选）。UAAP 开启时走统一尺度机制，
        # 不再构建旧金字塔（避免两套降采样并存）。
        if cfg.pyramid and not getattr(cfg, "uaap_enabled", False):
            self.merges = nn.ModuleList([
                PatchMerge3D(cfg.dim, cfg.pyramid_s, cfg.pyramid_t)
                for _ in range(cfg.enc_depth)
            ])
            self.unmerges = nn.ModuleList([
                PatchUnmerge3D(cfg.dim, cfg.pyramid_s, cfg.pyramid_t)
                for _ in range(cfg.dec_depth)
            ])
        else:
            self.merges = None
            self.unmerges = None

        # ffn_only 粒度：block 全部创建完后，把 FFN 子层包成可 checkpoint 单元。
        # 仅 ckpt_scope=="ffn_only" 生效；block 模式保持原样不动。
        if self.ckpt_scope == "ffn_only":
            for _blk in list(self.enc_blocks) + list(self.bottleneck) + list(self.dec_blocks):
                _blk.ffn = _FFNCheckpoint(_blk.ffn)
                _blk.ffn.enabled = self.grad_checkpointing

        # 2026-12-09 统一显存策略层：构造即打印启用状态（训练路径不走
        # enable_gradient_checkpointing()，必须在此处可见，杜绝静默不启用）。
        if _get_act_policy is not None:
            try:
                print(_get_act_policy().summary(), flush=True)
            except Exception as _ape:
                print(f"[activation-policy][warn] 摘要失败 {_ape}", flush=True)

        # 2026-12-10 可逆主干：构造期打印真实启用状态（杜绝静默不启用）。
        try:
            _rev_on = bool(_main_reversible_enabled() and _ReversibleResidual is not None)
            _n_rev = sum(1 for _m in self.modules()
                         if type(_m).__name__ == "ReversibleResidual")
            print(f"[main-reversible] enabled={_rev_on} blocks={_n_rev} "
                  f"mode={_rev_mode()} custom_bwd={bool(_custom_bwd_enabled())} "
                  f"rollback=PYRAGATE_MAIN_REVERSIBLE=0", flush=True)
        except Exception as _re:
            print(f"[main-reversible][warn] 状态摘要失败 {_re}", flush=True)

        # VLM 多尺度分层注入（北大桥 4096->3072 + 全局/cross-attn 双路径）
        self.vlm_injector = None
        if cfg.use_vlm:
            from vlm_bridge import VLMInjector
            # W1 修复：必须含 temporal_special / spatial_special 两个槽位，
            # 否则 forward 里 gidx 给专项块 +1 后 inject_high 分阶段索引整体后移。
            total_blocks = self._n_blocks
            self.vlm_injector = VLMInjector(
                dim=cfg.dim, num_heads=cfg.num_heads, n_blocks=total_blocks,
                vlm_dim=cfg.vlm_dim, stage_ratio=cfg.vlm_stage_ratio,
                low_rank=getattr(cfg, "vlm_low_rank", 0),
                bridge_rank=getattr(cfg, "vlm_bridge_rank", 0),
                legacy_dead_modules=bool(getattr(cfg, "legacy_dead_modules", False)),
            )

        # V2-27 全局条件空间 MoE：全模型仅一套、吃 cond [B,dim]、Top1、α 门控注入
        # blocks [inject_start, inject_end]。阶段1 use_moe=False（不实例化、0 参数）；
        # 阶段2 启用后 ≈1B，且 α=0 起步可严格回退到无专家主干。
        self.use_moe = bool(cfg.use_moe)
        self.global_moe = None
        if self.use_moe:
            n_blocks = cfg.enc_depth + cfg.bottleneck_depth + cfg.dec_depth
            inj_end = min(cfg.moe_inject_end, n_blocks - 1)
            self.global_moe = GlobalConditionalMoE(
                dim=cfg.dim, num_experts=cfg.moe_num_experts,
                hidden_mult=cfg.moe_hidden_mult, n_layers=cfg.moe_n_layers,
                inject_start=cfg.moe_inject_start, inject_end=inj_end,
            )

        # V2-29 专项注意力 Block（零输出门控起步，初始恒等）
        _share = bool(getattr(cfg, "share_special_ffn", False))
        self.temporal_special = None
        if getattr(cfg, "temporal_block", False):
            self.temporal_special = SpecializedBlock(
                cfg.dim, cfg.num_heads, "temporal",
                attn_backend=cfg.attn_backend, causal_temporal=cfg.causal_temporal,
                attn_core=cfg.attn_core, hybrid_chunk=cfg.hybrid_chunk,
                hybrid_fmap=cfg.hybrid_fmap,
                shared_ffn=(self.enc_blocks[-1].ffn if _share else None))
        self.spatial_special = None
        if getattr(cfg, "spatial_block", False):
            self.spatial_special = SpecializedBlock(
                cfg.dim, cfg.num_heads, "spatial",
                attn_backend=cfg.attn_backend,
                attn_core=cfg.attn_core, hybrid_chunk=cfg.hybrid_chunk,
                hybrid_fmap=cfg.hybrid_fmap,
                shared_ffn=(self.dec_blocks[-1].ffn if _share else None))

        # 2026-11-30 HELIOS-X 双螺旋：Structure 旁路（默认关，零影响）。
        # encoder 末端 fine token -> 1 次 PatchMerge 到 middle(7x12) -> 轻量 Structure 块
        # -> 输出 (ck,cv) 经 bottleneck 的 cross_kv 注入 Rendering 主链。
        # 实测：双链并行仅 +11.7% time / +17.1% peak（artifacts/helios_token_alloc_bench.json）。
        self.helios_struct = None
        if getattr(cfg, "helios_dual", False):
            _hg, _hw = tuple(getattr(cfg, "helios_struct_grid", (7, 12)))
            self.helios_merge = PatchMerge3D(cfg.dim, s=2, t=1)
            self.helios_struct_grid = _hg, _hw
            _sblocks = []
            for _ in range(int(getattr(cfg, "helios_struct_depth", 2))):
                _sblocks.append(JointAttention(cfg.dim, cfg.num_heads, qk_norm=True,
                                               attn_backend=cfg.attn_backend,
                                               attn_core=cfg.attn_core,
                                               hybrid_chunk=cfg.hybrid_chunk,
                                               hybrid_fmap=cfg.hybrid_fmap))
            self.helios_struct = nn.ModuleList(_sblocks)
            self.helios_struct_norm = nn.LayerNorm(cfg.dim)
            self.helios_ck = nn.Linear(cfg.dim, cfg.dim, bias=False)
            self.helios_cv = nn.Linear(cfg.dim, cfg.dim, bias=False)
            self.helios_gate = nn.Parameter(torch.tensor(0.3))  # 默认启用
            print(f"[helios-dual] structure strand: fine->merge->({_hg}x{_hw}) "
                  f"depth={getattr(cfg, 'helios_struct_depth', 2)} gate=0.3", flush=True)

        # 2026-11-30 HELIOS-X 完整双螺旋（字面意义）：两条等地位链全程并行。
        # 与上面的"旁路版"互斥：helios_full=True 时走完整双链 forward，替代原主干。
        self.helios_full = bool(getattr(cfg, "helios_full", False))
        self.helios_full_blocks = None
        if self.helios_full:
            if _HeliosFullBlock is None:
                raise RuntimeError("helios_full=True 但 helios_full.py 导入失败")
            self.helios_merge_full = PatchMerge3D(cfg.dim, s=2, t=1)  # fine->coarse
            self.helios_unmerge_full = PatchUnmerge3D(cfg.dim, s=2, t=1)  # coarse->fine
            self.helios_full_grid = tuple(getattr(cfg, "helios_full_grid", None)
                                          or getattr(cfg, "helios_struct_grid", (7, 12)))
            self.helios_C = _CrossStrandInterface(cfg.dim,
                                                  k_slots=int(getattr(cfg, "helios_full_c_slots", 8)),
                                                  num_heads=cfg.num_heads)
            _rounds = int(getattr(cfg, "helios_full_rounds", 12))
            _every = max(1, int(getattr(cfg, "helios_full_coupling_every", 3)))
            _blocks = []
            for _k in range(_rounds):
                s_attn = JointAttention(cfg.dim, cfg.num_heads, qk_norm=True,
                                        attn_backend=cfg.attn_backend,
                                        attn_core=cfg.attn_core,
                                        hybrid_chunk=cfg.hybrid_chunk,
                                        hybrid_fmap=cfg.hybrid_fmap)
                r_attn = SpatialAttention(cfg.dim, cfg.num_heads, qk_norm=True,
                                          attn_backend=cfg.attn_backend,
                                          attn_core=cfg.attn_core,
                                          hybrid_chunk=cfg.hybrid_chunk,
                                          hybrid_fmap=cfg.hybrid_fmap)
                hidden = int(cfg.dim * cfg.ffn_ratio * 2 / 3)
                if getattr(cfg, "ffn_type", "swiglu") == "sxpl" and _DPLCore is not None:
                    r_ffn = _SXPLFFN(cfg.dim, hidden_dim=hidden,
                                     groups=int(os.environ.get("PYRAGATE_SXPL_FFN_GROUPS", "8")),
                                     rank=int(os.environ.get("PYRAGATE_SXPL_FFN_RANK", "256")))
                elif getattr(cfg, "ffn_type", "swiglu") in ("hg", "st", "hg_a") and _HGConvGLU is not None:
                    r_ffn = _HGConvGLU(cfg.dim, hidden_dim=hidden, spatial=True,
                                       temporal=(cfg.ffn_type == "st"), dual_act=cfg.dual_act)
                else:
                    r_ffn = SwiGLU(cfg.dim, hidden_dim=hidden, dual_act=cfg.dual_act)
                _blocks.append(_HeliosFullBlock(cfg.dim, s_attn, r_attn, r_ffn,
                                                cfg.num_heads, coupled=((_k + 1) % _every == 0)))
            self.helios_full_blocks = nn.ModuleList(_blocks)
            self.helios_full_rounds = _rounds
            # Unified x0：两链共同约束（结构 coarse 上采样 + 渲染 fine 融合）
            self.helios_x0 = _UnifiedX0Head(cfg.dim, cfg.out_channels)
            # unified x0 (latent 48ch) 投影回 token 空间(dim) 作为残差注入主干
            self.helios_res_proj = nn.Linear(cfg.out_channels, cfg.dim, bias=False)
            nn.init.zeros_(self.helios_res_proj.weight)  # 零起步：残差从0渐入，不破坏 head
            print(f"[helios-full] rounds={_rounds} coupling_every={_every} "
                  f"C_slots={getattr(cfg, 'helios_full_c_slots', 8)} "
                  f"strand_grid={self.helios_full_grid}", flush=True)

        # 2026-11-30 HELIOS-X SDS（Single-Dual-Single）：共享前段 enc(8) ->
        # 非对称窄双链核心(12) -> 共享后段 dec(8)。enc/dec/bottleneck 深度已在
        # sds() 工厂设为 8/0/8；这里构造双链核心 + merge/unify。
        self.sds = bool(getattr(cfg, "sds_enabled", False))
        self.sds_core = None
        self.sdsx_cfg = None
        self.uscc = None
        if self.sds:
            if _SDSCoreBlock is None or _SDSMerge is None or _SDSUnify is None:
                raise RuntimeError("sds=True 但 helios_sds.py 导入失败")
            # 2026-12-06 SDS-X / USCC：默认开启；关闭时打印明确回滚状态，
            # 不允许"建了模块但不接线"或"配置缺失静默跳过"。
            from sdsx import SDSXConfig
            self.sdsx_cfg = SDSXConfig.from_cfg(cfg)
            if self.sdsx_cfg.enabled:
                print(f"[sdsx] ENABLED scf: packets={self.sdsx_cfg.packet_slots}"
                      f"x{len(self.sdsx_cfg.packet_types)} rank={self.sdsx_cfg.packet_rank}"
                      f" budget=[{self.sdsx_cfg.min_budget},{self.sdsx_cfg.max_budget}]"
                      f" cache={self.sdsx_cfg.cache_enabled}"
                      f" dual_pred={self.sdsx_cfg.dual_prediction}", flush=True)
                if self.sdsx_cfg.uscc_enabled:
                    from sdsx.control import UnifiedSceneControlCompiler
                    self.uscc = UnifiedSceneControlCompiler(self.sdsx_cfg)
                    _utr = self.uscc.trainable_param_count()
                    _utot = sum(p.numel() for p in self.uscc.parameters())
                    print("[uscc] ENABLED: AST/Grammar/World/Causal -> ControlPlan"
                          f" | params={_utot} trainable={_utr}"
                          f" (trainable=False 时控制平面仅推理期生效，"
                          f"训练期无 AST 输入走 neutral)", flush=True)
                else:
                    print("[uscc] DISABLED by uscc_enabled=False (neutral plan)",
                          flush=True)
            else:
                print("[sdsx] DISABLED -> legacy LowRankCrossComm / SDSUnify "
                      "(rollback path)", flush=True)
                if self.sdsx_cfg.uscc_enabled:
                    # USCC 的 ControlPlan 只能由 SCF 消费；SCF 不在时控制平面
                    # 无处施加，所以这里不构造。显式说明，避免日志里"看不到
                    # uscc 那行"被误读成静默跳过。
                    print("[uscc] SKIPPED: --no-sdsx 回滚路径无 SCF 消费控制计划"
                          "（uscc_enabled=True 但无处施加）", flush=True)
            _scf_cfg = (self.sdsx_cfg.to_dict()
                        if self.sdsx_cfg.enabled else None)
            self.sds_s_dim = int(cfg.dim * float(getattr(cfg, "sds_s_ratio", 0.5)))
            self.sds_r_dim = int(cfg.dim * float(getattr(cfg, "sds_r_ratio", 0.75)))
            self.sds_s_dim = max(64, (self.sds_s_dim // 64) * 64)
            self.sds_r_dim = max(64, (self.sds_r_dim // 64) * 64)
            # 2026-12-01 阶段2 P2 修复：ratio 极小时两链都会被 max(64,...) 钳到
            # 64，非对称语义丢失。当前 0.5/0.75 不触发，但保底保持宽链更宽。
            # 只在两者被钳成相同且目标 ratio 不同时，按目标相对大小错开一格。
            if self.sds_s_dim == self.sds_r_dim and \
                    float(getattr(cfg, "sds_s_ratio", 0.5)) != \
                    float(getattr(cfg, "sds_r_ratio", 0.75)):
                if float(getattr(cfg, "sds_r_ratio", 0.75)) > \
                        float(getattr(cfg, "sds_s_ratio", 0.5)):
                    self.sds_r_dim = min(int(cfg.dim), self.sds_r_dim + 64)
                else:
                    self.sds_s_dim = min(int(cfg.dim), self.sds_s_dim + 64)
            self.sds_comm_rank = int(getattr(cfg, "sds_comm_rank", 256))
            self.sds_s_grid = (max(1, cfg.helios_full_grid[0] if getattr(cfg, "helios_full_grid", None)
                                   else 7), max(1, cfg.helios_full_grid[1] if getattr(cfg, "helios_full_grid", None)
                                                else 12))
            # S 链 coarse：把 fine token 空间降 2x 到 7x12（PatchMerge3D）
            self.sds_coarse_merge = PatchMerge3D(cfg.dim, s=2, t=1)
            self.sds_merge = _SDSMerge(cfg.dim, self.sds_s_dim, self.sds_r_dim)
            _sds_blocks = []
            for _k in range(int(getattr(cfg, "sds_core_rounds", 12))):
                _s_attn = JointAttention(self.sds_s_dim, max(4, cfg.num_heads // 2),
                                         qk_norm=True, attn_backend=cfg.attn_backend,
                                         attn_core=cfg.attn_core,
                                         hybrid_chunk=cfg.hybrid_chunk,
                                         hybrid_fmap=cfg.hybrid_fmap)
                _r_attn = SpatialAttention(self.sds_r_dim, cfg.num_heads,
                                           qk_norm=True, attn_backend=cfg.attn_backend,
                                           attn_core=cfg.attn_core,
                                           hybrid_chunk=cfg.hybrid_chunk,
                                           hybrid_fmap=cfg.hybrid_fmap)
                _sh = int(self.sds_s_dim * cfg.ffn_ratio * 2 / 3)
                _rh = int(self.sds_r_dim * cfg.ffn_ratio * 2 / 3)
                if getattr(cfg, "ffn_type", "swiglu") == "sxpl" and _DPLCore is not None:
                    # 2026-12-09：SXPL 低秩 FFN 替换 SDS 双链核心 FFN（默认开）。
                    # step0 恒等 -> 旧 HG/HGM FFN 权重可安全丢弃。
                    _sxr = int(os.environ.get("PYRAGATE_SXPL_FFN_RANK", "256"))
                    _sxg = int(os.environ.get("PYRAGATE_SXPL_FFN_GROUPS", "8"))
                    _s_ffn = _SXPLFFN(self.sds_s_dim, hidden_dim=_sh,
                                      groups=_sxg, rank=_sxr)
                    _r_ffn = _SXPLFFN(self.sds_r_dim, hidden_dim=_rh,
                                      groups=_sxg, rank=_sxr)
                elif _HGConvGLU is not None:
                    # 2026-12-02 HOM-3：FFN 结构映射替换热启动。
                    # build_hgm_fused 在构造时解析当前 hg_convglu.HGConvGLU
                    # （可能是被 wired 替换后的 HGConvGLUWithCausalCond），
                    # 子类沿用基类全部字段名/形状 -> 旧 ckpt 逐键原样落位；
                    # 新增 mix.* 零初始化（mix.out.weight=0）-> step0 逐 bit 不变。
                    _hrep = bool(getattr(cfg, "hgm_replace_ffn", False)) \
                        and _build_hgm_fused is not None
                    _hscope = str(getattr(cfg, "hgm_replace_scope", "rendering")).lower()
                    _mixr = float(getattr(cfg, "hgm_mix_rank_ratio", 0.0625))
                    if _hrep and _hscope == "both":
                        _s_ffn = _build_hgm_fused(
                            self.sds_s_dim, hidden_dim=_sh,
                            spatial=True, temporal=False, mix_rank_ratio=_mixr)
                    else:
                        _s_ffn = _HGConvGLU(self.sds_s_dim, hidden_dim=_sh,
                                            spatial=True, temporal=False)
                    # N3：R 链（渲染/细节链）补时间算子；gate_temporal 零初始化，
                    # 起步严格恒等，训练后才逐步获得时序建模能力。
                    if _hrep:
                        _r_ffn = _build_hgm_fused(
                            self.sds_r_dim, hidden_dim=_rh,
                            spatial=True, temporal=True, mix_rank_ratio=_mixr)
                    else:
                        _r_ffn = _HGConvGLU(self.sds_r_dim, hidden_dim=_rh,
                                            spatial=True, temporal=True)
                else:
                    _s_ffn = SwiGLU(self.sds_s_dim, hidden_dim=_sh)
                    _r_ffn = SwiGLU(self.sds_r_dim, hidden_dim=_rh)
                _coupled = ((_k + 1) % max(1, int(getattr(cfg, "sds_coupling_every", 2))) == 0)
                # HAFB 条件维度：显式配置优先；否则按已开启的分析模块累加：
                #   WPT 频带比 (3) + FSDTCWPT 紧凑统计 (9)。
                _hafb_cd = int(getattr(cfg, "hafb_cond_dim", 0))
                if _hafb_cd <= 0:
                    _hafb_cd = 0
                    if bool(getattr(cfg, "band_cond_enabled", False)):
                        _hafb_cd += 3
                    if bool(getattr(cfg, "fsdtcwpt_enabled", False)):
                        _hafb_cd += 9
                # #52-C/D S-Path 残差旁路（默认关闭；独立实验 ckpt 开启，不污染基线）。
                _bypass_cfg = None
                if bool(getattr(cfg, "sds_bypass_enabled", False)):
                    _bypass_cfg = {
                        "enabled": True,
                        "alpha0": float(getattr(cfg, "sds_bypass_alpha0", 0.10)),
                        "alpha_max": float(getattr(cfg, "sds_bypass_alpha_max", 0.5)),
                        "bottleneck": int(getattr(cfg, "sds_bypass_bottleneck", 0)
                                          or self.sds_comm_rank),
                        "use_norm": bool(getattr(cfg, "sds_bypass_use_norm", True)),
                    }
                _sds_blocks.append(_SDSCoreBlock(
                    self.sds_s_dim, self.sds_r_dim, cfg.num_heads,
                    _s_attn, _r_attn, _s_ffn, _r_ffn,
                    comm_rank=self.sds_comm_rank, coupled=_coupled,
                    token_level=bool(getattr(cfg, "sds_comm_token_level", True)),
                    symmetric_comm=bool(getattr(cfg, "sds_symmetric_comm", True)),
                    hafb=bool(getattr(cfg, "hafb_enabled", False)),
                    hafb_cond_dim=_hafb_cd,
                    dyt_rendering=bool(getattr(cfg, "dyt_rendering", False)),
                    hgm_ffn=bool(getattr(cfg, "hgm_ffn_enabled", False)),
                    hgm_rank_ratio=float(getattr(cfg, "hgm_rank_ratio", 0.125)),
                    fused_norm=bool(getattr(cfg, "fused_ln_grn", False)),
                    fused_norm_scope=str(getattr(cfg, "fused_ln_grn_scope",
                                                 "rendering")),
                    cond_dim=(int(cfg.dim) if getattr(cfg, "aht_enabled", False)
                              else 0),
                    bypass_cfg=_bypass_cfg,
                    scf_cfg=_scf_cfg, layer_idx=_k))
            self.sds_core = nn.ModuleList(_sds_blocks)
            # AHT per-strand AdaLN：链时钟 σ → dim 偏置（零初始化，step0 恒等）。
            # 与共享条件 e 池化后相加，得到各链自己的 AdaLN 条件向量。
            self.aht_clock_emb = None
            if getattr(cfg, "aht_enabled", False):
                self.aht_clock_emb = nn.Linear(1, int(cfg.dim))
                nn.init.zeros_(self.aht_clock_emb.weight)
                nn.init.zeros_(self.aht_clock_emb.bias)
            self.sds_unify = _SDSUnify(
                self.sds_s_dim, self.sds_r_dim, cfg.dim,
                comm_rank=self.sds_comm_rank,
                token_level=bool(getattr(cfg, "sds_comm_token_level", True)),
                dual_cfg=({"enabled": True,
                           "joint_rank": int(self.sdsx_cfg.dual_joint_rank)}
                          if (self.sdsx_cfg is not None
                              and self.sdsx_cfg.enabled
                              and self.sdsx_cfg.dual_prediction) else None),
                legacy_dead_modules=bool(getattr(cfg, "legacy_dead_modules", False)))
            _n_coupled = sum(1 for b in self.sds_core if b.coupled)
            print(f"[sds] stem={int(getattr(cfg,'sds_stem_layers',8))} "
                  f"core={len(self.sds_core)} coupled={_n_coupled} "
                  f"tail={int(getattr(cfg,'sds_tail_layers',8))} "
                  f"S_dim={self.sds_s_dim} R_dim={self.sds_r_dim} "
                  f"comm_rank={self.sds_comm_rank} s_grid={self.sds_s_grid}", flush=True)

        # 2026-12-11 HELIOS-X 扩展子系统：UEIR 条件 / GCF2 Delta_v / HX7 冻结接口。
        # 默认开，PYRAGATE_HELIOS_X_EXT=0 整体回滚；零初始化保证 step0 逐值不变。
        self.hx_ext = None
        if _HeliosXExtBridge is not None and _helios_x_ext_enabled():
            try:
                self.hx_ext = _HeliosXExtBridge(
                    int(cfg.dim), int(getattr(cfg, "out_channels", 16)))
                print("[helios-x-ext] ueir=ON gcf2=ON projection=FROZEN "
                      f"(dim={cfg.dim}, v_channels={getattr(cfg, 'out_channels', 16)}; "
                      "rollback PYRAGATE_HELIOS_X_EXT=0)", flush=True)
            except Exception as _e:  # 不因扩展桥失败打断主干构造
                self.hx_ext = None
                print(f"[helios-x-ext] skipped: {type(_e).__name__}: {str(_e)[:120]}",
                      flush=True)

        # 2026-11-30 HSTA-R B 接线：AST 编译产物 + 子系统挂载（默认全关，零门控热启动）。
        # ① CompiledScene object slots -> 主干条件（零门控投影，恒等起步）
        self.ast_scene_inject = None
        if getattr(cfg, "ast_scene_inject", False):
            from ast_scene_inject import build_ast_scene_inject
            self.ast_scene_inject = build_ast_scene_inject(cfg, cfg.dim)
            print("[hsta-r] ASTSceneInject enabled (zero-gate -> identity)", flush=True)
        # ② TemporalStateMemory 挂到 SDS Structure 链（默认关）
        # 只认 cfg 开关，不进全局 monkey-patch。训练/采样必须同源：
        # 训练侧由 struct_entry(_opt).py 写进 architecture["model_flags"]，
        # 采样侧 wired_runtime.install_sampling 读 manifest 恢复 cfg，
        # 否则采样图会少这两个模块、权重被 strict=False 静默丢弃。
        self.helios_struct_mem = None
        if getattr(cfg, "helios_struct_mem", False) and self.sds:
            from helios_structure import TemporalStateMemory
            self.helios_struct_mem = TemporalStateMemory(self.sds_s_dim, num_slots=8)
        # ③ EBM 跨链一致性 gate 挂到 SDS 双链间（默认关，tanh gate）
        self.helios_ebm_gate = None
        self._ebm_s_proj = None
        if getattr(cfg, "helios_ebm_gate", False) and self.sds:
            from helios_efficiency import EnergyRegularizedCoupling
            # 2026-12-02 四能量落地：旧代码 with_energy 默认 False，四个 energy
            # MLP 根本不构造，名字叫 EBM 但只有推断 gate。这里真正构造四项
            # 能量头，并配合 _ebm_energy_loss 做对比监督（正样本=真实 s/r，
            # 负样本=r 加噪/错批）。能量头只在 loss 里用，不进主前向，
            # 所以对视频主干零影响；不想付这 4.7M 参数可设
            # cfg.helios_ebm_energy=False 退回轻量 gate。
            self.helios_ebm_gate = EnergyRegularizedCoupling(
                self.sds_r_dim, hidden=256,
                with_energy=bool(getattr(cfg, "helios_ebm_energy", True)))
            # s 链与 r 链宽度不同（4B: 1536 vs 2304）；把 s 摘要投到 r_dim 参与一致性。
            self._ebm_s_proj = nn.Linear(self.sds_s_dim, self.sds_r_dim, bias=False)
            print("[hsta-r] EBM consistency gate enabled on SDS strands", flush=True)

        # 新增轻量算子（4b5 全开；tiny 默认关）
        self.temporal_lowpass = TemporalLowPass(cfg.dim) if getattr(cfg, "temporal_lowpass", False) else None
        self.motion_head = MotionHead(cfg.dim) if getattr(cfg, "motion_head", False) else None
        self.freq_branch = FreqBranch(cfg.dim) if getattr(cfg, "freq_branch", False) else None

        # V2-28 轻量化条件编码器（用户拍板：低秩 r384 + 6层，纯 torch SDPA）
        # 风格编码器：输出的 route_logits 直接复用全局 MoE 的 style_logits 接口；
        # style_cond 零门控加法注入 cond（gate=0 严格恒等）。
        self.style_encoder = None
        if getattr(cfg, "style_encoder", False):
            from cond_encoders import HierarchicalStyleEncoder
            self.style_encoder = HierarchicalStyleEncoder(
                dim=cfg.dim, num_heads=cfg.num_heads,
                num_experts=getattr(cfg, "moe_num_experts", 3),
                n_layers=getattr(cfg, "cond_layers", 6),
                rank=getattr(cfg, "cond_rank", 384),
            )
        # 参考对齐编码器：替换原 ref_proj 旁路；输入由 ref_latent patchify 得 token，
        # 输出零门控加法注入 cond（ref_latent=None 时整条路不进图 → 恒等）。
        self.ref_align_encoder = None
        if getattr(cfg, "ref_align_encoder", False):
            from cond_encoders import ReferenceResampleAlignEncoder
            self.ref_align_encoder = ReferenceResampleAlignEncoder(
                dim=cfg.dim, num_heads=cfg.num_heads,
                n_layers=getattr(cfg, "cond_layers", 6),
                rank=getattr(cfg, "cond_rank", 384),
            )
        self.local_conv = LocalConvFFN(cfg.dim) if getattr(cfg, "local_conv", False) else None

        # 2026-12-08：旧 OutputHead 的三件套（detail_head 63.5M + head_mod 18.9M
        # + aux_head 2.36M）在 full_gated_head 启用时永不参与前向，84.8M 死参数。
        # 默认不构造；--restore-dead-modules 恢复（旧 ckpt 严格对照/回滚）。
        _restore_dead = bool(getattr(cfg, "legacy_dead_modules", False))
        self.head = OutputHead(cfg.dim, cfg.patch_size, cfg.out_channels,
                               (bool(cfg.aux_head) and _restore_dead),
                               head_adaln=(bool(getattr(cfg, "head_adaln", False))
                                           and _restore_dead),
                               detail_head=(bool(getattr(cfg, "detail_head", False))
                                            and _restore_dead),
                               detail_hidden=getattr(cfg, "detail_hidden", 19456),
                               out_lp_init=getattr(cfg, "out_lp_init", 0.0))
        # 2026-11-24：新完整门控输出头。旧 LinearHead 保留仅为旧 ckpt 兼容，
        # full_gated_head=True 时前向完全不使用旧头权重。
        self.full_head = None
        self._last_full_head_aux = None
        if getattr(cfg, "full_gated_head", False):
            self.full_head = FullGatedTokenHead(
                in_dim=cfg.dim,
                out_dim=math.prod(cfg.patch_size) * cfg.out_channels,
                t_emb_dim=cfg.t_emb_dim,
                groups=getattr(cfg, "full_head_groups", 4),
                vlm_dim=cfg.vlm_dim,
                ctx_dim=getattr(cfg, "full_head_ctx_dim", 128),
                compress_ratio=getattr(cfg, "full_head_compress", 4),
                hf_raw_hp=bool(getattr(cfg, "hf_raw_hp", False)),
            )
            self.full_head.set_switches(getattr(cfg, "full_head_disable", ()) or ())
            fh = self.full_head
            print("[full-head] Cmax=%d out_dim=%d groups=%d compress=%d "
                  "cfreq=%s hscale=%s pproj=%s fclamp=%s dual_high=%s hf_gen=%s group=%s rpe=%s aa=%s pyr=%s faux=%s vmag=%s"
                  % (fh.Cmax, fh.out_dim, cfg.full_head_groups,
                     cfg.full_head_compress, fh.enable_channel_freq,
                     fh.enable_head_scale, fh.enable_pre_proj_scale,
                     fh.enable_final_weight_clamp, fh.enable_dual_high,
                     fh.enable_hf_gen, fh.enable_group_mask, fh.enable_rpe,
                     fh.enable_antialias, fh.enable_pyramid,
                     fh.enable_frame_aux, fh.enable_vmag_aux),
                  flush=True)
            # 2026-12-01 1.3：cross_film / time_mod / sobel_mod 从未进入 forward
            # 且已永久冻结，对应的假开关已删除，这里不再打印它们的「状态」。
            print("[ab-freq] patch_subpixel=%s hf_raw_hp=%s"
                  % (bool(getattr(cfg, "patch_subpixel", False)),
                     bool(getattr(cfg, "hf_raw_hp", False))), flush=True)
            # W2 修复（原为备份版无条件执行，2026-11-26 改为 cfg.freeze_legacy_head 开关）：
            # 旧 OutputHead 共 85,361,538 参数
            # （detail_head 63.5M + head_mod 18.9M + aux_head 2.36M），
            # full_gated_head=True 时永不参与前向。构造期冻结后 train_staged
            # 的 make_optimizers 会因 `if not p.requires_grad: continue` 自动
            # 跳过，省梯度与优化器状态（≈342MB bf16）。
            # 权重仍留在 state_dict，strict=False 热启动逐 key 兼容。
            # 2026-12-01 阶段2 P2 修复：旧实现用 requires_grad_(False) 把旧 head
            # 从 optimizer 参数集合里删掉，param_groups 数量/顺序变化会导致旧
            # optimizer_state 无法 resume（train_staged 的 layout 检查会 fatal）。
            # full_gated_head=True 时旧 head 本就不参与 forward，保留 requires_grad
            # 也不会收到梯度、不会更新；代价只是多占 optimizer state 显存。
            # 只有 full_head 未启用时才真正冻结旧 head（此时它是活跃输出头）。
            if getattr(cfg, "freeze_legacy_head", False) and self.full_head is None:
                for _p in self.head.parameters():
                    _p.requires_grad_(False)
        # V2-31：细节头 ckpt 开关与主干保持一致（构造时 cfg 可能已开）
        self.head.detail_ckpt = bool(self.grad_checkpointing)
        # 2026-11-24：unpatchify 后的 latent 3×3 联合卷积残差（零卷积、零残差起步）
        self.latent_refine = (LatentRefine(cfg.out_channels)
                              if getattr(cfg, "latent_refine", False) else None)
        # 2026-11-26 双功能头：方块残差 + 语义 cross-attn，零门控起步。
        self.dual_sem_head = None
        if getattr(cfg, "dual_sem_head", False):
            try:
                from .semantic_boundary_head import SemanticBoundaryDualHead
            except ImportError:  # 允许以顶层模块方式构建（审计/脚本直跑）
                from semantic_boundary_head import SemanticBoundaryDualHead
            self.dual_sem_head = SemanticBoundaryDualHead(
                cfg.dim, cfg.num_heads, cfg.out_channels,
                patch_size=cfg.patch_size,
                ffn_hidden=int(getattr(cfg, "dual_sem_ffn_hidden", 4096)),
                sem_rank=int(getattr(cfg, "dual_sem_rank", 768)),
                sem_slots=int(getattr(cfg, "dual_sem_slots", 16)))

        # 2026-12-02 SRF / MSP（《思考了 51s》修订版第一、第二优先级）。
        # 放在 dual_sem_head 之后构造，因为 MSP 要把 B 路语义槽的职责从输出端
        # 挪到中段：开 MSP 时冻结 gate_semantic，避免"两处语义路径同时改结果"
        # （文档 §一 问题 1 的竞争风险）。两者默认都关，关时不构造任何参数。
        self.srf = None
        self.msp = None
        self.msm_encoder = None
        self.gspx = None
        # 2026-12-02 候选架构（默认关闭；关闭时不构造任何参数）。
        self.sr_cond = None
        self.sr_shared_proj = None
        self.sds_hwm_bridge = None
        self.nasr = None
        self.spb = None
        self.plan_cond = None
        self._last_plan_diag = None
        self._last_nasr_route = None
        self._last_spb_aux = None
        self._last_sds_hwm_diag = None
        if getattr(cfg, "gspx_enabled", False) and self.sds:
            try:
                from .gsp_x import GSPXController
            except ImportError:
                from gsp_x import GSPXController
            # 2026-12-06 GSPX-DIM 修复：把 SDS 链的真实宽度显式传进去。
            # 原先只传 cfg.dim，GSPXController 内部按 dim//2 / dim*0.75 自算，
            # 与这里的 64 对齐取整不一致，dim<256 时 d_s/d_r 形状对不上 s_tok/r_tok。
            self.gspx = GSPXController(
                cfg.dim, cfg.out_channels,
                sem=int(getattr(cfg, "gspx_sem", 256)),
                rank=int(getattr(cfg, "gspx_rank", 64)),
                s_dim=self.sds_s_dim, r_dim=self.sds_r_dim)
            print(f"[gspx] Global planning/control on (sem={self.gspx.sem} "
                  f"slots={self.gspx.n_slots} "
                  f"d_s={self.gspx.s_dim} d_r={self.gspx.r_dim})", flush=True)
        if getattr(cfg, "srf_enabled", False):
            if self.sds:
                try:
                    from .srf import SemanticRepresentationFeedback as _SRF
                except ImportError:
                    from srf import SemanticRepresentationFeedback as _SRF
                self.srf = _SRF(
                    cfg.dim, self.sds_s_dim, self.sds_r_dim,
                    rank=int(getattr(cfg, "srf_rank", 64)),
                    alpha_max=float(getattr(cfg, "srf_alpha_max", 0.2)))
                print(f"[srf] SemanticRepresentationFeedback on "
                      f"(rank={self.srf.rank} alpha_max="
                      f"{float(getattr(cfg, 'srf_alpha_max', 0.2)):.3f})", flush=True)
        if getattr(cfg, "msp_enabled", False):
            if self.sds:
                try:
                    from .srf import MaskedSemanticPlanner, SemanticSlotEncoder
                except ImportError:
                    from srf import MaskedSemanticPlanner, SemanticSlotEncoder
                self.msp = MaskedSemanticPlanner(
                    cfg.dim, cfg.out_channels, self.sds_s_dim, self.sds_r_dim,
                    rounds=int(getattr(cfg, "msp_rounds", 3)),
                    rank=int(getattr(cfg, "msp_rank", 64)),
                    n_blocks=int(getattr(cfg, "msp_blocks", 2)))
                self.msm_encoder = SemanticSlotEncoder(
                    cfg.out_channels, cfg.dim, self.msp.n_slots)
                if (getattr(cfg, "msp_disable_output_semantic", True)
                        and self.dual_sem_head is not None):
                    with torch.no_grad():
                        self.dual_sem_head.gate_semantic.fill_(0.0)
                    self.dual_sem_head.gate_semantic.requires_grad_(False)
                    print("[msp] dual_sem 的 B 路 gate_semantic 已冻结（职责移交中段规划）",
                          flush=True)
                print(f"[msp] MaskedSemanticPlanner on (slots={self.msp.n_slots} "
                      f"rounds={self.msp.rounds} inject_scale="
                      f"{float(getattr(cfg, 'msp_inject_scale', 1.0))})", flush=True)

        # 2026-12-02 候选架构构造（全部 opt-in，关闭时不建参数）。
        try:
            from .sr_condition_config import SRConditionConfig, with_split
        except ImportError:
            from sr_condition_config import SRConditionConfig, with_split
        _sr_mode = str(getattr(cfg, "sr_cond_mode", "legacy") or "legacy")
        if _sr_mode == "split":
            self.sr_cond = with_split(
                SRConditionConfig(mode="legacy"),
                s_off=tuple(getattr(cfg, "sr_cond_s_off", ()) or ()),
                r_off=tuple(getattr(cfg, "sr_cond_r_off", ()) or ()))
            print(f"[sr_cond] split mode on: s_only={self.sr_cond.describe()['s_only']} "
                  f"r_only={self.sr_cond.describe()['r_only']}", flush=True)
        else:
            self.sr_cond = SRConditionConfig(mode="legacy")

        if getattr(cfg, "sr_shared_proj_enabled", False) and self.sds:
            try:
                from .sr_shared_proj import SharedSRProjection
            except ImportError:
                from sr_shared_proj import SharedSRProjection
            self.sr_shared_proj = SharedSRProjection(
                cfg.dim, self.sds_s_dim, self.sds_r_dim,
                rank=int(getattr(cfg, "sr_shared_proj_rank", 64)))
            print(f"[sr_proj] shared trunk on (rank={self.sr_shared_proj.rank})", flush=True)

        if getattr(cfg, "sds_hwm_direct", False) and self.sds:
            try:
                from .sds_hwm_bridge import SDSHWMBridge
            except ImportError:
                from sds_hwm_bridge import SDSHWMBridge
            self.sds_hwm_bridge = SDSHWMBridge(
                self.sds_s_dim, self.sds_r_dim,
                state_dim=int(getattr(cfg, "sds_hwm_state_dim", 54)))
            print("[sds_hwm] direct bridge on (zero gate)", flush=True)

        if getattr(cfg, "nasr_enabled", False):
            try:
                from .nasr import NASRRouter
            except ImportError:
                from nasr import NASRRouter
            self.nasr = NASRRouter(
                caps={"s": float(getattr(cfg, "nasr_cap_s", 0.35)),
                      "r": float(getattr(cfg, "nasr_cap_r", 0.25))},
                warmup_steps=int(getattr(cfg, "nasr_warmup_steps", 1000)))
            print(f"[nasr] router on (caps={self.nasr.caps})", flush=True)

        if getattr(cfg, "spb_enabled", False) and self.sds:
            try:
                from .spb import SemanticPlanningBottleneck
            except ImportError:
                from spb import SemanticPlanningBottleneck
            self.spb = SemanticPlanningBottleneck(
                int(getattr(cfg, "cond_dim", cfg.dim)),
                sem=int(getattr(cfg, "spb_sem", 256)),
                n_slots=int(getattr(cfg, "spb_slots", 16)),
                align_weight=float(getattr(cfg, "spb_align_weight", 0.05)),
                gate_init=float(getattr(cfg, "spb_gate_init", 0.15)),
                s_dim=self.sds_s_dim, r_dim=self.sds_r_dim)
            print(f"[spb] bottleneck on (slots={self.spb.n_slots} sem={self.spb.sem})",
                  flush=True)

        if getattr(cfg, "plan_cond_enabled", False) and self.sds:
            try:
                from .plan_cond_proj import PlanConditionProjection
            except ImportError:
                from plan_cond_proj import PlanConditionProjection
            self.plan_cond = PlanConditionProjection(
                out_s=int(self.sds_s_dim), out_r=int(self.sds_r_dim),
                rank=int(getattr(cfg, "plan_cond_rank", 64)),
                max_nodes=int(getattr(cfg, "plan_cond_max_nodes", 32)))
            print("[plan_cond] node/edge projection on (zero gate)", flush=True)

        # 2026-12-03「全部去修」：训练集只有 text_emb，没有 plan / scene，
        # 上面两个模块的前向条件恒为 None → 梯度恒 0。这里加一个可学习的
        # text→world_state 适配器，缺计划/缺场景时生成伪世界状态，
        # 让 plan_cond 与 sds_hwm_bridge 真正进入计算图并接受梯度。
        self.text_state_proj = None
        if self.plan_cond is not None or self.sds_hwm_bridge is not None:
            # 输入是共享条件 `e` 池化后的宽度（= cfg.dim），不是 text_emb 的 cond_dim。
            _cd = int(cfg.dim)
            _sd = int(getattr(cfg, "sds_hwm_state_dim", 54))
            self.text_state_proj = nn.Sequential(
                nn.Linear(_cd, 256), nn.SiLU(), nn.Linear(256, _sd))
            print(f"[plan_cond] text→world_state 适配器 on ({_cd}->{_sd})", flush=True)

        # 2026-11-26 A1：频带 AdaLN 条件。每次前向只对 xt 做一次 rfft2，
        # 把 low/mid/high 占比经 3->64->dim 的零初始化 MLP 加到共享 cond。
        # 只在 band_cond_enabled=True 时进入计算图；零初始化保证 5200 基线不变。
        # 2026-12-01 enable-all：由 CLI --band-cond 经 cfg 透传；默认仍 False。
        self.band_cond_enabled = bool(getattr(cfg, "band_cond_enabled", False))
        self.band_mlp = nn.Sequential(
            nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, cfg.dim))
        nn.init.zeros_(self.band_mlp[-1].weight)
        nn.init.zeros_(self.band_mlp[-1].bias)

        # 2026-12-02 FSDTCWPT：融合选择性双树实能量小波包。
        # 无可学习参数（不进 state_dict，不影响 ckpt / optimizer layout），
        # 只输出 9 维紧凑统计供 HAFB 的条件路由器使用 -> 可零风险默认开启。
        self.fsdtcwpt = None
        if bool(getattr(cfg, "fsdtcwpt_enabled", False)):
            from fsdtcwpt import FSDTCWPT
            self.fsdtcwpt = FSDTCWPT(
                levels=int(getattr(cfg, "fsdtcwpt_levels", 3)), shift=1)
            print(f"[fsdtcwpt] on (levels={self.fsdtcwpt.levels}, "
                  f"out_dim={self.fsdtcwpt.out_dim}, 无可学习参数)", flush=True)

        # 2026-11-26 freqformer：轻量频域路由（默认关）。挂到非 GSA 的
        # SelfAttention；参数前缀 freqrouter.，Stage1 ckpt strict=False 直载。
        self.freqrouter = None
        if getattr(cfg, "freq_route", False):
            from freq_router import FreqRouter
            self.freqrouter = FreqRouter(
                cfg.dim, cfg.num_heads,
                rank=getattr(cfg, "freq_route_rank", 8),
                scale=getattr(cfg, "freq_route_scale", 1.0),
                topk=getattr(cfg, "freq_route_topk", 0),
            )

            def _attach_sa(blk):
                if getattr(blk, "attn_mode", None) == "gsa":
                    return
                sa = getattr(blk.attn, "attn", blk.attn)
                if hasattr(sa, "router"):
                    # 不走 nn.Module.__setattr__：否则 router 被注册成每个 block
                    # 的子模块，state_dict 会按 block 路径复制 30+ 份。顶层
                    # self.freqrouter 是唯一注册点，这里只做普通属性引用。
                    object.__setattr__(sa, "router", self.freqrouter)

            for _blk in list(self.enc_blocks) + list(self.bottleneck) + list(self.dec_blocks):
                _attach_sa(_blk)
            if self.temporal_special is not None:
                _attach_sa(self.temporal_special.block)
            if self.spatial_special is not None:
                _attach_sa(self.spatial_special.block)

        # v3: optional structured low-rank on the whole backbone.  This is
        # deliberately config-gated (default 0).  A from-scratch run can use
        # it because there is no warm-start state_dict to preserve; an old
        # checkpoint cannot be loaded strict after this changes key shapes.
        _blr = int(getattr(cfg, "band_lr_rank", 0) or 0)
        if _blr > 0 or any(int(getattr(cfg, f"band_lr_rank_{s}", 0) or 0) > 0
                          for s in ("enc", "bottleneck", "dec",
                                    "attn", "ffn", "ffn_enc", "ffn_bottleneck", "ffn_dec")) \
                or int(getattr(cfg, "band_lr_qk_rank", 0) or 0) > 0 \
                or int(getattr(cfg, "band_lr_vo_rank", 0) or 0) > 0 \
                or int(getattr(cfg, "band_lr_attn_groups", 0) or 0) > 0:
            self._apply_band_lr()

        # UMT5-XXL Enhanced（2026-12-07）：必须放在 __init__ 最末尾。
        # 新增参数排在旧参数之后 -> 旧 ckpt resume 是“纯插入”，
        # 不会触发参数注册顺序变化，也不需要 --reset-optim。
        # 默认构造并接线；--no-semantic-token 经 cfg 回滚 pooled-only。
        if bool(getattr(cfg, "semantic_token_enabled", True)):
            try:
                from text_token_refiner import SemanticTokenInjector
            except ImportError:  # pragma: no cover
                from .text_token_refiner import SemanticTokenInjector
            _wakeup = bool(getattr(cfg, "semantic_token_wakeup", True))
            _floor = float(getattr(cfg, "semantic_token_gate_floor", 0.05))
            self.semantic_token_injector = SemanticTokenInjector(
                dim=cfg.dim,
                token_dim=int(getattr(cfg, "semantic_token_dim", 512)),
                rank=int(getattr(cfg, "semantic_token_rank", 256)),
                layers=int(getattr(cfg, "semantic_token_layers", 2)),
                heads=int(getattr(cfg, "semantic_token_heads", 8)),
                gate_init=float(getattr(cfg, "semantic_token_gate_init", 0.0)),
                wakeup=_wakeup,
                gate_floor=_floor)
            print("[semantic-token] enabled: UMT5 multi-layer fusion + "
                  f"bidirectional refiner rank={cfg.semantic_token_rank} "
                  f"tokens={getattr(cfg, 'semantic_token_count', 64)} "
                  f"gate={float(self.semantic_token_injector.gate.detach()):.3f} "
                  f"gate_floor={_floor} wakeup={_wakeup}", flush=True)

        # 2026-12-09 多层语义 token 重读（用户亲订：借鉴 BiVidGen 多层条件注入，
        # 不引入 MLLM 规划器）。默认开；PYRAGATE_SEM_REREAD=0 完全不构造/不进图。
        # 必须用原始 token：refiner 已实测过平滑（token 间 cos 0.9999），
        # 拿它的输出在四个深度重读等于重复注入同一个常量。
        self.sem_reread = None
        if (bool(getattr(cfg, "semantic_token_enabled", True))
                and bool(getattr(cfg, "semantic_reread", True))):
            try:
                from multilayer_semantic_reread import (
                    MultiLayerSemanticReRead, sem_reread_enabled)
            except ImportError:  # pragma: no cover
                from .multilayer_semantic_reread import (
                    MultiLayerSemanticReRead, sem_reread_enabled)
            if sem_reread_enabled():
                self.sem_reread = MultiLayerSemanticReRead(
                    dim=cfg.dim,
                    token_dim=int(getattr(cfg, "semantic_token_dim", 512)),
                    rank=int(getattr(cfg, "semantic_token_rank", 256)),
                )
            else:
                print("[sem-reread] DISABLED by PYRAGATE_SEM_REREAD=0 (旧路径)", flush=True)

    def _sem_reread(self, z: torch.Tensor,
                    semantic_tokens: Optional[torch.Tensor],
                    semantic_token_mask: Optional[torch.Tensor],
                    depth: str,
                    sigma: Optional[torch.Tensor] = None) -> torch.Tensor:
        """多层语义重读：模块未构造 / token 缺失时严格恒等（旧路径）。"""
        if self.sem_reread is None or semantic_tokens is None:
            return z
        # 2 深度模式（默认）：bn_in/bn_out 不在启用列表里，静默跳过（恒等）。
        # 可回滚到 4 深度：PYRAGATE_SEM_REREAD_4DEPTH=1。
        if depth not in self.sem_reread.depths:
            return z
        return self.sem_reread(z, semantic_tokens, semantic_token_mask,
                               depth, sigma=sigma)

    def _apply_band_lr(self) -> None:
        """Replace dense qkv/o/w12/w3 with token-space low-rank factors.

        Rank resolution per segment: segment override > global band_lr_rank.
        Module gates: band_lr_attn / band_lr_ffn.  From-scratch only.
        """
        from text_cross_attn import LowRankLinear

        cfg = self.cfg
        g_rank = max(0, int(getattr(cfg, "band_lr_rank", 0) or 0))
        scope = str(getattr(cfg, "band_lr_scope", "all") or "all").lower()
        do_attn = bool(getattr(cfg, "band_lr_attn", True)) and scope in ("all", "attn")
        do_ffn = bool(getattr(cfg, "band_lr_ffn", True)) and scope in ("all", "ffn")

        def _seg_rank(name: str) -> int:
            v = int(getattr(cfg, f"band_lr_rank_{name}", 0) or 0)
            return v if v > 0 else g_rank

        def _rank_for(kind: str, seg: str) -> int:
            """kind-specific rank > kind+segment rank > segment rank > global."""
            v = int(getattr(cfg, f"band_lr_rank_{kind}_{seg}", 0) or 0)
            if v > 0:
                return v
            v = int(getattr(cfg, f"band_lr_rank_{kind}", 0) or 0)
            if v > 0:
                return v
            return _seg_rank(seg)

        before = sum(p.numel() for p in self.parameters())
        seen: set[int] = set()

        def _swap(mod: nn.Module, attr: str, rank: int) -> None:
            old = getattr(mod, attr, None)
            if not isinstance(old, nn.Linear) or rank <= 0:
                return
            if id(mod) in seen:
                return
            r = min(int(rank), old.in_features, old.out_features)
            new = LowRankLinear(old.in_features, old.out_features, r,
                                bias=old.bias is not None)
            new = new.to(device=old.weight.device, dtype=old.weight.dtype)
            # 2026-12-01 阶段2 P2 修复：warm-start 必须把 dense 权重/偏置
            # SVD 截断进低秩因子。原实现只建空因子，bias 直接丢、weight 也随机，
            # 低秩替换后首步不再是热启动而是重新初始化。
            new.copy_from_dense(old.weight.detach(),
                                None if old.bias is None else old.bias.detach())
            setattr(mod, attr, new)

        def _apply_group(modules, attn_rank: int, ffn_rank: int) -> None:
            nonlocal seen
            for m in modules:
                if do_attn and isinstance(m, SelfAttention):
                    _g = max(0, int(getattr(cfg, "band_lr_attn_groups", 0) or 0))
                    _qk = max(0, int(getattr(cfg, "band_lr_qk_rank", 0) or 0))
                    _vo = max(0, int(getattr(cfg, "band_lr_vo_rank", 0) or 0))
                    if _g > 0:
                        # 分组块对角：Q/K/V/O 各 G 组，组内全秩，组间零交互。
                        m.qkv = GroupedQKVLinear(m.dim, groups=_g).to(
                            device=m.qkv.weight.device, dtype=m.qkv.weight.dtype)
                        m.o = BlockDiagLinear(m.dim, m.dim, groups=_g).to(
                            device=m.o.weight.device, dtype=m.o.weight.dtype)
                    elif _qk > 0 or _vo > 0:
                        # Q/K/V 分开：qk=0 表示该分支 dense；vo=0 表示 V dense。
                        m.qkv = SplitQKVLinear(m.dim, q_rank=_qk, k_rank=_qk,
                                               v_rank=_vo).to(
                            device=m.qkv.weight.device, dtype=m.qkv.weight.dtype)
                        if _vo > 0:
                            _swap(m, "o", _vo)
                    else:
                        _swap(m, "qkv", attn_rank)
                        _swap(m, "o", attn_rank)
                if do_ffn and isinstance(m, SwiGLU):
                    _swap(m, "w12", ffn_rank)
                    _swap(m, "w3", ffn_rank)
                # 2026-11-30 N4：SDS/HELIOS-X 的 FFN 是 HGConvGLU 而非 SwiGLU，
                # 旧分支一个都匹配不到，导致 0% 压缩。四投影与 SwiGLU 同为 nn.Linear。
                if do_ffn and (_HGConvGLU is not None and isinstance(m, _HGConvGLU)
                               or all(hasattr(m, _a)
                                      for _a in ("w_d", "w_e", "w_c", "w_o"))):
                    for _attr in ("w_d", "w_e", "w_c", "w_o"):
                        _swap(m, _attr, ffn_rank)
                seen.add(id(m))

        for _blk in self.enc_blocks:
            _apply_group(_blk.modules(), _rank_for("attn", "enc"),
                         _rank_for("ffn", "enc"))
        for _blk in self.bottleneck:
            _apply_group(_blk.modules(), _rank_for("attn", "bottleneck"),
                         _rank_for("ffn", "bottleneck"))
        for _blk in self.dec_blocks:
            _apply_group(_blk.modules(), _rank_for("attn", "dec"),
                         _rank_for("ffn", "dec"))
        for _special in (self.temporal_special, self.spatial_special):
            if _special is not None:
                _apply_group(_special.modules(), _rank_for("attn", "dec"),
                             _rank_for("ffn", "dec"))
        # 2026-11-30 N4：SDS 双链核心不在 enc/bn/dec 遍历里，之前完全没被低秩覆盖。
        sds_core = getattr(self, "sds_core", None)
        if sds_core is not None:
            for _blk in sds_core:
                _apply_group(_blk.modules(), _rank_for("attn", "dec"),
                             _rank_for("ffn", "dec"))

        # HELIOS-X 完整双链：helios_full_blocks 不在 enc/bn/dec 遍历里，
        # 且用 HGConvGLU + 自定义 cross-attn，旧 _apply_group 匹配不到。
        # 这里显式覆盖双链的 attention / HGConvGLU FFN / C 接口与耦合投影。
        hf_blocks = getattr(self, "helios_full_blocks", None)
        if hf_blocks is not None:
            h_ffn = _rank_for("ffn", "dec")
            h_attn = _rank_for("attn", "dec")
            # 双链 attn / C 投影没有独立 rank 配置（全局 attn rank 默认 0），
            # 完整双链从零训练，沿用 dec 段 FFN rank 让这部分也真正被压缩。
            if h_attn <= 0:
                h_attn = h_ffn
            hf_parts = list(hf_blocks) + ([self.helios_C] if self.helios_C is not None else [])
            hf_before = sum(p.numel() for m in hf_parts for p in m.parameters())
            for _blk in hf_blocks:
                if do_attn and h_attn > 0:
                    for _sa in (_blk.s_attn, _blk.r_attn):
                        _a = getattr(_sa, "attn", None)
                        if isinstance(_a, SelfAttention):
                            _swap(_a, "qkv", h_attn)
                            _swap(_a, "o", h_attn)
                    for _attr in ("s_from_c_q", "s_from_c_kv",
                                  "r_from_c_q", "r_from_c_kv",
                                  "s_from_r_q", "s_from_r_kv",
                                  "r_from_s_q", "r_from_s_kv"):
                        _swap(_blk, _attr, h_attn)
                if do_ffn and h_ffn > 0:
                    _rf = _blk.r_ffn
                    if isinstance(_rf, _HGConvGLU) or all(
                            hasattr(_rf, _a) for _a in ("w_d", "w_e", "w_c", "w_o")):
                        for _attr in ("w_d", "w_e", "w_c", "w_o"):
                            _swap(_rf, _attr, h_ffn)
            if do_attn and h_attn > 0 and self.helios_C is not None:
                for _attr in ("s_read", "r_read", "update"):
                    _swap(self.helios_C, _attr, h_attn)
            hf_after = sum(p.numel() for m in hf_parts for p in m.parameters())
            print(f"[band-lr][helios-full] rank attn={h_attn} ffn={h_ffn} "
                  f"params {hf_before/1e9:.3f}B -> {hf_after/1e9:.3f}B "
                  f"({100.0*(hf_before-hf_after)/max(hf_before,1):.1f}% cut)", flush=True)

        after = sum(p.numel() for p in self.parameters())
        print(f"[band-lr] attn enc/bn/dec={_rank_for('attn', 'enc')}/"
              f"{_rank_for('attn', 'bottleneck')}/{_rank_for('attn', 'dec')} "
              f"qk={int(getattr(cfg, 'band_lr_qk_rank', 0) or 0)} "
              f"vo={int(getattr(cfg, 'band_lr_vo_rank', 0) or 0)} "
              f"groups={int(getattr(cfg, 'band_lr_attn_groups', 0) or 0)} "
              f"ffn enc/bn/dec={_rank_for('ffn', 'enc')}/"
              f"{_rank_for('ffn', 'bottleneck')}/{_rank_for('ffn', 'dec')} "
              f"attn={do_attn} ffn={do_ffn} params "
              f"{before/1e9:.3f}B -> {after/1e9:.3f}B "
              f"({100.0*(before-after)/max(before,1):.1f}% cut)", flush=True)

    # ------------------------------------------------------------------
    # 梯度检查点（V2-23）
    # 只削减「前向激活」显存：不减少权重/梯度/优化器状态。
    # 21.46GB 卡上 4.5B 全参的瓶颈是 权重9.07+梯度9.07=18.14GB，
    # 检查点救不了这部分，但能把 token 数上限显著抬高（配合 Adafactor）。
    # ------------------------------------------------------------------
    def _set_ffn_ckpt(self, enabled: bool):
        for _blk in list(self.enc_blocks) + list(self.bottleneck) + list(self.dec_blocks):
            if isinstance(_blk.ffn, _FFNCheckpoint):
                _blk.ffn.enabled = enabled

    def enable_gradient_checkpointing(self) -> "UViT3D":
        self.grad_checkpointing = True
        if self.ckpt_scope == "ffn_only":
            self._set_ffn_ckpt(True)
        self.head.detail_ckpt = True       # V2-31：细节头同步纳入
        # 2026-12-09 统一显存策略层：启动日志可见启用状态（杜绝静默不启用）。
        if _get_act_policy is not None:
            try:
                print(_get_act_policy().summary(), flush=True)
            except Exception as _e:
                print(f"[activation-policy][warn] 摘要打印失败 {_e}", flush=True)
        return self

    def disable_gradient_checkpointing(self) -> "UViT3D":
        self.grad_checkpointing = False
        self._set_ffn_ckpt(False)
        self.head.detail_ckpt = False      # V2-31：细节头同步关闭
        return self

    def _blk_call(self, blk: nn.Module, z: torch.Tensor,
                 cond: torch.Tensor, grid: Tuple[int, int, int],
                  sigma: Optional[torch.Tensor] = None,
                  ffn_modulation: Optional[torch.Tensor] = None,
                  tier_mod: Optional[torch.Tensor] = None,
                  cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                  text_tokens: Optional[torch.Tensor] = None,
                  text_mask: Optional[torch.Tensor] = None,
                  text_valid: Optional[torch.Tensor] = None,
                  cross_strength: Optional[torch.Tensor] = None) -> torch.Tensor:
        """block 前向：按 ckpt_scope 决定重算粒度。
          - "block"（默认）：整块套 checkpoint（GPU 实测省 ~1.1GiB 激活）；
          - "ffn_only"：整块不套，改由 block 内 FFN 子层自套（SelfAttn 不重算）。
        均用 use_reentrant=False（支持非 tensor grid / 闭包 cond 梯度 / 冻结分支）。
        sigma 透传给频域路由；ffn_modulation 透传给 a2_v2 语义层 FFN 调制（None 恒等）。
        text_tokens 只在 bottleneck 传入；其它 block 为 None，整条路不进图。
        cross_strength：PAU 的 per-block 跨模态强度 [B,1,1]；None 表示不调制。
        只缩放 V（K 决定匹配位置，缩放 K 会改 softmax 温度而非注入量）。
        """
        if cross_kv is not None and cross_strength is not None:
            _ck, _cv = cross_kv
            cross_kv = (_ck, _cv * cross_strength.to(dtype=_cv.dtype))
        # 异构四区：读取块区标记。默认只统计（不强制 SAVE，避免激活暴增 OOM）；
        # PYRAGATE_HETERO_FORCE=1 时 B 区跳过 checkpoint（真·保留激活）。
        # A/C 区默认已降级为 D/B（见 hetero_reversible.zone_of）。
        _hz = str(getattr(blk, "hetero_zone", "D_anchor"))
        if str(os.environ.get("PYRAGATE_HETERO_FORCE", "0")).strip().lower() \
                not in ("0", "false", "no", "off") and _hz == "B_save_act":
            return blk(z, cond, grid, sigma=sigma, ffn_modulation=ffn_modulation,
                       tier_mod=tier_mod, cross_kv=cross_kv, text_tokens=text_tokens,
                       text_mask=text_mask, text_valid=text_valid)
        # 2026-12-10 可逆块必须跳过外层 block checkpoint：
        # 可逆 custom backward 已只存输出 + 逆推输入，再套 checkpoint 会二次重算。
        # 实测 20 步稳态（dim768×4块）：rev+ckpt 31.1ms / rev 无 ckpt 22.2ms /
        # standard+ckpt 28.3ms；显存 104.13 / 104.13 / 102.70 MiB。
        # 即 rev+无ckpt 比 standard+ckpt 快 21%，显存仅 +1.4MiB。
        # SXPL 梯度不被跳过：custom backward 用 autograd.grad 覆盖所有可训参数。
        if (getattr(blk, "rev", None) is not None and torch.is_grad_enabled()
                and _custom_bwd_enabled()):
            return blk(z, cond, grid, sigma=sigma,
                       ffn_modulation=ffn_modulation, tier_mod=tier_mod,
                       cross_kv=cross_kv, text_tokens=text_tokens,
                       text_mask=text_mask, text_valid=text_valid)
        # 2026-12-09 统一策略层：SAC/TapeSAC/SXPL-aware 参与 checkpoint 决策。
        # 默认(topk=0)全部 RECOMPUTE(=现状逐位等价)；SXPL 语义块 PROTECTED 强制保梯度路径。
        # name 用类名（含 SXPL/Semantic 等关键字即受保护）+ id 保证唯一且稳定。
        _policy_skip = False
        if (_get_act_policy is not None and self.grad_checkpointing
                and torch.is_grad_enabled()):
            try:
                _pn = f"{type(blk).__name__}_{id(blk) % 100000}"
                _pn += "_sxpl" if getattr(blk, "ffn_type", "") == "sxpl" else ""
                _policy_skip = not _get_act_policy().want_checkpoint(
                    _pn, blk, seq_len=int(z.shape[1]))
            except Exception as _pe:
                print(f"[activation-policy][warn] 决策失败走旧路径 {_pe}", flush=True)
        if _policy_skip:
            return blk(z, cond, grid, sigma=sigma,
                       ffn_modulation=ffn_modulation, tier_mod=tier_mod,
                       cross_kv=cross_kv, text_tokens=text_tokens,
                       text_mask=text_mask, text_valid=text_valid)
        if not ((self.grad_checkpointing
                 and getattr(blk, "_ckpt_allowed", True))
                and torch.is_grad_enabled()):
            return blk(z, cond, grid, sigma=sigma,
                       ffn_modulation=ffn_modulation, tier_mod=tier_mod,
                       cross_kv=cross_kv, text_tokens=text_tokens,
                       text_mask=text_mask, text_valid=text_valid)
        if self.ckpt_scope == "ffn_only":
            return blk(z, cond, grid, sigma=sigma,
                       ffn_modulation=ffn_modulation, tier_mod=tier_mod,
                       cross_kv=cross_kv, text_tokens=text_tokens,
                       text_mask=text_mask, text_valid=text_valid)

        # 2026-12-10 随机量化激活压缩（ActNN 思路）：把 checkpoint 保存的
        # 块输入 z 换成 int8+scale（省 ~50% 激活），前向逐位等价、反向无偏重建。
        # 与 torch.utils.checkpoint 一样在重算时恢复 RNG；闭包参数梯度用
        # autograd.backward 累加，不破坏 SXPL 梯度路径。
        # 回滚 PYRAGATE_SQACT=0（走下面原 ckpt 路径）。
        if (_quant_checkpoint is not None and _sqact_enabled is not None
                and _sqact_enabled()):
            if not getattr(self, "_sqact_logged", False):
                self._sqact_logged = True
                print("[sqact] checkpoint 激活随机量化: ON bits="
                      f"{os.environ.get('PYRAGATE_SQACT_BITS', '8')} "
                      "group=" f"{os.environ.get('PYRAGATE_SQACT_GROUP', '256')} "
                      "(回滚 PYRAGATE_SQACT=0)", flush=True)
            _ck, _cv = cross_kv if cross_kv is not None else (None, None)
            _ts = (cond, sigma, ffn_modulation, tier_mod, _ck, _cv,
                   text_tokens, text_mask, text_valid)
            _nt = {"grid": grid, "outer_ckpt": _outer_ckpt}

            def _sq_blk_fn(_z, ts, nt):
                _c, _s, _f, _t, _k, _v, _tt, _tm, _tv = ts
                _x = (_k, _v) if _k is not None else None
                _oc = nt.get("outer_ckpt")
                if _oc is not None:
                    with _oc():
                        return blk(_z, _c, nt["grid"], sigma=_s,
                                   ffn_modulation=_f, tier_mod=_t, cross_kv=_x,
                                   text_tokens=_tt, text_mask=_tm, text_valid=_tv)
                return blk(_z, _c, nt["grid"], sigma=_s,
                           ffn_modulation=_f, tier_mod=_t, cross_kv=_x,
                           text_tokens=_tt, text_mask=_tm, text_valid=_tv)

            return _quant_checkpoint(_sq_blk_fn, z, _ts, _nt)

        def _blk_fn(_z, _c, _g, _s, _f, _t, _x, _tt, _tm, _tv):
            # 2026-12-09：标记外层已在 checkpoint 重算中，内层 SXPL FFN 据此
            # 跳过自身嵌套 checkpoint（避免传播状态被重复重算两次）。
            if _outer_ckpt is not None:
                with _outer_ckpt():
                    return blk(_z, _c, _g, sigma=_s, ffn_modulation=_f, tier_mod=_t,
                               cross_kv=_x, text_tokens=_tt, text_mask=_tm,
                               text_valid=_tv)
            return blk(_z, _c, _g, sigma=_s, ffn_modulation=_f, tier_mod=_t,
                       cross_kv=_x, text_tokens=_tt, text_mask=_tm,
                       text_valid=_tv)
        return _ckpt.checkpoint(
            _blk_fn, z, cond, grid, sigma, ffn_modulation, tier_mod, cross_kv,
            text_tokens, text_mask, text_valid,
            use_reentrant=False, preserve_rng_state=True,
        )

    def _sds_core_call(self, blk: nn.Module,
                       s_tok: torch.Tensor, r_tok: torch.Tensor,
                       grid_s, grid,
                       sigma: Optional[torch.Tensor] = None,
                       ffn_modulation: Optional[torch.Tensor] = None,
                       tier_mod: Optional[torch.Tensor] = None,
                       hafb_aux_cond: Optional[torch.Tensor] = None,
                       sigma_s: Optional[torch.Tensor] = None,
                       sigma_r: Optional[torch.Tensor] = None,
                       cond_s: Optional[torch.Tensor] = None,
                       cond_r: Optional[torch.Tensor] = None,
                       control_plan=None):
        """SDS 双链核心检查点包装（2026-12-04）。

        与 _blk_call 同一开关口径（grad_checkpointing / _ckpt_allowed /
        grad_enabled / ckpt_scope），但 SDSCoreBlock 吃两条链、返回 (s, r)
        二元组，故单写一份。只包核心块本体；SRF 回注留在循环里不重算
        （末层零初始化残差，包进去无收益反增重算量）。
        grid / grid_s 是非张量，作为闭包常量捕获，不喂 checkpoint 参数表。

        AHT：sigma_s/sigma_r 为各链独立时钟；cond_s/cond_r 为各链 AdaLN
        条件向量；None 时回退共享 sigma / 纯 LayerNorm（基线）。
        """
        if not ((self.grad_checkpointing
                 and getattr(blk, "_ckpt_allowed", True))
                and torch.is_grad_enabled()):
            return blk(s_tok, r_tok, grid_s, grid, sigma=sigma,
                       ffn_modulation=ffn_modulation, tier_mod=tier_mod,
                       hafb_aux_cond=hafb_aux_cond,
                       sigma_s=sigma_s, sigma_r=sigma_r,
                       cond_s=cond_s, cond_r=cond_r,
                       control_plan=control_plan)
        if self.ckpt_scope == "ffn_only":
            return blk(s_tok, r_tok, grid_s, grid, sigma=sigma,
                       ffn_modulation=ffn_modulation, tier_mod=tier_mod,
                       hafb_aux_cond=hafb_aux_cond,
                       sigma_s=sigma_s, sigma_r=sigma_r,
                       cond_s=cond_s, cond_r=cond_r,
                       control_plan=control_plan)

        def _core_fn(_s, _r, _sig, _ffn, _tier, _cond, _ss, _sr, _cs, _cr):
            # control_plan 是控制平面 dataclass（非张量），作为闭包常量捕获，
            # 不传给 checkpoint 的参数表。
            if _outer_ckpt is not None:
                with _outer_ckpt():
                    return blk(_s, _r, grid_s, grid, sigma=_sig,
                               ffn_modulation=_ffn, tier_mod=_tier,
                               hafb_aux_cond=_cond, sigma_s=_ss, sigma_r=_sr,
                               cond_s=_cs, cond_r=_cr, control_plan=control_plan)
            return blk(_s, _r, grid_s, grid, sigma=_sig,
                       ffn_modulation=_ffn, tier_mod=_tier,
                       hafb_aux_cond=_cond, sigma_s=_ss, sigma_r=_sr,
                       cond_s=_cs, cond_r=_cr, control_plan=control_plan)
        return _ckpt.checkpoint(
            _core_fn, s_tok, r_tok, sigma, ffn_modulation, tier_mod,
            hafb_aux_cond, sigma_s, sigma_r, cond_s, cond_r,
            use_reentrant=False, preserve_rng_state=True,
        )

    def _cross_strength_for(self, cross_budget: Optional[torch.Tensor],
                            gidx: int) -> Optional[torch.Tensor]:
        """PAU per-block 跨模态强度：clamp(1+δ, 0, 2)，返回 [B,1,1]。

        δ=0（零初始化/未启用）→ 1.0，乘上去逐值不变，保证 step0 恒等。
        δ<0 可把该块的跨模态注入压到 0；δ>0 最多放大到 2 倍。
        gidx 越界（compiler 块数少于实际块数）→ None，安全退化。
        """
        if cross_budget is None or cross_budget.dim() != 2:
            return None
        if gidx >= cross_budget.shape[1]:
            return None
        s = (1.0 + cross_budget[:, gidx].float()).clamp(0.0, 2.0)
        return s.to(dtype=cross_budget.dtype).view(-1, 1, 1)

    def _ebm_energy_loss(self, s_tok: torch.Tensor,
                         r_tok: torch.Tensor,
                         margin: float = 0.1) -> torch.Tensor:
        """四能量对比损失（layout/object/motion/appearance）。

        数据里没有"负样本视频"，所以负样本用两条自洽构造：
          ① 渲染链加噪：r + 0.5·std(r)·ε（破坏 appearance/motion 一致性）；
          ② 批内错配：batch>1 时把 r 沿 batch 滚动一位（破坏 object/layout 对应）。
        目标：E(正) 低、E(负) 高，hinge margin 0.1。四项等权，返回标量。
        只回传能量头与 s/r 池化摘要，不经过视频主头输出。
        """
        ebm = self.helios_ebm_gate
        # 双链宽度不同（S=1536 / R=2304）：能量投影按 r_dim*2 构造，
        # 先把 s 池化摘要投到 r_dim，保证 pair = r_dim + r_dim = 投影输入宽度。
        s_for_energy = s_tok
        if self._ebm_s_proj is not None and s_tok.shape[-1] != r_tok.shape[-1]:
            _sp = s_tok.mean(dim=1, keepdim=True)          # [B,1,S_dim]
            if _sp.dtype != self._ebm_s_proj.weight.dtype:
                _sp = _sp.to(self._ebm_s_proj.weight.dtype)
            # 直接改用投到 R_dim 的池化摘要（_pooled 再 mean 也不变），
            # 使 pair = R_dim(s) + R_dim(r) = 投影层期望的 r_dim*2。
            s_for_energy = self._ebm_s_proj(_sp)           # [B,1,R_dim]
        with torch.no_grad():
            scale = r_tok.float().std().clamp(min=1e-3)
        noise = torch.randn_like(r_tok) * (0.5 * scale).to(r_tok.dtype)
        r_noisy = r_tok + noise
        e_pos = ebm.forward_energy(s_for_energy, r_tok)
        e_neg = ebm.forward_energy(s_for_energy, r_noisy)
        terms = []
        for k in ("layout", "object", "motion", "appearance"):
            terms.append(torch.relu(margin + e_pos[k].float() - e_neg[k].float()).mean())
        if r_tok.shape[0] > 1:
            r_shift = torch.roll(r_tok, shifts=1, dims=0)
            e_shift = ebm.forward_energy(s_for_energy, r_shift)
            for k in ("layout", "object", "motion", "appearance"):
                terms.append(
                    torch.relu(margin + e_pos[k].float() - e_shift[k].float()).mean())
        loss = torch.stack(terms).mean()
        # 能量尺度锚定：防止四项 MLP 靠整体放大能量刷 hinge，把正样本能量压到 0。
        anchor = torch.stack([e_pos[k].float().pow(2).mean()
                              for k in ("layout", "object", "motion", "appearance")]).mean()
        return loss + 0.01 * anchor

    def _tier_mod_for(self, tier_mod: Optional[torch.Tensor], gidx: int
                      ) -> Optional[torch.Tensor]:
        """按全局 block 序号取金字塔 tier 增量；None 恒等。

        v3.2: 4 个 context/register tokens 也在这里按 tier 注入，保证它们
        不是挂在 bottleneck 外面的死参数，而是逐层进入 AdaLN 条件。
        """
        base = None
        if tier_mod is not None:
            n = tier_mod.shape[1]
            i = _tier_index(gidx, getattr(self, "_n_pau_blocks", self._n_blocks), n)
            base = tier_mod[:, i]
        ctx = getattr(self, "_ctx_tiers", None)
        if ctx is not None:
            j = _tier_index(gidx, getattr(self, "_n_pau_blocks", self._n_blocks),
                            ctx.shape[1])
            c = ctx[:, j]
            base = c if base is None else base + c
        return base

    def _ffn_mod_for(self, ffn_modulation: Optional[torch.Tensor], gidx: int
                     ) -> Optional[torch.Tensor]:
        """从 [B,n_blocks,C] 或 [B,C] 调制中取第 gidx 块；None/N 越界 → None。"""
        if ffn_modulation is None:
            return None
        if ffn_modulation.dim() == 2:
            return ffn_modulation
        if ffn_modulation.dim() == 3 and gidx < ffn_modulation.shape[1]:
            return ffn_modulation[:, gidx]
        return None

    @staticmethod
    def _merge_cond(base: torch.Tensor, *adds: Optional[torch.Tensor]) -> torch.Tensor:
        """四路条件汇流：按给定顺序逐项加法，None 跳过。

        仅做代码合并，不改加法顺序：band_cond → VLM global_cond →
        style_cond → ref_align，与改前逐值等价。

        2026-12-02 dtype 对齐：架构更新后某些新增条件路（fp32 门控/日志量）
        会把 base 提升到 fp32，而下游 ada_embedder 权重是 bf16，PyTorch
        Linear 不接受混合 dtype（mat1 Float / mat2 BFloat16）。在加法前把
        每路对齐到 base.dtype（主干 bf16），逐值等价、仅消除类型提升。
        """
        for a in adds:
            if a is not None:
                if a.dtype != base.dtype:
                    a = a.to(base.dtype)
                base = base + a
        return base

    def _cond(self, t_emb: torch.Tensor, text_emb: torch.Tensor,
              vlm_cond: Optional[torch.Tensor] = None,
              sigma: Optional[torch.Tensor] = None,
              ref_latent: Optional[torch.Tensor] = None,
              grid: Optional[Tuple[int, int, int]] = None,
              style_cond: Optional[torch.Tensor] = None,
              cur_tokens: Optional[torch.Tensor] = None,
              band_cond: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """融合时间步 + 文本 + VLM 全局语义 -> 共享 embedder 输出 e [B,dim]。

        Returns (e, snr_gates):
          e: 全块共享的 6 段调制基（教师式 adaLN）
          snr_gates: [B, n_blocks] 或 None（SNR 分层时逐块缩放条件粒度）
        style_cond / cur_tokens 为 V2-28 两个轻量编码器的可选输入，None 时整条路不进图。
        """
        t = self.t_embed(t_emb)
        c = self.cond_proj(text_emb)
        # 四路条件统一汇流：band_cond → VLM global_cond → style_cond → ref_align，
        # 加法顺序与改前一致（逐值等价）；None 项整条路不进图。
        vlm_add = None
        if self.vlm_injector is not None and vlm_cond is not None:
            vlm_add = self.vlm_injector.global_cond(vlm_cond)
        ref_add = None
        if ref_latent is not None:
            ref_tok = self.patchify(ref_latent).flatten(2).transpose(1, 2)  # [B,Nr,dim]
            if self.ref_align_encoder is not None:
                ctx = cur_tokens if cur_tokens is not None else ref_tok
                ref_add = self.ref_align_encoder(ctx, ref_tok)
            elif self.ref_align and getattr(self, "ref_proj", None) is not None:
                # 旧轻量旁路（向后兼容 tiny/无新编码器配置；ref_proj 默认已删除）
                ref_add = torch.tanh(self.ref_gate).to(ref_tok.dtype) * self.ref_proj(
                    self.ref_norm(ref_tok.mean(dim=1)))
        cond = self._merge_cond(t + c, band_cond, vlm_add, style_cond, ref_add)
        # 兜底：任何一路（含 t_embed/cond_proj 自身）若仍非 embedder dtype，
        # 在进 Linear 前对齐。主干 bf16，此处 cast 逐值等价、只消类型冲突。
        _emb_dtype = self.ada_embedder.embedder[1].weight.dtype
        if cond.dtype != _emb_dtype:
            cond = cond.to(_emb_dtype)
        e_raw = self.ada_embedder(cond)                 # 共享两层 MLP -> [B, 6*dim]
        d = self.cfg.dim
        if e_raw.shape[-1] == self.cond_segments * d:
            e = e_raw.unflatten(-1, (self.cond_segments, d))          # [B,6,dim] 教师同构
        else:
            e = e_raw                                   # 兼容旧 1 段表
        # SNR 分层：sigma 是流匹配噪声级（t_emb 通常由 sigma 编码），无额外标注。
        # 高噪声阶段给粗粒度条件、低噪声阶段给细粒度：用 sigma 经小 MLP 出逐块 gate。
        snr_gates = None
        if self.snr_cond:
            from text_cross_attn import sigma_to_batch
            sig = sigma if sigma is not None else t_emb.mean(dim=-1, keepdim=True)
            # σ 归一化唯一走 sigma_to_batch，不在主干内另写 reshape/device/dtype 口径。
            sig = sigma_to_batch(sig, e)
            # sigma_to_batch 的契约是 float32；snr_mlp 权重随模型是 bf16，
            # 这里只在进入 MLP 前对齐权重 dtype，不把 sigma 本身退回 bf16。
            sig = sig.to(dtype=self.snr_mlp[0].weight.dtype)
            snr_gates = torch.sigmoid(self.snr_mlp(sig))   # [B, n_blocks]
        return e, snr_gates

    def _block_cond(self, e: torch.Tensor, snr_gates: Optional[torch.Tensor],
                    idx: int) -> torch.Tensor:
        """取第 idx 块的实际条件（SNR 分层时逐块缩放）。"""
        if snr_gates is None:
            return e
        g = snr_gates[:, idx:idx + 1]                   # [B,1]
        if e.dim() == 3:                                # [B,6,C] 6 段逐样本调制
            return e * g.unsqueeze(-1)
        return e * g

    def _moe_block_cond(self, e: torch.Tensor, snr_gates: Optional[torch.Tensor],
                        idx: int, c_expert: Optional[torch.Tensor]) -> torch.Tensor:
        """V2-27：在 [inject_start, inject_end] 的 block 上加法注入全局专家条件。

        c_expert = α · top1_expert(e)，α=0 起步 → 严格逐 bit 恒等（回退红线）。
        注入是加法而非 FFN 替换：主干 FFN 恒定保留，无死参数、无 3×FFN 算力。
        """
        cond = self._block_cond(e, snr_gates, idx)
        if c_expert is not None and self.global_moe is not None:
            mo = self.global_moe
            if mo.inject_start <= idx <= mo.inject_end:
                # 2026-11-23：cond 可能是逐块 6 段调制 [B,6,C]，c_expert 是 [B,C]，
                # 直接相加在 batch>1 时会广播崩；沿段轴广播。
                ce = c_expert.unsqueeze(1) if (cond.dim() == 3 and c_expert.dim() == 2) else c_expert
                cond = cond + ce
        return cond

    def _unpatchify_full_head(self, v_tok: torch.Tensor, B0: int,
                              Tt: int, Ht: int, Wt: int) -> torch.Tensor:
        """[B*T, out_dim, Ht, Wt] -> [B, C, T, H, W] for the full head."""
        pt, ph, pw = self.cfg.patch_size
        v = v_tok.permute(0, 2, 3, 1).contiguous()
        v = v.view(B0, Tt, Ht, Wt, pt, ph, pw, self.cfg.out_channels)
        v = v.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
        return v.reshape(B0, self.cfg.out_channels, Tt * pt, Ht * ph, Wt * pw)

    def isara_conv_project(self, feat: torch.Tensor, grid):
        """iREPA 学生侧 Conv2d 投影：[B,N,C] -> [B,N,D]，grid=(T,H,W)。

        官方 iREPA 的 Conv2d 投影作用于学生特征；教师特征只做空间 z-score。
        返回 (projected, new_grid)。
        """
        if self.isara_proj is None:
            raise RuntimeError("[isara] isara_proj 未初始化（cfg.repa_dim=0?）")
        return _irepa_conv_project(feat, self.isara_proj, grid)

    @staticmethod
    def isara_spatial_zscore(feat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """沿 token 维做 per-sample z-score；iREPA 官方 spnorm(zscore) 的等价实现。

        feat: [B,N,D] -> [B,N,D] fp32。教师侧调用时必须先 detach。
        """
        return _irepa_zscore(feat, eps=eps)

    def sara_saliency(self, raw_stu: torch.Tensor, raw_tea: torch.Tensor,
                      text_emb: torch.Tensor) -> torch.Tensor:
        """SARA-lite 文本显著性：用未归一化特征 + 文本算 per-token w。

        官方 SARA 需要 V-JEPA/SAM3.1/Qwen3-VL 的 Stage1 aligner；这里用现有
        pooled b2 文本 embedding 做轻量近似，日志中会明确标注 SARA-LITE。
        raw_tea 应由调用方 detach。
        """
        if self.sara_text_align is None:
            raise RuntimeError("[sara] sara_text_align 未初始化")
        return _sara_saliency(self.sara_text_align, raw_stu, raw_tea, text_emb)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, text_emb: torch.Tensor,
                vlm_hidden: Optional[torch.Tensor] = None, return_aux: bool = False,
                sigma: Optional[torch.Tensor] = None,
                ref_latent: Optional[torch.Tensor] = None,
                style_logits: Optional[torch.Tensor] = None,
                style_tokens: Optional[torch.Tensor] = None,
                backbone_no_grad: bool = False,
                skip_blocks: Optional[List[int]] = None,
                crossmodal_budget: Optional[float] = None,
                ffn_modulation: Optional[torch.Tensor] = None,
                syntax_signals: Optional[dict] = None,
                text_tokens: Optional[torch.Tensor] = None,
                text_mask: Optional[torch.Tensor] = None,
                text_valid: Optional[torch.Tensor] = None,
                semantic_tokens: Optional[torch.Tensor] = None,
                semantic_token_mask: Optional[torch.Tensor] = None,
                feature_pool: Optional[List[torch.Tensor]] = None,
                msp_targets: Optional[torch.Tensor] = None,
                gspx_targets: Optional[torch.Tensor] = None,
                spb_targets: Optional[torch.Tensor] = None,
                compiled_scene=None,
                semantic_plan=None,
                clocks: Optional[Dict[str, torch.Tensor]] = None,
                state_bus: Optional[Dict[str, Any]] = None,
                scene_ast=None, world_state=None, control_plan=None,
                field_tokens: Optional[torch.Tensor] = None,
                field_mask: Optional[torch.Tensor] = None):
        # HSTA-R B 接线：compiled_scene 是 ast_compiler_adapter.CompiledScene（采样前
        # 编译一次），None 时整条 AST 条件路不进图，默认零影响。
        """
        x: [B, C, T, H, W] latent
        t_emb: [B, t_emb_dim]
        text_emb: [B, cond_dim] batch 级文本条件（训练侧应为"文本加载 + dropout 之后"的版本）
        vlm_hidden: [B, L, vlm_dim] Qwen3-VL hidden（可选；给定时走多尺度分层注入）
        sigma: [B,1] 流匹配噪声级（SNR 分层条件用，None 时从 t_emb 推）
        ref_latent: [B,C,T',H',W'] 参考帧 latent（参考残差对齐用，None 时旁路恒等）
        style_logits: [B,E] VLM 风格头下发的 top1 路由 logits（None 时用 MoE 内部 router）
        style_tokens: [B,L,dim] 风格 token（V2-28 风格编码器输入；None 时该路恒等）
        text_tokens: [B,L,3072] 官方 Wan text_embedder 投影后的 UMT5 token 序列；
                     仅 v3 bottleneck text_cross 使用，None 时整条路不进图
        text_mask: [B,L] bool/int 文本 padding mask（True=有效 token）
        semantic_tokens: [B,64,512] UMT5 多层融合语义 token；None 时 Enhanced
                     条件路整段旁路，退回 pooled-only（与旧 ckpt 兼容）
        semantic_token_mask: [B,64] bool，True=该语义桶含真实 token。传给
                     Refiner 的 key_padding_mask、交叉注意力 softmax 屏蔽与
                     pooled mask-aware mean；None 时退化为旧的全 token 口径
        field_tokens: [B,n_fields,3072] 结构化字段槽（ENTITY/APPEARANCE/SPATIAL/
                     ACTION/ORIGINAL_PROMPT 各自一个掩码均值向量）。给定时拼在
                     text_tokens 前面一起进 text_cross 的 K/V，让交叉注意力按
                     字段读取；None 时退回"只有摊平文本 token"的旧口径。
        field_mask: [B,n_fields] bool，True=该字段有真实 token
        crossmodal_budget: float 跨模态注入强度；None 时才允许 PAU 的 cross_budget 接管，
                     训练循环固定传 0.5，所以 PAU 这一路当前仍被覆盖（见 syntax_signals）
        ffn_modulation: [B,n_blocks,C] 或 [B,C] 逐块 FFN 调制；None 恒等。
                     通常来自 PAU 的 ffn_mod，按 gidx 逐块取列，越界自动退化为 None
        syntax_signals: 预计算好的 PAU 输出字典（由调用方传入以避免重复前向）；
                     None 时本 forward 自行调用 syntax_compiler
        compiled_scene: ast_compiler_adapter.CompiledScene；None 时整条 AST 条件路不进图
        feature_pool: 传入 list 则把每层池化特征 append 进去（多尺度对齐/REPA 用）
        backbone_no_grad: 冻结主干且只训 full_head 时，主干不建激活图；Head 照常反传。

        条件字段一致性（2026-12-01 教训）：vlm_hidden / style_tokens / ref_latent /
        crossmodal_budget 都是可选参数，不传不会报错，只会让该路恒等。训练与采样必须
        逐项对齐，否则"同一份权重、两种前向"，出图差异在日志里没有任何痕迹。
        """
        B, C, T, H, W = x.shape
        # σ 统一入口：允许 float/标量/1D/2D；下游 full_head/snr_cond/text gate
        # 一律拿 [B,1]，不再各自假设 sigma 是 tensor。
        if sigma is not None:
            if not torch.is_tensor(sigma):
                sigma = torch.as_tensor(float(sigma), device=x.device, dtype=torch.float32)
            else:
                sigma = sigma.to(device=x.device, dtype=torch.float32)
            if sigma.ndim == 0:
                sigma = sigma.reshape(1, 1)
            elif sigma.ndim == 1:
                sigma = sigma.reshape(-1, 1)
            elif sigma.ndim > 2:
                sigma = sigma.reshape(-1, 1)
            if sigma.shape[0] == 1 and B != 1:
                sigma = sigma.expand(B, 1)
            if sigma.shape[0] != B:
                raise ValueError(f"sigma batch {sigma.shape[0]} != x batch {B}")
        if feature_pool is not None:
            feature_pool.clear()
        # 2026-12-08 结构化字段槽：把 ENTITY/APPEARANCE/SPATIAL/ACTION/ORIGINAL
        # 各自作为一个独立槽，**拼在 text_cross 的 K/V 序列最前面**，让交叉注意力
        # 按字段读取，而不是把结构化解析结果重新摊平成一段文本再全局平均。
        # 只在 text_cross 真正启用且给了字段数据时生效；否则整段旁路（零影响）。
        if self.structured_field_slots is not None and field_tokens is not None:
            _ft = field_tokens
            if _ft.ndim == 2:
                _ft = _ft.unsqueeze(0)
            _ref = text_tokens if text_tokens is not None else x
            _ft = _ft.to(device=x.device, dtype=_ref.dtype)
            _slots, _smask = self.structured_field_slots(_ft, field_mask)
            if text_tokens is None:
                text_tokens = _slots
                text_mask = _smask
            else:
                text_tokens = torch.cat(
                    [_slots.to(text_tokens.dtype), text_tokens], dim=1)
                if text_mask is None:
                    _tm = torch.ones(text_tokens.shape[0],
                                     text_tokens.shape[1] - _slots.shape[1],
                                     device=text_tokens.device, dtype=torch.bool)
                else:
                    _tm = text_mask.to(device=text_tokens.device, dtype=torch.bool)
                    if _tm.ndim == 1:
                        _tm = _tm.unsqueeze(0)
                text_mask = torch.cat([_smask, _tm], dim=1)
        self._ctx_tiers = None
        self._last_repa_feature = None
        self._last_enc_feature = None
        self._last_clsc_feature = None
        self._last_gspx_aux = None
        self._last_gspx_stats = None
        pt, ph, pw = self.cfg.patch_size
        assert T % pt == 0 and H % ph == 0 and W % pw == 0, \
            f"输入 {x.shape} 必须能被 patch_size {self.cfg.patch_size} 整除"

        # 门控时序观测 r_t：原始 latent 相邻帧残差均值，3 帧滑动窗口。
        # 只做监控/门控输入，detach 后不向主干回传梯度。
        frame_res_frames = None
        if self.full_head is not None:
            with torch.no_grad():
                if T > 1:
                    d = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(
                        dim=(1, 3, 4)).float()          # [B,T-1]
                    # 把首帧差分复制到 t=0，使长度恢复到 T；再对时间做
                    # kernel=3 的滑动平均，输出仍为 [B,T]。
                    d_full = torch.cat([d[:, :1], d], dim=1)  # [B,T]
                    d3 = F.pad(d_full.unsqueeze(1), (1, 1), mode="replicate")
                    r = F.avg_pool1d(d3, kernel_size=3, stride=1).squeeze(1)  # [B,T]
                else:
                    r = x.new_zeros(B, 1, dtype=torch.float32)
                frame_res_frames = r.reshape(-1).detach()   # [B*T]

        # 双流 Head 的高流输入：raw xt 的 patch 内高通。只在空间 patch
        # (ph,pw) 上做去均值；当前 patch_size=(1,2,2)。通道顺序铺成
        # [ph,pw,C]，与后续 unpatchify 的 [pt,ph,pw,C] 完全一致。
        pixel_hp = None
        if self.full_head is not None:
            if pt != 1:
                raise RuntimeError("dual high-freq path currently requires patch_t=1")
            hp = x.reshape(B, C, T, H // ph, ph, W // pw, pw)
            hp = hp - hp.mean(dim=(4, 6), keepdim=True)
            hp = hp.permute(0, 2, 3, 5, 4, 6, 1).contiguous()
            hp = hp.reshape(B * T, H // ph, W // pw, ph * pw * C)
            pixel_hp = hp.permute(0, 3, 1, 2).contiguous()   # [B*T, ph*pw*C, H/ph, W/pw]

        # 只训 Head 时，主干不需要保存任何反向激活。no_grad 必须只覆盖主干，
        # 不能包住后面的 full_head，否则输出头也会失去梯度。
        backbone_ctx = torch.no_grad() if backbone_no_grad else nullcontext()
        with backbone_ctx:
            # E1: 抗混叠预滤波（默认关；开启时零门控起步，等价旧模型）
            x_in = self.aa_filter(x) if self.aa_filter is not None else x
            z = self.patchify(x_in)                     # [B, dim, T/pt, H/ph, W/pw]
            if self.patch_sub is not None:
                z = z + self.patch_sub(x).to(dtype=z.dtype)
            z = z.flatten(2).transpose(1, 2)            # [B, N, dim]
            grid = (T // pt, H // ph, W // pw)
            # 局部归纳偏置：patch token 上做 depthwise spatial conv（零门控起步）
            if self.local_conv is not None:
                z = self.local_conv(z, grid)

            # 北大桥只算一次：4096 -> dim，低分辨率用池化、高分辨率用 per-token
            vlm_cond = None
            if self.vlm_injector is not None and vlm_hidden is not None:
                vlm_cond = self.vlm_injector.bridge(vlm_hidden)   # [B, L, dim]

            # 融合版跨模态（图1 拓扑）：压缩摘要 K/V 进每层注意力场。
            # A = VLM(vlm_cond) 持 α 特权；B = 视频 latent 只看 a' 压缩摘要。
            # 放在 _cond 之前，使 A 侧 α 回注能进 global_cond；默认整段不进图。
            cross_kv = None
            if (self.crossmodal is not None
                    and getattr(self.cfg, "a2_crossmodal_in_attn", False)
                    and crossmodal_budget is not None
                    and float(crossmodal_budget) > 0 and vlm_cond is not None):
                alpha = vlm_cond.mean(dim=1)                 # A 私有全局信号
                a_out, cross_kv = self.crossmodal.compute_cross_kv(
                    vlm_cond, z, alpha)
                vlm_cond = (vlm_cond + float(crossmodal_budget)
                            * (a_out - vlm_cond))             # α 沿 A 路径生效

            # V2-28 分层风格条件编码器：风格 token -> 风格条件(加法入 cond) + 路由 logits(喂 MoE)。
            # style_tokens=None 时整条路不进图；外部若显式传 style_logits 则优先用它（覆盖编码器路由）。
            style_cond = None
            # 2026-12-01 B 类修复：不能再用 enabled() 作为入口条件。
            # out_gate 零初始化时 enabled() 恒 False → 编码器永不前向，
            # out_gate 永远拿不到梯度，形成自锁。只要给了 style_tokens 就进图，
            # 由 tanh(out_gate)=0 保证起步恒等，同时让 gate 第一步可学。
            if self.style_encoder is not None and style_tokens is not None:
                style_cond, style_route = self.style_encoder(style_tokens)
                if style_logits is None:
                    style_logits = style_route

            # A1：频带条件只做一次 rfft2，不在 30 个 Block 里逐块 FFT。
            # 输出零初始化；关闭时 band_cond=None，前向与 5200 基线逐 bit 一致。
            band_cond = None
            _hafb_wpt = None      # HAFB 的 WPT 低维摘要 [B,3]（频带条件未开时为 None）
            self._last_band_cond_norm = None
            if self.band_cond_enabled:
                from x0_fourier_band_loss import x0_band_energy_ratios
                _bd = x0_band_energy_ratios(x.detach()).to(
                    dtype=self.band_mlp[0].weight.dtype)
                band_cond = self.band_mlp(_bd)
                _hafb_wpt = _bd
                # 2026-12-07：默认保留 tensor，避免 forward 内 GPU->CPU 同步 /
                # torch.compile graph break；日志端 bcn= 读取时才同步（每 log_every 步一次）。
                # PYRAGATE_DIAG_NORM_EAGER_SYNC=1 可回滚到旧的每步 float() 行为。
                _bcn_norm = band_cond.detach().float().norm(dim=-1).mean()
                self._last_band_cond_norm = (float(_bcn_norm) if _DIAG_NORM_EAGER_SYNC
                                            else _bcn_norm)

            # 2026-12-02 HAFB 条件路由器：WPT 频带比(3) + FSDTCWPT 紧凑统计(9)。
            # FSDTCWPT 无可学习参数，detach 后只作条件；不改变任何输出路径。
            _hafb_cond = None
            _hparts = []
            if _hafb_wpt is not None:
                _hparts.append(_hafb_wpt)
            self._last_fsd_cond = None
            if self.fsdtcwpt is not None:
                _fs = self.fsdtcwpt(x.detach())
                _fsc = _fs["cond"]                    # [B,T,9] 或 [B,9]
                self._last_fsd_cond = _fsc.detach()
                _hparts.append(_fsc)
            if _hparts:
                if len(_hparts) == 1:
                    _hafb_cond = _hparts[0]
                else:
                    _ref = _hparts[-1]
                    _al = []
                    for _p in _hparts:
                        if _p is _ref:
                            _al.append(_p)
                        elif _p.dim() == 2 and _ref.dim() == 3:
                            _al.append(_p[:, None, :].expand(-1, _ref.shape[1], -1))
                        elif _p.dim() == 3 and _ref.dim() == 2:
                            _al.append(_p.mean(dim=1))
                        else:
                            _al.append(_p)
                    _hafb_cond = torch.cat(_al, dim=-1)
                _hafb_cond = _hafb_cond.to(dtype=x.dtype)

            e, snr_gates = self._cond(t_emb, text_emb, vlm_cond, sigma, ref_latent, grid,
                                      style_cond=style_cond, cur_tokens=z,
                                      band_cond=band_cond)

            # UMT5-XXL Enhanced：语义 token 真进前向。refined token 作为 K/V 被
            # latent token 交叉注意力消费；pooled 分支进 AdaLN 条件。
            # semantic_tokens=None 或 injector 未构造时整段旁路（严格旧路径）。
            if (self.semantic_token_injector is not None
                    and semantic_tokens is not None):
                z, _sem_cond = self.semantic_token_injector(
                    z, semantic_tokens, token_mask=semantic_token_mask)
                if _sem_cond is not None:
                    e = e + _sem_cond.unsqueeze(1).to(dtype=e.dtype)

            # HSTA-R B 接线①：CompiledScene object slots -> 主干条件（零门控起步）。
            # compiled_scene=None 或模块未启用时整段不进图；gate=0 时严格恒等。
            if self.ast_scene_inject is not None and compiled_scene is not None:
                e = self.ast_scene_inject(compiled_scene, e)

            # HELIOS-X HX1：UEIR 帧实体编译产物 -> 零门控条件增量（step0 逐值恒等）。
            if self.hx_ext is not None:
                e = self.hx_ext.apply_to_condition(e, grid)

            # PAU-DiT 语法平面：默认不实例化 → 全零信号 → 逐值等价主线。
            # _vlm_intent 这里是 NorthBridge 的 pooled 输出（宽 dim=3072），
            # 而编译器 intent 层按 4096 建；补零适配在 SyntaxCompiler 内部完成，
            # 见 __init__ 处的维度契约注释。传原始宽度即可，不要在这里 pad。
            self._syn_tier = None
            self._last_syntax_aux = None
            # PAU 的 per-block 跨模态强度（None = 本步不加调制，等价旧路径）。
            self._cross_budget_per_block = None
            # EBM 四能量对比损失（None = 本步不产生，训练 patch 会跳过）。
            self._last_ebm_aux = None
            # MSP 掩码建模辅助损失（None = 本步不产生或未给 targets）。
            self._last_msp_aux = None
            if self.syntax_compiler is not None:
                if syntax_signals is None:
                    _cond_vec = e.mean(dim=1) if e.dim() == 3 else e
                    _vlm_intent = (vlm_cond.mean(dim=1)
                                   if vlm_cond is not None else None)
                    syntax_signals = self.syntax_compiler(
                        _cond_vec, sigma=sigma, vlm_intent=_vlm_intent,
                        threshold=getattr(self.cfg, "pau_skip_threshold", 0.0))
                # aux loss 是编译器自己的监督图，必须带梯度取出；其余控制信号
                # 才 detach 后注入主干。aux 不进主干的 detach 字典。
                if isinstance(syntax_signals, dict):
                    self._last_syntax_aux = syntax_signals.pop("aux_loss", None)
                # 辅助控制平面信号：注入主干前 detach，切断编译器 <-> 主干/文本 的
                # 跨路径梯度；编译器参数 requires_grad 不变，专用 aux loss 接入后
                # 仍可学习。非张量值（skip_blocks 整数表等）原样保留。
                syntax_signals = {
                    k: (v.detach() if torch.is_tensor(v) else v)
                    for k, v in syntax_signals.items()}
                self._syn_tier = syntax_signals["tier_mod"]
                if skip_blocks is None:
                    skip_blocks = syntax_signals["skip_blocks"]
                if ffn_modulation is None:
                    ffn_modulation = syntax_signals["ffn_mod"]
                # 2026-12-02 PAU budget 融合（用户拍板：不是覆盖，是分工）。
                # A 侧 α 回注混合系数仍用调用方给的固定值（训练=0.5），不动；
                # PAU 的 per-block cross_budget 改为调制 B 侧跨模态 K/V 注入强度：
                #   strength_i = clamp(1 + cross_budget[:, i], 0, 2)
                # 零初始化时 cross_budget≡0 → strength≡1 → 与未接 PAU 逐值等价；
                # 训练后 PAU 可逐块把跨模态压到 0（该块不注入）或放到 2 倍。
                # 只在调用方没给 budget（None）时，才用 PAU 均值当绝对 budget，
                # 保持旧调用方的语义。
                if crossmodal_budget is None:
                    _cb = float(syntax_signals["cross_budget"].mean())
                    crossmodal_budget = _cb if _cb > 0 else None
                else:
                    self._cross_budget_per_block = syntax_signals["cross_budget"]

            # a2_v2 语义层接线（图1/非对称特权）：crossmodal 默认不实例化；
            # 仅当 a2_crossmodal=True 且 ASTree 下发 budget>0 且 VLM 条件存在时消费。
            # 用 vlm_cond 作模态 A（α 特权方）、latent token z 作模态 B。
            if (self.crossmodal is not None and cross_kv is None
                    and crossmodal_budget is not None
                    and float(crossmodal_budget) > 0 and vlm_cond is not None):
                # 旧路径（a2_crossmodal_in_attn=False）：一次性 token 融合，向后兼容。
                alpha = e.mean(dim=1) if e.dim() == 3 else e     # [B,dim] 特权信号
                z_orig = z
                _, z = self.crossmodal(vlm_cond, z, alpha)
                z = z_orig + float(crossmodal_budget) * (z - z_orig)  # budget 插值

            # V2-27 全局条件 MoE：全模型算一次 c_expert [B,dim]，再按 gidx 加法注入。
            # 处理的是条件向量（长度 dim=3072）而非 990 token，算力开销 ≈ 0。
            c_expert = None
            if self.global_moe is not None:
                c_expert = self.global_moe(e.mean(dim=1) if e.dim() == 3 else e,
                                           style_logits=style_logits)

            # 2026-11-29 MRSE-UDiT：encoder 之前的多分辨率空间交换（默认关）。
            # z: [B,N,dim] -> [B*Tt,dim,Ht,Wt] -> MRSE -> 展回。零门控严格恒等。
            self._last_mrse_aux = None
            # UAAP E6 统一可靠性图辅助输出（训练期 loss 用），每步先清空。
            self._last_uaap_aux = None
            self._last_uaap_grid = None
            if self.mrse is not None:
                Tt, Ht, Wt = grid
                v = z.view(B, Tt, Ht, Wt, self.cfg.dim).permute(0, 1, 4, 2, 3)
                v = v.reshape(B * Tt, self.cfg.dim, Ht, Wt)
                _te = None
                if getattr(self.mrse.cfg, "reliability", None) is not None and \
                        getattr(self.mrse.cfg, "use_timestep", False):
                    _te = t_emb.unsqueeze(1).expand(B, Tt, -1).reshape(B * Tt, -1)
                v2, _maux = self.mrse(v, t_emb=_te)
                z = v2.reshape(B, Tt, self.cfg.dim, Ht, Wt).permute(0, 1, 3, 4, 2)
                z = z.reshape(B, Tt * Ht * Wt, self.cfg.dim)
                if _maux:
                    self._last_mrse_aux = _maux
                    self._last_mrse_grid = grid

            # 全局 block 序号：encoder -> bottleneck -> decoder
            gidx = 0
            # AST 只能软跳非关键块；文本 cross/AdaLN 关键块强制保护。
            _skip = set(skip_blocks or ()) - set(self._protected_blocks)


            if self.sds:
                # ===== HELIOS-X SDS（Single-Dual-Single）=====
                # Stage A 共享前段(enc 前 N 层) -> Stage B 非对称窄双链核心
                # (低秩跨链通信) -> Stage C 共享后段(dec 后 N 层) -> full_head。
                # 双链是计算分工，不是参数翻倍；总参数受 3.999B 硬上限约束。
                Tf, Hf, Wf = (int(grid[0]), int(grid[1]), int(grid[2]))
                # 2026-11-30 N2 修复：s_grid 不能在构造期写死 (7,12)，
                # 否则 32x48 等非 14x24 fine 网格会因 Ns != Tf*Hc*Wc 直接崩。
                # 由实际输入 grid 推导，并用 PatchMerge3D 返回的 grid 兜底。
                if Hf % 2 or Wf % 2:
                    raise ValueError(
                        f"SDS 要求 fine 网格 H/W 均为偶数（s=2 coarse），得到 grid={grid}")
                # --- Stage A: Shared Stem（复用 enc_blocks 前 N 层，全 dim）---
                _stem_n = len(self.enc_blocks)
                for i, blk in enumerate(self.enc_blocks):
                    if gidx not in _skip:
                        z = self._blk_call(blk, z,
                                           self._moe_block_cond(e, snr_gates, gidx, c_expert),
                                           grid, sigma=sigma,
                                           ffn_modulation=self._ffn_mod_for(ffn_modulation, gidx),
                                           tier_mod=self._tier_mod_for(self._syn_tier, gidx),
                                           cross_kv=cross_kv, text_tokens=text_tokens,
                                           text_mask=text_mask, text_valid=text_valid,
                                           cross_strength=self._cross_strength_for(
                                               self._cross_budget_per_block, gidx))
                    # REPA tap：共享前段第 repa_layer 层 token 特征（教师侧离线 DINOv2）。
                    # 2026-12-08：tap 不再依赖 repa_proj 是否构造——iSARA 的
                    # _compute_isara_loss 消费此 tap 配 isara_proj，删掉死权重后仍需产出。
                    if (int(getattr(self.cfg, "repa_dim", 0) or 0) > 0
                            and i == int(getattr(self.cfg, "repa_layer", 4))):
                        self._last_repa_feature = z
                    # CLSC-lite 浅层教师 tap（独立于 REPA，避免师生同为最后一层）。
                    if i == self._clsc_tap_layer:
                        self._last_clsc_feature = z
                    gidx += 1
                self._last_enc_feature = z
                # --- Stem -> Dual Core：S 降到 coarse，R 保持 fine，分叉到两条窄链 ---
                z_coarse, grid_c = self.sds_coarse_merge(z, grid)
                # grid_c = (Tf, Hf//2, Wf//2)，来自真实分块；SDSUnify 只需 (Hc, Wc)。
                grid_s = (int(grid_c[0]), int(grid_c[1]), int(grid_c[2]))
                Hc, Wc = grid_s[1], grid_s[2]
                s_tok, r_tok = self.sds_merge(z_coarse, z)
                # --- MSP：语义计划在双链入口注入（文档 §三：把语义槽从输出端
                # 移到中段）。targets 只在训练期由 msm_encoder(干净 latent) 提供，
                # 内部已 detach；推理期 targets=None → 纯预测路径。
                # 三个注入投影末层零初始化 → step0 对 s/r/cond 均严格恒等。
                _srf_cond = None
                if self.gspx is not None:
                    _gsp_out = self.gspx(
                        e.mean(dim=1) if e.dim() == 3 else e,
                        sigma=sigma, targets=gspx_targets)
                    s_tok = s_tok + _gsp_out["d_s"]
                    r_tok = r_tok + _gsp_out["d_r"]
                    _srf_cond = _gsp_out["d_cond"]
                    self._last_gspx_aux = _gsp_out["aux_loss"]
                    self._last_gspx_stats = _gsp_out["stats"]
                if self.msp is not None:
                    _msp_out = self.msp(
                        e.mean(dim=1) if e.dim() == 3 else e,
                        sigma=sigma,
                        targets=msp_targets,
                        inject_scale=float(getattr(self.cfg, "msp_inject_scale", 1.0)))
                    s_tok = s_tok + _msp_out["d_s"]
                    r_tok = r_tok + _msp_out["d_r"]
                    _srf_cond = (_msp_out["d_cond"] if _srf_cond is None
                                  else _srf_cond + _msp_out["d_cond"])
                    if self.training and torch.is_grad_enabled():
                        self._last_msp_aux = _msp_out["aux_loss"]
                # 2026-12-02 候选架构注入（全部 opt-in）：共享 S-R 投影 /
                # 世界状态直连 / SPB 计划 token，经 NASR（若启用）加权。
                # 三层都零初始化 + 默认关闭，关闭时这段只做几次属性判空。
                self._last_nasr_route = None
                self._last_sds_hwm_diag = None
                self._last_spb_aux = None
                self._last_plan_diag = None
                if (self.sr_shared_proj is not None or self.sds_hwm_bridge is not None
                        or self.spb is not None or self.plan_cond is not None):
                    _cp = e.mean(dim=1) if e.dim() == 3 else e
                    # 2026-12-03 通信优化：null 判定与 σ 原先是两次 GPU→CPU 同步。
                    # 合并成一次 2 元张量取回，语义完全不变（仍是全零文本 ⇒ uncond）。
                    if text_emb is None:
                        _is_null = True
                        _sig = 0.5 if sigma is None else float(sigma.detach().float().mean())
                    else:
                        _probe = torch.stack((
                            text_emb.detach().float().abs().max(),
                            (sigma.detach().float().mean()
                             if sigma is not None
                             else text_emb.detach().float().new_full((), 0.5)),
                        ))
                        _pv = _probe.tolist()
                        _is_null = (_pv[0] == 0.0)
                        if os.environ.get("GRAD_PROBE") == "1":
                            print(f"[inj-probe] is_null={_is_null} "
                                  f"text_absmax={_pv[0]:.5f} sigma={_pv[1]:.4f} "
                                  f"grad_on={torch.is_grad_enabled()} "
                                  f"training={self.training}", flush=True)
                        _sig = float(_pv[1])
                    _avail = {
                        "global": self.sr_shared_proj is not None,
                        "state": self.sds_hwm_bridge is not None,
                        "spb": self.spb is not None,
                        # 2026-12-03：plan 组原先要求 semantic_plan 非 None，
                        # 训练集没有计划 → 该组恒不可用 → gain 恒 0 → 模块永不训练。
                        # 现在缺计划时用 text→world_state 伪状态，故只要模块在就可注入。
                        "plan": self.plan_cond is not None,
                        "local": compiled_scene is not None,
                        "event": False,
                        "geometry": False,
                    }
                    _w_s: dict = {}
                    _w_r: dict = {}
                    if self.nasr is not None:
                        _route = self.nasr(
                            sigma=_sig, availability=_avail,
                            confidence=0.5,
                            task=("uncond" if _is_null else "cond"),
                            # None => NASR 走 internal_counter 并在 diag 标 step_source，
                            # 不再把缺失步号静默当成 0 导致 warmup 永远不增长。
                            step=getattr(self, "_train_step", None))
                        self._last_nasr_route = _route.to_dict()
                        _w_s = dict(_route.for_chain("s"))
                        _w_r = dict(_route.for_chain("r"))
                    else:
                        # 未接 NASR：不做噪声自适应，全尺度注入（仍受 SR 条件配置约束）
                        _w_s = {"global": 1.0, "state": 1.0, "spb": 1.0, "plan": 1.0}
                        _w_r = {"global": 1.0, "state": 1.0, "spb": 1.0, "plan": 1.0}
                    if not _is_null:
                        # 2026-12-03 修复：原实现用 float(...) 取 gain，等价 detach，
                        # NASR 的路由参数永远拿不到梯度。改为保留张量形态；
                        # 被门控挡掉时返回 None，调用点统一用 `is not None` 判断。
                        def _gain(chain: str, group: str, kind: str):
                            if _is_null:
                                return None
                            raw = (_w_s if chain == "s" else _w_r).get(group, 0.0)
                            if (self.sr_cond is not None
                                    and not self.sr_cond.allows(chain, kind)):
                                return None
                            if torch.is_tensor(raw):
                                if float(raw.detach()) == 0.0:
                                    return None
                                return raw
                            g = float(raw)
                            return None if g == 0.0 else g

                        # 伪世界状态：训练集无 plan/scene 时由文本生成，
                        # 保证 plan_cond / sds_hwm_bridge 真正进入计算图。
                        _ws_real = (getattr(semantic_plan, "world_state", None)
                                    if semantic_plan is not None else None)
                        _enc_real = getattr(self.ast_scene_inject,
                                            "_last_world_encoding", None)
                        _pseudo_ws = None
                        if (self.text_state_proj is not None
                                and (_ws_real is None or _enc_real is None)):
                            _wt = self.text_state_proj[0].weight.dtype
                            _st = self.text_state_proj(_cp.to(_wt))
                            _mk = torch.ones(_st.shape[0], 1,
                                             device=_st.device, dtype=_st.dtype)
                            _pseudo_ws = _PseudoWorldState(_st.unsqueeze(1), _mk)
                        if os.environ.get("GRAD_PROBE") == "1":
                            def _fv(x):
                                return round(float(x.detach()) if torch.is_tensor(x)
                                             else float(x), 5)
                            print(f"[inj-probe] pseudo_ws={_pseudo_ws is not None} "
                                  f"w_s={ {k: _fv(v) for k, v in _w_s.items()} } "
                                  f"w_r={ {k: _fv(v) for k, v in _w_r.items()} } "
                                  f"sr_cond_allows_plan_s="
                                  f"{self.sr_cond.allows('s', 'plan') if self.sr_cond else None} "
                                  f"sr_cond_allows_state_s="
                                  f"{self.sr_cond.allows('s', 'state') if self.sr_cond else None}",
                                  flush=True)

                        if self.sr_shared_proj is not None:
                            _p_s, _p_r = self.sr_shared_proj(_cp)
                            _gs = _gain("s", "global", "plan")
                            _gr = _gain("r", "global", "plan")
                            if _gs is not None:
                                s_tok = s_tok + _gs * _p_s.unsqueeze(1).to(s_tok.dtype)
                            if _gr is not None:
                                r_tok = r_tok + _gr * _p_r.unsqueeze(1).to(r_tok.dtype)
                        if self.sds_hwm_bridge is not None:
                            _enc = _enc_real if _enc_real is not None else _pseudo_ws
                            if _enc is not None:
                                _b_s, _b_r = self.sds_hwm_bridge(_enc)
                                _gs = _gain("s", "state", "state")
                                _gr = _gain("r", "state", "state")
                                if _gs is not None:
                                    s_tok = s_tok + _gs * _b_s.unsqueeze(1).to(s_tok.dtype)
                                if _gr is not None:
                                    r_tok = r_tok + _gr * _b_r.unsqueeze(1).to(r_tok.dtype)
                                self._last_sds_hwm_diag = self.sds_hwm_bridge.diagnostics()
                        if self.spb is not None and text_emb is not None:
                            # 2026-12-08 L2 隔离：SPB.token_proj 期望 Qwen3-VL 4096 维 token，
                            # 而 L2 的 text_tokens 是 Wan 3072 维序列，只服务 text_cross。
                            # 传 None 保持 SPB 原有 pooled 路（其 token_proj 仍是死参数，
                            # 待用户拍板删除），不在此处混用两套维度。
                            _spb_out = self.spb(text_emb, tokens=None,
                                                targets=spb_targets,
                                                token_mask=text_mask)
                            if _spb_out.chain_deltas is not None:
                                _sd_s, _sd_r = _spb_out.chain_deltas
                                _gs = _gain("s", "spb", "plan")
                                _gr = _gain("r", "spb", "plan")
                                if _gs is not None:
                                    s_tok = s_tok + _gs * _sd_s.unsqueeze(1).to(s_tok.dtype)
                                if _gr is not None:
                                    r_tok = r_tok + _gr * _sd_r.unsqueeze(1).to(r_tok.dtype)
                            if _spb_out.loss is not None:
                                self._last_spb_aux = _spb_out.loss
                        if self.plan_cond is not None:
                            # 有真计划用真计划；没有则用文本派生的伪世界状态。
                            # 两者都走同一个 world_state 只读视图，不另建几何状态。
                            _plan_in = semantic_plan
                            if _plan_in is None and _pseudo_ws is not None:
                                _plan_in = _PseudoPlan(_pseudo_ws)
                            if _plan_in is not None:
                                _po = self.plan_cond(_plan_in)
                                _gs = _gain("s", "plan", "plan")
                                _gr = _gain("r", "plan", "plan")
                                if _gs is not None:
                                    s_tok = s_tok + _gs * _po.delta_s.unsqueeze(1).to(s_tok.dtype)
                                if _gr is not None:
                                    r_tok = r_tok + _gr * _po.delta_r.unsqueeze(1).to(r_tok.dtype)
                                self._last_plan_diag = _po.diagnostics
                    else:
                        # 严格 Null：SPB 仍要被判空路径覆盖（不注入），但保留 loss 供审计
                        if self.spb is not None and text_emb is not None:
                            # 2026-12-08 L2 隔离：SPB.token_proj 期望 Qwen3-VL 4096 维 token，
                            # 而 L2 的 text_tokens 是 Wan 3072 维序列，只服务 text_cross。
                            # 传 None 保持 SPB 原有 pooled 路（其 token_proj 仍是死参数，
                            # 待用户拍板删除），不在此处混用两套维度。
                            _spb_out = self.spb(text_emb, tokens=None,
                                                targets=spb_targets,
                                                token_mask=text_mask)
                            if _spb_out.loss is not None:
                                self._last_spb_aux = _spb_out.loss
                # --- Stage B: 双链核心（低秩跨链通信）---
                # PAU 控制信号必须在这里显式透传：SDSCoreBlock 本身支持
                # ffn_modulation / tier_mod，但旧调用点没传，于是 PAU 算出的
                # 控制只能作用在 stem/tail 单链块，进不到双链核心（2026-12-01 修）。
                # _ffn_mod_for / _tier_mod_for 在 gidx 越界时返回 None，
                # 表示"该块不加调制"，属安全退化而不是报错。
                _n_core = len(self.sds_core)
                # 2026-12-06 USCC：每个去噪步编译一次 ControlPlan（batch 共享）。
                # 无 AST / 世界状态时返回 neutral plan，SCF 仍按事件路由工作。
                _control_plan = control_plan
                if _control_plan is None and getattr(self, "uscc", None) is not None:
                    _control_plan = self.uscc.compile(
                        ast=scene_ast, world=world_state, sigma=sigma,
                        grid=grid, batch=int(x.shape[0]), device=x.device)
                for _k, _blk in enumerate(self.sds_core):
                    _ffn_core = (self._ffn_mod_for(ffn_modulation, gidx)
                                 if ffn_modulation is not None else None)
                    _tier_core = (self._tier_mod_for(self._syn_tier, gidx)
                                  if self._syn_tier is not None else None)
                    # AHT：按链/阶段取独立时钟；clocks=None（基线）→ 两者 None，
                    # 块内回退共享 sigma，前向逐 bit 等价旧版。
                    if clocks is not None and _aht_strand_sigma is not None:
                        _stage = _k / max(1, _n_core - 1)
                        _sig_s = _aht_strand_sigma(clocks, "s")
                        _sig_r = _aht_strand_sigma(clocks, "r", _stage)
                    else:
                        _sig_s = _sig_r = None
                    # per-strand AdaLN 条件：共享条件 e 池化 + 链时钟零初始化偏置。
                    # aht_clock_emb 为 None（基线/未启用）→ 条件 None，纯 LayerNorm。
                    _cond_s = _cond_r = None
                    if _sig_s is not None and getattr(self, "aht_clock_emb", None) is not None:
                        _pe = e.mean(dim=1) if e.dim() == 3 else e
                        _cond_s = _pe + self.aht_clock_emb(_sig_s)
                        _cond_r = _pe + self.aht_clock_emb(_sig_r)
                    s_tok, r_tok = self._sds_core_call(
                        _blk, s_tok, r_tok, grid_s, grid, sigma=sigma,
                        ffn_modulation=_ffn_core, tier_mod=_tier_core,
                        hafb_aux_cond=_hafb_cond,
                        sigma_s=_sig_s, sigma_r=_sig_r,
                        cond_s=_cond_s, cond_r=_cond_r,
                        control_plan=_control_plan)
                    # SRF：每轮把"刚形成"的双链表征摘要回注——不是输出端修正。
                    # Δs 只进 Structure 链、Δr 只进 Rendering 链、Δcond 累积后给
                    # tail 的逐块条件。末层零初始化 → step0 严格恒等。
                    if self.srf is not None:
                        _ds, _dr, _dc, _ = self.srf(
                            s_tok, r_tok, grid_s, grid, sigma=sigma)
                        s_tok = s_tok + _ds
                        r_tok = r_tok + _dr
                        _srf_cond = _dc if _srf_cond is None else _srf_cond + _dc
                    gidx += 1
                # HSTA-R B 接线②③：Structure 时间状态摘要 + EBM 跨链一致性（默认全关）
                if self.helios_struct_mem is not None:
                    # s_tok [B,N,Sdim] -> 池化摘要 [B,Sdim] -> 无状态 slot 更新;
                    # 每步重建 state（不跨去噪步缓存，避免错误记忆污染，符合 §9.2 纠错）。
                    mem = self.helios_struct_mem
                    mem.reset()
                    s_sum = s_tok.mean(dim=1)
                    state = mem(s_sum)                       # [B,S,Sdim]
                    # N1 修复：输出门 tanh(0)=0 起步，严格恒等；不打开时零影响 S 链。
                    s_tok = s_tok + torch.tanh(mem.out_gate).to(s_tok.dtype) * state.mean(dim=1, keepdim=True)
                if self.helios_ebm_gate is not None:
                    # s/r 链宽不同：s 摘要投到 r_dim 后算一致性校正，只作用于 r 链；
                    # s 链保持自身表示（避免跨维相加破坏结构状态）。
                    # dtype 对齐：FRESH 模块权重在 bf16 主干下为 bf16，
                    # 上游 s_tok 若因门控 fp32 提升，进 Linear 前对齐避免混合 dtype。
                    _s_pool = s_tok.mean(dim=1, keepdim=True)
                    if _s_pool.dtype != self._ebm_s_proj.weight.dtype:
                        _s_pool = _s_pool.to(self._ebm_s_proj.weight.dtype)
                    _s_aligned = self._ebm_s_proj(_s_pool)
                    _r_sum = r_tok.mean(dim=1, keepdim=True)
                    if _r_sum.dtype != _s_aligned.dtype:
                        _r_sum = _r_sum.to(_s_aligned.dtype)
                    _g = torch.tanh(self.helios_ebm_gate.infer_gate).to(_s_aligned.dtype)
                    r_tok = r_tok + _g * (_s_aligned - _r_sum)
                    # 四能量对比损失：只在训练态生成，供 train_staged 加到主 loss。
                    if (self.training and torch.is_grad_enabled()
                            and getattr(self.helios_ebm_gate, "with_energy", False)):
                        self._last_ebm_aux = self._ebm_energy_loss(s_tok, r_tok)
                    else:
                        self._last_ebm_aux = None
                self._last_sds_struct = s_tok
                self._last_sds_render = r_tok
                # --- Dual Core -> Tail：汇聚回统一 dim ---
                z = self.sds_unify(s_tok, r_tok, grid, (Hc, Wc))
                # --- Stage C: Shared Tail（复用 dec_blocks 后 N 层，全 dim）---
                for blk in self.dec_blocks:
                    if gidx not in _skip:
                        _tail_cond = self._moe_block_cond(e, snr_gates, gidx, c_expert)
                        # SRF/MSP 累积的语义反馈并入逐块条件（[B,1,dim] 可广播到
                        # [B,6,C] 的分段调制）。None 时逐值等价旧路径。
                        if _srf_cond is not None:
                            _tail_cond = _tail_cond + _srf_cond
                        z = self._blk_call(blk, z,
                                           _tail_cond,
                                           grid, sigma=sigma,
                                           ffn_modulation=self._ffn_mod_for(ffn_modulation, gidx),
                                           tier_mod=self._tier_mod_for(self._syn_tier, gidx),
                                           cross_kv=cross_kv, text_tokens=text_tokens,
                                           text_mask=text_mask, text_valid=text_valid,
                                           cross_strength=self._cross_strength_for(
                                               self._cross_budget_per_block, gidx))
                    gidx += 1
                if feature_pool is not None:
                    feature_pool.append(z.mean(dim=1))
                # 空间专项块 / 轻量算子照常（在 if 块外共用）

            elif self.helios_full:
                # ===== HELIOS-X 完整双螺旋（蓝图 §3 字面实现）=====
                # 两条等地位链全程并行：S(coarse 7x12) / R(fine 14x24)，
                # 双向稀疏耦合 + C接口 + 共同约束 unified x0。
                Tf, Hf, Wf = grid                       # fine: 真实 token 网格
                # 分叉：R = 当前 fine token；S = fine 下采样到 coarse。
                # 2026-12-01 P1 修复：coarse 网格直接取 merge 返回的 s_grid，
                # 不再用固定的 self.helios_full_grid，避免非 14x24 fine 网格崩。
                r_tok = z
                s_tok, s_grid = self.helios_merge_full(z, grid)
                _sg = tuple(s_grid)
                if len(_sg) == 3:
                    Hc, Wc = int(_sg[1]), int(_sg[2])
                else:
                    Hc, Wc = int(_sg[0]), int(_sg[1])
                grid_s = (Tf, Hc, Wc)
                # 跨链接口 C
                c_state = self.helios_C(None, s_tok, r_tok)
                for _k, _blk in enumerate(self.helios_full_blocks):
                    # 结构链低频更新：非更新轮只做耦合读取，不重算全局注意力
                    _struct_round = ((_k + 1) % int(getattr(self.cfg, 'helios_full_struct_update_every', 2))) == 0
                    if _struct_round or _k == 0:
                        s_tok, r_tok = _blk(s_tok, r_tok, c_state, grid_s, grid, sigma=sigma)
                    else:
                        # 低频轮：跨轮截断 BPTT（不是「冻结参数」——本层参数
                        # 仍从 r 链与自身输出拿梯度），只为省掉跨轮反传的激活。
                        # 2026-12-01 1.3：是否 detach 做成 cfg 开关，默认保持
                        # 旧语义 True，便于做「全 BPTT」对照消融。
                        _s_in = (s_tok.detach()
                                 if bool(getattr(self.cfg,
                                                 "helios_full_struct_detach", True))
                                 else s_tok)
                        s_tok, r_tok = _blk(_s_in, r_tok, c_state, grid_s, grid, sigma=sigma)
                    # C_{k+1}=F_C(S_{k+1},R_{k+1})
                    c_state = self.helios_C(c_state, s_tok, r_tok)
                self._last_helios_struct = s_tok
                self._last_helios_render = r_tok
                self._last_helios_C = c_state
                # 共同约束 unified x0：结构 coarse 上采样的残差 + 渲染 fine 残差
                # 写到 z 上，后续 full_head/后处理链路完全复用
                x0_res = self.helios_x0(s_tok, r_tok, s_grid=(Hc, Wc),
                                        r_grid=(Hf, Wf), sigma=sigma)
                # 把 unified x0 (latent [B,C,T,H,W]) 投影回 token 空间作为残差注入
                _res_lat = x0_res.permute(0, 2, 3, 4, 1).reshape(B, Tf * Hf * Wf, -1)
                z = z + self.helios_res_proj(_res_lat.to(z.dtype))
                # 关键 tap：让训练侧 loss 仍读得到主干特征
                self._last_enc_feature = z
                if feature_pool is not None:
                    feature_pool.append(z.mean(dim=1))
            else:
                # encoder + skip 收集（低分辨率段：共享 embedder 输出 e 已含全局 cond）
                skip_feats = []
                for i, blk in enumerate(self.enc_blocks):
                    if gidx not in _skip:
                        z = self._blk_call(blk, z, self._moe_block_cond(e, snr_gates, gidx, c_expert),
                                           grid, sigma=sigma,
                                           ffn_modulation=self._ffn_mod_for(ffn_modulation, gidx),
                                           tier_mod=self._tier_mod_for(self._syn_tier, gidx),
                                           cross_kv=cross_kv,
                                           text_tokens=text_tokens,
                                           text_mask=text_mask,
                                           text_valid=text_valid)
                    if (int(getattr(self.cfg, "repa_dim", 0) or 0) > 0
                            and i == int(getattr(self.cfg, "repa_layer", 8))):
                        # 只存 tap，不在模型里算 DINOv2；训练侧对 x0/真实帧算 target。
                        # 2026-12-08：同上，tap 不依赖 repa_proj 构造（iSARA 消费）。
                        self._last_repa_feature = z
                    if i == self._clsc_tap_layer:
                        self._last_clsc_feature = z
                    skip_feats.append(z)
                    gidx += 1
                    if self.merges is not None and i < len(self.merges):
                        z, grid = self.merges[i](z, grid)
                # 2026-12-09 多层语义重读①：encoder 末端重读原始 token。
                z = self._sem_reread(z, semantic_tokens, semantic_token_mask,
                                     "enc_end", sigma=sigma)
                # 多 σ 一致性 tap：encoder 末端、进入 bottleneck 前的 token 特征。
                self._last_enc_feature = z
                if feature_pool is not None:
                    feature_pool.append(z.mean(dim=1))

                # 2026-11-30 HELIOS-X：Structure 旁路。从 encoder 末端 fine token
                # 下采样到 middle(7x12)，跑轻量结构块，产出 (ck,cv) 供 bottleneck cross-attn。
                # Rendering 主链 = 现有主干本身；两者在 bottleneck 稀疏耦合。
                _helios_kv = None
                if self.helios_struct is not None:
                    Tf, Hf, Wf = grid
                    zs, sgrid = self.helios_merge(z, grid)   # fine -> middle，N 缩 4 倍
                    for _sblk in self.helios_struct:
                        zs = _sblk(self.helios_struct_norm(zs), grid=sgrid, sigma=sigma)
                    _hg, _hw = self.helios_struct_grid
                    _g = torch.tanh(self.helios_gate).to(zs.dtype)
                    ck = self.helios_ck(zs) * _g
                    cv = self.helios_cv(zs) * _g
                    _helios_kv = (ck, cv)   # [B, M, C]，M=T*7*12
                    self._last_helios_struct = zs

                # 2026-11-29 UAAP：encoder 全在 fine -> analyze 降到 coarse。
                # skip_feats 已在上面按 fine 粒度收集（uaap 模式下 merges=None，
                # 不降采样），decoder 全 fine 时天然对齐，无需 unmerge。
                _uaap_cache = None
                _grid_fine = grid
                if self.uaap is not None:
                    Tf, Hf, Wf = grid
                    vf = z.view(B, Tf, Hf, Wf, self.cfg.dim).permute(0, 1, 4, 2, 3)
                    vf = vf.reshape(B * Tf, self.cfg.dim, Hf, Wf)
                    _ute = None
                    if self.uaap.reliability is not None and self.uaap.cfg.use_timestep:
                        _ute = t_emb.unsqueeze(1).expand(B, Tf, -1).reshape(B * Tf, -1)
                    zc, _uaap_cache = self.uaap.analyze(vf, t_emb=_ute)
                    # coarse grid：空间减半，T 不变
                    Hc, Wc = zc.shape[-2], zc.shape[-1]
                    z = zc.reshape(B, Tf, self.cfg.dim, Hc, Wc).permute(0, 1, 3, 4, 2)
                    z = z.reshape(B, Tf * Hc * Wc, self.cfg.dim)
                    grid = (Tf, Hc, Wc)

                # V2-29 纯时序专项块（主干中段，encoder 之后）：专治频闪/角色抖动/动作跳变
                if self.temporal_special is not None:
                    # 走 _blk_call 纳入 checkpoint（此前直接调用 → 激活全程驻留漏网点）
                    if gidx not in _skip:
                        z = self._blk_call(self.temporal_special, z,
                                           self._moe_block_cond(e, snr_gates, gidx, c_expert),
                                           grid, sigma=sigma,
                                           ffn_modulation=self._ffn_mod_for(ffn_modulation, gidx),
                                           tier_mod=self._tier_mod_for(self._syn_tier, gidx),
                                           cross_kv=cross_kv,
                                           text_tokens=text_tokens,
                                           text_mask=text_mask,
                                           text_valid=text_valid)
                    gidx += 1  # 专项块也占一个 block 槽位，避免后续注入索引错位

                # 4-tier context/register tokens：只在 bottleneck 入口做一次。
                # read/write 在序列空间完成；tokens 本身不进 (T,H,W)，不破坏 N==T*H*W。
                if self.context_tokens is not None:
                    z, self._ctx_tiers, _ctx_cond = self.context_tokens(z)
                    e = e + (_ctx_cond.unsqueeze(1) if e.dim() == 3 else _ctx_cond)

                # bottleneck：完整 3D 联合注意力 + v3 文本 cross-attn
                # HELIOS-X：用 Structure 旁路的 (ck,cv) 作为 cross_kv 注入，
                # 让结构规划经 cross-attention 约束 Rendering 主链。未开启时沿用外部 cross_kv。
                _bn_cross_kv = _helios_kv if _helios_kv is not None else cross_kv
                # 2026-12-09 多层语义重读②：bottleneck 入口重读原始 token。
                z = self._sem_reread(z, semantic_tokens, semantic_token_mask,
                                     "bn_in", sigma=sigma)
                for blk in self.bottleneck:
                    if gidx not in _skip:
                        z = self._blk_call(blk, z, self._moe_block_cond(e, snr_gates, gidx, c_expert),
                                           grid, sigma=sigma,
                                           ffn_modulation=self._ffn_mod_for(ffn_modulation, gidx),
                                           tier_mod=self._tier_mod_for(self._syn_tier, gidx),
                                           cross_kv=_bn_cross_kv,
                                           text_tokens=text_tokens,
                                           text_mask=text_mask,
                                           text_valid=text_valid)
                    gidx += 1
                # 2026-12-09 多层语义重读③：bottleneck 出口重读原始 token。
                z = self._sem_reread(z, semantic_tokens, semantic_token_mask,
                                     "bn_out", sigma=sigma)
                if feature_pool is not None:
                    feature_pool.append(z.mean(dim=1))

                # 2026-11-29 UAAP：bottleneck 在 coarse 跑完后 -> synthesize 抗混叠
                # 重建回 fine，grid 恢复为 encoder 末端的 fine 网格。
                if self.uaap is not None and _uaap_cache is not None:
                    Tf, Hc, Wc = grid
                    zc = z.view(B, Tf, Hc, Wc, self.cfg.dim).permute(0, 1, 4, 2, 3)
                    zc = zc.reshape(B * Tf, self.cfg.dim, Hc, Wc)
                    vf, _ua = self.uaap.synthesize(zc, _uaap_cache)
                    z = vf.reshape(B, Tf, self.cfg.dim, _grid_fine[1], _grid_fine[2])
                    z = z.permute(0, 1, 3, 4, 2).reshape(B, Tf * _grid_fine[1] * _grid_fine[2], self.cfg.dim)
                    grid = _grid_fine
                    if _ua:
                        self._last_uaap_aux = _ua
                        self._last_uaap_grid = grid

                # decoder + 加权 skip 融合（高分辨率段：per-token cross-attn 注入）
                for i, blk in enumerate(self.dec_blocks):
                    # UAAP 模式下 unmerges=None（构造时跳过），synthesize 已恢复 fine，
                    # skip_feats 为 fine 粒度，直接对齐。
                    if self.unmerges is not None and i < len(self.unmerges):
                        z, grid = self.unmerges[i](z, grid)
                    if i < len(skip_feats):
                        z = self.skips[i](z, skip_feats[-(i + 1)], grid=grid)
                    if gidx not in _skip:
                        z = self._blk_call(blk, z, self._moe_block_cond(e, snr_gates, gidx, c_expert),
                                           grid, sigma=sigma,
                                           ffn_modulation=self._ffn_mod_for(ffn_modulation, gidx),
                                           tier_mod=self._tier_mod_for(self._syn_tier, gidx),
                                           cross_kv=cross_kv,
                                           text_tokens=text_tokens,
                                           text_mask=text_mask,
                                           text_valid=text_valid)
                    if vlm_cond is not None and cross_kv is None:
                        # 融合版：摘要 K/V 已在每层 attention 注入，跳过独立 cross-attn，
                        # 避免两套 VLM→latent 路径重复（省 n_high × O(N·L) 开销）。
                        z = self.vlm_injector.inject_high(gidx, z, vlm_cond)
                    if self.local_conv is not None and getattr(self.cfg, "local_every_dec_block", False):
                        # 每个 decoder block 后再次做深度 3×3 局部混合。只复用同一组
                        # depthwise 权重/gate，不新增参数；直接压 token 网格的 patch 间差异，
                        # 解决「只在 patchify 入口做一次 2% 平滑、30 个 block 后早已失效」。
                        z = self.local_conv(z, grid)
                    gidx += 1
                # 2026-12-09 多层语义重读④：decoder 末端重读原始 token。
                z = self._sem_reread(z, semantic_tokens, semantic_token_mask,
                                     "dec_end", sigma=sigma)
                if feature_pool is not None:
                    feature_pool.append(z.mean(dim=1))

            # V2-29 纯空间专项块（深层，decoder 之后）：专磨单帧五官/线条，不增加时序计算
            if self.spatial_special is not None:
                # 走 _blk_call 纳入 checkpoint（此前直接调用 → 激活全程驻留漏网点）
                if gidx not in _skip:
                    z = self._blk_call(self.spatial_special, z,
                                       self._moe_block_cond(e, snr_gates, gidx, c_expert),
                                       grid, sigma=sigma,
                                       ffn_modulation=self._ffn_mod_for(ffn_modulation, gidx),
                                       tier_mod=self._tier_mod_for(self._syn_tier, gidx),
                                       cross_kv=cross_kv,
                                       text_tokens=text_tokens,
                                       text_mask=text_mask,
                                       text_valid=text_valid)
                gidx += 1

            # 新增轻量算子（时序低通 / 频域 / 运动头）——都在最终 token 特征上施加
            if self.freq_branch is not None:
                z = self.freq_branch(z)
            if self.temporal_lowpass is not None:
                z = self.temporal_lowpass(z, grid)

            # 最终 token 特征输出前做一次固定强度高斯邻域混合：直接压 patch 均值跳变。
            # 只在末层做 1 次，不像 per-decoder 那样 12 次拖慢 5 倍；不新增参数。
            if self.local_conv is not None:
                s_raw = _os.environ.get("SAKIKO_LOCAL_OUT_STRENGTH")
                s = float(s_raw) if s_raw not in (None, "") else float(
                    getattr(self.cfg, "local_out_strength", 0.0) or 0.0)
                if s > 0:
                    z = self.local_conv.smooth(z, grid, s)

        if backbone_no_grad:
            # 明确边界：Head 输入不需要梯度，但 Head 自身参数仍正常构建反向图。
            z = z.detach()
            e = e.detach()

        self._last_full_head_aux = None
        # MRSE/UAAP 的 aux 在 forward 开头（backbone 内）清零、在各自 block 处赋值，
        # 不能在这里清零：训练侧 loss 在 forward 返回后读取，尾部清零会让 E6 loss
        # 永远读到 None（原 MRSE 即因此从未真正生效）。
        self._last_token_bd = None
        self._last_corr_defect = None
        self._last_vmag_loss = None
        self._last_out_rms = None
        self._last_rms_target = None
        self._last_band_heads_latent = None
        self._last_band_base_v_latent = None
        self._last_bandlr_heads_latent = None
        self._last_bandlr_base_bands_latent = None
        self._last_bandlr_low_gate = None
        self._last_bandlr_structure_reg = None
        if self.full_head is not None:
            # Full gated head consumes final token features in a per-frame 2D
            # layout. It replaces the old per-token LinearHead entirely; the
            # old head weights are kept only for checkpoint compatibility and
            # are intentionally not used here.
            B0, N0, C0 = z.shape
            Tt, Ht, Wt = grid
            z_frames = (z.view(B0, Tt, Ht, Wt, C0)
                        .permute(0, 1, 4, 2, 3)
                        .reshape(B0 * Tt, C0, Ht, Wt))
            t_frames = t_emb.repeat_interleave(Tt, dim=0)
            ctx = e.mean(dim=1) if e.dim() == 3 else e
            ctx_frames = ctx.repeat_interleave(Tt, dim=0)
            sigma_frames = None
            if sigma is not None:
                sigma_frames = sigma.view(-1, 1).repeat_interleave(Tt, dim=0)
            v_tok, self._last_full_head_aux = self.full_head(
                z_frames, t_frames, ctx_frames,
                frames=Tt, training=self.training, sigma=sigma_frames,
                pixel_hp=pixel_hp, frame_residual=frame_res_frames,
            )
            if self.training:
                # Token-Boundary 梯度连续性：只算低频通道（高频边缘允许跳变）。
                tbd_src = getattr(self.full_head, "_last_feat", None)
                if tbd_src is None:
                    tbd_src = v_tok
                low_gate = getattr(self.full_head, "_last_low_gate", None)
                self._last_token_bd = token_gradient_continuity(
                    tbd_src.permute(0, 2, 3, 1), channel_mask=low_gate)
                self._last_corr_defect = getattr(self.full_head, "_last_corr_defect", None)
                self._last_vmag_loss = getattr(self.full_head, "_last_vmag_loss", None)
                self._last_out_rms = getattr(self.full_head, "_last_out_rms", None)
                self._last_rms_target = getattr(self.full_head, "_last_rms_target", None)
            else:
                self._last_corr_defect = None
                self._last_vmag_loss = None
                self._last_out_rms = None
                self._last_rms_target = None
            pt, ph, pw = self.cfg.patch_size
            # 修复（2026-11-24）：full head 返回 [B*T, out_dim, Ht, Wt]。必须先
            # permute 成 [B*T, Ht, Wt, out_dim]，再按 [pt,ph,pw,C] 拆通道。
            # 旧代码直接 view 会把 C 轴和 W 轴错位成一个全局置换，head 只能
            # 学到 patch 常量先验，是 32px mosaic / pred_patch_res≈0 的根因。
            v = self._unpatchify_full_head(v_tok, B0, Tt, Ht, Wt)

            # A3-v3：三个 raw 头先 unpatchify 到 latent，再在 latent 空间
            # 做硬带限/缩放/残差相加。频带定义与采样评估完全一致。
            bh = getattr(self.full_head, "_last_band_heads", None)
            bb = getattr(self.full_head, "_last_band_base_v", None)
            self._last_band_head_rms = None
            if bh is not None and bb is not None:
                try:
                    from .x0_fourier_band_loss import band_limit_5d
                except ImportError:
                    from x0_fourier_band_loss import band_limit_5d
                base_v = self._unpatchify_full_head(bb, B0, Tt, Ht, Wt)
                s = float(getattr(self.full_head, "band_head_scale_buf", 0.05))
                heads = []
                for _i, _h in enumerate(bh):
                    _hl = band_limit_5d(
                        self._unpatchify_full_head(_h, B0, Tt, Ht, Wt), _i) * s
                    heads.append(_hl)
                v = v + heads[0] + heads[1] + heads[2]
                self._last_band_base_v_latent = base_v.detach()
                self._last_band_heads_latent = tuple(heads)
                self._last_band_head_rms = tuple(
                    float(x.detach().float().pow(2).mean().sqrt()) for x in heads)
            else:
                self._last_band_heads_latent = None
                self._last_band_base_v_latent = None

            # bandhead 线（2026-11-26）：多尺度低秩频带头。full_head 只在
            # token 空间产出 low/mid/high 三分量；这里统一 unpatchify 到
            # latent，再做与评估完全一致的硬带限。
            #   low  = base_low + g*(head_low - base_low)   （软直接，g 可训）
            #   mid  = base_mid + scale*head_mid            （残差）
            #   high = base_high + scale*head_high          （残差；默认冻结为 0）
            # base 取 A3 三头叠加后的 v，保证 A3 与 bandlr 同时开启时不丢分量。
            blr = getattr(self.full_head, "_last_bandlr", None)
            if blr is not None:
                try:
                    from .x0_fourier_band_loss import band_limit_5d
                except ImportError:
                    from x0_fourier_band_loss import band_limit_5d
                base_v = v
                base_l = band_limit_5d(base_v, 0)
                base_m = band_limit_5d(base_v, 1)
                base_h = band_limit_5d(base_v, 2)
                h_l = band_limit_5d(
                    self._unpatchify_full_head(blr[0], B0, Tt, Ht, Wt), 0)
                h_m = band_limit_5d(
                    self._unpatchify_full_head(blr[1], B0, Tt, Ht, Wt), 1)
                h_h = band_limit_5d(
                    self._unpatchify_full_head(blr[2], B0, Tt, Ht, Wt), 2)
                gate_raw = getattr(
                    getattr(self.full_head, "bandlr", None),
                    "low_gate_logit", None)
                if gate_raw is not None:
                    low_gate = torch.sigmoid(gate_raw.float()).to(dtype=v.dtype)
                else:
                    low_gate = v.new_tensor(0.047)
                s = float(getattr(self.full_head, "band_head_scale_buf", 0.05))
                # loss 用的 low 残差对 base 做 detach：v-band 监督只训头，
                # 不把主干已经学到的低频再拉一遍。
                low_eff_loss = low_gate * (h_l - base_l.detach())
                mid_eff = h_m * s
                high_eff = h_h * s
                v = (base_l + low_gate * (h_l - base_l)
                     + base_m + mid_eff + base_h + high_eff)
                self._last_bandlr_base_bands_latent = (
                    base_l.detach(), base_m.detach(), base_h.detach())
                self._last_bandlr_heads_latent = (low_eff_loss, mid_eff, high_eff)
                self._last_bandlr_low_gate = low_gate.detach()
                self._last_bandlr_structure_reg = getattr(
                    self.full_head, "_last_bandlr_structure_reg", None)
            else:
                self._last_bandlr_heads_latent = None
                self._last_bandlr_base_bands_latent = None
                self._last_bandlr_low_gate = None
                self._last_bandlr_structure_reg = None
            aux = None
        else:
            v, aux = self.head(z, grid, cond_e=(e.mean(dim=1) if e.dim() == 3 else e))
        if self.latent_refine is not None:
            v = self.latent_refine(v)
        # 双功能头（方块 + 语义）：在最终 latent 速度场上做可学习残差纠正。
        # 与 local_conv / GatedSkip._lowpass / latent_refine / full_head 均不共享权重。
        if self.dual_sem_head is not None:
            _ctx = e.mean(dim=1) if e.dim() == 3 else e
            v = self.dual_sem_head(v, z, _ctx, grid)
        # HELIOS-X HX5 Delta_v（零起步）+ HX7 冻结恒等调用。
        if self.hx_ext is not None:
            v = self.hx_ext.apply_to_v(v, e)
        # 运动头：帧级运动向量（辅助监督用，附在 return_aux 里一并返回，不进主速度场）
        if return_aux:
            if self.motion_head is not None:
                motion = self.motion_head(z, grid)
                return v, aux, motion   # 4b5: (v, aux, motion)
            return v, aux               # tiny/无运动头: 保持 2-tuple
        return v


# 命名兼容层：新代码应使用 UDiT3D / UDiT3DConfig；旧 checkpoint、配置与
# import 继续使用 UViT3D / UViT3DConfig，二者指向同一组类和 state_dict 键。
UDiT3D = UViT3D
UDiT3DConfig = UViT3DConfig


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def disable_all_skips(model: UViT3D):
    """消融：关闭全部 skip 门控（§1.3 红线 8，退化为直筒对照）。"""
    for s in model.skips:
        s.disable()






# ---------------------------------------------------------------------------
# 初始化 / 训练封装（F2 谱初始化 + F5 谱范数冻结）
# ---------------------------------------------------------------------------

def reinit_linear_teacher_spectrum(model: nn.Module, std: float = 0.02,
                                   skip_prefixes: Tuple[str, ...] = ("head_mod", "scale_shift_table",
                                                                      "gate", "log_threshold", "out_gate",
                                                                      # 2026-11-29: text-cross 的 q/k/v/o 是官方 Wan2.2
                                                                      # 文本先验；F2 只应重设自研学生 Linear，不能把它再随机化。
                                                                      "text_cross"),
                                   skip_roots: Tuple[str, ...] = ("ada_embedder",)):
    """F2: 把学生所有 nn.Linear 权重重初始化为 normal(0, std)。
    教师 M85 实测权重 std 0.017-0.028 (~N(0,0.02))，torch 默认 kaiming-uniform
    在 dim=3072 时 std≈0.0104，新模块起点比教师工作点矮 2×。
    跳过零初始化门控/阈值/ AdaLN 表（保持恒等起步语义）。

    ★ 2026-11-23 实测修复：原先只按名字后缀跳过，导致一批「严格零初始化」的层被
    覆盖成 N(0,0.02)（`ada_embedder.embedder.3`、`freq_branch.net.2`、`local_conv`
    内部 Linear 等），AdaLN-Zero 的恒等起步全部失效 —— 200 步短测 step1 loss
    2.807 直接高于零预测 1.578 就是这个原因。
    现在改为：先记录所有「当前严格为 0」的参数名，重初始化后逐个恢复为 0，
    不依赖命名约定；skip_roots 只作额外保险。
    """
    zero_names = [n for n, p in model.named_parameters()
                  if p.numel() and float(p.abs().max().item()) == 0.0]
    n = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and not any(name.endswith(p) or f".{p}" in name for p in skip_prefixes) \
                and not any(name == r or name.startswith(r + ".") for r in skip_roots):
            with torch.no_grad():
                mod.weight.normal_(0, std)
                if mod.bias is not None:
                    mod.bias.zero_()
            n += 1
    params = dict(model.named_parameters())
    restored = 0
    with torch.no_grad():
        for nm in zero_names:
            p = params.get(nm)
            if p is not None:
                p.zero_()
                restored += 1
    if restored:
        print(f"[init] F2 恢复 {restored} 个严格零初始化参数（恒等起步保护）", flush=True)
    return n


def freeze_spectral_power_iteration(model: nn.Module):
    """F5: 预热后冻结 spectral_norm 的 u/v 幂迭代。

    torch 2.9 的 `_SpectralNorm` 没有 `use_parametrization` 开关（旧代码写它是
    no-op，实际每个 forward 仍在跑幂迭代）。这里把 n_power_iterations 置 0：
    `_power_method` 的循环不执行，u/v 不再更新，sigma 固定为当前估计值。
    """
    n = 0
    for _, mod in model.named_modules():
        if hasattr(mod, "parametrizations") and "weight" in mod.parametrizations:
            try:
                sn = mod.parametrizations.weight[0]
                if hasattr(sn, "n_power_iterations"):
                    sn.n_power_iterations = 0
                    n += 1
            except (AttributeError, IndexError):
                pass
    return n


# ===========================================================================
# R2-G4 联合算子（J-14/15/16/17/18/19/20/23）—— opt-in，默认关
# ---------------------------------------------------------------------------
# 设计契约（务必先读）：
#  1. 以下全部是**新增独立类**，不接入 UViT3D / 任何既有 block 的默认路径。
#     既有类的构造签名、forward 签名、参数名、state_dict key 一律未改。
#  2. 默认：所有类 `enabled=False`，forward 为严格恒等旁路（返回输入原样）；
#     环境变量 `PYRAGATE_J14`..`PYRAGATE_J23` 未设或为 0/false 时同样关闭。
#  3. 开启：构造 `enabled=True`，或设 `PYRAGATE_Jxx=1`。回滚：改回
#     `enabled=False` 或 `PYRAGATE_Jxx=0`，即刻回到默认路径（零风险）。
#  4. OP_105 注意力约定：ROCm RX 7900 XT 上**不默认启用** Flash/自定义核。
#     J-15 的注意力用显式 matmul + softmax（math 等价），无自定义算子。
#  5. 新参数均为零/恒等初始化，老 ckpt 可 strict=False 热启动；不污染旧 key。
# ===========================================================================

_R2G4_ENV_ON = ("1", "true", "yes", "on")


def _r2g4_env_on(tag: str) -> bool:
    """读取 R2-G4 opt-in 环境开关（默认关）。"""
    return str(os.environ.get(tag, "0")).strip().lower() in _R2G4_ENV_ON


def r2g4_joint_switches() -> Dict[str, bool]:
    """返回全部 R2-G4 联合算子开关状态（全默认关）。"""
    return {f"PYRAGATE_J{j}": _r2g4_env_on(f"PYRAGATE_J{j}")
            for j in (14, 15, 16, 17, 18, 19, 20, 23)}


class J14SharedLowRankQKV(nn.Module):
    """J-14 共享低秩 QKV：W_Q=W0+ΔQ, W_K=W0+ΔK, W_V=W0+ΔV。

    W0=A0@B0 是 Q/K/V **共享基底**（只存一份），ΔQ/ΔK/ΔV 是各分支专属
    低秩残差。不是把三个 nn.Linear 简单合并：参数量 2·d·(r_base+3·r_branch)
    远小于 3·d²，且共享部分被显式约束为同一因子。

    enabled=False（默认）：forward 返回 (x, x, x) 原样旁路，零风险。
    回滚：enabled=False 或 PYRAGATE_J14=0。
    """

    def __init__(self, dim: int, base_rank: int = 8, branch_rank: int = 8,
                 enabled: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.base_rank = int(base_rank)
        self.branch_rank = int(branch_rank)
        self.enabled = bool(enabled) or _r2g4_env_on("PYRAGATE_J14")
        d, rb, rs = self.dim, self.base_rank, self.branch_rank
        # 共享基底 + 各分支专属残差；两因子都小值初始化，保证第一步梯度可达
        # （若把第二因子置零，Q/K/V 全 0 会让所有参数梯度死掉）。
        self.base_a = nn.Parameter(torch.empty(d, rb))
        self.base_b = nn.Parameter(torch.empty(rb, d))
        nn.init.normal_(self.base_a, std=0.02)
        nn.init.normal_(self.base_b, std=0.02 / max(1.0, rb ** 0.5))
        for name in ("q", "k", "v"):
            u = nn.Parameter(torch.empty(d, rs))
            v = nn.Parameter(torch.empty(rs, d))
            nn.init.normal_(u, std=0.02)
            nn.init.normal_(v, std=0.02 / max(1.0, rs ** 0.5))
            self.register_parameter(f"res_{name}_a", u)
            self.register_parameter(f"res_{name}_b", v)

    def effective_weights(self):
        """返回 (W_Q, W_K, W_V)，每个形状 [dim, dim] 且 = W0 + Δbranch。"""
        w0 = self.base_a @ self.base_b
        out = []
        for name in ("q", "k", "v"):
            w = w0 + getattr(self, f"res_{name}_a") @ getattr(self, f"res_{name}_b")
            out.append(w)
        return tuple(out)

    def forward(self, x: torch.Tensor):
        if not self.enabled:
            return x, x, x
        wq, wk, wv = self.effective_weights()
        return x @ wq.transpose(-1, -2), x @ wk.transpose(-1, -2), x @ wv.transpose(-1, -2)


class J15UnifiedSpatiotemporalAttention(nn.Module):
    """J-15 统一时空注意力：Y = X + Phi_s + Phi_t + Phi_st(Phi_s, Phi_t)。

    Phi_s：每帧内 H*W 个 token 的空间注意力；
    Phi_t：每个空间位置跨 T 帧的时间注意力；
    Phi_st：跨轴项，仅当 cross_axis=True 且 Phi_s/Phi_t 均显著时才建（运行时
            门控，避免无意义地建跨轴关系）。
    全程显式 matmul + softmax（math 等价），ROCm 上不默认启用 Flash/自定义核。
    三个投影均零初始化 -> 起步严格恒等 X。

    enabled=False（默认）：forward 直接返回 X。回滚：PYRAGATE_J15=0。
    """

    def __init__(self, dim: int, num_heads: int = 4, cross_axis: bool = True,
                 gate_eps: float = 1e-3, enabled: bool = False):
        super().__init__()
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"
        self.dim, self.heads, self.cross_axis = int(dim), int(num_heads), bool(cross_axis)
        self.gate_eps = float(gate_eps)
        self.enabled = bool(enabled) or _r2g4_env_on("PYRAGATE_J15")
        self.qkv_s = nn.Linear(dim, 3 * dim, bias=False)
        self.qkv_t = nn.Linear(dim, 3 * dim, bias=False)
        self.proj_s = nn.Linear(dim, dim, bias=False)
        self.proj_t = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.proj_s.weight)
        nn.init.zeros_(self.proj_t.weight)
        self.cross_built = False
        if self.cross_axis:
            self.phi_st = nn.Sequential(
                nn.Linear(2 * dim, dim), nn.SiLU(), nn.Linear(dim, dim))
            nn.init.zeros_(self.phi_st[-1].weight)
            nn.init.zeros_(self.phi_st[-1].bias)
            self.cross_built = True

    @staticmethod
    def _math_attn(q, k, v):
        d = q.shape[-1]
        sc = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(float(d))
        w = torch.softmax(sc.float(), dim=-1).to(q.dtype)
        return torch.matmul(w, v)

    def _mha(self, qkv, proj, y):
        b, n, c = y.shape
        h = self.heads
        q, k, v = qkv(y).chunk(3, dim=-1)
        vf = lambda t: t.view(b, n, h, c // h).transpose(1, 2)
        o = self._math_attn(vf(q), vf(k), vf(v))
        return proj(o.transpose(1, 2).reshape(b, n, c))

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int]):
        if not self.enabled:
            return x
        b, n, c = x.shape
        t, hh, ww = grid
        if n != t * hh * ww:
            raise ValueError(f"J15: N={n} 与 grid={grid} 不一致")
        # Phi_s：每帧空间注意力
        phi_s = self._mha(self.qkv_s, self.proj_s,
                          x.reshape(b * t, hh * ww, c)).reshape(b, n, c)
        # Phi_t：每个空间位置时间注意力
        xt = x.view(b, t, hh * ww, c).permute(0, 2, 1, 3).reshape(b * hh * ww, t, c)
        pt = self._mha(self.qkv_t, self.proj_t, xt)
        phi_t = pt.view(b, hh * ww, t, c).permute(0, 2, 1, 3).reshape(b, n, c)
        # Phi_st：仅当两轴都显著时才建跨轴关系（必要才建）
        need = False
        if self.cross_built:
            ns = float(phi_s.detach().float().pow(2).mean().sqrt())
            nt = float(phi_t.detach().float().pow(2).mean().sqrt())
            need = ns > self.gate_eps and nt > self.gate_eps
        phi_st = self.phi_st(torch.cat([phi_s, phi_t], dim=-1)) if need else torch.zeros_like(x)
        self.last_cross_used = need
        return x + phi_s + phi_t + phi_st


# J-16 防嵌套重算：模块级深度计数，外层已 checkpoint 时内层跳过。
_J16_CKPT_DEPTH = 0


class J16UnifiedTransformerBlock(nn.Module):
    """J-16 统一 Transformer Block：Attention/FFN/Checkpoint/Skip 统一图。

    外层已进入 checkpoint 时，内层块自动跳过自身 checkpoint（防嵌套重算）。
    `self.nested_skipped` 记录跳过的次数，供测试断言。

    enabled=False（默认）：forward 直接返回 X（不改任何既有 block）。
    回滚：enabled=False 或 PYRAGATE_J16=0。
    """

    def __init__(self, attn: nn.Module, ffn: nn.Module, dim: int,
                 use_checkpoint: bool = False, enabled: bool = False):
        super().__init__()
        self.attn, self.ffn = attn, ffn
        self.dim = int(dim)
        self.use_checkpoint = bool(use_checkpoint)
        self.enabled = bool(enabled) or _r2g4_env_on("PYRAGATE_J16")
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.skip_gate = nn.Parameter(torch.full((1,), 0.1))
        self.nested_skipped = 0

    def _step(self, x, *args, **kwargs):
        h = self.attn(self.norm1(x), *args, **kwargs)
        h = self.ffn(self.norm2(x + h), *args, **kwargs)
        return x + torch.tanh(self.skip_gate).to(x.dtype) * h

    def forward(self, x, *args, **kwargs):
        if not self.enabled:
            return x
        global _J16_CKPT_DEPTH
        if self.use_checkpoint and self.training and torch.is_grad_enabled():
            if _J16_CKPT_DEPTH > 0:
                self.nested_skipped += 1
                return self._step(x, *args, **kwargs)
            _J16_CKPT_DEPTH += 1
            try:
                return _ckpt.checkpoint(self._step, x, *args,
                                        use_reentrant=False, **kwargs)
            finally:
                _J16_CKPT_DEPTH -= 1
        return self._step(x, *args, **kwargs)


class J17LiftingWavelet(nn.Module):
    """J-17 提升小波 Patch Merge/Unmerge：LL/LH/HL/HH 分解 + 完美重建。

    用可逆 lifting（predict/update）实现：对任意 predict 系数 p，正向
    `l=a+p·b, h=b-p·l` 的逆为 `b=h+p·l, a=l-p·b`，数学上严格可逆。
    H/W 为偶数时满足完美重建条件（fp32 逐位、bf16 有限误差）。

    ⚠ 与 PatchMerge3D 的 `nn.Linear(dim*s*s*t, dim)` **不等价**——普通线性
    投影一般不可逆，不能称为可逆变换；只有这里的 lifting 分解具备完美重建。

    enabled=False（默认）：forward 原样返回 x。回滚：PYRAGATE_J17=0。
    """

    def __init__(self, channels: int, levels: int = 1, enabled: bool = False):
        super().__init__()
        self.channels = int(channels)
        self.levels = int(levels)
        self.enabled = bool(enabled) or _r2g4_env_on("PYRAGATE_J17")
        # lifting 系数，初值 Haar 风格；可学习，正反共用（保证可逆）
        self.predict = nn.Parameter(torch.tensor(0.5))

    @staticmethod
    def _split2(x):
        return (x[..., 0::2, 0::2], x[..., 0::2, 1::2],
                x[..., 1::2, 0::2], x[..., 1::2, 1::2])

    @staticmethod
    def _merge2(a, b, c, d):
        bsz, ch, h, w = a.shape[0], a.shape[1], a.shape[2] * 2, a.shape[3] * 2
        out = torch.empty((bsz, ch, h, w), dtype=a.dtype, device=a.device)
        out[..., 0::2, 0::2] = a
        out[..., 0::2, 1::2] = b
        out[..., 1::2, 0::2] = c
        out[..., 1::2, 1::2] = d
        return out

    def _lvl_decompose(self, x):
        if x.shape[-1] % 2 or x.shape[-2] % 2:
            raise ValueError("J17: H/W 必须为偶数才能做 lifting 分解")
        a, b, c, d = self._split2(x)
        p = self.predict.to(x.dtype)
        l0, h0 = a + p * b, b - p * (a + p * b)
        l1, h1 = c + p * d, d - p * (c + p * d)
        ll, lh = l0 + p * l1, l1 - p * (l0 + p * l1)
        hl, hh = h0 + p * h1, h1 - p * (h0 + p * h1)
        return ll, lh, hl, hh

    def _lvl_reconstruct(self, ll, lh, hl, hh):
        p = self.predict.to(ll.dtype)
        # 垂直 lifting 的逆：先由 (ll,lh) 复原 l1，再复原 l0；(hl,hh) 同理
        l1 = lh + p * ll
        l0 = ll - p * l1
        h1 = hh + p * hl
        h0 = hl - p * h1
        # 水平 lifting 的逆：先由 (l0,h0) 复原 b，再复原 a
        b = h0 + p * l0
        a = l0 - p * b
        d = h1 + p * l1
        c = l1 - p * d
        return self._merge2(a, b, c, d)

    def decompose(self, x: torch.Tensor):
        """x: [B,C,H,W] -> (LL, LH, HL, HH)，可多级；细节缓存在 self。"""
        cur = x
        details = []
        for _ in range(self.levels):
            parts = self._lvl_decompose(cur)
            details.append(parts[1:])
            cur = parts[0]
        self._last_details = details
        return parts

    def reconstruct(self, ll, lh, hl, hh) -> torch.Tensor:
        """(最末级 LL/LH/HL/HH) -> x，严格逆（多级细节取 decompose 缓存）。"""
        cur = self._lvl_reconstruct(ll, lh, hl, hh)
        for lh_i, hl_i, hh_i in reversed(getattr(self, "_last_details", [])[:-1]):
            cur = self._lvl_reconstruct(cur, lh_i, hl_i, hh_i)
        return cur

    def forward(self, x: torch.Tensor):
        if not self.enabled:
            return x
        return self.decompose(x)


class J18MotionConditionedLocalSpatiotemporal(nn.Module):
    """J-18 运动条件局部时空：Y = X + Phi(X, Δt, ∇xyX, M)。

    运动量 M（每帧标量/3 维）与 Δt 经小 MLP 得到逐 token 时间滤波强度，
    强度越大时间低通越强；∇xyX 提供局部结构幅度，防止大运动抹掉纹理。
    时间滤波用 depthwise Conv1d（纯 torch，ROCm 无自定义核），恒等初始化。

    enabled=False（默认）：forward 直接返回 X。回滚：PYRAGATE_J18=0。
    """

    def __init__(self, dim: int, kernel: int = 3, enabled: bool = False):
        super().__init__()
        self.dim, self.k = int(dim), int(kernel)
        self.enabled = bool(enabled) or _r2g4_env_on("PYRAGATE_J18")
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel,
                              padding=kernel // 2, groups=dim, bias=False)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :, kernel // 2] = 1.0
        self.gate = nn.Sequential(nn.Linear(3, dim), nn.SiLU(), nn.Linear(dim, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.dt = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int],
                motion: Optional[torch.Tensor] = None):
        if not self.enabled:
            return x
        b, n, c = x.shape
        t, hh, ww = grid
        if n != t * hh * ww:
            raise ValueError("J18: N 与 grid 不一致")
        x4 = x.view(b, t, hh, ww, c)
        gx = (x4[:, :, :, 1:, :] - x4[:, :, :, :-1, :]).abs().mean(dim=-1)
        gy = (x4[:, :, 1:, :, :] - x4[:, :, :-1, :, :]).abs().mean(dim=-1)
        gx = F.pad(gx, (0, 1))
        gy = F.pad(gy, (0, 0, 0, 1))
        gmag = (gx + gy).sqrt().reshape(b, t, hh * ww)
        if motion is None:
            m = torch.zeros(b, t, device=x.device, dtype=x.dtype)
        else:
            m = motion.reshape(b, t, -1).float().norm(dim=-1).to(x.dtype)
        mt = m.unsqueeze(-1).expand(b, t, hh * ww)
        dt = self.dt.to(x.dtype).expand(b, t, hh * ww)
        cond = torch.stack([gmag, dt, mt], dim=-1)
        strength = torch.sigmoid(self.gate(cond)).reshape(b, n, 1).to(x.dtype)
        # 2026-12-10 修复对方交付的 reshape bug：原 permute(0,3,1,2) 把 c/t/S
        # 维度搅乱，恒等初始化的 conv 输出 ≠ x，导致 motion=None 时开启即变化 2.72。
        # 正确：x(b,t,S,c) -> (b,S,c,t) -> (b*S,c,t) 做时间轴 depthwise conv，逆回来。
        # 实测 roundtrip maxdiff=0（恒等），修复后 J18 可安全启用。
        yt = x.view(b, t, hh * ww, c).permute(0, 2, 3, 1).reshape(b * hh * ww, c, t)
        lp = self.conv(yt).view(b, hh * ww, c, t).permute(0, 3, 1, 2).reshape(b, n, c)
        return x + strength * (lp - x)


class J19FrequencyAwareDetailReconstruction(nn.Module):
    """J-19 频率感知细节重建：D = H(X, Spec(X))。

    频谱门控**同时**考虑 ①幅值 ②空间分布 ③边缘一致性 ④时间连续性，
    四路信号各自投影后拼接经 MLP 得门控，防止把噪声当细节放大。
    门控/detail 均零初始化 -> 起步严格恒等 X。

    enabled=False（默认）：forward 直接返回 X。回滚：PYRAGATE_J19=0。

    ★ 2026-12-11 频率信号四路径（用户亲订 FFT→DCT，默认 DCT；原 FFT 保留回滚）：
      频谱信号 ①amp 由 PYRAGATE_J19_SIGNAL 切换，输出恒为 [B,C]：
        dct  (默认)：1D DCT-II 实数频谱 dct1_seq(x).abs().mean(dim=1)，
                     与项目 SAKIKO_SPECTRUM_BACKEND=wpt 默认 DCT 口径一致，
                     纯实数、无复数 backward。（用户要求把原 FFT 换成 DCT）
        fft  (回滚)：原 rfft(x,dim=1).abs().mean(dim=1)，展平 token 轴复数频谱。
                     PYRAGATE_J19_SIGNAL=fft 一键回退旧数学。
        axis (方案A)：沿真实 T/H/W 轴分别做 rfft，取低频/高频能量比（评审）。
        band (方案B)：均值+相邻差分的频带能量描述符，不用复数 FFT（评审）。
      四路径只替换 ①amp 一项；②③④ 与 spec_proj/gate/detail 完全不变 ⇒
      step0 严格恒等（gate/detail 零初始化）四路都成立。
      实测 A/B（2026-12-11）：换频率算法不降 OOM（峰值大头在 [B,N,dim] 投影），
      DCT 与 FFT 同为 1D 频域描述符、数值口径等价；默认 DCT 是用户明确要求。
      回滚：PYRAGATE_J19_SIGNAL=fft。
    """

    # 默认 dct（用户亲订 FFT→DCT）；fft 为回滚基线；axis/band 为评审实验方案
    _SIGNAL_PATHS = ("dct", "fft", "axis", "band")

    def __init__(self, dim: int, hidden: int = 64, enabled: bool = False):
        super().__init__()
        self.dim, self.hidden = int(dim), int(hidden)
        self.enabled = bool(enabled) or _r2g4_env_on("PYRAGATE_J19")
        _sp = str(os.environ.get("PYRAGATE_J19_SIGNAL", "dct")).strip().lower()
        self.signal_path = _sp if _sp in self._SIGNAL_PATHS else "dct"
        self.spec_proj = nn.Linear(dim, hidden)
        self.gate = nn.Sequential(
            nn.Linear(4 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        self.detail = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        nn.init.zeros_(self.detail.weight)

    def _amp_signal(self, xf, x4, grid):
        """①频谱信号 -> [B,C]；三路径同形状，只换算法。

        xf = x.float() 的 [B,N,C] fp32 副本（由 _signals 只算一次传入，避免
       评审指出的"重复写回"）；x4 = xf 的 [B,T,H,W,C] view。
        """
        b, n, c = xf.shape
        t, hh, ww = grid
        if self.signal_path == "dct":
            # 默认（用户亲订 FFT→DCT）：1D DCT-II 实数频谱，复用项目现成实现，
            # 与 FreqBranch / SAKIKO_SPECTRUM_BACKEND=wpt 的默认 DCT 口径一致。
            # 沿同一 token 维 dim=1，输出 [B,C]，无复数 backward。
            try:
                from wavelet_loss import dct1_seq
            except ImportError:
                from .wavelet_loss import dct1_seq
            return dct1_seq(xf).abs().mean(dim=1)
        if self.signal_path == "fft":
            # 回滚基线：原沿展平 token 轴 rfft（复数），PYRAGATE_J19_SIGNAL=fft
            return torch.fft.rfft(xf, dim=1).abs().mean(dim=1)
        if self.signal_path == "axis":
            # 方案A：沿真实 T/H/W 轴分轴频谱，取低频/高频能量比，避免 token 顺序混淆。
            # x4 [B,T,H,W,C]；每轴 rfft 后 abs，低频取前 1/4 频点均值，高频取后 1/2。
            def band_ratio(ax):
                s = torch.fft.rfft(x4, dim=ax).abs()          # [B,T,H,W,C]（ax 变频率维）
                f = s.shape[ax]
                lo = s.narrow(ax, 0, max(1, f // 4)).mean(dim=ax)          # 去掉频率维
                hi = s.narrow(ax, f // 2, max(1, f - f // 2)).mean(dim=ax)
                # 对除 batch(0) 和 channel(末) 外的所有轴求均值 -> [B,C]
                rest = tuple(d for d in range(1, lo.ndim - 1))
                return lo.mean(dim=rest), hi.mean(dim=rest)
            tlo, thi = band_ratio(1) if t > 1 else (x4.mean(dim=(1, 2, 3)),) * 2
            hlo, hhi = band_ratio(2) if hh > 1 else (x4.mean(dim=(1, 2, 3)),) * 2
            wlo, whi = band_ratio(3) if ww > 1 else (x4.mean(dim=(1, 2, 3)),) * 2
            lo = (tlo + hlo + wlo) / 3.0
            hi = (thi + hhi + whi) / 3.0
            return lo + hi / lo.clamp_min(1e-6)             # [B,C]
        # band（方案B）：均值=低频能量代理，相邻差分=高频能量，纯实数无复数 FFT
        low = x4.mean(dim=(1, 2, 3))
        high = (x4[:, 1:] - x4[:, :-1]).abs().mean(dim=(1, 2, 3)) if t > 1 else low * 0
        high = high + ((x4[:, :, :, 1:] - x4[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
                       if ww > 1 else 0)
        return low + high

    def _signals(self, x, grid):
        b, n, c = x.shape
        t, hh, ww = grid
        xf = x.float()                              # 唯一一次 fp32 拷贝（原 3 次，评审"减少中间写回"）
        x4 = xf.view(b, t, hh, ww, c)
        amp = self._amp_signal(xf, x4, grid)                               # ①幅值/频带
        spatial = xf.abs().var(dim=1)                                      # ②空间分布
        zedge = torch.zeros(b, c, device=x.device, dtype=torch.float32)
        ex = ((x4[:, :, :, 1:, :] - x4[:, :, :, :-1, :]).abs().mean(dim=(2, 3)).mean(dim=1)
              if ww > 1 else zedge)
        ey = ((x4[:, :, 1:, :, :] - x4[:, :, :-1, :, :]).abs().mean(dim=(2, 3)).mean(dim=1)
              if hh > 1 else zedge)
        edge = (ex + ey) * 0.5                                             # ③边缘一致性
        temp = ((x4[:, 1:] - x4[:, :-1]).abs().mean(dim=(2, 3)).mean(dim=1)
                if t > 1 else zedge)                                       # ④时间连续
        return [amp, spatial, edge, temp]

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int]):
        if not self.enabled:
            return x
        sigs = [self.spec_proj(s.to(x.dtype)) for s in self._signals(x, grid)]
        g = torch.sigmoid(self.gate(torch.cat(sigs, dim=-1)))
        d = g.unsqueeze(1) * self.detail(x)
        return x + d.to(x.dtype)


class J20AntiAliasSubpixelResidual(nn.Module):
    """J-20 抗锯齿 patch + 子像素残差：X_L = H_LP(X), X_H = X - X_L。

    低通是固定可分离 FIR [1,2,1]/4（H/W 两向），无自定义核。X_H 由减法
    定义，因此 `X_L + X_H` 在浮点误差内严格重建 X（fp32 ≤1e-5）。
    子像素残差作为**独立**小值初始化旁路暴露（`subpixel_detail`），不并入
    X_H，以保持分解的严格可逆性与第一步梯度可达。

    enabled=False（默认）：返回 (X, zeros_like(X))，严格恒等。
    回滚：PYRAGATE_J20=0。
    """

    def __init__(self, channels: int, dim: int, ph: int = 2, pw: int = 2,
                 enabled: bool = False):
        super().__init__()
        self.channels, self.dim = int(channels), int(dim)
        self.ph, self.pw = int(ph), int(pw)
        self.enabled = bool(enabled) or _r2g4_env_on("PYRAGATE_J20")
        k = torch.tensor([1.0, 2.0, 1.0]) / 4.0
        kern = torch.outer(k, k)[None, None]
        self.register_buffer("fir", kern.expand(channels, 1, 3, 3).contiguous(),
                             persistent=False)
        self.proj = nn.Conv2d(channels * ph * pw, dim, 1)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)
        # 小非零门控：tanh(0.1)≈0.0997，保证第一步子像素旁路梯度可达
        self.detail_gate = nn.Parameter(torch.tensor([0.1]))

    def _lowpass(self, x):
        b, c, t, h, w = x.shape
        v = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        dt = v.dtype
        lp = F.conv2d(v.float(), self.fir.float(), padding=1, groups=c).to(dt)
        return lp.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)

    def subpixel_detail(self, x):
        """可选子像素残差 [B,C,T,H,W] -> [B,dim,T,H/ph,W/pw]，零起步。"""
        b, c, t, h, w = x.shape
        if h % self.ph or w % self.pw:
            raise ValueError("J20: H/W 必须能被 ph/pw 整除")
        v = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        sub = v.reshape(b * t, c, h // self.ph, self.ph, w // self.pw, self.pw)
        sub = sub.permute(0, 1, 3, 5, 2, 4).contiguous()
        sub = sub.reshape(b * t, c * self.ph * self.pw, h // self.ph, w // self.pw)
        out = self.proj(sub)
        g = torch.tanh(self.detail_gate).to(out.dtype)
        return g * out.reshape(b, t, self.dim, h // self.ph, w // self.pw).permute(0, 2, 1, 3, 4)

    def forward(self, x: torch.Tensor):
        if not self.enabled:
            return x, torch.zeros_like(x)
        xl = self._lowpass(x)
        return xl, x - xl


class J23CoarseToFine(nn.Module):
    """J-23 由粗到精：低分辨率结构 + 局部残差 + 全局调制（三者分工）。

    三个模块**不预测同一份完整输出**：
      coarse : 2×2 空间下采样 -> 小 MLP -> 上采样，只出低频结构 S（零起步）；
      local  : depthwise Conv2d，只出高频局部残差 R（零起步）；
      global : 全局池化 -> scale/shift，只做调制 M（零起步，恒等）。
    Y = X + S + R + sigmoid(scale)·(S+R) + shift。

    enabled=False（默认）：forward 直接返回 X。回滚：PYRAGATE_J23=0。
    """

    def __init__(self, dim: int, hidden: int = 64, enabled: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.enabled = bool(enabled) or _r2g4_env_on("PYRAGATE_J23")
        self.coarse = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(),
                                    nn.Linear(hidden, dim))
        self.local = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.glob = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(),
                                  nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.coarse[-1].weight)
        nn.init.zeros_(self.coarse[-1].bias)
        nn.init.zeros_(self.local.weight)
        nn.init.zeros_(self.glob[-1].weight)
        nn.init.zeros_(self.glob[-1].bias)

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int]):
        if not self.enabled:
            return x
        b, n, c = x.shape
        t, hh, ww = grid
        if n != t * hh * ww or hh % 2 or ww % 2:
            raise ValueError("J23: 要求 N=T*H*W 且 H/W 为偶数")
        x4 = x.view(b, t, hh, ww, c)
        # 低频结构 S：2×2 平均下采样 -> MLP -> 重复上采样
        dns = x4.reshape(b, t, hh // 2, 2, ww // 2, 2, c).mean(dim=(3, 5))
        s = self.coarse(dns).repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        s = s.reshape(b, n, c)
        # 高频局部残差 R：depthwise 3×3
        v = x4.permute(0, 1, 4, 2, 3).reshape(b * t, c, hh, ww)
        r = self.local(v).reshape(b, t, c, hh, ww).permute(0, 1, 3, 4, 2).reshape(b, n, c)
        # 全局调制 M：只出 scale/shift
        scale, shift = self.glob(x.mean(dim=1)).chunk(2, dim=-1)
        base = s + r
        return x + base + torch.sigmoid(scale).unsqueeze(1) * base + shift.unsqueeze(1)
