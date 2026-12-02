#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""UAAP-UDiT：Unified Anti-Aliased Pyramid（2026-11-29）。

按 GPT 方案把「旧 PatchMerge 的 token 压缩 / skip / decoder 恢复」与
「MRSE 的 Haar 分解 / 尺度残差 / E4 双向交换 / E6 可靠性图」融合为
**一条**主干尺度机制，而不是两套金字塔串联或并行。

统一尺度转换单元（UAAPScaleUnit）：
  analyze(v)      : fine token [B*T,C,H,W] --Haar--> coarse LL [B*T,C,H/2,W/2]
                    + 细节残差 (LH,HL,HH) 缓存；E4 双向交换后输出 coarse。
  [bottleneck]    : 主干 Transformer 在 coarse token 上计算（真压缩 336->84，
                    第一版一次分解；bottleneck 权重始终有梯度）。
  synthesize(c)   : ilwt2(coarse, 缓存细节) 完美抗混叠重建回 fine；
                    E6 可靠性图 r 控制细节保底回注强度。

关键口径与边界：
  - 第一版只做两级：token 空间 14x24 -> 7x12（单帧空间 token 336->84），
    再往下的 4x6 过小不做；时间维 T 不变（t=1）。
  - Haar / ilwt2 无损（往返误差 ~1e-6），细节残差全程缓存不经 Transformer，
    因此重建是严格抗混叠的；但「coarse 经主干重算」意味着 uaap=True 与旧
    单分辨率 ckpt **不逐值等价**，只能结构加载后重新收敛（见实现文档）。
  - uaap=False 时本模块不进入 forward，旧路径逐值不变。
  - 无 FFT、无外部依赖；E4/E6 输出零门控起步，旧权重可热启动。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from wavelet_loss import ilwt2
from mrse import MRSEPyramid, CrossScaleExchange, ReliabilityMap


@dataclass
class UAAPConfig:
    enabled: bool = False
    levels: int = 1                 # 一次 Haar 分解 = fine+coarse 两级（14x24->7x12）
    projection_dim: int = 128       # E4 轻量通道投影维度
    zero_init_residual: bool = True # E4 输出门控零初始化
    reliability: bool = True        # E6 统一可靠性图
    reliability_hidden: int = 32
    use_timestep: bool = True
    detail_gate_init: float = 0.0   # E6 细节保底回注门控初值（0=严格重建）


class UAAPScaleUnit(nn.Module):
    """统一抗混叠金字塔尺度转换单元。输入 v: [B*T, C, H, W] token 特征图。"""

    def __init__(self, cfg: UAAPConfig, channels: int, t_dim: int = 0):
        super().__init__()
        self.cfg = cfg
        # 只取第一级 Haar（fine + coarse 两级）；MRSEPyramid(levels=1) 产出
        # scales=[v0, LL0], details=[(LH0,HL0,HH0)]，正好一次分解。
        self.pyramid = MRSEPyramid(max(1, int(cfg.levels)))
        # E4 输出门控靠 gate_c2f/gate_f2c（tanh，零起步）保证恒等；
        # 内部投影最后一层必须保留正常初始化，否则 tanh'(0)=1 时
        # dL/dgate = dL/dout * proj(=0) = 0，门控永远学不起来（E1 教训）。
        self.exchange = CrossScaleExchange(
            channels, int(cfg.projection_dim), zero_init=False)
        self.reliability = (
            ReliabilityMap(channels, int(cfg.reliability_hidden),
                           t_dim if cfg.use_timestep else 0)
            if cfg.reliability else None)
        self.gate_detail = nn.Parameter(torch.tensor(float(cfg.detail_gate_init)))

    def analyze(self, v: torch.Tensor, t_emb: Optional[torch.Tensor] = None):
        """fine -> coarse。返回 (coarse, cache)。

        coarse: [B*T, C, H/2, W/2]，已做 E4 双向交换（coarse 端）。
        cache : 供 synthesize 的 L0 细节残差、pad 量、t_emb。
        """
        in_dtype = v.dtype
        Btc, C, H, W = v.shape
        scales, details, (ph, pw) = self.pyramid(v)
        coarse = scales[1]                        # LL0，未经交换的粗尺度
        # E4 fine->coarse：细节残差幅度摘要经 f2c 注入 coarse（补细节到粗尺度）。
        # gate_f2c 零起步（tanh），初始恒等且门控可学（内部投影非零初始化）。
        lo, hi, di = details[0]
        dsum = (lo.abs() + hi.abs() + di.abs()).to(in_dtype)
        if dsum.shape[-2:] != coarse.shape[-2:]:
            dsum = F.avg_pool2d(dsum, 2)
        gf = torch.tanh(self.exchange.gate_f2c).to(in_dtype)
        coarse = coarse + gf * self.exchange.f2c(dsum).to(in_dtype)
        cache: Dict[str, object] = {
            "details": details,
            "pad": (ph, pw),
            "shape": (Btc, C, H, W),
            "t_emb": t_emb,
        }
        return coarse.to(in_dtype), cache

    def synthesize(self, coarse_bn: torch.Tensor, cache: Dict[str, object]):
        """coarse -> fine。返回 (fine, aux)。

        coarse_bn: bottleneck 输出的 coarse [B*T, C, H/2, W/2]。
        用 ilwt2 抗混叠重建，E6 可靠性图控制细节保底回注。
        """
        in_dtype = coarse_bn.dtype
        details = cache["details"]
        ph, pw = cache["pad"]
        Btc, C, H, W = cache["shape"]
        t_emb = cache.get("t_emb", None)

        lo, hi, di = details[0]
        # ilwt2 内部转 fp32，输出需 cast 回输入 dtype（bf16 训练实测）。
        fine = ilwt2((coarse_bn.float(), lo.float(), hi.float(), di.float())).to(in_dtype)

        # E4 coarse->fine：粗尺度上下文上采样后经 c2f 注入 fine（补全局上下文）。
        # gate_c2f 零起步，初始恒等且可学。
        ctx_up = F.interpolate(coarse_bn, size=fine.shape[-2:], mode="nearest")
        gc = torch.tanh(self.exchange.gate_c2f).to(in_dtype)
        fine = fine + gc * self.exchange.c2f(ctx_up).to(in_dtype)

        r = None
        if self.reliability is not None:
            r = self.reliability(fine, details[0], t_emb=t_emb)
            # 细节保底回注：可靠性低（r 小）的区域多补原始细节残差，抗坍塌。
            detail = (lo + hi + di).to(in_dtype)
            if detail.shape[-2:] != fine.shape[-2:]:
                detail = F.interpolate(detail, size=fine.shape[-2:], mode="nearest")
            g = torch.tanh(self.gate_detail).to(in_dtype)
            fine = fine + g * (1.0 - r) * detail

        # 裁回原始 H/W（L0 可能 pad 到偶数）。
        if ph or pw:
            fine = fine[..., :H, :W]
            if r is not None:
                r = r[..., :H, :W]

        aux: Dict[str, object] = {}
        if r is not None:
            aux["reliability"] = r
        return fine, aux


def build_uaap(cfg, dim: int, t_dim: int = 0) -> Optional[UAAPScaleUnit]:
    """从主干 UViT3DConfig 读取 uaap_* 开关构造；未启用返回 None。"""
    if not bool(getattr(cfg, "uaap_enabled", False)):
        return None
    uc = UAAPConfig(
        enabled=True,
        levels=int(getattr(cfg, "uaap_levels", 1)),
        projection_dim=int(getattr(cfg, "uaap_projection_dim", 128)),
        zero_init_residual=bool(getattr(cfg, "uaap_zero_init_residual", True)),
        reliability=bool(getattr(cfg, "uaap_reliability", True)),
        reliability_hidden=int(getattr(cfg, "uaap_reliability_hidden", 32)),
        use_timestep=bool(getattr(cfg, "uaap_use_timestep", True)),
        detail_gate_init=float(getattr(cfg, "uaap_detail_gate_init", 0.0)),
    )
    return UAAPScaleUnit(uc, dim, t_dim=t_dim)
