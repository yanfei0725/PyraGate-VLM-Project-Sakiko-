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

import os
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
        # G9：analyze 阶段预计算细节和并随 cache 传给 synthesize，避免重复相加；
        # 常量/掩码按 (shape,dtype,device) 复用。G9_UAAP_CACHE=0 回滚。
        self._precompute = str(os.environ.get("G9_UAAP_CACHE", "1")).strip().lower() \
            not in ("0", "false", "no", "off")
        self._const_cache: dict = {}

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
        if self._precompute:
            cache["detail_sum"] = lo + hi + di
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
            detail = cache.get("detail_sum") if self._precompute else None
            if detail is None:
                detail = (lo + hi + di)
            detail = detail.to(in_dtype)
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


# ---------------------------------------------------------------------------
# R2-G7 / J-10 + J-25 辅助：共享 Lifting / 跨尺度交换 / 可靠性原语（全 opt-in）
# ---------------------------------------------------------------------------
# 设计口径：UAAP 与 MRSE 的实现复用点只有三个原语 —— Lifting(Haar/可学习)、
# CrossScaleExchange(E4)、ReliabilityMap(E6)。这里把它们收进一个原语束，
# UAAP 上层仍保留 analyze/synthesize 接口，J-25 上层保留 bridge forward 接口；
# **两个上层互斥使用同一原语束，绝不默认叠加两套多尺度**。
# 生产主干维持 sakiko.py:3237-3249 的既有互斥（uaap_enabled -> self.mrse=None）。
# 回滚：不实例化以下任何新类即可，UAAPScaleUnit / build_uaap 一行未改。

# 与 wavelet_loss.lwt2 的 (LL,LH,HL,HH) 通道顺序严格对齐的正交 Haar 基。
_HAAR4 = 0.5 * torch.tensor(
    [[1., 1., 1., 1.],
     [1., -1., 1., -1.],
     [1., 1., -1., -1.],
     [1., -1., -1., 1.]])


class LearnableHaarLifting(nn.Module):
    """opt-in 可学习 2x2 Lifting；初始化为与 lwt2/ilwt2 逐值等价的正交 Haar。

    ``learnable=False`` 时基矩阵为 buffer（固定 Haar），用于逐值对齐回归测试。
    逆变换用解析逆 4x4 矩阵（正交基下等于转置），不做迭代求解。
    """

    def __init__(self, channels: int, learnable: bool = True) -> None:
        super().__init__()
        base = _HAAR4.clone()
        if bool(learnable):
            self.matrix = nn.Parameter(base)
        else:
            self.register_buffer("matrix_fixed", base, persistent=False)
            self.matrix = None  # type: ignore[assignment]

    def _M(self) -> torch.Tensor:
        return self.matrix if self.matrix is not None else self.matrix_fixed

    def analyze(self, x: torch.Tensor):
        in_dtype = x.dtype
        h, w = x.shape[-2], x.shape[-1]
        ph, pw = h % 2, w % 2
        xp = F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x
        b, c, hh, ww = xp.shape
        p = F.unfold(xp.float(), 2, stride=2).view(b, c, 4, -1)
        m = self._M().to(torch.float32)
        y = torch.einsum("ij,bcjn->bcin", m, p).view(b, c, 4, hh // 2, ww // 2)
        y = y.to(in_dtype)
        return y[:, :, 0], (y[:, :, 1], y[:, :, 2], y[:, :, 3]), (ph, pw)

    def synthesize(self, coarse: torch.Tensor,
                   details: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                   pad: Tuple[int, int], shape: Tuple[int, ...]) -> torch.Tensor:
        in_dtype = coarse.dtype
        b, c, ho, wo = shape
        ph, pw = pad
        hh, ww = ho + ph, wo + pw
        n = (hh // 2) * (ww // 2)
        y = torch.stack((coarse, details[0], details[1], details[2]), dim=2)
        y = y.float().reshape(b, c, 4, n)
        mi = torch.linalg.inv(self._M().to(torch.float32))
        p = torch.einsum("ji,bcin->bcjn", mi, y).reshape(b, c * 4, n)
        xr = F.fold(p, (hh, ww), 2, stride=2)
        return xr[..., :ho, :wo].to(in_dtype)


class SharedMultiscalePrimitives(nn.Module):
    """J-10/J-25 共享原语束：Lifting + E4 交换 + E6 可靠性，无上层任务接口。

    只含**一套**多尺度机制；不继承也不内嵌 MRSEPyramid / 固定 UAAPScaleUnit。
    """

    def __init__(self, channels: int, proj_dim: int = 128,
                 reliability_hidden: int = 32, t_dim: int = 0,
                 learnable_lifting: bool = True) -> None:
        super().__init__()
        self.lifting = LearnableHaarLifting(channels, learnable=learnable_lifting)
        self.exchange = CrossScaleExchange(channels, int(proj_dim), zero_init=False)
        self.reliability = ReliabilityMap(channels, int(reliability_hidden), int(t_dim))


class UAAPScaleUnitLearnable(nn.Module):
    """opt-in：可学习 Lifting + 可靠性约束多尺度分解（默认不实例化）。

    保留 ``analyze(v, t_emb)`` / ``synthesize(coarse, cache)`` 上层接口，和
    UAAPScaleUnit 一致；门控零起步时 analyze+synthesize 严格重建输入。
    ``primitives`` 可与 J25MultiscaleBridgeAux 共享同一实例（互斥上层）。
    """

    def __init__(self, channels: int, proj_dim: int = 128,
                 reliability_hidden: int = 32, t_dim: int = 0,
                 use_timestep: bool = True, detail_gate_init: float = 0.0,
                 learnable_lifting: bool = True,
                 primitives: Optional[SharedMultiscalePrimitives] = None) -> None:
        super().__init__()
        self.channels = int(channels)
        self.use_timestep = bool(use_timestep)
        self.cfg = UAAPConfig(
            enabled=True, levels=1, projection_dim=int(proj_dim),
            reliability=True, reliability_hidden=int(reliability_hidden),
            use_timestep=bool(use_timestep),
            detail_gate_init=float(detail_gate_init))
        self.primitives = (
            primitives if primitives is not None else SharedMultiscalePrimitives(
                channels, proj_dim, reliability_hidden,
                t_dim if use_timestep else 0, learnable_lifting))
        self.gate_detail = nn.Parameter(torch.tensor(float(detail_gate_init)))

    def analyze(self, v: torch.Tensor, t_emb: Optional[torch.Tensor] = None):
        in_dtype = v.dtype
        coarse, details, pad = self.primitives.lifting.analyze(v)
        lo, hi, di = details
        dsum = (lo.abs() + hi.abs() + di.abs()).to(in_dtype)
        if dsum.shape[-2:] != coarse.shape[-2:]:
            dsum = F.avg_pool2d(dsum, 2)
        gf = torch.tanh(self.primitives.exchange.gate_f2c).to(in_dtype)
        w = self.primitives.exchange.f2c[0].weight.dtype
        coarse = coarse + gf * self.primitives.exchange.f2c(dsum.to(w)).to(in_dtype)
        cache = {"details": details, "pad": pad, "shape": tuple(v.shape),
                 "t_emb": t_emb, "detail_sum": lo + hi + di}
        return coarse, cache

    def synthesize(self, coarse_bn: torch.Tensor, cache: Dict[str, object]):
        in_dtype = coarse_bn.dtype
        details = cache["details"]
        ph, pw = cache["pad"]
        b, c, ho, wo = cache["shape"]
        fine = self.primitives.lifting.synthesize(
            coarse_bn, details, (ph, pw), (b, c, ho, wo))
        ctx_up = F.interpolate(coarse_bn, size=fine.shape[-2:], mode="nearest")
        gc = torch.tanh(self.primitives.exchange.gate_c2f).to(in_dtype)
        w = self.primitives.exchange.c2f[0].weight.dtype
        fine = fine + gc * self.primitives.exchange.c2f(ctx_up.to(w)).to(in_dtype)
        rdt = self.primitives.reliability.net[0].weight.dtype
        r = self.primitives.reliability(
            fine.to(rdt), tuple(d.to(rdt) for d in details),
            t_emb=cache.get("t_emb")).to(in_dtype)
        detail = cache["detail_sum"].to(in_dtype)
        if detail.shape[-2:] != fine.shape[-2:]:
            detail = F.interpolate(detail, size=fine.shape[-2:], mode="nearest")
        g = torch.tanh(self.gate_detail).to(in_dtype)
        fine = fine + g * (1.0 - r) * detail
        if ph or pw:
            fine = fine[..., :ho, :wo]
            r = r[..., :ho, :wo]
        return fine, {"reliability": r}


class J25MultiscaleBridgeAux(nn.Module):
    """J-25 辅助上层接口：语义条件 -> 共享原语多尺度读出 -> 门控注入。

    与 UAAPScaleUnitLearnable 使用**同一个** SharedMultiscalePrimitives 实例，
    但保留 bridge 自己的 ``forward(x, cond, inject)`` 接口；二者上层互斥，
    不会同时挂进主干形成两套多尺度。默认不实例化、``inject=False`` 严格恒等。
    回滚：不实例化本类即可。
    """

    def __init__(self, dim: int, primitives: Optional[SharedMultiscalePrimitives] = None,
                 proj_dim: int = 128, reliability_hidden: int = 32,
                 t_dim: int = 0, learnable_lifting: bool = True,
                 gate_init: float = 0.0) -> None:
        super().__init__()
        self.primitives = (
            primitives if primitives is not None else SharedMultiscalePrimitives(
                dim, proj_dim, reliability_hidden, t_dim, learnable_lifting))
        self.read = nn.Linear(int(dim), int(dim))
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x: torch.Tensor, cond: torch.Tensor,
                inject: bool = False):
        """x:[B,C,H,W] 特征图；cond:[B,C] 语义条件；inject=False 严格恒等。"""
        if not inject:
            return {"x": x, "coarse": None, "reliability": None}
        in_dtype = x.dtype
        coarse, details, _ = self.primitives.lifting.analyze(x)
        gf = torch.tanh(self.primitives.exchange.gate_f2c).to(in_dtype)
        w = self.primitives.exchange.f2c[0].weight.dtype
        c = cond.to(in_dtype).reshape(cond.shape[0], -1, 1, 1)
        c = c.expand(-1, -1, *coarse.shape[-2:])
        coarse = coarse + gf * self.primitives.exchange.f2c(c.to(w)).to(in_dtype)
        rdt = self.primitives.reliability.net[0].weight.dtype
        r = self.primitives.reliability(
            x.to(rdt), tuple(d.to(rdt) for d in details), t_emb=None).to(in_dtype)
        if r.shape[-2:] != coarse.shape[-2:]:
            r_pool = F.avg_pool2d(r, r.shape[-2] // coarse.shape[-2],
                                  r.shape[-2] // coarse.shape[-2])
        else:
            r_pool = r
        cond_out = (coarse * r_pool.to(in_dtype)).mean(dim=(2, 3))
        rw = self.read.weight.dtype
        msg = self.read(cond_out.to(rw)).to(in_dtype).reshape(cond.shape[0], -1, 1, 1)
        return {"x": x + torch.tanh(self.gate).to(in_dtype) * msg,
                "coarse": coarse, "reliability": r}
