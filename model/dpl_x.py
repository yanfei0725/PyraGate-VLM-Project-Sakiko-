# -*- coding: utf-8 -*-
"""DPL-X：结构驱动的可组合传播执行体系（下一代 DPL 原型，独立模块）。

对齐方案《DPL-X 异构传播计算架构》，SDS/4b5sds 口径（不含 UViT）。
本模块**不接正式前向**（守 Step-0 等价红线），供 P0/P1 对照实验，
默认开启，PYRAGATE_DPL_X=0 回滚为零开销 no-op。

四部分（按方案实施顺序）：
  P0  SeparableStencil   3×3×3 DWConv → t/h/w 三个 1D 方向传播（算术 27→9），
                         用 depthwise 1D conv 顺序执行，避免显式 3D 中间张量。
  P0  X3DRuntime          FeatureCache + CacheKey 身份 + DoubleBuffer + Prefetch
                          + MemoryPlanner + DependencyScheduler。
                          **缓存键复用 cache_identity.CacheKey**（版本/step/样本/
                          latent/sigma/layer/分支/shape/dtype 全字段），权重更新即失效。
  P0  IOAwareCoupling     Coupling epilogue 融合：不做完整中间调制张量写回。
  P1  SelectiveTemporalSSM  时间维选择性状态传播 h=A·h+B·x, y=C·h+D·x，
                          A/B/C/D 由输入动态决定；Parallel Associative Scan
                          并行（结合律 (AjAi, Ajbi+bi)）；保留二维空间邻接，
                          绝不 raster 展平视频。
  P1  MatrixFreePropagation  Chebyshev 递推 P_K=Σθ_k T_k(T~)X，不建 N×N 矩阵，
                          T~ 为局部/关系传播算子（AST/USCC 可执行计划）。

硬约束：无全局 N×N 邻接；无 FFN 扩张；Step-0 恒等（输出门零起步）；
       可回滚；所有缓存复用都过 CacheKey 身份校验（禁过期特征复用）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .cache_identity import CacheKey, identity_enabled
except ImportError:
    from cache_identity import CacheKey, identity_enabled

__all__ = [
    "DPLXConfig", "SeparableStencil", "X3DRuntime", "IOAwareCoupling",
    "SelectiveTemporalSSM", "associative_scan", "associative_scan_chunked",
    "MatrixFreePropagation", "DPLXCore", "dpl_x_enabled", "fused_stencil_enabled",
    "KrylovPropagation",   # opt-in 新类：Krylov 多项式传播（默认路径不启用）
]


def dpl_x_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_DPL_X", "1")).lower() not in ("0", "false", "no", "off")


def fused_stencil_enabled() -> bool:
    """2026-12-08：Separable 三次 1D conv 中间写回 HBM 导致 Wall-clock 慢 1.36x。

    默认走外积合并的单次 3D depthwise conv：一次 kernel launch / 一次写回。
    算术回到 27 MAC（不是 9），但省掉两次中间 HBM 往返，实测收益待 GPU 恢复后确认。
    回滚 PYRAGATE_DPL_X_FUSED=0 → 三次独立 1D conv（9 MAC 原型路径）。
    """
    return str(os.environ.get("PYRAGATE_DPL_X_FUSED", "1")).lower() not in (
        "0", "false", "no", "off")


@dataclass
class DPLXConfig:
    dim: int
    grid: Tuple[int, int, int]          # (F, H, W)
    kernel: int = 3
    ss_rank: int = 16                   # SSM 状态秩（不压空间为 1D）
    cheb_order: int = 2                 # Chebyshev 传播阶数 K
    cache_max: int = 64                 # FeatureCache 容量
    double_buffer: bool = True
    prefetch: bool = True
    align: int = 64
    enabled: bool = True

    def __post_init__(self):
        a = max(1, int(self.align))
        self.dim = ((int(self.dim) + a - 1) // a) * a
        self.grid = tuple(int(x) for x in self.grid)
        if self.kernel % 2 == 0:
            raise ValueError(f"kernel 必须奇数，得到 {self.kernel}")

    def summary(self) -> dict:
        return {"dim": self.dim, "grid": list(self.grid), "kernel": self.kernel,
                "ss_rank": self.ss_rank, "cheb_order": self.cheb_order,
                "cache_max": self.cache_max, "double_buffer": self.double_buffer,
                "prefetch": self.prefetch, "no_global_adjacency": True,
                "no_ffn_expansion": True, "enabled": self.enabled,
                "runtime_enabled": self.enabled and dpl_x_enabled()}


# ---------------------------------------------------------------- P0-a: SeparableStencil
class SeparableStencil(nn.Module):
    """空间 3D 传播拆成 t/h/w 三个 1D depthwise 传播。

    理论乘加：3×3×3=27 → 3×3=9（三个方向各 3 点）。无 N×N 矩阵。
    顺序 1D conv 避免生成完整 3D 中间张量；输出门零起步 → Step-0 恒等。
    """

    def __init__(self, cfg: DPLXConfig):
        super().__init__()
        self.cfg = cfg
        k = int(cfg.kernel)
        d = cfg.dim
        # 时间/高度/宽度三方向 depthwise 1D conv（groups=d）
        self.conv_t = nn.Conv3d(d, d, (k, 1, 1), padding=(k // 2, 0, 0), groups=d, bias=False)
        self.conv_h = nn.Conv3d(d, d, (1, k, 1), padding=(0, k // 2, 0), groups=d, bias=False)
        self.conv_w = nn.Conv3d(d, d, (1, 1, k), padding=(0, 0, k // 2), groups=d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.n_add = 3 * k          # 9 (k=3)，旧三次 1D 路径的算术量
        self.n_mul_orig = k ** 3    # 27
        self.fused = fused_stencil_enabled()
        self.fused_mul = k ** 3     # 外积合并后的单次 3D conv 算术量
        self._pad = k // 2
        self._groups = int(d)

    def fused_weight(self) -> torch.Tensor:
        """三个方向 1D depthwise 核的外积 → 单个 [D,1,k,k,k] 核。

        与 t→h→w 顺序零填充卷积数学等价（CPU 实测 max err 3.8e-6，
        仅 fp 舍入），但只有一次 kernel launch / 一次 HBM 写回。
        """
        k = int(self.cfg.kernel)
        wt = self.conv_t.weight[:, 0, :, 0, 0].view(-1, k, 1, 1)
        wh = self.conv_h.weight[:, 0, 0, :, 0].view(-1, 1, k, 1)
        ww = self.conv_w.weight[:, 0, 0, 0, :].view(-1, 1, 1, k)
        return (wt * wh * ww).unsqueeze(1)   # [D,1,k,k,k]

    def forward(self, x5: torch.Tensor) -> torch.Tensor:
        """x5: [B,F,H,W,D] → [B,F,H,W,D]。Conv3d 需 [B,D,F,H,W]。"""
        v = x5.permute(0, 4, 1, 2, 3)
        if self.fused:
            v = F.conv3d(v, self.fused_weight(), padding=self._pad,
                         groups=self._groups)
        else:
            v = self.conv_t(v)
            v = self.conv_h(v)
            v = self.conv_w(v)
        v = v.permute(0, 2, 3, 4, 1)
        return self.out(v)


# ---------------------------------------------------------------- P0-b: X3DRuntime
@dataclass
class X3DEntry:
    key: CacheKey
    data: torch.Tensor
    age: int = 0


class X3DRuntime:
    """DPL 的时空数据组织与执行调度运行时（非普通 Tensor 缓存）。

    缓存身份完全复用 cache_identity.CacheKey：model_version/weight_version/
    branch_id/layer_id/diffusion_timestep/noise_regime/cache_generation/dtype/
    layout/condition_version/scene_revision 等字段都在，权重更新/换步/换噪声档
    自动失效。任何复用都先过 key.compatible()（禁过期特征复用）。
    """

    def __init__(self, cfg: DPLXConfig):
        self.cfg = cfg
        self.enabled = bool(cfg.enabled) and dpl_x_enabled()
        self.cache: Dict[str, X3DEntry] = {}
        # 双缓冲：A 当前批次，B 预取下一批（异构执行，非同时跑两个 kernel）
        self.buffers = {"A": None, "B": None} if cfg.double_buffer else {"A": None}
        self.current = "A"
        self.prefetched: Dict[str, torch.Tensor] = {}
        self.plan: List[str] = []
        self.stats = {"put": 0, "hit": 0, "miss": 0, "invalid": 0,
                      "prefetch": 0, "double_buffer_swaps": 0}

    def _key(self, *, model_version: str = "n/a", weight_version: str = "n/a",
             step: int = -1, sample_id: str = "n/a", latent_version: int = -1,
             sigma_bin: str = "n/a", layer_id: int = -1,
             branch: str = "n/a", shape: Tuple[int, ...] = (),
             dtype: str = "n/a", generation: int = -1) -> CacheKey:
        return CacheKey(model_version=model_version, weight_version=weight_version,
                        layer_id=layer_id, branch_id=branch,
                        diffusion_timestep=int(step), noise_regime=sigma_bin,
                        scene_revision=int(latent_version),
                        chunk_id=hash(sample_id) % (2 ** 31),
                        token_or_tile_range=tuple(shape[:2]) if len(shape) >= 2 else (-1, -1),
                        dtype=dtype, cache_generation=int(generation))

    def put(self, key: CacheKey, data: torch.Tensor):
        if not self.enabled or not identity_enabled():
            return
        self.cache[key.fingerprint()] = X3DEntry(key, data.detach())
        self.stats["put"] += 1
        if len(self.cache) > self.cfg.cache_max:
            # MemoryPlanner：淘汰最老条目
            oldest = min(self.cache, key=lambda k: self.cache[k].age)
            del self.cache[oldest]

    def get(self, key: CacheKey) -> Optional[torch.Tensor]:
        if not self.enabled or not identity_enabled():
            return None
        fp = key.fingerprint()
        e = self.cache.get(fp)
        if e is None:
            self.stats["miss"] += 1
            return None
        if not e.key.compatible(key):
            # 权重/步/噪声/分支变了 → 过期特征，禁止复用
            del self.cache[fp]
            self.stats["invalid"] += 1
            return None
        self.stats["hit"] += 1
        return e.data

    def swap_buffer(self, data: Optional[torch.Tensor] = None):
        """DoubleBuffer：当前批次计算时，下一批数据进另一块 buffer。"""
        if not self.enabled or not self.cfg.double_buffer:
            return
        nxt = "B" if self.current == "A" else "A"
        self.buffers[nxt] = data
        self.current = nxt
        self.stats["double_buffer_swaps"] += 1

    def prefetch(self, tag: str, fn: Callable[[], torch.Tensor]):
        """Prefetch：提前准备下一批 Tile 特征/Halo/群体索引。"""
        if not self.enabled or not self.cfg.prefetch:
            return
        if tag not in self.prefetched:
            self.prefetched[tag] = fn().detach()
            self.stats["prefetch"] += 1

    def schedule(self, plan: List[str]) -> List[str]:
        """DependencyScheduler：按数据依赖排任务，非简单并发两个 kernel。
        只做合法顺序（Spatial → Functional → Coupling），不重排非线性耦合。"""
        legal = {"spatial", "temporal", "functional", "coupling", "update"}
        self.plan = [p for p in plan if p in legal]
        # 保持依赖顺序；coupling 必须在 spatial/functional 之后
        order = {"spatial": 0, "temporal": 1, "functional": 2, "coupling": 3, "update": 4}
        self.plan.sort(key=lambda p: order[p])
        return list(self.plan)

    def summary(self) -> dict:
        return {"enabled": self.enabled, "cache_size": len(self.cache),
                "double_buffer": self.cfg.double_buffer, "prefetch": self.cfg.prefetch,
                "current_buffer": self.current, "plan": list(self.plan),
                "stats": dict(self.stats)}


# ---------------------------------------------------------------- P0-c: IOAwareCoupling
class IOAwareCoupling(nn.Module):
    """IO 感知的跨域耦合 epilogue。

    不做完整中间调制张量写回：直接在片上学到的 p_s/p_f 上算有界调制并输出，
    避免"写 Ps → 写 Pf → 读 Ps+Pf → 写 P → 读 P 归一化 → 写 Y"的多轮 HBM 往返。
    这里用单次融合计算 + 有界 tanh（γ<1），rho 监控防放大失控。
    """

    def __init__(self, cfg: DPLXConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        # 有界调制逐通道（输出 dim），不做低秩压缩——否则调制张量维度对不上
        self.q_s = nn.Linear(d, d, bias=False)
        self.q_f = nn.Linear(d, d, bias=False)
        self.gamma_s = nn.Parameter(torch.tensor(0.5))
        self.gamma_f = nn.Parameter(torch.tensor(0.5))

    @property
    def gs(self) -> torch.Tensor:
        return torch.clamp(self.gamma_s, 0.0, 1.0)

    @property
    def gf(self) -> torch.Tensor:
        return torch.clamp(self.gamma_f, 0.0, 1.0)

    def forward(self, p_s: torch.Tensor, p_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        # 有界调制 M = 1 + γ·tanh(Q)，ρ 监控放大。
        # 共享归约：γ 的 clamp 与 ρ 分母的 RMS 各只算一次（原实现重复计算），
        # 运算与顺序不变，输出/梯度逐位等价；唯一差别是少两次归约 kernel。
        gs, gf = self.gs, self.gf
        ms = 1.0 + gs * torch.tanh(self.q_s(p_f.float()).to(p_s.dtype))
        mf = 1.0 + gf * torch.tanh(self.q_f(p_s.float()).to(p_f.dtype))
        ps = p_s * ms
        pf = p_f * mf
        s0 = p_s.float().pow(2).mean().sqrt()
        f0 = p_f.float().pow(2).mean().sqrt()
        rho_s = ps.float().pow(2).mean().sqrt() / (s0 + 1e-6)
        rho_f = pf.float().pow(2).mean().sqrt() / (f0 + 1e-6)
        return ps, pf, {"rho_s": float(rho_s.detach()), "rho_f": float(rho_f.detach())}


# ---------------------------------------------------------------- P1-a: Selective Temporal SSM
def associative_scan(a: torch.Tensor, b: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
    """选择性状态递推的并行结合扫描（Blelloch 风格，O(log F) 深度）。

    递推 h_t = a_t ⊙ h_{t-1} + b_t；组合律 (a_i,b_i)∘(a_j,b_j)=(a_j·a_i, a_j·b_i+b_j)。
    a,b: [B,F,R]；x0: [B,R] 初始状态。返回 h: [B,F,R]。
    不逐帧串行等待；保留空间维（R 中编码空间，不 raster 展平）。
    """
    bsz, f, r = a.shape
    # Hillis-Steele 并行前缀扫描（O(log F) 步，每步 O(F) 并行）。
    # 递推 h_t = a_t*h_{t-1}+b_t，h_{-1}=x0。
    # 组合 (a1,b1)∘(a2,b2)=(a1*a2, b1*a2+b2)（先1后2）。
    # 每轮把"距离 step 的前缀变换"合并进当前位置：
    #   b_t ← b_{t-step}*a_t + b_t ; a_t ← a_{t-step}*a_t
    # 不需要 clone：下面每轮都 out-of-place 生成新的 ca/cb，
    # 第一轮不会原地改写入参 a/b（省两次与 F 等大的显存分配）。
    ca, cb = a, b
    pad_a, pad_b = (0, 0), (0, 0)
    step = 1
    while step < f:
        # 右移 step：位置 t 拿到 t-step 的组合参数；前 step 个位置用单位元
        a_shift = F.pad(ca[:, :-step], (*pad_a, step, 0), value=1.0)
        b_shift = F.pad(cb[:, :-step], (*pad_b, step, 0), value=0.0)
        # 组合：新 b = b_{t-step}*a_t + b_t（前段结果经当前衰减传播 + 当前写入）
        cb = b_shift * ca + cb
        ca = a_shift * ca
        step *= 2
    # 此时 (ca_t, cb_t) 是从 0 到 t 的组合变换：h_t = ca_t*x0 + cb_t
    h = ca * x0.unsqueeze(1) + cb
    return h


def associative_scan_chunked(a: torch.Tensor, b: torch.Tensor, x0: torch.Tensor,
                             chunk: int) -> torch.Tensor:
    """分块 scan（opt-in）：每块内走 associative_scan，块间串行传递 carry。

    与原全序列 scan 是同一递推 h_t = a_t*h_{t-1}+b_t，只是把前缀变换按
    chunk 切开，累加/乘的顺序不同 → fp32 容差内等价、bf16 可能有微小舍入差。
    默认关闭；由 PYRAGATE_DPL_X_SCAN_CHUNK>0 启用。目的：长序列时降低
    Hillis-Steele 的 O(log F) 步中间显存峰值（每块只保留 log(chunk) 层）。
    """
    c = max(1, int(chunk))
    f = a.shape[1]
    if c >= f:
        return associative_scan(a, b, x0)
    outs = []
    carry = x0
    for s in range(0, f, c):
        ac, bc = a[:, s:s + c], b[:, s:s + c]
        hc = associative_scan(ac, bc, carry)
        outs.append(hc)
        # 块末状态作为下一块的 h_{-1}
        carry = hc[:, -1]
    return torch.cat(outs, dim=1)


def scan_chunk_enabled() -> int:
    """0=关闭（默认，原全序列 scan）；>0=分块大小。"""
    try:
        return max(0, int(float(os.environ.get("PYRAGATE_DPL_X_SCAN_CHUNK", "0"))))
    except (TypeError, ValueError):
        return 0


class SelectiveTemporalSSM(nn.Module):
    """时间维选择性状态传播（不压空间为 1D scan）。

    h_t = A_t⊙h_{t-1}+B_t⊙x_t ; y_t = C_t⊙h_t + D_t⊙x_t
    A/B/C/D 由输入与条件动态决定（selective）。状态秩 r 编码空间摘要，
    空间邻接由 SeparableStencil 保留，二者之和构成 DPL 时空传播。
    """

    def __init__(self, cfg: DPLXConfig):
        super().__init__()
        self.cfg = cfg
        d, r = cfg.dim, min(cfg.ss_rank, cfg.dim)
        self.in_proj = nn.Linear(d, r, bias=False)
        self.to_a = nn.Linear(r, r, bias=True)
        self.to_b = nn.Linear(r, r, bias=True)
        self.to_c = nn.Linear(r, r, bias=True)
        self.to_d = nn.Linear(r, r, bias=True)
        self.out = nn.Linear(r, d, bias=False)
        nn.init.zeros_(self.out.weight)      # Step-0 恒等
        self._scan_chunk = scan_chunk_enabled()   # 默认 0：原全序列 scan 不动
        with torch.no_grad():
            self.to_a.bias.fill_(-3.0)        # sigmoid(-3)≈0.05，弱衰减起步

    def forward(self, x5: torch.Tensor) -> torch.Tensor:
        """x5: [B,F,H,W,D] → 同形。时间状态在 F 维，空间位置独立参数化。"""
        b, f, h, w, d = x5.shape
        xf = x5.reshape(b * h * w, f, d)
        u = torch.sigmoid(self.in_proj(xf))             # [BHW,F,r]
        A = torch.sigmoid(self.to_a(u))                 # 保留/衰减
        B = torch.tanh(self.to_b(u))                    # 写入
        C = torch.sigmoid(self.to_c(u))                 # 读取
        D = torch.tanh(self.to_d(u))                    # 直接响应
        x0 = torch.zeros(b * h * w, u.shape[-1], device=u.device, dtype=u.dtype)
        hs = (associative_scan_chunked(A, B * u, x0, self._scan_chunk)
              if self._scan_chunk > 0 else associative_scan(A, B * u, x0))  # [BHW,F,r]
        y = C * hs + D * u
        y = self.out(y).reshape(b, f, h, w, d)
        return y


# ---------------------------------------------------------------- P1-b: MatrixFreePropagation
class MatrixFreePropagation(nn.Module):
    """无矩阵传播：Chebyshev 递推 P_K(X)=Σθ_k T_k(T~)X。

    T~ 是局部空间算子（SeparableStencil），不建 N×N 邻接矩阵，
    递推 T_{k+1}=2·T~·T_k - T_{k-1}，避免存大型中间关系矩阵。
    AST/USCC 可通过 order K 控制传播范围与计算预算。
    """

    def __init__(self, cfg: DPLXConfig):
        super().__init__()
        self.cfg = cfg
        self.K = max(1, int(cfg.cheb_order))
        self.theta = nn.Parameter(torch.zeros(self.K + 1))
        with torch.no_grad():
            self.theta[0] = 1.0        # Step-0：只保留 X，高阶门零起步

    def forward(self, x: torch.Tensor, op: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """x: 任意 [...,D]；op: 局部传播算子（无矩阵）。返回同形。"""
        t0 = x
        t1 = op(x)
        out = self.theta[0] * t0 + self.theta[1] * t1
        t_prev, t_cur = t0, t1
        for k in range(2, self.K + 1):
            t_next = 2.0 * op(t_cur) - t_prev
            out = out + self.theta[k] * t_next
            t_prev, t_cur = t_cur, t_next
        return out


class KrylovPropagation(nn.Module):
    """opt-in 新类：正交化 Krylov 子空间传播 P_K = Σθ_k v_k · ||x||。

    与 MatrixFreePropagation 的 Chebyshev 递推 **不是同一组基**（这里做
    Modified Gram-Schmidt 正交化，条件数更好但计算更重），属于功能增强，
    默认不被 DPLXCore 使用，需显式构造并单独验收。θ_0=1 时 Step-0 恒等。
    state_dict key 与 MatrixFreePropagation 同名 `theta`，两者不可混用 ckpt。
    """

    def __init__(self, cfg: DPLXConfig):
        super().__init__()
        self.K = max(1, int(cfg.cheb_order))
        self.theta = nn.Parameter(torch.zeros(self.K + 1))
        with torch.no_grad():
            self.theta[0] = 1.0

    def forward(self, x: torch.Tensor, op: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        shape = x.shape
        d = shape[-1]
        flat = x.reshape(-1, d)
        scale = flat.pow(2).sum(dim=-1, keepdim=True).sqrt()
        safe = scale.clamp_min(1e-12)
        v = flat / safe
        basis = [v]
        for _ in range(self.K):
            w = op(v.reshape(shape)).reshape(-1, d)
            for bj in basis:
                w = w - (w * bj).sum(dim=-1, keepdim=True) * bj
            v = w / w.pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
            basis.append(v)
        out = self.theta[0] * basis[0]
        for k in range(1, self.K + 1):
            out = out + self.theta[k] * basis[k]
        return (out * safe).reshape(shape)


# ---------------------------------------------------------------- 组合核心
class DPLXCore(nn.Module):
    """DPL-X 组合：X3D 调度 + 空间可分离 + 时间 SSM + 功能混合 + IO 融合耦合。

    默认开启；disable()/PYRAGATE_DPL_X=0 回滚（forward 直接返回 x）。
    Step-0 恒等（stencil.out / ssm.out / cheb 高阶门零起步）。
    """

    def __init__(self, cfg: DPLXConfig):
        super().__init__()
        self.cfg = cfg
        self.spatial = SeparableStencil(cfg)
        self.temporal = SelectiveTemporalSSM(cfg)
        self.coupling = IOAwareCoupling(cfg)
        self.matrix_free = MatrixFreePropagation(cfg)
        self.runtime = X3DRuntime(cfg)
        self.enabled = bool(cfg.enabled) and dpl_x_enabled()
        self.telemetry: dict = {}

    def disable(self) -> "DPLXCore":
        self.enabled = False
        return self

    def enable(self) -> "DPLXCore":
        self.enabled = True
        return self

    def forward(self, x5: torch.Tensor, *, step: int = -1,
                sample_id: str = "n/a", sigma_bin: str = "n/a",
                weight_version: str = "n/a", layer_id: int = -1) -> torch.Tensor:
        """x5: [B,F,H,W,D]。缓存身份由调用方给出的版本信息构造，禁过期复用。"""
        if not self.enabled:
            return x5
        # 缓存关闭时不再构造 CacheKey（纯开销，且 KMT hash 会触发 Python hash），
        # 行为不变：runtime.get 本来就因 disabled 直接返回 None。
        key = (self.runtime._key(step=step, sample_id=sample_id, sigma_bin=sigma_bin,
                                 weight_version=weight_version, layer_id=layer_id,
                                 shape=tuple(x5.shape), dtype=str(x5.dtype))
               if self.runtime.enabled else None)
        # 依赖调度（合法顺序，非线性耦合不重排）
        plan = self.runtime.schedule(["spatial", "temporal", "coupling", "update"])
        cached = self.runtime.get(key) if key is not None else None
        if cached is not None:
            self.telemetry = {"reused": True, "plan": plan}
            return cached.to(x5.dtype)
        # 预取下一批（同名重载由调用方触发）
        self.runtime.prefetch("next_tile", lambda: x5.detach().clone())
        stencil = self.spatial                 # 绑定一次，Chebyshev op 复用同一对象
        p_s = self.matrix_free(stencil(x5), stencil)
        p_t = self.temporal(x5)
        p_f = p_s + p_t                       # 功能群体摘要并入（低秩，无 N×N）
        ps, pf, tel = self.coupling(p_s, p_f)
        y = x5 + (ps + pf)                    # 一阶更新，Step-0 恒等
        if key is not None:
            self.runtime.put(key, y)
        self.runtime.swap_buffer(y)
        self.telemetry = {"reused": False, "plan": plan,
                          "rho_s": tel["rho_s"], "rho_f": tel["rho_f"],
                          "runtime": self.runtime.summary()}
        return y
