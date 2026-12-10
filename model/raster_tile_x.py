#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HSTA-R R3：RasterTile-X — 时空瓦片执行系统（独立算子原型）。

对齐 HELIOS-X HSTA-R 文档 §5。把时空 latent 划分为规则 Tile，按对象/区域/
时间建立工作项，用局部 Tile Attention + Halo + Shifted + Global Correction
组织局部计算。**这是独立算子原型，不进主干 forward、不改 loss、不改 ckpt。**

文档 §5.2 的 9 个组件对应实现：
  1 Tile Binner        -> TileBinner.bin()            静态规则分桶
  2 Tile Worklist       -> TileWorkItem / build_worklist()  紧凑任务表
  3 Tile Scheduler      -> TileScheduler.select()      路径/时钟/优先级
  4 Tile Attention      -> tile_attention()            局部时空注意力
  5 Halo Exchange       -> gather_with_halo()         邻接边界交换
  6 Shifted Tile        -> TileBinner(bin_shifted)     跨层变分块起点
  7 Global Tokens       -> global_correction()        稀疏远程修正
  8 Tile Cache          -> TileCache                   误差门限复用
  9 Tile Fusion         -> fused_tile_attention()      合并算子减少中间张量

数据契约（文档 §5.3 TileWorkItem）：tile_id / pyramid_level / frame_range /
spatial_bounds / halo_bounds / object_ids / relation_ids / ast_node_ids /
update_clock / compute_policy / cache_version。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# attention：math 后端做数值对齐基准；实际部署由主干 attn_backend 决定
try:
    from attn_backend import attention as _dispatch_attn
except ImportError:  # pragma: no cover
    from .attn_backend import attention as _dispatch_attn


# ---------------------------------------------------------------------------
# 1/2/3. Tile Binner + Worklist + Scheduler（纯整数/CPU，无 GPU 张量）
# ---------------------------------------------------------------------------
@dataclass
class TileWorkItem:
    """文档 §5.3 工作项数据契约。"""
    tile_id: int
    pyramid_level: int = 1
    frame_range: Tuple[int, int] = (0, 1)
    spatial_bounds: Tuple[int, int, int, int] = (0, 0, 0, 0)  # y0,y1,x0,x1
    halo_bounds: Tuple[int, int, int, int] = (0, 0, 0, 0)
    object_ids: List[int] = field(default_factory=list)
    relation_ids: List[int] = field(default_factory=list)
    ast_node_ids: List[str] = field(default_factory=list)
    update_clock: str = "local"       # global/regional/local
    compute_policy: str = "tile_attn"
    cache_version: int = 0


class TileBinner:
    """静态规则 Tile Binner：把 (T,H,W) latent 网格切成规则时空 Tile。"""

    def __init__(self, tile_hw: Tuple[int, int] = (4, 4),
                 tile_t: int = 1, halo: int = 1, shifted: bool = False):
        self.th, self.tw = int(tile_hw[0]), int(tile_hw[1])
        self.tile_t = max(1, int(tile_t))
        self.halo = max(0, int(halo))
        self.shifted = bool(shifted)

    def bin(self, grid: Tuple[int, int, int]) -> List[TileWorkItem]:
        T, H, W = (int(x) for x in grid)
        dy = self.th // 2 if self.shifted else 0   # 6. Shifted Tile：跨层改起点
        dx = self.tw // 2 if self.shifted else 0
        items: List[TileWorkItem] = []
        tid = 0
        for t0 in range(0, T, self.tile_t):
            for y0 in range(-dy, H, self.th):
                for x0 in range(-dx, W, self.tw):
                    y1, x1 = y0 + self.th, x0 + self.tw
                    # 边界 clamp；halo 只用于取邻域，不改变真实 tile 范围
                    hy0, hy1 = max(0, y0 - self.halo), min(H, y1 + self.halo)
                    hx0, hx1 = max(0, x0 - self.halo), min(W, x1 + self.halo)
                    if hy1 <= hy0 or hx1 <= hx0:     # 完全在界外的 shifted tile
                        continue
                    items.append(TileWorkItem(
                        tile_id=tid, frame_range=(t0, min(T, t0 + self.tile_t)),
                        spatial_bounds=(max(0, y0), min(H, y1), max(0, x0), min(W, x1)),
                        halo_bounds=(hy0, hy1, hx0, hx1),
                        update_clock="local", compute_policy="tile_attn",
                    ))
                    tid += 1
        return items


class TileScheduler:
    """文档 §5.2-3：按 update_clock/优先级选择计算路径。静态时钟，无学习。"""

    def __init__(self, global_every: int = 8, regional_every: int = 4):
        self.global_every = max(1, global_every)
        self.regional_every = max(1, regional_every)

    def select(self, item: TileWorkItem, step: int,
               importance: float = 0.5) -> Tuple[bool, str]:
        """返回 (是否执行, 计算策略)。重要 tile 提级到 regional/global 时钟。"""
        if importance >= 0.9 or step % self.global_every == 0:
            return True, "global_correction"
        if importance >= 0.6 or step % self.regional_every == 0:
            return True, "regional"
        return True, item.compute_policy


# ---------------------------------------------------------------------------
# 4/5/9. Tile Attention + Halo Exchange + Fusion
# ---------------------------------------------------------------------------
def gather_with_halo(x: torch.Tensor, grid: Tuple[int, int, int],
                     item: TileWorkItem, halo: int) -> torch.Tensor:
    """从 [B, N, C] 取单个 tile 的 halo 邻域，返回 [B, Nh, C]。"""
    B, N, C = x.shape
    T, H, W = grid
    y0, y1, x0, x1 = item.halo_bounds
    t0, t1 = item.frame_range
    feat = x.view(B, T, H, W, C)
    return feat[:, t0:t1, y0:y1, x0:x1, :].reshape(B, -1, C)


def tile_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   num_heads: int, backend: str = "math") -> torch.Tensor:
    """局部 Tile 时空注意力。q/k/v: [B, Nt, C]（同一 tile 的 halo 邻域）。"""
    B, Nt, C = q.shape
    h = num_heads
    qh = q.view(B, Nt, h, C // h).transpose(1, 2)
    kh = k.view(B, Nt, h, C // h).transpose(1, 2)
    vh = v.view(B, Nt, h, C // h).transpose(1, 2)
    # 独立原型固定 math 后端：tile 形状多变，flash/triton 会对每种形状重编译。
    # 生产接入时由主干 attn_backend 统一决策，这里不做伪装。
    y = _dispatch_attn(qh, kh, vh, backend="math")
    return y.transpose(1, 2).reshape(B, Nt, C)


def fused_tile_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                         num_heads: int) -> torch.Tensor:
    """Tile Fusion：q/k/v 一次线性投影后并入单次 attention，减少中间张量。

    这里 q/k/v 已经由 caller 投影好，fusion 的价值在于 halo 邻域只 gather 一次
    并共享（由 RasterTileX.forward 的 once-gather 实现），本函数用 SDPA 单 kernel
    替代手写 softmax+matmul，减少显存往返。
    """
    B, Nt, C = q.shape
    h = num_heads
    qh = q.view(B, Nt, h, C // h).transpose(1, 2)
    kh = k.view(B, Nt, h, C // h).transpose(1, 2)
    vh = v.view(B, Nt, h, C // h).transpose(1, 2)
    y = F.scaled_dot_product_attention(qh, kh, vh)
    return y.transpose(1, 2).reshape(B, Nt, C)


# ---------------------------------------------------------------------------
# 7/8. Global Correction + Tile Cache
# ---------------------------------------------------------------------------
def global_correction(x: torch.Tensor, global_tokens: torch.Tensor,
                      gate: float = 0.1) -> torch.Tensor:
    """稀疏远程修正：少量 global token 经注意力补局部 Tile 缺失的长程关系。"""
    B, N, C = x.shape
    G = global_tokens.shape[1]
    attn = torch.softmax(torch.bmm(x, global_tokens.transpose(1, 2)) / (C ** 0.5), dim=-1)
    msg = torch.bmm(attn, global_tokens)
    return x + float(gate) * msg


class TileCache:
    """文档 §5.2-8：通过误差检查的 Tile 中间状态可复用。绑定 cache_version。"""

    def __init__(self, err_thresh: float = 1e-3, max_entries: int = 512):
        self.err_thresh = float(err_thresh)
        self.max_entries = int(max_entries)
        self._store: Dict[int, Tuple[int, torch.Tensor]] = {}

    def get(self, item: TileWorkItem, probe: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if probe is None:
            return None
        hit = self._store.get(item.tile_id)
        if hit is None or hit[0] != item.cache_version:
            return None
        cached = hit[1]
        if cached.shape != probe.shape:
            return None
        err = float((cached - probe).abs().mean())
        return cached if err <= self.err_thresh else None

    def put(self, item: TileWorkItem, value: torch.Tensor) -> None:
        if len(self._store) >= self.max_entries:
            self._store.clear()  # 简单容量策略；生产可用 LRU
        self._store[item.tile_id] = (item.cache_version, value.detach().clone())

    def clear(self) -> None:
        self._store.clear()

    def stats(self) -> dict:
        return {"entries": len(self._store), "err_thresh": self.err_thresh}


# ---------------------------------------------------------------------------
# 顶层模块：把 1-9 组件串成可调用的独立算子
# ---------------------------------------------------------------------------
class RasterTileX(nn.Module):
    """独立 RasterTile-X 算子。输入 [B, T, H, W, C] 或 [B, N, C] + grid。

    不进主干 forward；供 R3 独立验收与后续 Rendering Strand 候选接入。
    """

    def __init__(self, dim: int, num_heads: int = 4,
                 tile_hw: Tuple[int, int] = (4, 4), tile_t: int = 1,
                 halo: int = 1, global_tokens: int = 4,
                 shifted: bool = False, global_gate: float = 0.1):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        assert self.dim % self.num_heads == 0
        self.binner = TileBinner(tile_hw, tile_t, halo, shifted)
        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=False)
        self.proj = nn.Linear(self.dim, self.dim, bias=False)
        self.gtok = nn.Parameter(torch.randn(1, int(global_tokens), self.dim) * 0.02)
        # 零起步：初始等价恒等映射，热启动不破坏权重
        nn.init.zeros_(self.proj.weight)
        self.global_gate = nn.Parameter(torch.tensor(float(global_gate)))
        self.cache = TileCache()
        self.last_worklist: List[TileWorkItem] = []
        # G9：tile 计划只由 binner 配置与 grid 决定，缓存避免每步重建工作项；
        # 同时复用无状态的 TileScheduler。G9_RASTER_PLAN_CACHE=0 回滚。
        self._plan_cache: Dict[tuple, List[TileWorkItem]] = {}
        self._sched = TileScheduler()
        self._plan_cache_on = (
            str(os.environ.get("G9_RASTER_PLAN_CACHE", "1")).strip().lower()
            not in ("0", "false", "no", "off"))

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int],
                step: int = 0, use_cache: bool = False) -> torch.Tensor:
        B, N, C = x.shape
        T, H, W = grid
        assert N == T * H * W, f"N={N} != T*H*W={T*H*W}"
        if self._plan_cache_on:
            key = (tuple(grid), self.binner.th, self.binner.tw,
                   self.binner.tile_t, self.binner.halo, self.binner.shifted)
            items = self._plan_cache.get(key)
            if items is None:
                items = self.binner.bin(grid)
                self._plan_cache[key] = items
            sched = self._sched
        else:
            items = self.binner.bin(grid)
            sched = TileScheduler()
        self.last_worklist = items
        out = torch.zeros_like(x)

        for it in items:
            do_run, policy = sched.select(it, step)
            if not do_run:
                continue
            tile = gather_with_halo(x, grid, it, self.binner.halo)
            q, k, v = self.qkv(tile).chunk(3, dim=-1)
            y = (fused_tile_attention(q, k, v, self.num_heads)
                 if policy in ("tile_attn", "regional")
                 else tile_attention(q, k, v, self.num_heads))
            y = self.proj(y)
            # 只把真实 tile 范围写回（halo 仅提供上下文，不覆盖邻域）
            gy0, gy1, gx0, gx1 = it.spatial_bounds
            hy0, hy1, hx0, hx1 = it.halo_bounds
            t0, t1 = it.frame_range
            # 从带 halo 的 y 中切出真实 tile 区
            yy = y.view(B, max(1, t1 - t0), hy1 - hy0, hx1 - hx0, C)
            oy0, oy1 = gy0 - hy0, gy1 - hy0
            ox0, ox1 = gx0 - hx0, gx1 - hx0
            real = yy[:, :, oy0:oy1, ox0:ox1, :]
            out_tile = out.view(B, T, H, W, C)
            out_tile[:, t0:t1, gy0:gy1, gx0:gx1, :] += real

        out = global_correction(out, self.gtok.expand(B, -1, -1),
                                float(torch.tanh(self.global_gate)))
        return out


def build_raster_tile_x(dim: int, **kwargs) -> RasterTileX:
    return RasterTileX(dim, **kwargs)


# ---------------------------------------------------------------------------
# R2-G7 / OP_089：路径审计标记 + 独立 opt-in 壳（不做性能瓶颈优化）
# ---------------------------------------------------------------------------
# 审计事实：uvit3d.py 全文无 raster_tile_x / RasterTileX 引用；主干里只有
# cross_scale_consistency.py 与 gcl_geometry.py 复用无状态的 TileBinner。
# 因此 RasterTileX 本体默认不进主干，本轮不把它当瓶颈改执行路径。
IN_TRUNK = False


class RasterTileXOptIn(RasterTileX):
    """独立 opt-in 壳：默认 ``enabled=False`` 时 forward 严格恒等。

    仅用于 R3 独立验收/后续候选接入；生产主干不构造、不引用。启用后与原
    ``RasterTileX.forward`` 逐值等价（参数/state_dict/签名全部继承）。
    回滚：不实例化本类，或保持 ``enabled=False``。
    """

    def __init__(self, dim: int, *args, enabled: bool = False, **kwargs) -> None:
        super().__init__(dim, *args, **kwargs)
        self.enabled = bool(enabled)

    def forward(self, x: torch.Tensor, grid: Tuple[int, int, int],
                step: int = 0, use_cache: bool = False) -> torch.Tensor:
        if not self.enabled:
            return x
        return super().forward(x, grid, step=step, use_cache=use_cache)
