# -*- coding: utf-8 -*-
"""共享 S-R 条件投影层（2026-12-02）。

审计结论：现有 `to_s` / `to_r` 是两套独立矩阵，输入侧共享 `cond_proj`，
**不存在**"共享 trunk + 双链出口"的投影层。本模块补的就是这一层。

设计约束（为什么这么写）：
- 共享 trunk 只算一次，S/R 各自只出一个低秩出口，省掉一次同规模矩阵乘；
- 出口末层**零初始化** → step0 对 s_tok / r_tok 严格恒等，旧 ckpt 可热启动；
- `share_trunk=False` 时可退化成两条独立 trunk，用于 A/B 对照（证明共享本身有效）；
- 不做任何 in-place 操作，不碰现有 `cond_proj` / `plan` 权重。

用法（注入端）::

    proj = SharedSRProjection(dim=768, s_dim=128, r_dim=128, rank=64)
    d_s, d_r = proj(cond)          # cond: [B, dim]
    s_tok = s_tok + d_s.unsqueeze(1)
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SharedSRProjection"]


class SharedSRProjection(nn.Module):
    """共享 trunk + S/R 双出口的条件投影。

    Args:
        dim: 条件向量宽度（SDS 主干 dim）。
        s_dim: S 链条宽。
        r_dim: R 链条宽。
        rank: 共享 trunk 低秩宽度。
        share_trunk: False 时退化为两条独立 trunk（A/B 对照用）。
        zero_init: True 时两个出口末层零初始化（默认，保证 step0 恒等）。
    """

    def __init__(self, dim: int, s_dim: int, r_dim: int, rank: int = 64,
                 share_trunk: bool = True, zero_init: bool = True,
                 norm: bool = True) -> None:
        super().__init__()
        if dim <= 0 or s_dim <= 0 or r_dim <= 0 or rank <= 0:
            raise ValueError("dim/s_dim/r_dim/rank must be positive")
        self.dim = int(dim)
        self.s_dim = int(s_dim)
        self.r_dim = int(r_dim)
        self.rank = int(rank)
        self.share_trunk = bool(share_trunk)

        def _trunk() -> nn.Sequential:
            layers = [nn.Linear(dim, rank * 2), nn.SiLU(), nn.Linear(rank * 2, rank)]
            return nn.Sequential(*layers)

        if self.share_trunk:
            self.trunk = _trunk()
            self.trunk_r: Optional[nn.Module] = None
        else:
            self.trunk = _trunk()
            self.trunk_r = _trunk()

        self.norm = nn.LayerNorm(rank) if norm else nn.Identity()
        self.to_s = nn.Linear(rank, s_dim)
        self.to_r = nn.Linear(rank, r_dim)
        if zero_init:
            for head in (self.to_s, self.to_r):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        # G9：share_trunk 时 h_s==h_r，把 to_s/to_r 合成一次投影；
        # G9_SR_FUSE=0 回滚。参数名/key 不变。
        self._fuse = str(os.environ.get("G9_SR_FUSE", "1")).strip().lower() \
            not in ("0", "false", "no", "off")
        self._last_diag: Dict[str, Any] = {}

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """cond: [B, dim] -> (d_s [B, s_dim], d_r [B, r_dim])。"""
        if cond.dim() != 2 or cond.shape[-1] != self.dim:
            raise ValueError(
                f"cond must be [B, {self.dim}], got {tuple(cond.shape)}")
        # 权重可能是 bf16、输入是 fp32（或反之）：对齐到权重 dtype，避免静默失败。
        target = self.trunk[0].weight.dtype
        if cond.dtype != target:
            cond = cond.to(target)
        h_s = self.norm(self.trunk(cond))
        if self.trunk_r is None:
            h_r = h_s
        else:
            h_r = self.norm(self.trunk_r(cond))
        if self._fuse and self.trunk_r is None:
            w = torch.cat([self.to_s.weight, self.to_r.weight], dim=0)
            bb = torch.cat([self.to_s.bias, self.to_r.bias], dim=0)
            d = F.linear(h_s, w, bb)
            d_s = d[..., :self.s_dim]
            d_r = d[..., self.s_dim:]
        else:
            d_s = self.to_s(h_s)
            d_r = self.to_r(h_r)
        if self.training:
            with torch.no_grad():
                self._last_diag = {
                    "d_s_norm": float(d_s.float().norm(dim=-1).mean()),
                    "d_r_norm": float(d_r.float().norm(dim=-1).mean()),
                    "shared_trunk": self.share_trunk,
                }
        return d_s, d_r

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, s_dim={self.s_dim}, r_dim={self.r_dim}, "
                f"rank={self.rank}, share_trunk={self.share_trunk}")

    def diagnostics(self) -> Dict[str, Any]:
        out = dict(self._last_diag)
        with torch.no_grad():
            out["to_s_weight_norm"] = float(self.to_s.weight.float().norm())
            out["to_r_weight_norm"] = float(self.to_r.weight.float().norm())
        return out
