#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""多层语义 Token 重读（2026-12-09）。

复用而非重造：直接包装已有的 ``TextCrossAttention``（text_cross_attn.py），
它已具备 text_dim 可配、σ 门控、gate_floor 防饿死、token_mask / text_valid
的 null 语义。本模块只负责"在多个深度调用它 + 开关 + 诊断"，不写新注意力。

为什么不复用 ckpt 里的 crossmodal：
  它确实把 cross_kv 送进每层 block，但只吃 VLM 的 3072 维 vlm_cond，
  且被 a2_crossmodal_in_attn + budget 门控；用户已暂缓 VLM，且我们的语义
  token 是 512 维，无法直接复用其训练权重。

为什么用原始 semantic_tokens 而不是 refiner 输出：
  实测 step2720 的 2 层 refiner 把样本内 token 间 cos 从 raw 0.57~0.80
  抬到 0.99967~0.99991（过平滑），中心化变化量 norm 2e-5 vs 均值 11.81。
  用 refiner 输出在四个深度重读等于重复注入同一个常量。

设计纪律：默认开；PYRAGATE_SEM_REREAD=0 完全不构造/不进图；
zero_init_o=False + gate_floor>0 避免零门控死锁（2026-12-08 事故）；
PYRAGATE_SEM_REREAD_WAKEUP=0 可回滚到严格零起步。
"""
from __future__ import annotations

import math
import os
from typing import Optional, List, Dict

import torch
import torch.nn as nn

__all__ = ["MultiLayerSemanticReRead", "sem_reread_enabled"]


def sem_reread_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_SEM_REREAD", "1")).strip().lower() not in (
        "0", "false", "no", "off")


def _wakeup_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_SEM_REREAD_WAKEUP", "1")).strip().lower() not in (
        "0", "false", "no", "off")


class MultiLayerSemanticReRead(nn.Module):
    """在四个深度用同一个 TextCrossAttention 重读 512 维语义 token。

    forward(z, semantic_tokens, token_mask, depth, sigma=None) -> z'
      z: [B,N,dim]；semantic_tokens: [B,K,512]；token_mask: [B,K] bool。
    """

    # 2026-12-09 OOM 实测：4 深度在 19.94G 卡上 step2876 爆（差 216MiB），
    # checkpoint 也救不回（参数+qkv 权重常驻）。降到 2 深度（一头一尾），
    # 参数 6.3M→3.15M、激活减半。仍是"多层重读"，且 enc末/dec末是关键点。
    # 想恢复 4 深度：PYRAGATE_SEM_REREAD_4DEPTH=1（显存够的机器上）。
    # 2026-12-09 新增单深度旋钮：PYRAGATE_SEM_REREAD_DEPTH=1 只保留 enc_end，
    # 用于显存紧的卡上先验证"重读到底有没有用"（训练几步代替离线测评）；
    # =2（默认）enc_end+dec_end；4DEPTH=1 时四点全开。
    @staticmethod
    def _resolve_depths():
        _four = str(os.environ.get("PYRAGATE_SEM_REREAD_4DEPTH", "0")).strip().lower() in (
            "1", "true", "yes", "on")
        if _four:
            return ("enc_end", "bn_in", "bn_out", "dec_end")
        try:
            _n = int(os.environ.get("PYRAGATE_SEM_REREAD_DEPTH", "2"))
        except ValueError:
            _n = 2
        if _n <= 1:
            return ("enc_end",)
        return ("enc_end", "dec_end")

    DEPTHS = _resolve_depths.__func__()

    def __init__(self, dim: int, token_dim: int = 512, rank: int = 64,
                 base_gate: float = 0.1, gate_floor: float = 0.05) -> None:
        super().__init__()
        try:
            from text_cross_attn import TextCrossAttention
        except ImportError:  # pragma: no cover
            from .text_cross_attn import TextCrossAttention
        self.token_dim = int(token_dim)
        self.depths = self.DEPTHS
        # 2026-12-09 rank 旋钮：env 覆盖 cfg 传值，用于显存紧张时实测。
        # 不改默认（仍用 cfg 的 256），只给调参一个入口。
        _rank_env = os.environ.get("PYRAGATE_SEM_REREAD_RANK", "").strip()
        if _rank_env:
            try:
                rank = int(_rank_env)
            except ValueError:
                pass
        self.rank = int(rank)
        wakeup = _wakeup_enabled()
        # 复用已有类：只换 text_dim=512；rank 低秩省参数；
        # freeze_kv=False 让 K/V 能从语义 token 学到东西；
        # zero_init_o=not wakeup：默认非零起步，避免门控死锁。
        self.cross = TextCrossAttention(
            dim=int(dim),
            num_heads=max(1, int(dim) // 128),
            text_dim=int(token_dim),
            rank=self.rank,
            base_gate=float(base_gate) if wakeup else 0.0,
            gate_floor=float(gate_floor) if wakeup else 0.0,
            zero_init_o=not wakeup,
            freeze_kv=False,
        )
        self.last_diag = None
        self._wakeup = wakeup
        n = sum(p.numel() for p in self.parameters())
        print(f"[sem-reread] REUSE TextCrossAttention depths={self.depths} "
              f"text_dim={token_dim} rank={rank} params={n:,} "
              f"gate={base_gate if wakeup else 0.0} floor={gate_floor if wakeup else 0.0} "
              f"wakeup={wakeup} (回滚 PYRAGATE_SEM_REREAD=0)", flush=True)

    @torch.no_grad()
    def diagnostics(self) -> dict:
        return {
            "base_gate": round(float(self.cross.base_gate), 6),
            "gate_floor": float(self.cross.gate_floor),
            "last": self.last_diag,
            "params": sum(p.numel() for p in self.parameters()),
        }

    def forward(self, z: torch.Tensor, semantic_tokens: torch.Tensor,
                token_mask: Optional[torch.Tensor], depth: str,
                sigma: Optional[torch.Tensor] = None) -> torch.Tensor:
        if depth not in self.depths:
            raise KeyError(f"unknown sem-reread depth: {depth}")
        if semantic_tokens is None:
            return z
        if semantic_tokens.ndim == 2:
            semantic_tokens = semantic_tokens.unsqueeze(1)
        if semantic_tokens.shape[-1] != self.token_dim:
            raise ValueError(f"semantic token dim {semantic_tokens.shape[-1]} "
                             f"!= {self.token_dim}")

        # null 样本（token_mask 全 False）必须严格零贡献：
        # 交给 TextCrossAttention 的 text_valid 统一处理。
        if token_mask is None:
            text_valid = None
            safe_mask = None
        else:
            m = token_mask.to(device=z.device, dtype=torch.bool)
            if m.ndim == 1:
                m = m.unsqueeze(0)
            # SDPA 在全 False 上会出 NaN，退化成全看；再由 text_valid 关掉残差。
            safe_mask = m | (~m.any(dim=-1, keepdim=True))
            text_valid = m.any(dim=-1, keepdim=True).to(dtype=z.dtype)

        # 2026-12-09 OOM 修复：4 深度 cross-attn 激活把 19.94G 卡顶破（step2876
        # 只差 216MiB）。把 cross 前向包进梯度检查点：激活重算、不驻留，
        # 功能/数值完全不变，只省显存。PYRAGATE_SEM_REREAD_CKPT=0 回滚。
        if (torch.is_grad_enabled() and self.training
                and str(os.environ.get("PYRAGATE_SEM_REREAD_CKPT", "1")).strip().lower()
                not in ("0", "false", "no", "off")):
            from torch.utils.checkpoint import checkpoint
            z2 = checkpoint(
                self.cross, z, semantic_tokens,
                text_mask=safe_mask, sigma=sigma, text_valid=text_valid,
                use_reentrant=False)
        else:
            z2 = self.cross(z, semantic_tokens, text_mask=safe_mask, sigma=sigma,
                            text_valid=text_valid)
        if torch.is_grad_enabled() and self.training:
            self.last_diag = {
                "depth": depth,
                "delta_norm": round(float((z2 - z).detach().float().norm()), 6),
            }
        return z2


# =============================================================================
# J-11 Cross-Depth Semantic Computation（opt-in，默认不进主干）
# -----------------------------------------------------------------------------
# Y_l = X_l + Σ_{j∈K(l)} a_lj P_lj(X_j) + 预算路由。
# K(l) 只取最近 history 层（稀疏分层读取历史层），不是每层读所有历史层；
# 预算路由再按可学习分数从 K(l) 中保留 top-k 对，进一步稀疏化。
# 回滚：不构造本类即可，MultiLayerSemanticReRead 默认路径完全不受影响。
# =============================================================================
class CrossDepthSemanticComputation(nn.Module):
    """跨层重读联合算子：稀疏分层读历史层 + 预算路由。

    Args:
        dim: 每层特征宽度。
        n_layers: 层数。
        rank: 跨层投影 P_lj 的低秩宽度。
        history: 每层最多往前读多少层（稀疏关键；设为 n_layers 才等于全历史）。
        budget: 预算比例 0<budget<=1；每层实际读取对数 = ceil(budget*|K(l)|)。
    """

    def __init__(self, dim: int, n_layers: int, rank: int = 64,
                 history: int = 2, budget: float = 1.0) -> None:
        super().__init__()
        if min(dim, n_layers, rank) <= 0 or history <= 0:
            raise ValueError("dim/n_layers/rank/history must be positive")
        if not (0.0 < budget <= 1.0):
            raise ValueError("budget must be in (0, 1]")
        self.dim = int(dim)
        self.n_layers = int(n_layers)
        self.rank = int(rank)
        self.history = int(history)
        self.budget = float(budget)
        self.proj = nn.ModuleDict()     # key "l_j"：P_lj
        self.route = nn.ParameterDict()  # key "l_j"：a_lj 的 logit
        for l in range(1, self.n_layers):
            for j in range(max(0, l - self.history), l):
                key = f"{l}_{j}"
                p = nn.Sequential(nn.Linear(dim, rank), nn.SiLU(),
                                  nn.Linear(rank, dim))
                # 出口零初始化 → 起步严格恒等（Y_l = X_l），可训练解锁。
                nn.init.zeros_(p[-1].weight)
                nn.init.zeros_(p[-1].bias)
                self.proj[key] = p
                self.route[key] = nn.Parameter(torch.zeros(1))
        self.last_read: List[List[int]] = []

    def forward(self, xs: List[torch.Tensor],
                budget: Optional[float] = None) -> List[torch.Tensor]:
        """xs: 长度为 n_layers 的 [B,N,dim] 列表 -> 同形状重读后的列表。"""
        if len(xs) != self.n_layers:
            raise ValueError(f"expected {self.n_layers} layers, got {len(xs)}")
        b = self.budget if budget is None else float(budget)
        if not (0.0 < b <= 1.0):
            raise ValueError("budget must be in (0, 1]")
        self.last_read = []
        ys: List[torch.Tensor] = []
        for l, x in enumerate(xs):
            keys = [f"{l}_{j}" for j in range(max(0, l - self.history), l)]
            k = max(0, min(len(keys), math.ceil(b * len(keys))))
            if 0 < k < len(keys):
                scores = torch.stack([self.route[key] for key in keys], dim=0)
                picked = torch.topk(scores, k, dim=0).indices.flatten().tolist()
                keys = [keys[i] for i in picked]
            acc = torch.zeros_like(x)
            for key in keys:
                j = int(key.split("_")[1])
                a = torch.sigmoid(self.route[key]).to(dtype=x.dtype)
                acc = acc + a * self.proj[key](xs[j])
            self.last_read.append([int(key.split("_")[1]) for key in keys])
            ys.append(x + acc)
        return ys

    def diagnostics(self) -> Dict[str, object]:
        return {"last_read": self.last_read, "history": self.history,
                "budget": self.budget, "pairs": len(self.proj)}


def _selfcheck() -> None:
    torch.manual_seed(0)
    m = MultiLayerSemanticReRead(dim=64, token_dim=32)
    z = torch.randn(2, 20, 64)
    tok = torch.randn(2, 8, 32)
    mask = torch.ones(2, 8, dtype=torch.bool)
    for d in m.depths:
        z2 = m(z, tok, mask, d)
        assert z2.shape == z.shape and torch.isfinite(z2).all()
        z2.sum().backward()
    empty = torch.zeros(2, 8, dtype=torch.bool)
    z3 = m(z, tok, empty, "enc_end")
    assert torch.allclose(z3, z, atol=1e-6), "null 分支必须严格零贡献"
    print("[multilayer_semantic_reread] selfcheck OK (reuse TextCrossAttention)")


if __name__ == "__main__":
    _selfcheck()
