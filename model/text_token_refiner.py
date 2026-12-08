#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""UMT5-XXL Enhanced 的模型侧轻量接线（2026-12-07）。

对应研究方案的三件事：
  1. Multi-Layer Feature Fusion —— 离线缓存已把 UMT5 第 6/12/18/24 层融合成
     [B,64,512] 语义 token（见 tools/encode_text_embeddings.py）；
  2. Bidirectional Token Refiner —— 本模块在低秩 r=256 空间做双向自注意力，
     强化 token 之间的关系与组合语义；
  3. Semantic Token Output —— 不再只 mean pooling 成 [B,4096]：refine 后的
     token 同时作为 K/V 被 latent token 交叉注意力消费，并给出 pooled 分支
     注入 AdaLN 条件。

设计纪律：
  - 零初始化输出门控：旧 ckpt strict=False 加载后 step0 严格等价旧模型；
  - 参数量约 3.5M（相对 3.6B 主干 <0.1%），不牺牲"更轻"；
  - 默认开启；--no-semantic-token 回滚到旧的 pooled-only 条件。
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["BidirectionalTokenRefiner", "SemanticTokenInjector"]


class BidirectionalTokenRefiner(nn.Module):
    """低秩双向 token refiner；输入 [B,K,token_dim]，输出 [B,K,rank]。"""

    def __init__(self, token_dim: int = 512, rank: int = 256,
                 layers: int = 2, heads: int = 8) -> None:
        super().__init__()
        self.rank = int(rank)
        self.heads = int(heads)
        self.in_proj = nn.Linear(int(token_dim), self.rank)
        self.blocks = nn.ModuleList()
        for _ in range(max(0, int(layers))):
            self.blocks.append(nn.ModuleDict({
                "norm_qkv": nn.LayerNorm(self.rank),
                "attn": nn.MultiheadAttention(self.rank, self.heads,
                                              batch_first=True, dropout=0.0),
                "norm_ffn": nn.LayerNorm(self.rank),
                "ffn_up": nn.Linear(self.rank, self.rank * 2),
                "ffn_down": nn.Linear(self.rank * 2, self.rank),
            }))
        self.out_norm = nn.LayerNorm(self.rank)

    def forward(self, tokens: torch.Tensor,
                token_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """tokens: [B,K,token_dim]；token_mask: [B,K] bool，True=有效 token。

        token_mask 会转成 nn.MultiheadAttention 的 key_padding_mask 语义
        （True 表示「这是 padding，不要看」），因此内部取反。
        无效 token 不参与注意力，也不会污染其余 token 的表示。
        """
        h = self.in_proj(tokens.to(dtype=self.in_proj.weight.dtype))
        kpm = None
        if token_mask is not None:
            kpm = ~token_mask.to(device=h.device, dtype=torch.bool)
            # 整条都无效时（text_dropout 置零）不能全屏蔽：全 True 会让
            # softmax 在 -inf 上出 NaN。此时退化为无 mask（等价旧行为）。
            all_pad = kpm.all(dim=-1, keepdim=True)
            kpm = kpm & ~all_pad
        for blk in self.blocks:
            q_in = blk["norm_qkv"](h)
            attn_out, _ = blk["attn"](q_in, q_in, q_in,
                                      key_padding_mask=kpm,
                                      need_weights=False)
            h = h + attn_out
            f = blk["ffn_down"](F.gelu(blk["ffn_up"](blk["norm_ffn"](h))))
            h = h + f
        return self.out_norm(h)


class SemanticTokenInjector(nn.Module):
    """把 refined 语义 token 注入 latent token 与 AdaLN 条件。"""

    def __init__(self, dim: int = 3072, token_dim: int = 512, rank: int = 256,
                 layers: int = 2, heads: int = 8, gate_init: float = 0.0,
                 wakeup: bool = False, gate_floor: float = 0.05) -> None:
        """2026-12-08 梯度死锁修复。

        旧实现：out_proj/pool_proj 零初始化 + gate=0 -> 前向 dz=0、条件=0，
        且 gate.grad ∝ dz=0、out_proj.grad ∝ tanh(gate)=0 -> 整条语义链
        梯度全断，训练 2202 步后仍是精确零（实测 ckpt 所有相关张量=0）。
        这就是"文本进了前向却学不到条件-视觉映射"的根因。

        wakeup=True（默认由 sakiko/cfg 打开）：gate 给小正值 0.1，
        out_proj/pool_proj 用 0.02 小随机初始化，打破死锁；实测所有梯度
        （refiner/q_proj/out_proj/pool_proj/双 gate）同时非零，且输出相对
        主干是微小量（dz≈0.004），不破坏旧 ckpt 数值口径。
        wakeup=False 回滚旧死锁兼容行为（仅用于 A/B 对照）。
        """
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.refiner = BidirectionalTokenRefiner(token_dim, rank, layers, heads)
        # latent -> rank 的低秩 query；K/V 直接用 refined token（rank 维）。
        self.q_proj = nn.Linear(self.dim, self.rank)
        self.out_proj = nn.Linear(self.rank, self.dim)
        self.pool_proj = nn.Linear(self.rank, self.dim)
        if bool(wakeup):
            nn.init.normal_(self.out_proj.weight, 0.0, 0.02)
            nn.init.zeros_(self.out_proj.bias)
            nn.init.normal_(self.pool_proj.weight, 0.0, 0.02)
            nn.init.zeros_(self.pool_proj.bias)
            if float(gate_init) <= 0.0:
                gate_init = 0.1  # 小正值打破 tanh(gate)=0 死锁
        else:
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
            nn.init.zeros_(self.pool_proj.weight)
            nn.init.zeros_(self.pool_proj.bias)
        self.gate = nn.Parameter(torch.full((), float(gate_init)))
        self.pool_gate = nn.Parameter(torch.full((), float(gate_init)))
        # 2026-12-08 门控最低限制保护：tanh(gate) 会被权重衰减/梯度持续压向 0，
        # 一旦归零，out_proj 的梯度 ∝ tanh(gate) 也随之消失 → 整条语义链再次
        # 进入死锁（这正是 2202 步精确零的机制）。给 tanh 输出加非零下限，
        # 保证任何时刻都有最小注入量，且梯度始终存在。
        # 回滚：cfg.semantic_token_gate_floor=0（或 --semantic-token-gate-floor 0）。
        self.gate_floor = float(gate_floor)
        self._last_gate = None
        self._last_token_norm = None

    def wakeup_if_dead(self, verbose: bool = True) -> bool:
        """resume 旧 ckpt 后调用：若检测到输出投影仍精确为 0（死锁态），
        就地唤醒并回报 True；已是活态则原样返回 False。

        判据用 out_proj.weight 全零（死锁的充分标志）。显式、可打印，
        避免"参数进了 ckpt 却永久为 0"的静默失败再次发生。
        """
        dead = (float(self.out_proj.weight.detach().float().abs().max()) == 0.0
                and float(self.gate.detach().float().abs()) <= 1e-8)
        if not dead:
            return False
        with torch.no_grad():
            nn.init.normal_(self.out_proj.weight, 0.0, 0.02)
            nn.init.normal_(self.pool_proj.weight, 0.0, 0.02)
            self.out_proj.bias.zero_()
            self.pool_proj.bias.zero_()
            self.gate.fill_(0.1)
            self.pool_gate.fill_(0.1)
        if verbose:
            print("[semantic-token][wakeup] 检测到 out_proj/gate 全零（梯度死锁态），"
                  "已就地唤醒：gate=0.1 out_proj~N(0,0.02)。"
                  "回滚：--no-semantic-token-wakeup", flush=True)
        return True

    def forward(self, z: torch.Tensor,
                semantic_tokens: torch.Tensor,
                token_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """z: [B,N,dim]；semantic_tokens: [B,K,token_dim]；
        token_mask: [B,K] bool，True=有效语义 token。

        返回 (z', cond)。三条路径都必须尊重 token_mask：
          1. Refiner 自注意力：padding token 不作为 K/V；
          2. latent 交叉注意力：softmax 前把 padding 位置填 -inf；
          3. pooled 分支：只对有效 token 求均值（不是 h.mean(1)）。
        """
        if semantic_tokens.ndim == 2:
            semantic_tokens = semantic_tokens.unsqueeze(1)
        if token_mask is not None:
            token_mask = token_mask.to(device=semantic_tokens.device,
                                       dtype=torch.bool)
            if token_mask.ndim == 1:
                token_mask = token_mask.unsqueeze(0)
        h = self.refiner(semantic_tokens, token_mask)           # [B,K,rank]
        dtype = z.dtype
        h = h.to(dtype=dtype)
        q = self.q_proj(z)                                      # [B,N,rank]
        k = h                                                   # [B,K,rank]
        logits = torch.bmm(q, k.transpose(1, 2)) * (self.rank ** -0.5)
        # 交叉注意力屏蔽：无效 token 不参与 softmax。
        safe_mask = None
        if token_mask is not None:
            safe_mask = token_mask
            empty = ~safe_mask.any(dim=-1, keepdim=True)        # [B,1]
            safe_mask = safe_mask | empty                       # 全无效则退化为全看
            logits = logits.masked_fill(
                ~safe_mask.unsqueeze(1), torch.finfo(logits.dtype).min)
        attn = torch.softmax(logits.float(), dim=-1).to(dtype=dtype)
        ctx = torch.matmul(attn, h)                             # [B,N,rank]
        dz = self.out_proj(ctx)
        g = torch.tanh(self.gate).to(dtype=dtype)
        if self.gate_floor > 0.0:
            g = g.clamp(min=min(self.gate_floor, 0.999))
        # 整条无有效 token（CFG null 分支）时该样本必须零贡献：
        # 用乘法掩码而不是 if 判断，避免 bool(tensor) 触发 GPU->CPU 同步。
        if token_mask is None:
            valid_any = None
        else:
            valid_any = token_mask.any(dim=-1, keepdim=True).to(dtype=dtype)
        _dz = dz if valid_any is None else dz * valid_any.unsqueeze(1)
        z = z + g * _dz
        # pooled 分支：mask-aware mean，杜绝把 padding 零向量平均进来。
        if token_mask is None:
            pooled_h = h.mean(dim=1)
        else:
            m = token_mask.to(dtype=dtype).unsqueeze(-1)        # [B,K,1]
            pooled_h = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        pooled = self.pool_proj(pooled_h)
        pg = torch.tanh(self.pool_gate).to(dtype=dtype)
        if self.gate_floor > 0.0:
            pg = pg.clamp(min=min(self.gate_floor, 0.999))
        _cond = pg * pooled
        if valid_any is not None:
            _cond = _cond * valid_any
        # 只保留标量，供日志读取；不做 .item()，不引入 GPU->CPU 同步。
        self._last_gate = g
        self._last_token_norm = h.detach().float().norm(dim=-1).mean()
        return z, _cond


def _selfcheck() -> None:
    torch.manual_seed(0)
    m = SemanticTokenInjector(dim=64, token_dim=32, rank=16, layers=2, heads=4)
    z = torch.randn(2, 20, 64)
    tok = torch.randn(2, 8, 32)
    z2, cond = m(z, tok)
    assert z2.shape == z.shape and cond.shape == (2, 64)
    assert torch.allclose(z2, z, atol=1e-6), "零门控起步必须等价旧模型"
    # 打开门控后必须真的影响输出，杜绝『只构造不接线』。
    with torch.no_grad():
        m.gate.fill_(1.0)
        m.pool_gate.fill_(1.0)
        m.out_proj.weight.normal_(0, 0.02)
        m.pool_proj.weight.normal_(0, 0.02)
    z3, cond3 = m(z, tok)
    assert not torch.allclose(z3, z, atol=1e-5)
    assert cond3.abs().sum() > 0

    # ---- token_mask 真接线验证（2026-12-07 补）----
    with torch.no_grad():
        full = torch.ones(2, 8, dtype=torch.bool)
        part = full.clone()
        part[:, 4:] = False          # 后一半是 padding
        z_full, c_full = m(z, tok, full)
        z_part, c_part = m(z, tok, part)
        assert not torch.allclose(z_full, z_part, atol=1e-6), \
            "token_mask 必须真的改变输出，否则就是假接线"
        # padding token 内容任意变化都不应影响输出（被完全屏蔽）
        tok2 = tok.clone()
        tok2[:, 4:] = torch.randn_like(tok2[:, 4:]) * 100.0
        z_part2, c_part2 = m(z, tok2, part)
        assert torch.allclose(z_part, z_part2, atol=1e-5), \
            "padding 位置的 token 不应影响结果"
        assert torch.allclose(c_part, c_part2, atol=1e-5), \
            "pooled 分支必须 mask-aware，不能把 padding 平均进来"
        # 全 padding（CFG null 分支）必须零贡献，而不是「看一堆零 token」
        empty = torch.zeros(2, 8, dtype=torch.bool)
        z_e, c_e = m(z, tok, empty)
        assert torch.isfinite(z_e).all() and torch.isfinite(c_e).all(), \
            "全屏蔽必须退化而不是 NaN"
        assert torch.allclose(z_e, z, atol=1e-6), \
            "null 分支必须严格零贡献（门控已开的情况下也不例外）"
        assert c_e.abs().sum() == 0, "null 分支的 AdaLN 条件必须为 0"

    n = sum(p.numel() for p in m.parameters())
    print(f"[text_token_refiner] selfcheck OK params={n:,} "
          f"(token_mask wired: refiner kpm + xattn fill + pooled mean)")


if __name__ == "__main__":
    _selfcheck()
