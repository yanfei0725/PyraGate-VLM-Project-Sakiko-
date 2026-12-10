"""Trainable Bidirectional Sparse Attention (BSA) - paper-faithful core.

参考：Bidirectional Sparse Attention for Faster Video Diffusion Training
(arXiv 2509.01085, ByteDance). 本文件是从论文机制出发的 PyTorch 重写，
不是 FastVideo 的 training-free VSA 推理实现，也未复制 BSA 参考代码。

三个关键点：
1) Annealed Attention Sparsity Schedule：全局步号控制，前 warmup 步全注意力；
   之后每 step_every 步提高 sparsity，直到上限；KV 预算同步降到 kv_min_ratio。
2) 可微选择：Gumbel soft mask + 硬 top-k 的 straight-through 估计。
3) 双向动态：Query 端按语义相似度；KV 端按统计相关度分块选择。
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_GLOBAL_STEP = 0


def set_global_step(step: int) -> None:
    global _GLOBAL_STEP
    _GLOBAL_STEP = int(step)


def get_global_step() -> int:
    return _GLOBAL_STEP


class AnnealedSparsitySchedule:
    """BSA 退火调度器；所有阈值都可由环境变量覆盖，便于短程 A/B。"""

    def __init__(self,
                 warmup_steps: int | None = None,
                 step_every: int | None = None,
                 increment: float | None = None,
                 max_sparsity: float | None = None,
                 kv_min_ratio: float | None = None,
                 tau_start: float | None = None,
                 tau_end: float | None = None,
                 tau_steps: int | None = None):
        self.warmup_steps = int(
            warmup_steps if warmup_steps is not None
            else os.environ.get("BSA_WARMUP_STEPS", "1000"))
        self.step_every = int(
            step_every if step_every is not None
            else os.environ.get("BSA_STEP_EVERY", "30"))
        self.increment = float(
            increment if increment is not None
            else os.environ.get("BSA_SPARSITY_INCREMENT", "0.03"))
        self.max_sparsity = float(
            max_sparsity if max_sparsity is not None
            else os.environ.get("BSA_MAX_SPARSITY", "0.95"))
        self.kv_min_ratio = float(
            kv_min_ratio if kv_min_ratio is not None
            else os.environ.get("BSA_KV_MIN_RATIO", "0.10"))
        self.tau_start = float(
            tau_start if tau_start is not None
            else os.environ.get("BSA_TAU_START", "2.0"))
        self.tau_end = float(
            tau_end if tau_end is not None
            else os.environ.get("BSA_TAU_END", "0.5"))
        self.tau_steps = int(
            tau_steps if tau_steps is not None
            else os.environ.get("BSA_TAU_STEPS", "2000"))

    def state(self, step: int | None = None) -> dict:
        s = get_global_step() if step is None else int(step)
        if s < self.warmup_steps:
            return {"active": False, "sparsity": 0.0,
                    "q_keep": 1.0, "kv_keep": 1.0,
                    "tau": self.tau_start, "step": s}
        n = max(0, (s - self.warmup_steps) // max(1, self.step_every))
        sparsity = min(self.max_sparsity, n * self.increment)
        q_keep = max(1.0 - self.max_sparsity, 1.0 - sparsity)
        kv_keep = max(self.kv_min_ratio, 1.0 - sparsity)
        t = min(1.0, (s - self.warmup_steps) / max(1, self.tau_steps))
        tau = self.tau_start + (self.tau_end - self.tau_start) * t
        return {"active": True, "sparsity": sparsity,
                "q_keep": q_keep, "kv_keep": kv_keep,
                "tau": tau, "step": s}


def _st_topk(logits: torch.Tensor, keep_ratio: float, tau: float,
             training: bool) -> torch.Tensor:
    """Straight-through Gumbel top-k：前向硬选择，反向走 soft mask。"""
    B, H, N = logits.shape
    k = max(1, min(N, int(round(N * max(0.0, min(1.0, keep_ratio))))))
    if training:
        gumbel = -torch.empty_like(logits).exponential_().log_()
        soft = F.softmax((logits + gumbel) / max(tau, 1e-4), dim=-1)
    else:
        soft = F.softmax(logits / max(tau, 1e-4), dim=-1)
    idx = torch.topk(logits, k=k, dim=-1).indices
    hard = torch.zeros_like(logits).scatter_(-1, idx, 1.0)
    if not training:
        return hard
    return (hard - soft).detach() + soft


def _causal_mask(n: int, device, dtype) -> torch.Tensor:
    m = torch.ones(n, n, device=device, dtype=torch.bool).triu(1)
    return torch.zeros(n, n, device=device, dtype=dtype).masked_fill(m, -1e4)


def bsa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                  is_causal: bool = False,
                  global_step: int | None = None,
                  schedule: AnnealedSparsitySchedule | None = None,
                  block_size: int = 64,
                  scale: float | None = None,
                  rope_grid=None) -> torch.Tensor:
    """BSA 前向。q/k/v 形状 [B,H,N,D]，返回同形状。

    只在 schedule.active 时启用稀疏；warmup 期间数学上等价于全注意力。
    """
    sch = schedule or AnnealedSparsitySchedule()
    st = sch.state(global_step)
    if not st["active"] or st["sparsity"] <= 0.0:
        return F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=is_causal, scale=scale)
    # 2026-12-05：短序列守卫。TemporalAttention 的序列长度只有 T=4，
    # 在它上面做块稀疏毫无意义（nb=1），且 pad 到 64 反而白算 16 倍。
    if int(block_size) > 0 and q.shape[2] < int(block_size) * 2:
        return F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=is_causal, scale=scale)

    B, H, N, D = q.shape
    device, dtype = q.device, q.dtype
    sc = float(scale or (D ** -0.5))
    training = q.requires_grad or k.requires_grad or v.requires_grad

    # Query 端：语义相似度（与 batch 内 query 质心比较）决定信息量。
    qn = F.normalize(q.float(), dim=-1)
    proto = F.normalize(qn.mean(dim=2, keepdim=True), dim=-1)
    q_logits = (qn * proto).sum(dim=-1)                    # [B,H,N]
    if rope_grid is not None and len(rope_grid) == 3:
        # 时间/空间分别路由：两路各自 top-k，再按 OR 合并保留集合。
        # 这是论文"分别针对时间和空间维度调整稀疏度"的轻量落地；
        # bias 只影响选择，不改变 attention 数值本身。
        Tg, Hg, Wg = (int(rope_grid[0]), int(rope_grid[1]), int(rope_grid[2]))
        if Tg * Hg * Wg == N:
            pos = torch.arange(N, device=device)
            t_idx = pos // (Hg * Wg)
            s_idx = pos % (Hg * Wg)
            tb = float(os.environ.get("BSA_TIME_BIAS", "0.10")) * (
                t_idx.float() / max(1, Tg - 1) - 0.5)
            sb = float(os.environ.get("BSA_SPACE_BIAS", "0.10")) * (
                (s_idx % Wg).float() / max(1, Wg - 1) - 0.5)
            mult = float(os.environ.get("BSA_AXIS_KEEP_MULT", "1.20"))
            k_t = min(1.0, st["q_keep"] * mult)
            k_s = min(1.0, st["q_keep"] * mult)
            mt = _st_topk(q_logits + tb[None, None, :], k_t, st["tau"], training)
            ms = _st_topk(q_logits + sb[None, None, :], k_s, st["tau"], training)
            mq = 1.0 - (1.0 - mt) * (1.0 - ms)
        else:
            mq = _st_topk(q_logits, st["q_keep"], st["tau"], training)
    else:
        mq = _st_topk(q_logits, st["q_keep"], st["tau"], training)

    # KV 端：分块统计相关度；每块一个 logit，再按预算保留块。
    # 2026-12-07 修复：KV 分块基数必须用 k 的实际长度 K，不能用 q 的 N。
    # cross_kv 场景 k = cat(self_k[M=N], cross_k)，长度 N+M≠N；旧代码用 N 算
    # nb 后 reshape k 会 shape mismatch（step1028 实测 N=384 / K=416 崩溃）。
    # KV 选择向量 mk 必须覆盖 K 个 key，才能与 logits[B,H,N,K] 做 mask。
    # 回滚：BSA_KV_LEN_FIX=0 恢复旧 N-based 分块（可复现旧崩溃，仅对照用）。
    bs = max(1, int(block_size))
    _kv_len_fix = os.environ.get("BSA_KV_LEN_FIX", "1").strip().lower() not in ("0", "false", "off")
    K = k.shape[2] if _kv_len_fix else N
    if not globals().get("_BSA_KV_LEN_FIX_LOGGED"):
        globals()["_BSA_KV_LEN_FIX_LOGGED"] = True
        print(f"[bsa-kv-fix] KV 分块基数=k.shape[2] enabled={_kv_len_fix} "
              f"rollback=BSA_KV_LEN_FIX=0", flush=True)
    nb = (K + bs - 1) // bs
    pad = nb * bs - K
    if pad:
        kp = F.pad(k, (0, 0, 0, pad))
    else:
        kp = k
    kb = kp.reshape(B, H, nb, bs, D).float().mean(dim=3)   # [B,H,nb,D]
    denom = mq.sum(dim=2, keepdim=True).clamp_min(1.0)
    q_sel = (q.float() * mq.unsqueeze(-1)).sum(dim=2) / denom
    kv_logits = (F.normalize(q_sel, dim=-1).unsqueeze(2)
                 * F.normalize(kb, dim=-1)).sum(dim=-1)     # [B,H,nb]
    mk_block = _st_topk(kv_logits, st["kv_keep"], st["tau"], training)
    mk = mk_block.unsqueeze(3).expand(B, H, nb, bs).reshape(B, H, nb * bs)[..., :K]
    mk = mk.to(dtype=q.dtype)

    # 软 mask 乘到注意力 logits；非稀疏路径仍是标准 softmax attention。
    logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) * sc
    mask = mq.to(torch.float32)[..., :, None] * mk.to(torch.float32)[..., None, :]
    logits = logits + (1.0 - mask) * (-1e4)
    if is_causal:
        logits = logits + _causal_mask(N, device, torch.float32)
    y = F.softmax(logits, dim=-1).to(dtype) @ v
    return y


def vsa2_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   is_causal: bool = False,
                   global_step: int | None = None,
                   schedule: AnnealedSparsitySchedule | None = None,
                   block_size: int = 32,
                   scale: float | None = None,
                   rope_grid=None) -> torch.Tensor:
    """VSA2 近似版：更细的块路由 + sparse rebasing。

    官方 VSA2 论文（fine-grained router + sparse rebasing）未放代码，本实现
    只保留设计思想，不声称复现官方 kernel；用于和 BSA 做收益 A/B。
    """
    y = bsa_attention(q, k, v, is_causal=is_causal,
                      global_step=global_step, schedule=schedule,
                      block_size=block_size, scale=scale, rope_grid=rope_grid)
    strength = float(os.environ.get("VSA2_REBASE_STRENGTH", "0.25"))
    if strength > 0.0:
        # 用 value 的 token 均值做廉价 rebasing，避免为统计再算一遍 full attention。
        target = v.mean(dim=2, keepdim=True).detach()
        y = y + strength * (target - y.mean(dim=2, keepdim=True).detach())
    return y
