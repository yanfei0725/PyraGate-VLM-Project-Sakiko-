"""BSA 真稀疏执行路径（query gather + KV block gather + 分组 bmm）。

与 Dense BSA 的关系
-------------------
`bsa_attention()`（`bsa_attention.py`）**保持原样不动**，作为兼容性基线：
它先算完整 N×N 的 `q@k^T`，再把不要的位置用 `(1-mask)*(-1e4)` 压掉，
softmax 与 `@v` 也都在完整 N 上做。稀疏「选择」是真的，但计算量一点没省。

本文件是**新实现**，只对「有效 Query 行 × 选中 KV 块」做计算。

三类 Query 行的显式语义（本实现的核心约定）
------------------------------------------
真稀疏路径不能靠 dense 版那种「整行减 1e4」的隐式行为 —— 因为 softmax 平移
不变，整行全 mask 时 dense 版实际算的是**完整 attention**。这里把三类行分开
定义，任何一种都有确定输出：

1. **正常行** `valid = q_valid & (mq > 0)`
   只对 `nk` 个选中 KV 块做 attention。query 端与 KV 端都做了 gather，
   计算量正比于 `kq × nk*bs`，而不是 `N × N`。

2. **全零 Query 行** `zero = q_valid & (mq <= 0)`
   query 本身有效，但没被 query 端 top-k 选中（即 q_keep 之外的行）。
   **输出恒为 0 向量，明确表示「本行不参与」**。
   绝不对空/无意义的 KV 集合做 softmax，也绝不退化成完整注意力。

3. **无效 Query 行** `invalid = ~q_valid`
   query 本身是零向量（或调用方标记为 padding/无效）。
   在**选择阶段**就把 `q_logits` 置 `-inf`，使其永不进入 top-k；
   输出恒为 0。

空集合保护
----------
`kq = max(1, ...)`、`nk = max(1, ...)` 保证至少各保留 1 个，因此 softmax 的
输入维度恒 ≥ 1。若外部强制传入 0，显式抛错而不是让 softmax 产出 NaN。

未做（明确留白）
----------------
- `rope_grid` 双路 OR 合并后每行保留数量不固定，无法组成统一 bmm，
  此时自动退化为「只 KV 稀疏 + 行 mask」（仍遵守上述三类行语义，只是
  query 端不省计算）。
- 跨 head 的 block 集合不同，用 batch 维 bmm 天然支持，无需额外处理。
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .bsa_attention import AnnealedSparsitySchedule

_EPS_Q = 1e-8

# ---------------------------------------------------------------------------
# 2026-12-08 WSL SDPA 安全包装。
# gfx1100 + WSL ROCm wheel 上 SDPA 的 FLASH/EFFICIENT 后端会抛
# hipErrorInvalidImage；裸 F.scaled_dot_product_attention 会自动选中坏后端，
# 导致 BSA warmup / 短序列 / 全零行补算等所有 fallback 分支直接崩训练。
# 这里在 POSIX 上钉死 MATH 后端；Windows 保持原行为不动（历史配方）。
# 回滚：PYRAGATE_BSA_SDPA_SAFE=0。
# ---------------------------------------------------------------------------
try:
    from torch.nn.attention import SDPBackend, sdpa_kernel as _sdpa_kernel
    _HAS_SDPA_KERNEL = True
except Exception:                                    # pragma: no cover
    SDPBackend = None
    _sdpa_kernel = None
    _HAS_SDPA_KERNEL = False


def _bsa_sdpa(q, k, v, *, is_causal=False, scale=None, attn_mask=None):
    """BSA 内部所有 SDPA 的统一入口：WSL 上钉死 MATH，避免坏 kernel。"""
    _safe = str(os.environ.get("PYRAGATE_BSA_SDPA_SAFE", "1")).strip().lower() not in (
        "0", "false", "no", "off")
    if (_safe and os.name != "nt" and _HAS_SDPA_KERNEL and q.is_cuda):
        with _sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0,
                is_causal=is_causal, scale=scale)
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=0.0,
        is_causal=is_causal, scale=scale)


def _block_indices(kv_logits: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    """按块相关度取硬 top-k 索引，返回 [B,H,nk]，nk >= 1。"""
    nb = kv_logits.shape[-1]
    nk = max(1, min(nb, int(round(nb * max(0.0, min(1.0, float(keep_ratio)))))))
    return torch.topk(kv_logits, k=nk, dim=-1).indices


def _select_logits(q: torch.Tensor, kp: torch.Tensor, st: dict,
                   bs: int, rope_grid=None, q_valid: torch.Tensor | None = None,
                   policy: str = "baseline", schedule=None):
    """选择打分。

    Args:
        policy:
            "baseline"  —— 原选择逻辑，与 Dense BSA 一致（默认，保证数值基线）
            "protected" —— 叠加重要性保护 + 局部连续性平滑（见 bsa_policy.py）

    Returns:
        kv_logits: [B,H,nb] 块级相关度
        mq:        [B,H,N]  0/1 硬 mask（无效行恒 0）
        q_idx:     [B,H,kq] 硬索引；双路 OR 合并导致数量不固定时为 None
    """
    B, H, N, D = q.shape
    nb = kp.shape[2] // bs
    qn = F.normalize(q.float(), dim=-1)
    proto = F.normalize(qn.mean(dim=2, keepdim=True), dim=-1)
    q_logits = (qn * proto).sum(dim=-1)                     # [B,H,N]

    # 无效行（query 恒零）在选择阶段就排除，避免它们被 top-k 选中
    if q_valid is not None and not bool(q_valid.all()):
        q_logits = q_logits.masked_fill(~q_valid, float("-inf"))

    kq = max(1, min(N, int(round(N * st["q_keep"]))))
    q_idx = None
    if rope_grid is not None and len(rope_grid) == 3:
        Tg, Hg, Wg = (int(rope_grid[0]), int(rope_grid[1]), int(rope_grid[2]))
        if Tg * Hg * Wg == N:
            device = q.device
            pos = torch.arange(N, device=device)
            t_idx = pos // (Hg * Wg)
            s_idx = pos % (Hg * Wg)
            tb = float(os.environ.get("BSA_TIME_BIAS", "0.10")) * (
                t_idx.float() / max(1, Tg - 1) - 0.5)
            sb = float(os.environ.get("BSA_SPACE_BIAS", "0.10")) * (
                (s_idx % Wg).float() / max(1, Wg - 1) - 0.5)
            it = torch.topk(q_logits + tb[None, None, :], kq, dim=-1).indices
            isp = torch.topk(q_logits + sb[None, None, :], kq, dim=-1).indices
            mt = torch.zeros_like(q_logits).scatter_(-1, it, 1.0)
            ms = torch.zeros_like(q_logits).scatter_(-1, isp, 1.0)
            mq = 1.0 - (1.0 - mt) * (1.0 - ms)              # OR 合并，数量不固定
            # 2026-12-08 修复：OR 合并后每行保留数不固定 → 旧代码 q_idx=None，
            # 调用方退回"只 KV 稀疏、query 端照算"（文件头自述的退化陷阱）。
            # 这里按合并后的优势分重新收敛到固定 kq 个，使 q_idx 有效、query 端
            # 真正 gather+bmm 省算力。默认开启；回滚：BSA_QSPARSE_FIX=0 恢复
            # 旧的 q_idx=None 退化行为（逐位等价旧路径，便于 A/B）。
            if str(os.environ.get("BSA_QSPARSE_FIX", "1")).lower() not in ("0", "false", "no"):
                _merged_score = torch.where(mq > 0, q_logits, float("-inf"))
                q_idx = torch.topk(_merged_score, kq, dim=-1).indices
                mq = torch.zeros_like(q_logits).scatter_(-1, q_idx, 1.0)
                if q_valid is not None:
                    mq = mq * q_valid.to(mq.dtype)
        else:
            q_idx = torch.topk(q_logits, kq, dim=-1).indices
            mq = torch.zeros_like(q_logits).scatter_(-1, q_idx, 1.0)
    else:
        q_idx = torch.topk(q_logits, kq, dim=-1).indices
        mq = torch.zeros_like(q_logits).scatter_(-1, q_idx, 1.0)

    if q_valid is not None:
        mq = mq * q_valid.to(mq.dtype)                       # 无效行 mask 归零

    kb = kp.reshape(B, H, nb, bs, D).float().mean(dim=3)     # [B,H,nb,D]
    denom = mq.sum(dim=2, keepdim=True).clamp_min(1.0)
    q_sel = (q.float() * mq.unsqueeze(-1)).sum(dim=2) / denom
    kv_logits = (F.normalize(q_sel, dim=-1).unsqueeze(2)
                 * F.normalize(kb, dim=-1)).sum(dim=-1)      # [B,H,nb]

    # ---- 策略层：重要性保护 + 局部连续性 ----
    if policy == "protected":
        from .bsa_policy import importance_boost, smooth_block_logits, route_entropy
        kv_logits = kv_logits + importance_boost(kp, nb, bs)
        kv_logits = smooth_block_logits(kv_logits)
        if schedule is not None and hasattr(schedule, "note_route_entropy"):
            schedule.note_route_entropy(route_entropy(kv_logits))
    elif policy != "baseline":
        raise ValueError(f"未知 policy {policy!r}，可选 baseline / protected")

    return kv_logits, mq, q_idx


def bsa_attention_sparse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                         is_causal: bool = False,
                         global_step: int | None = None,
                         schedule: AnnealedSparsitySchedule | None = None,
                         block_size: int = 64,
                         scale: float | None = None,
                         rope_grid=None,
                         force_fp32: bool = True,
                         query_sparse: bool = True,
                         zero_row_mode: str = "skip",
                         q_valid: torch.Tensor | None = None,
                         policy: str = "baseline",
                         attn_bias: torch.Tensor | None = None) -> torch.Tensor:
    """真稀疏 BSA：只算「有效 Query 行 × 选中 KV 块」。

    Args:
        query_sparse: True 时 query 端也 gather（真正省 query 侧计算）。
            双路 rope 或显式关闭时退化为「只 KV 稀疏 + 行 mask」。
        zero_row_mode:
            "skip"  —— 全零 Query 行输出 0（默认，语义明确，不退化成完整注意力）
            "dense" —— 全零 Query 行用 SDPA 补算完整注意力。
                       仅用于与 Dense BSA 做**数值兼容性对照**，会抵消 query
                       侧稀疏的收益。
        q_valid: [B,H,N] bool，标记 query 是否有效。None 时按 `||q|| > eps` 自动判定。
        force_fp32: 与 dense 版一致的 fp32 累加，便于数值对齐与公平计时。
        attn_bias: 可选加性 logits bias（[B,H,N,N] 或可广播到该形状）。
            2026-12-04：freqformer 的 router_bias / local_bias 会在这里折入，
            保证稀疏路径与稠密基线数值等价 —— 否则这两条 bias 会被静默丢掉。
    """
    if zero_row_mode not in ("skip", "dense"):
        raise ValueError(f"zero_row_mode 只能是 'skip' 或 'dense'，收到 {zero_row_mode!r}")

    sch = schedule or AnnealedSparsitySchedule()
    st = sch.state(global_step)
    if not st["active"] or st["sparsity"] <= 0.0:
        # 2026-12-05：即使不稀疏也必须把 attn_bias 折入，否则 warmup 期的
        # router_bias / local_bias 会被静默丢弃，数值与稠密基线不一致。
        if attn_bias is not None:
            _sc0 = float(scale or (q.shape[-1] ** -0.5))
            _lg = torch.matmul(q.float(), k.float().transpose(-1, -2)) * _sc0
            _ab0 = attn_bias.float()
            if _ab0.dim() == 3:
                _ab0 = _ab0.unsqueeze(0)
            _lg = _lg + _ab0
            if is_causal:
                _n, _m = _lg.shape[-2], _lg.shape[-1]
                _mask = torch.ones(_n, _m, device=_lg.device, dtype=torch.bool).triu(1)
                _lg = _lg.masked_fill(_mask, float("-inf"))
            return torch.matmul(torch.softmax(_lg, dim=-1),
                                v.float()).to(q.dtype)
        return _bsa_sdpa(q, k, v, is_causal=is_causal, scale=scale)
    # 2026-12-05：短序列守卫。TemporalAttention 的序列长度只有 T=4，
    # block_size=64 时 nb=1、top-k 无意义，且 pad 到 64 会白算 16 倍。
    if int(block_size) > 0 and q.shape[2] < int(block_size) * 2:
        return _bsa_sdpa(q, k, v, is_causal=is_causal, scale=scale)

    B, H, N, D = q.shape
    Nk = k.shape[2]          # kv 长度，可与 q 长度不同（cross-attention / cross_kv 拼接）
    device = q.device
    sc = float(scale or (D ** -0.5))
    bs = max(1, int(block_size))
    nb = (Nk + bs - 1) // bs
    pad = nb * bs - Nk
    kp = F.pad(k, (0, 0, 0, pad)) if pad else k
    vp = F.pad(v, (0, 0, 0, pad)) if pad else v

    # ---- 行分类（三类，显式）----
    if q_valid is None:
        q_valid = q.float().norm(dim=-1) > _EPS_Q        # [B,H,N]
    else:
        q_valid = q_valid.bool()

    kv_logits, mq, q_idx = _select_logits(q, kp, st, bs,
                                          rope_grid=rope_grid, q_valid=q_valid,
                                          policy=policy, schedule=sch)
    blk_idx = _block_indices(kv_logits, st["kv_keep"])   # [B,H,nk]
    nk = blk_idx.shape[-1]
    if nk < 1:
        raise RuntimeError("KV 端选中块数为 0，拒绝进入 softmax")

    # ---- KV 端 gather：只保留选中块 ----
    k_blocks = kp.reshape(B, H, nb, bs, D)
    v_blocks = vp.reshape(B, H, nb, bs, D)
    kidx = blk_idx[..., None, None].expand(B, H, nk, bs, D)
    k_sel = k_blocks.gather(2, kidx).reshape(B, H, nk * bs, D)
    v_sel = v_blocks.gather(2, kidx).reshape(B, H, nk * bs, D)

    # 被选块的 key 真实位置：屏蔽 padding / 实现 causal
    pos_k = (blk_idx[..., None] * bs
             + torch.arange(bs, device=device)).reshape(B, H, nk * bs)
    valid_k = pos_k < Nk

    do_q_sparse = bool(query_sparse) and q_idx is not None

    if do_q_sparse:
        # ---- 正常行：query gather 后只算 kq 行 ----
        kq = q_idx.shape[-1]
        if kq < 1:
            raise RuntimeError("Query 端选中行数为 0，拒绝进入 softmax")
        qidx = q_idx[..., None].expand(B, H, kq, D)
        q_sel_rows = q.gather(2, qidx)                   # [B,H,kq,D]

        if force_fp32:
            logits = torch.matmul(q_sel_rows.float(),
                                  k_sel.float().transpose(-1, -2)) * sc
            v_use = v_sel.float()
        else:
            logits = torch.matmul(q_sel_rows, k_sel.transpose(-1, -2)) * sc
            v_use = v_sel

        # 加性 bias（router_bias / local_bias）必须与稠密基线一致地折入 logits。
        # 这一步在 gather 之后做：bias 是 [B,H,N,Nk] 的全量，先按 q_idx 取行、
        # 再按 blk_idx 展平后的列索引取列，与 logits 的 [B,H,kq,nk*bs] 对齐。
        if attn_bias is not None:
            _ab = attn_bias
            if _ab.dim() == 3:                       # [H,N,Nk] -> [1,H,N,Nk]
                _ab = _ab.unsqueeze(0)
            # router_bias 常见形状 [B,H,1,Nk]（行维广播），先展开到 N 行。
            if _ab.shape[2] == 1 and N != 1:
                _ab = _ab.expand(-1, -1, N, -1)
            elif _ab.shape[2] != N:
                raise RuntimeError(
                    f"attn_bias 行维 {_ab.shape[2]} 既不是 1 也不等于 N={N}")
            if _ab.shape[0] == 1 and B != 1:
                _ab = _ab.expand(B, -1, -1, -1)
            # bias 的列维对齐到 pad 后的长度（kp 已经 pad 到 nb*bs）；
            # 补齐部分填 0（等价于「不额外改变 logits」）。
            if _ab.shape[-1] < nb * bs:
                _ab = F.pad(_ab, (0, nb * bs - _ab.shape[-1]), value=0.0)
            elif _ab.shape[-1] > nb * bs:
                _ab = _ab[..., :nb * bs]
            # 行：按 q_idx 取。gather(2, idx) 要求 idx 与 _ab 同为 4 维，
            # 且非 dim=2 的维要么相等要么为 1 → 用 [B,H,kq,Nk] 索引。
            _row_idx = q_idx[..., None].expand(B, H, kq, _ab.shape[-1])
            _ab_rows = _ab.gather(2, _row_idx)       # [B,H,kq,Nk]
            # 列：blk_idx 是 [B,H,nk]，展平后索引连续块
            _col = (blk_idx[..., None] * bs + torch.arange(bs, device=device)).reshape(
                B, H, -1)                            # [B,H,nk*bs]
            _ab_sel = _ab_rows.gather(3, _col[..., None, :].expand(B, H, kq, _col.shape[-1]))
            logits = logits + _ab_sel.to(logits.dtype)

        if pad:
            logits = logits.masked_fill((~valid_k)[..., None, :], float("-inf"))
        if is_causal:
            # gather 后列顺序被打乱，按真实位置重建下三角约束。
            # query 侧没有 padding，q_idx 本身就是这些行的真实位置。
            allow = pos_k[..., None, :] <= q_idx[..., :, None]   # [B,H,kq,nk*bs]
            logits = logits.masked_fill(~allow, float("-inf"))

        y_sel = torch.matmul(F.softmax(logits, dim=-1), v_use).to(q.dtype)
        # 只有被选中的行会被写入；全零行与无效行保持 0 —— 这就是它们的显式语义
        y = torch.zeros(B, H, N, D, device=device, dtype=q.dtype)
        y = y.scatter(2, qidx, y_sel)
        # 兜底：极端情况下（某 head 全无效导致 top-k 落到无效行）强制清零
        if not bool(q_valid.all()):
            y = y * q_valid[..., None].to(y.dtype)

        if zero_row_mode == "dense":
            # 兼容性对照模式：全零行补算完整注意力（与 Dense BSA 数值一致）
            need = q_valid & (mq <= 0)
            if bool(need.any()):
                y_full = _bsa_sdpa(q, k, v, is_causal=is_causal, scale=scale)
                y = torch.where(need[..., None], y_full.to(y.dtype), y)
        return y

    # ---- 退化路径：query 端不 gather，只做 KV 稀疏 ----
    if force_fp32:
        logits = torch.matmul(q.float(), k_sel.float().transpose(-1, -2)) * sc
        v_use = v_sel.float()
    else:
        logits = torch.matmul(q, k_sel.transpose(-1, -2)) * sc
        v_use = v_sel

    # 加性 bias 也要折入退化路径（与 query-gather 路径保持一致）。
    # 列索引直接用选中块的展平位置；bias 先 pad 到 nb*bs 对齐。
    if attn_bias is not None:
        _ab = attn_bias
        if _ab.dim() == 3:
            _ab = _ab.unsqueeze(0)
        # router_bias 常见形状是 [B,H,1,Nk]（行维广播），先展开到 N 行，
        # 否则下面 gather(3) 的索引维对不上（实测 [4,24,1,384] vs 索引 336 行）。
        if _ab.shape[2] == 1 and N != 1:
            _ab = _ab.expand(-1, -1, N, -1)
        elif _ab.shape[2] != N:
            raise RuntimeError(
                f"attn_bias 行维 {_ab.shape[2]} 既不是 1 也不等于 N={N}")
        if _ab.shape[0] == 1 and B != 1:
            _ab = _ab.expand(B, -1, -1, -1)
        if _ab.shape[-1] < nb * bs:
            _ab = F.pad(_ab, (0, nb * bs - _ab.shape[-1]), value=0.0)
        elif _ab.shape[-1] > nb * bs:
            _ab = _ab[..., :nb * bs]
        _col = (blk_idx[..., None] * bs + torch.arange(bs, device=device)).reshape(
            B, H, -1)                            # [B,H,nk*bs]
        _ab_sel = _ab.gather(3, _col[..., None, :].expand(B, H, N, _col.shape[-1]))
        logits = logits + _ab_sel.to(logits.dtype)

    if pad:
        logits = logits.masked_fill((~valid_k)[..., None, :], float("-inf"))
    if is_causal:
        pos_q = torch.arange(N, device=device)
        allow = pos_k[..., None, :] <= pos_q[None, None, :, None]
        logits = logits.masked_fill(~allow, float("-inf"))

    y = torch.matmul(F.softmax(logits, dim=-1), v_use).to(q.dtype)

    if zero_row_mode == "skip":
        # 全零行 / 无效行：输出 0，不保留任何「整行全 mask 后 softmax 退化」的结果
        keep = (mq > 0) & q_valid
        y = y * keep[..., None].to(y.dtype)
    else:
        need = q_valid & (mq <= 0)
        if bool(need.any()):
            y_full = _bsa_sdpa(q, k, v, is_causal=is_causal, scale=scale)
            y = torch.where(need[..., None], y_full.to(y.dtype), y)
        if not bool(q_valid.all()):
            y = y * q_valid[..., None].to(y.dtype)
    return y


def reference_dense_hard(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                         is_causal: bool = False,
                         global_step: int | None = None,
                         schedule: AnnealedSparsitySchedule | None = None,
                         block_size: int = 64,
                         scale: float | None = None,
                         rope_grid=None) -> torch.Tensor:
    """数值参考：dense 全 N×N 计算 + **硬** mask（兼容性基线）。

    它复刻 Dense BSA 的计算路径（全 N×N、`(1-mask)*(-1e4)`），只把
    straight-through 的 soft mask 换成硬 0/1。因此：
      - 正常行应与 `bsa_attention_sparse()` 一致
      - 全零行在它这里仍是「完整 attention」（softmax 平移不变所致），
        与真稀疏路径的「输出 0」语义不同 —— 这是有意的设计差异，不是 bug
    """
    sch = schedule or AnnealedSparsitySchedule()
    st = sch.state(global_step)
    if not st["active"] or st["sparsity"] <= 0.0:
        return _bsa_sdpa(q, k, v, is_causal=is_causal, scale=scale)
    # 短序列守卫（同主函数）：块数 < 2 时稀疏无意义
    if int(block_size) > 0 and q.shape[2] < int(block_size) * 2:
        return _bsa_sdpa(q, k, v, is_causal=is_causal, scale=scale)

    B, H, N, D = q.shape
    sc = float(scale or (D ** -0.5))
    bs = max(1, int(block_size))
    nb = (N + bs - 1) // bs
    pad = nb * bs - N
    kp = F.pad(k, (0, 0, 0, pad)) if pad else k

    kv_logits, mq, _ = _select_logits(q, kp, st, bs, rope_grid=rope_grid)
    blk_idx = _block_indices(kv_logits, st["kv_keep"])
    mk_block = torch.zeros_like(kv_logits).scatter_(-1, blk_idx, 1.0)
    mk = mk_block.unsqueeze(3).expand(B, H, nb, bs).reshape(B, H, nb * bs)[..., :N]

    logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) * sc
    mask = mq.to(torch.float32)[..., :, None] * mk.to(torch.float32)[..., None, :]
    logits = logits + (1.0 - mask) * (-1e4)
    if is_causal:
        m = torch.ones(N, N, device=q.device, dtype=torch.bool).triu(1)
        logits = logits.masked_fill(m, float("-inf"))
    return (F.softmax(logits, dim=-1).to(v.dtype) @ v).to(q.dtype)


def sparse_flops(N: int, D: int, block_size: int, kv_keep: float,
                 q_keep: float = 1.0) -> tuple:
    """返回 (dense_flops, sparse_flops)，只算 attention 主体部分。

    dense:   QK^T 2N²D + AV 2N²D
    sparse:  QK^T 2·kq·(nk·bs)·D + AV 同量，kq = round(N·q_keep), nk = round(nb·kv_keep)
    """
    bs = max(1, int(block_size))
    nb = (N + bs - 1) // bs
    nk = max(1, min(nb, int(round(nb * kv_keep))))
    kq = max(1, min(N, int(round(N * q_keep))))
    return 4 * N * N * D, 4 * kq * (nk * bs) * D
