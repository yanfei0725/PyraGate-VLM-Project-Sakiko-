"""Triton FlashAttention-2 kernel for AMD RDNA3 (gfx1100)。

存在理由
--------
本机 ROCm 环境下 PyTorch 的 `flash` / `mem_efficient` SDPA 后端在 gfx1100 上
抛 `hipErrorInvalidImage`（实测连 1x2x128x64 bf16 都炸，与精度无关），只有
`math` 后端可用。而 `aotriton_v2.dll` 虽然内嵌了 gfx1100，实际调度仍失败。

实测验证：本机 Triton 3.8.0 后端**完全正常**，手写 FA2 kernel 可跑通
（512x64 fp16，对比 matmul 参照 max_err=1.2e-4）。因此用 Triton 自建一条
可用的融合注意力路径。

实现要点
--------
- 在线 softmax（flash 算法）：分块遍历 KV，维护 running max / sum / acc，
  显存 O(N·D) 而不是 O(N²)。
- 因果掩码：只在 `is_causal` 时对块做边界判定，对角块内部逐元素比位置。
- 支持任意 N（非 block 整数倍时自动 mask 掉越界行）。
- fp16 / bf16 输入，fp32 累加。

未做
----
- 反向传播（当前只做前向；训练需要反向，见文件末尾说明）。
- GQA/MQA（本模型 num_heads 与 kv_heads 相同，不需要）。
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

# AMDGPU 后端在 num_stages>=2 时会对 ttg.async_copy_global_to_local 报
# "failed to legalize operation"，导致整模型训练编译直接失败（实测
# head_dim=128 / bf16 / 24 heads 必现，独立小 shape 不触发）。
# stages=1 关闭软件流水线即可绕过，代价是少了 prefetch 重叠。
# 可用 TRITON_FA2_STAGES 覆盖。
_NUM_STAGES = int(os.environ.get("TRITON_FA2_STAGES", "1") or 1)

# `tl.arange` 要求长度是 2 的幂（否则 "arange's range must be a power of 2"）。
# 模型里并非所有 head_dim 都是 2 的幂（实测 13 层成 128、12 层失败），
# 所以按 DPAD = next_pow2(D) 开数组，超出 D 的列在 load 时 mask 掉、store 时丢弃。


@triton.jit
def _attn_fwd_kernel(
    Q, K, V, O, LSE,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, M, N,
    sm_scale,
    D: tl.constexpr,
    DPAD: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STORE_LSE: tl.constexpr = False,
):
    # M = q 序列长度，N = kv 序列长度。二者**必须分开**：
    #   早期版本只有一个 N，把它同时当 q 行数上限和 kv 长度。
    #   模型里 SlotsCrossAttention 的 q 只有 16/256 行、kv 有 5376，
    #   等长 self-attention 测不出来，但训练第一步就 loss=NaN
    #   （q 按 5376 去读 → 越界读 + 把 kv 全当成可见 → 数值完全错）。
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    off_z = pid_bh // H
    off_h = pid_bh % H

    q_offset = off_z * stride_qz + off_h * stride_qh
    k_offset = off_z * stride_kz + off_h * stride_kh
    v_offset = off_z * stride_vz + off_h * stride_vh
    o_offset = off_z * stride_oz + off_h * stride_oh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, DPAD)
    k_mask = offs_k < D

    q_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, DPAD], tl.float32)

    # 因果时只需遍历到当前块（含），后面的块全部不可见
    if IS_CAUSAL:
        hi = tl.minimum(N, (pid_m + 1) * BLOCK_M)
    else:
        hi = N

    for start_n in range(0, hi, BLOCK_N):
        cur_n = start_n + offs_n
        n_mask = cur_n < N

        k_ptrs = K + k_offset + cur_n[:, None] * stride_kn + offs_k[None, :] * stride_kk
        k = tl.load(k_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)

        s = tl.dot(q, tl.trans(k)) * sm_scale

        # 掩码：越界 + 因果对角块
        if IS_CAUSAL:
            causal_mask = cur_n[None, :] <= offs_m[:, None]
            s = tl.where(causal_mask & n_mask[None, :], s, -float("inf"))
        else:
            s = tl.where(n_mask[None, :], s, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        # 整行全 -inf 时（越界块）m_new 仍是 -inf，exp 会 NaN，用最大值兜底
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)

        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v_ptrs = V + v_offset + cur_n[:, None] * stride_vn + offs_k[None, :] * stride_vk
        v = tl.load(v_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)

        m_i = tl.maximum(m_i, m_new)

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_safe[:, None]

    o_ptrs = O + o_offset + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok
    tl.store(o_ptrs, acc.to(O.dtype.element_ty),
             mask=(offs_m[:, None] < M) & k_mask[None, :])

    if STORE_LSE:
        # LSE = m_i + log(l_i)，反向重算 P 用。整行全 -inf 时写 0 避免 NaN。
        lse = m_i + tl.log(l_safe)
        lse = tl.where(lse == lse, lse, 0.0)
        tl.store(LSE + pid_bh * M + offs_m, lse, mask=offs_m < M)


def _pick_blocks(D: int, dtype: torch.dtype):
    """按 shared memory 上限反推块大小。

    RDNA3（gfx1100）每 CU 的 LDS 只有 64KB，kernel 里同时要放：
      K 块 BLOCK_N×DPAD、V 块 BLOCK_N×DPAD（前向）
      反向还要再放 dK/dV 累加器 BLOCK_N×DPAD（fp32）
    早期版本只按 D 选块，导致 head_dim=128 时 64×32 需要 131072 字节、
    直接 "out of resource: shared memory"（实测 25 个 attention 层里有 12 层
    因此回退，等于没加速）。这里改成按容量算，确保不超限。
    """
    dphi = _pow2_ceil(int(D))
    esz = 4 if dtype == torch.float32 else 2      # 单元素字节数
    # 保守预算：留一半给 K/V 双缓冲与归约临时量，只按 32KB 规划
    budget = 32768

    def fits(bm: int, bn: int) -> bool:
        # K + V 两块（前向）；反向 dk/dv 为 fp32 累加器外加一份
        need = bn * dphi * esz * 2 + bn * dphi * 4
        return need <= budget

    for bm, bn in ((128, 64), (64, 64), (64, 32), (32, 32), (32, 16), (16, 16)):
        if fits(bm, bn):
            return (bm, bn)
    return (16, 16)


def _pow2_ceil(n: int) -> int:
    """不小于 n 的最小 2 的幂。"""
    p = 1
    while p < n:
        p <<= 1
    return p


def fa2_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                is_causal: bool = False,
                scale: float | None = None,
                block_m: int | None = None,
                block_n: int | None = None) -> torch.Tensor:
    """Triton FlashAttention-2 前向。

    Args:
        q, k, v: [B, H, N, D]，dtype 需一致（fp16/bf16/fp32）
        is_causal: 是否下三角因果
        scale: 默认 1/sqrt(D)

    Returns:
        [B, H, N, D]

    只做前向。训练需要反向时见文件末尾 TODO。
    """
    assert q.shape == k.shape == v.shape, f"q/k/v 形状须一致: {q.shape} {k.shape} {v.shape}"
    B, H, N, D = q.shape
    if N == 0:
        return torch.zeros_like(q)

    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o = torch.empty_like(q)
    sm_scale = float(scale if scale is not None else D ** -0.5)

    bm, bn = _pick_blocks(D, q.dtype)
    bm = int(block_m or bm)
    bn = int(block_n or bn)

    grid = (triton.cdiv(N, bm), B * H)
    _attn_fwd_kernel[grid](
        q, k, v, o, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        B, H, N, N,
        sm_scale,
        D=D,
        DPAD=_pow2_ceil(D),
        IS_CAUSAL=bool(is_causal),
        BLOCK_M=bm,
        BLOCK_N=bn,
        STORE_LSE=False,
        num_warps=4,
        num_stages=_NUM_STAGES,
    )
    return o


# TODO(训练用): 反向传播。
#   前向目前不保存 softmax 统计量（m_i/l_i），无法直接反传。
#   训练场景需要：
#     1) 前向额外输出 LSE = m_i + log(l_i)，形状 [B,H,N]
#     2) 实现 _attn_bwd_kernel，用标准 FA2 反向公式（重算 S 再做 dK/dV/dQ）
#     3) 包成 torch.autograd.Function
#   纯推理测速/采样不需要反向，当前实现已够用。


# ===========================================================================
# 反向传播
# ===========================================================================
# FA2 反向的核心技巧：不保存 N×N 的 softmax 矩阵，只保存 LSE（log-sum-exp），
# 反向时用同样的分块循环重算 S，再基于重算的 P 计算 dV/dP/dS/dK/dQ。
# 但重算 S 需要 O，而 O 也是重算才能得到 —— 为了少写一个 kernel，这里采用
# 「前向额外存 O 与 LSE，反向重算 S」的方案（显存 O(N·D)，不是 O(N²)）。


@triton.jit
def _attn_bwd_preprocess(
    O, dO, Delta,
    Z, H, M,
    stride_oz, stride_oh, stride_om, stride_ok,
    stride_doz, stride_doh, stride_dom, stride_dok,
    D: tl.constexpr, DPAD: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """预计算 Delta = rowsum(dO * O)，反向公式里到处要用。M = q 序列长度。"""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    off_z = pid_bh // H
    off_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, DPAD)
    k_mask = offs_k < D
    m_mask = offs_m < M

    o = tl.load(O + off_z * stride_oz + off_h * stride_oh
                + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok,
                mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
    do = tl.load(dO + off_z * stride_doz + off_h * stride_doh
                 + offs_m[:, None] * stride_dom + offs_k[None, :] * stride_dok,
                 mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + pid_bh * M + offs_m, delta, mask=m_mask)


@triton.jit
def _attn_bwd_dkdv(
    Q, K, V, dO, dK, dV, LSE, Delta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_doz, stride_doh, stride_dom, stride_dok,
    stride_dkz, stride_dkh, stride_dkn, stride_dkk,
    stride_dvz, stride_dvh, stride_dvn, stride_dvk,
    Z, H, M, N,
    sm_scale,
    D: tl.constexpr,
    DPAD: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """对固定的 KV 块，遍历所有 Q 块累加 dK/dV。"""
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    off_z = pid_bh // H
    off_h = pid_bh % H

    q_off = off_z * stride_qz + off_h * stride_qh
    k_off = off_z * stride_kz + off_h * stride_kh
    v_off = off_z * stride_vz + off_h * stride_vh
    do_off = off_z * stride_doz + off_h * stride_doh
    dk_off = off_z * stride_dkz + off_h * stride_dkh
    dv_off = off_z * stride_dvz + off_h * stride_dvh

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, DPAD)
    k_mask = offs_k < D
    n_mask = offs_n < N

    k_ptrs = K + k_off + offs_n[:, None] * stride_kn + offs_k[None, :] * stride_kk
    v_ptrs = V + v_off + offs_n[:, None] * stride_vn + offs_k[None, :] * stride_vk
    k = tl.load(k_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
    v = tl.load(v_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)

    dk = tl.zeros([BLOCK_N, DPAD], tl.float32)
    dv = tl.zeros([BLOCK_N, DPAD], tl.float32)

    # 因果：只需处理 n 之后的 Q 块
    if IS_CAUSAL:
        lo = (pid_n * BLOCK_N) // BLOCK_M * BLOCK_M
    else:
        lo = 0

    for start_m in range(lo, M, BLOCK_M):
        cur_m = start_m + offs_m
        m_mask = cur_m < M

        q_ptrs = Q + q_off + cur_m[:, None] * stride_qm + offs_k[None, :] * stride_qk
        q = tl.load(q_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        do_ptrs = dO + do_off + cur_m[:, None] * stride_dom + offs_k[None, :] * stride_dok
        do = tl.load(do_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)

        s = tl.dot(q, tl.trans(k)) * sm_scale
        if IS_CAUSAL:
            s = tl.where(offs_n[None, :] <= cur_m[:, None], s, -float("inf"))
        s = tl.where(n_mask[None, :] & m_mask[:, None], s, -float("inf"))

        lse = tl.load(LSE + pid_bh * M + cur_m, mask=m_mask, other=0.0)
        p = tl.exp(s - lse[:, None])
        p = tl.where(m_mask[:, None] & n_mask[None, :], p, 0.0)

        dv = tl.dot(tl.trans(p).to(v.dtype), do, dv)

        delta = tl.load(Delta + pid_bh * M + cur_m, mask=m_mask, other=0.0)
        dp = tl.dot(do, tl.trans(v))
        # S = (Q·Kᵀ)·sm_scale，所以对 Q/K 的梯度必须再乘一次 sm_scale；
        # 漏乘会让 dQ/dK 恰好偏小 1/scale（实测 D=64 时正好差 8.0000×）。
        ds = p * (dp - delta[:, None]) * sm_scale
        ds = ds.to(q.dtype)

        dk = tl.dot(tl.trans(ds), q, dk)

    dk_ptrs = dK + dk_off + offs_n[:, None] * stride_dkn + offs_k[None, :] * stride_dkk
    dv_ptrs = dV + dv_off + offs_n[:, None] * stride_dvn + offs_k[None, :] * stride_dvk
    tl.store(dk_ptrs, dk.to(dK.dtype.element_ty),
             mask=n_mask[:, None] & k_mask[None, :])
    tl.store(dv_ptrs, dv.to(dV.dtype.element_ty),
             mask=n_mask[:, None] & k_mask[None, :])


@triton.jit
def _attn_bwd_dq(
    Q, K, V, dO, dQ, LSE, Delta,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_doz, stride_doh, stride_dom, stride_dok,
    stride_dqz, stride_dqh, stride_dqm, stride_dqk,
    Z, H, M, N,
    sm_scale,
    D: tl.constexpr,
    DPAD: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """对固定的 Q 块，遍历所有 KV 块累加 dQ。"""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    off_z = pid_bh // H
    off_h = pid_bh % H

    q_off = off_z * stride_qz + off_h * stride_qh
    k_off = off_z * stride_kz + off_h * stride_kh
    v_off = off_z * stride_vz + off_h * stride_vh
    do_off = off_z * stride_doz + off_h * stride_doh
    dq_off = off_z * stride_dqz + off_h * stride_dqh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, DPAD)
    k_mask = offs_k < D
    m_mask = offs_m < M

    q_ptrs = Q + q_off + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
    do_ptrs = dO + do_off + offs_m[:, None] * stride_dom + offs_k[None, :] * stride_dok
    do = tl.load(do_ptrs, mask=m_mask[:, None], other=0.0)

    lse = tl.load(LSE + pid_bh * M + offs_m, mask=m_mask, other=0.0)
    delta = tl.load(Delta + pid_bh * M + offs_m, mask=m_mask, other=0.0)

    dq = tl.zeros([BLOCK_M, DPAD], tl.float32)

    if IS_CAUSAL:
        hi = tl.minimum(N, (pid_m + 1) * BLOCK_M)
    else:
        hi = N

    for start_n in range(0, hi, BLOCK_N):
        cur_n = start_n + offs_n
        n_mask = cur_n < N

        k_ptrs = K + k_off + cur_n[:, None] * stride_kn + offs_k[None, :] * stride_kk
        v_ptrs = V + v_off + cur_n[:, None] * stride_vn + offs_k[None, :] * stride_vk
        k = tl.load(k_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
        v = tl.load(v_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)

        s = tl.dot(q, tl.trans(k)) * sm_scale
        if IS_CAUSAL:
            s = tl.where(cur_n[None, :] <= offs_m[:, None], s, -float("inf"))
        s = tl.where(n_mask[None, :] & m_mask[:, None], s, -float("inf"))

        p = tl.exp(s - lse[:, None])
        p = tl.where(m_mask[:, None] & n_mask[None, :], p, 0.0)

        dp = tl.dot(do, tl.trans(v))
        # 同 dkdv：链式法则里 S=(Q·Kᵀ)·sm_scale，回传到 Q 要乘 sm_scale。
        ds = p * (dp - delta[:, None]) * sm_scale
        ds = ds.to(q.dtype)

        dq = tl.dot(ds, k, dq)

    dq_ptrs = dQ + dq_off + offs_m[:, None] * stride_dqm + offs_k[None, :] * stride_dqk
    tl.store(dq_ptrs, dq.to(dQ.dtype.element_ty),
             mask=m_mask[:, None] & k_mask[None, :])


def _fa2_forward_with_lse(q, k, v, is_causal=False, scale=None):
    """前向 + 返回 LSE [B,H,M]（反向需要）。q 长 M，kv 长 N，允许 M != N。"""
    B, H, M, D = q.shape
    N = k.shape[2]
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o = torch.empty_like(q)
    lse = torch.empty((B, H, M), device=q.device, dtype=torch.float32)
    sm_scale = float(scale if scale is not None else D ** -0.5)
    bm, bn = _pick_blocks(D, q.dtype)

    grid = (triton.cdiv(M, bm), B * H)
    _attn_fwd_kernel[grid](
        q, k, v, o, lse,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        B, H, M, N, sm_scale,
        D=D, DPAD=_pow2_ceil(D), IS_CAUSAL=bool(is_causal), BLOCK_M=bm, BLOCK_N=bn,
        num_warps=4, num_stages=_NUM_STAGES, STORE_LSE=True,
    )
    return o, lse


def _fa2_backward(q, k, v, o, do, lse, is_causal=False, scale=None):
    B, H, M, D = q.shape
    N = k.shape[2]          # kv 长度，可与 q 长度 M 不同（cross-attention）
    q, k, v, do = q.contiguous(), k.contiguous(), v.contiguous(), do.contiguous()
    sm_scale = float(scale if scale is not None else D ** -0.5)
    bm, bn = _pick_blocks(D, q.dtype)

    delta = torch.empty((B, H, M), device=q.device, dtype=torch.float32)
    _attn_bwd_preprocess[(triton.cdiv(M, bm), B * H)](
        o, do, delta, B, H, M,
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        do.stride(0), do.stride(1), do.stride(2), do.stride(3),
        D=D, DPAD=_pow2_ceil(D), BLOCK_M=bm, num_warps=4,
    )

    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)

    _attn_bwd_dkdv[(triton.cdiv(N, bn), B * H)](
        q, k, v, do, dk, dv, lse, delta,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        do.stride(0), do.stride(1), do.stride(2), do.stride(3),
        dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
        dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
        B, H, M, N, sm_scale,
        D=D, DPAD=_pow2_ceil(D), IS_CAUSAL=bool(is_causal), BLOCK_M=bm, BLOCK_N=bn,
        num_warps=4, num_stages=_NUM_STAGES,
    )
    _attn_bwd_dq[(triton.cdiv(M, bm), B * H)](
        q, k, v, do, dq, lse, delta,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        do.stride(0), do.stride(1), do.stride(2), do.stride(3),
        dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
        B, H, M, N, sm_scale,
        D=D, DPAD=_pow2_ceil(D), IS_CAUSAL=bool(is_causal), BLOCK_M=bm, BLOCK_N=bn,
        num_warps=4, num_stages=_NUM_STAGES,
    )
    return dq, dk, dv


class _FA2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, is_causal, scale):
        o, lse = _fa2_forward_with_lse(q, k, v, is_causal, scale)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.is_causal = is_causal
        ctx.scale = scale
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = _fa2_backward(q, k, v, o, do.contiguous(), lse,
                                   ctx.is_causal, ctx.scale)
        return dq, dk, dv, None, None


def fa2_attention(q, k, v, is_causal=False, scale=None):
    """带 autograd 的 Triton FA2（训练可用）。

    支持 q_len != kv_len 的 cross-attention（模型里 SlotsCrossAttention /
    _attend 的 q 只有 16/256 行、kv 有 5376，必须走这条）。
    因果掩码按位置对齐处理，仅在同长度 self-attention 场景有意义。
    """
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(f"fa2_attention 需要 4 维 [B,H,N,D]，得到 "
                         f"{tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}")
    if q.shape[0] != k.shape[0] or q.shape[1] != k.shape[1]:
        raise ValueError(f"B/H 不一致: q={tuple(q.shape)} k={tuple(k.shape)}")
    if q.shape[3] != k.shape[3] or k.shape[3] != v.shape[3]:
        raise ValueError(f"head_dim 不一致: q={q.shape[3]} k={k.shape[3]} v={v.shape[3]}")
    if k.shape[2] != v.shape[2]:
        raise ValueError(f"kv 长度不一致: k={k.shape[2]} v={v.shape[2]}")
    return _FA2Function.apply(q, k, v, is_causal, scale)
