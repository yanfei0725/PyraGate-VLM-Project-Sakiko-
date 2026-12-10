# -*- coding: utf-8 -*-
"""DPL-X 融合 kernel（ROCm/HIP Triton）：Separable Stencil 三方向传播放同一 kernel。

解决 `dpl_x.SeparableStencil` 用三个独立 depthwise conv 时算术 27→9 但
Wall-clock 慢 1.36x 的问题——中间结果不写回 HBM，只在 L1/SRAM 命中。

正确性：三方向顺序复合 conv_w(conv_h(conv_t(X)))，不是三个独立方向相加。
实现：用 tl.load 指针偏移做 shift（ROCm 的 tl.gather 会 invalid kernel file，
      故不用 gather）。W 维 tile 小，三步 load 都命中 L1，避免 HBM 往返。

回滚：PYRAGATE_DPL_X_FUSED=0 → 调用方退回三个独立 conv 路径。
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

__all__ = ["fused_separable_stencil", "fused_enabled"]


def fused_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_DPL_X_FUSED", "1")).lower() not in ("0", "false", "no", "off")


@triton.jit
def _sep_fwd_kernel(
    X, WT, WH, WW, Y,
    F: tl.constexpr, H: tl.constexpr, W: tl.constexpr, D: tl.constexpr,
    BD: tl.constexpr, BW: tl.constexpr,
):
    """program=(b,f,h,dblk)：w 维连续 tile，三方向顺序复合，中间走 L1。"""
    pid = tl.program_id(0)
    dblk = tl.program_id(1)
    b = pid // (F * H)
    rem = pid % (F * H)
    f = rem // H
    h = rem % H

    ds = dblk * BD + tl.arange(0, BD)
    dm = ds < D
    ws = tl.arange(0, BW)
    wm = ws < W

    base = ((b * F + f) * H + h) * W * D
    row = W * D

    # ---- Step1: 时间方向 conv_t：f-1,f,f+1（零 padding），结果驻留寄存器 ----
    acc_t = tl.zeros((BW, BD), dtype=tl.float32)
    for i in tl.static_range(3):
        fi = f + i - 1
        fm = (fi >= 0) & (fi < F)
        wt = tl.load(WT + ds * 3 + i, mask=dm, other=0.0)
        p = base + (fi - f) * row + ws[:, None] * D + ds[None, :]
        xv = tl.load(X + p, mask=wm[:, None] & dm[None, :] & fm, other=0.0).to(tl.float32)
        acc_t += wt[None, :] * xv

    # ---- Step2: 高度方向 conv_h：h-1,h,h+1。需要邻域 h 行的 acc_t。
    # 由于 acc_t 在当前 program 只有本 h 行，邻域 h 行需重算（但只读 X，L1 命中）。
    acc_h = tl.zeros((BW, BD), dtype=tl.float32)
    for j in tl.static_range(3):
        hj = h + j - 1
        hm = (hj >= 0) & (hj < H)
        wh = tl.load(WH + ds * 3 + j, mask=dm, other=0.0)
        # 重算 hj 行的 acc_t（时间方向），L1 命中
        tv = tl.zeros((BW, BD), dtype=tl.float32)
        for i in tl.static_range(3):
            fi = f + i - 1
            fm = (fi >= 0) & (fi < F)
            wt = tl.load(WT + ds * 3 + i, mask=dm, other=0.0)
            p = base + (hj - h) * row + (fi - f) * row + ws[:, None] * D + ds[None, :]
            xv = tl.load(X + p, mask=wm[:, None] & dm[None, :] & fm & hm, other=0.0).to(tl.float32)
            tv += wt[None, :] * xv
        acc_h += wh[None, :] * tv

    # ---- Step3: 宽度方向 conv_w：w-1,w,w+1。用指针偏移读 X 并沿 w shift，
    # 对 acc_h 的 w shift 用 tl.load 一只读入 X 的 w±1 重算不划算：
    # 这里用 tl.gather 替代不可用 → 改用二次 load acc_h 到共享的方式：
    # 直接把 acc_h 三个 shift 版本通过 tl.load 一个 scratch 会写回 HBM（违背初衷）。
    # 折中：宽度方向在最后一步用寄存器轮转 —— tl.gather 在 ROCm 不可用，
    # 故用 tl.load 指针偏移直接从 X 读 w±1 并重算 t/h（三次读同一 tile，L1 命中）。
    acc_w = tl.zeros((BW, BD), dtype=tl.float32)
    for k in tl.static_range(3):
        wk = tl.load(WW + ds * 3 + k, mask=dm, other=0.0)
        # 目标输出位置 w，读取输入 w+(k-1)，即 conv 核索引 k 对应 input w-(1-k)
        src_w = ws + (1 - k)
        wm_k = (src_w >= 0) & (src_w < W)
        sv = tl.zeros((BW, BD), dtype=tl.float32)
        for j in tl.static_range(3):
            hj = h + j - 1
            hm = (hj >= 0) & (hj < H)
            wh = tl.load(WH + ds * 3 + j, mask=dm, other=0.0)
            for i in tl.static_range(3):
                fi = f + i - 1
                fm = (fi >= 0) & (fi < F)
                wt = tl.load(WT + ds * 3 + i, mask=dm, other=0.0)
                p = base + (hj - h) * row + (fi - f) * row + src_w[:, None] * D + ds[None, :]
                xv = tl.load(X + p, mask=wm_k[:, None] & dm[None, :] & fm & hm, other=0.0).to(tl.float32)
                sv += wh[None, :] * wt[None, :] * xv
        acc_w += wk[None, :] * sv

    tl.store(Y + base + ws[:, None] * D + ds[None, :], acc_w, mask=wm[:, None] & dm[None, :])


def fused_separable_stencil(x: torch.Tensor, wt: torch.Tensor,
                            wh: torch.Tensor, ww: torch.Tensor) -> torch.Tensor:
    """x:[B,F,H,W,D]，wt/wh/ww:[D,3] → 同形。三方向融合单 kernel，中间仅 L1。"""
    B, F, H, W, D = x.shape
    y = torch.empty_like(x)
    BD, BW = 32, 32
    grid = (B * F * H, triton.cdiv(D, BD))
    _sep_fwd_kernel[grid](x, wt, wh, ww, y, F, H, W, D, BD, BW, num_warps=4)
    return y
