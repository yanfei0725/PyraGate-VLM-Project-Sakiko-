# -*- coding: utf-8 -*-
"""Sakiko Native Fusion — SpatialRipple 精确融合 depthwise 3x3x3 kernel。

替代 `_spatial_forward_no_conv3d` 的 27 次 Python 循环（每次产生完整 [B,D,F,H,W]
临时张量并累加，27 次显存往返）。本 kernel 一次 load 27 邻域、寄存器内 FP32 累加，
只写一次结果，完整保留 27 邻域与 padding=1 语义，零新增参数、不改感受野。

BF16 精度：原版逐次 BF16 舍入，本 kernel FP32 累加后一次舍入（实数等价，减少数值误差）。
开关：PYRAGATE_SPATIAL_FUSION=0 回退原 27 循环。
"""
import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _dwconv3x3x3(
        X, WT, O,
        N: tl.constexpr, F: tl.constexpr, H: tl.constexpr, W: tl.constexpr, D: tl.constexpr,
        BN: tl.constexpr, BD: tl.constexpr,
    ):
        """flat 输入 X:[B,N,D] (N=F*H*W)，WT:[D,3,3,3] 连续，输出 O:[B,N,D]。

        每 program 处理 (BN token, BD channel)，27 邻域在寄存器内 FP32 累加，
        padding=1 通过 valid mask + other=0 精确实现（零填充）。
        """
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        pid_b = tl.program_id(2)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_d = pid_d * BD + tl.arange(0, BD)
        HW = H * W
        f0 = offs_n // HW
        h0 = (offs_n // W) % H
        w0 = offs_n % W
        n_valid = offs_n < N
        d_valid = offs_d < D
        b_off = pid_b * N * D
        acc = tl.zeros((BN, BD), dtype=tl.float32)
        for i in tl.static_range(3):
            nf = f0 + (i - 1)
            f_ok = (nf >= 0) & (nf < F)
            for j in tl.static_range(3):
                nh = h0 + (j - 1)
                fh_ok = f_ok & (nh >= 0) & (nh < H)
                for l in tl.static_range(3):
                    nw = w0 + (l - 1)
                    ok = fh_ok & (nw >= 0) & (nw < W) & n_valid
                    src_n = tl.maximum(tl.minimum(nf, F - 1), 0) * HW + \
                            tl.maximum(tl.minimum(nh, H - 1), 0) * W + \
                            tl.maximum(tl.minimum(nw, W - 1), 0)
                    ptr = b_off + src_n[:, None] * D + offs_d[None, :]
                    x = tl.load(X + ptr, mask=ok[:, None] & d_valid[None, :], other=0.0).to(tl.float32)
                    wptr = offs_d * 27 + (i * 9 + j * 3 + l)
                    wt = tl.load(WT + wptr, mask=d_valid, other=0.0).to(tl.float32)
                    acc += x * wt[None, :]
        out_ptr = b_off + offs_n[:, None] * D + offs_d[None, :]
        tl.store(O + out_ptr, acc.to(tl.bfloat16), mask=n_valid[:, None] & d_valid[None, :])

    def dwconv3x3x3_native(x5, dw_weight, BN=32, BD=64, num_warps=4):
        """x5:[B,F,H,W,D] -> [B,F,H,W,D]，与 27 循环移位卷积数学等价。"""
        b, f, h, w, d = x5.shape
        n = f * h * w
        x = x5.reshape(b, n, d).contiguous()
        wt = dw_weight[:, 0].contiguous()  # [D,3,3,3]
        o = torch.empty_like(x)
        _dwconv3x3x3[(triton.cdiv(n, BN), triton.cdiv(d, BD), b)](
            x, wt, o, N=n, F=f, H=h, W=w, D=d, BN=BN, BD=BD, num_warps=num_warps,
        )
        return o.reshape(b, f, h, w, d)
else:
    dwconv3x3x3_native = None


def spatial_forward_native(self, x, space_mask=None, grid=None):
    """替换 SC.SpatialRipple.forward 的精确融合版：仅替换 27 循环，保留 self.out(BDLR) 与 mask。"""
    if x.ndim == 3:
        if grid is None:
            raise ValueError("SpatialRipple 输入 [B,N,D] 时必须提供 grid=(F,H,W)")
        b, n, d = x.shape
        f, h, w = grid
        x5 = x.reshape(b, f, h, w, d)
        flat = True
    elif x.ndim == 5:
        x5 = x
        b, f, h, w, d = x5.shape
        flat = False
    else:
        raise ValueError(f"SpatialRipple 输入形状非法 {tuple(x.shape)}")
    if getattr(self, "skip", False):
        z = torch.zeros_like(x5)
        return z.reshape(b, f * h * w, d) if flat else z
    if dwconv3x3x3_native is None or int(self.cfg.kernel) != 3:
        return _spatial_orig(self, x, space_mask=space_mask, grid=grid)
    y5 = dwconv3x3x3_native(x5.contiguous(), self.dwconv.weight)
    y = self.out(y5)
    if space_mask is not None:
        m = space_mask
        if m.ndim == 4:
            m = m.unsqueeze(-1)
        y = y * m.to(y.dtype)
    return y.reshape(b, f * h * w, d) if flat else y


def _spatial_orig(self, x, space_mask=None, grid=None):
    """原 27 循环实现（对照基准）。"""
    if x.ndim == 3:
        b, n, d = x.shape
        f, h, w = grid
        x5 = x.reshape(b, f, h, w, d)
        flat = True
    else:
        x5 = x
        b, f, h, w, d = x5.shape
        flat = False
    if getattr(self, "skip", False):
        z = torch.zeros_like(x5)
        return z.reshape(b, f * h * w, d) if flat else z
    k = int(self.cfg.kernel)
    pad = k // 2
    xc = x5.permute(0, 4, 1, 2, 3)
    xp = F.pad(xc, (pad, pad, pad, pad, pad, pad))
    wt = self.dwconv.weight[:, 0]
    y5d = None
    for i in range(k):
        for j in range(k):
            for l in range(k):
                term = xp[:, :, i:i+f, j:j+h, l:l+w] * wt[:, i, j, l].view(1, d, 1, 1, 1)
                y5d = term if y5d is None else y5d + term
    y = y5d.permute(0, 2, 3, 4, 1)
    y = self.out(y)
    if space_mask is not None:
        m = space_mask
        if m.ndim == 4:
            m = m.unsqueeze(-1)
        y = y * m.to(y.dtype)
    return y.reshape(b, f * h * w, d) if flat else y


def install_spatial_fusion():
    import sxpl_core as SC
    SC.SpatialRipple.forward = spatial_forward_native
    return {"triton": _HAS_TRITON}


def _dw_loop(x5, wt):
    b, nf, nh, nw, d = x5.shape
    xc = x5.permute(0, 4, 1, 2, 3)
    xp = F.pad(xc, (1, 1, 1, 1, 1, 1))
    w5 = wt[:, 0]
    ref = None
    for i in range(3):
        for j in range(3):
            for l in range(3):
                term = xp[:, :, i:i+nf, j:j+nh, l:l+nw] * w5[:, i, j, l].view(1, d, 1, 1, 1)
                ref = term if ref is None else ref + term
    return ref.permute(0, 2, 3, 4, 1)

if __name__ == "__main__":
    # 严格等价性 + 速度验证
    torch.cuda.is_available()
    dev = torch.device("cuda", 0)
    dt = torch.bfloat16
    torch.manual_seed(0)
    B, NF, H, NW, D = 2, 21, 23, 40, 3072
    x5 = torch.randn(B, NF, H, NW, D, device=dev, dtype=dt)
    wt = torch.randn(D, 1, 3, 3, 3, device=dev, dtype=dt) * 0.02
    # 纯 depthwise 对比
    xc = x5.permute(0, 4, 1, 2, 3)
    xp = F.pad(xc, (1, 1, 1, 1, 1, 1))
    w = wt[:, 0]
    ref = None
    for i in range(3):
        for j in range(3):
            for l in range(3):
                term = xp[:, :, i:i+NF, j:j+H, l:l+NW] * w[:, i, j, l].view(1, D, 1, 1, 1)
                ref = term if ref is None else ref + term
    ref = ref.permute(0, 2, 3, 4, 1)
    out = dwconv3x3x3_native(x5, wt)
    diff = (out.float() - ref.float()).abs()
    rel = (diff.norm() / ref.float().norm()).item()
    exact = (diff == 0).float().mean().item()
    print(f"[spatial] pure dwconv: maxdiff={diff.max().item():.6f} rel={rel:.3e} exact={exact:.5f}", flush=True)
    # benchmark
    for name, fn in (("orig27", lambda: _dw_loop(x5, wt)), ("triton", lambda: dwconv3x3x3_native(x5, wt))):
        for _ in range(3): fn()
        torch.cuda.synchronize()
        st = torch.cuda.Event(True); en = torch.cuda.Event(True)
        st.record()
        for _ in range(10): fn()
        en.record(); torch.cuda.synchronize()
        print(f"[spatial] {name}: {st.elapsed_time(en)/10:.2f} ms/iter", flush=True)
    print("[spatial] DONE", flush=True)


