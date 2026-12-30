# -*- coding: utf-8 -*-
"""SXPL 真 tile streaming（按帧分块 + 空间 halo 精确卷积）——零新增参数、免训练。

V1.0.2 的 core_native 仍先完整生成 p_s / p_f（各 [B,N,3072]，720P CFG 下各 ~929MB），
再对 coupling/update 分块。本模块把 spatial / functional / coupling / update 全部
按「帧块（tile）」流式执行：

    X_tile -> { S_tile (3x3x3 halo 精确), F_tile } -> C_tile -> U_tile -> Y_tile

- SpatialRipple 的 3x3x3 depthwise 卷积跨帧有邻域依赖：kernel 直接按全局帧索引
  读取完整输入 X 并对越界帧做零填充（等价 F.pad(pad=1)），只写出本 tile 的帧，
  不复制 halo、不重复计算、无接缝。
- FunctionalRipple / CrossDomainCoupling / StateUpdate 均为逐 token 运算，按 tile
  切片即逐位等价。
- 逐 batch 元素循环，使每个 tile 切片是连续视图（无拷贝）。

开关：
  PYRAGATE_TILE_STREAM=0     关闭，回退 core_native（V1.0.2 行为）
  PYRAGATE_STREAM_FRAMES=N   每 tile 帧数（默认 4）
"""
import os
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _dwconv3x3x3_tile(
        X, WT, O,
        F: tl.constexpr, H: tl.constexpr, W: tl.constexpr, D: tl.constexpr,
        F0, TF,
        BN: tl.constexpr, BD: tl.constexpr,
    ):
        """X:[1,F*H*W,D] 全局输入（contiguous），WT:[D,3,3,3]，O:[1,TF*H*W,D] 本 tile 输出。

        输出 token tn -> 全局帧 f=F0+tn//HW，27 邻域在寄存器内 FP32 累加，
        越界帧/行/列按 0 填充（与 padding=1 的零填充语义逐位一致）。
        """
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        T = TF * H * W
        HW = H * W
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_d = pid_d * BD + tl.arange(0, BD)
        tf = offs_n // HW
        h0 = (offs_n // W) % H
        w0 = offs_n % W
        n_valid = offs_n < T
        d_valid = offs_d < D
        acc = tl.zeros((BN, BD), dtype=tl.float32)
        for i in tl.static_range(3):
            nf = F0 + tf + (i - 1)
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
                    ptr = src_n[:, None] * D + offs_d[None, :]
                    x = tl.load(X + ptr, mask=ok[:, None] & d_valid[None, :], other=0.0).to(tl.float32)
                    wt = tl.load(WT + offs_d * 27 + (i * 9 + j * 3 + l), mask=d_valid, other=0.0).to(tl.float32)
                    acc += x * wt[None, :]
        out_ptr = offs_n[:, None] * D + offs_d[None, :]
        tl.store(O + out_ptr, acc.to(tl.bfloat16), mask=n_valid[:, None] & d_valid[None, :])

    def dwconv3x3x3_tile(xb, wt, f0, tf, f, h, w, d, BN=32, BD=64, num_warps=4):
        """xb:[1,F*H*W,D] -> 本 tile [1, tf*H*W, D]。"""
        T = tf * h * w
        o = torch.empty((1, T, d), device=xb.device, dtype=xb.dtype)
        _dwconv3x3x3_tile[(triton.cdiv(T, BN), triton.cdiv(d, BD))](
            xb, wt, o, F=f, H=h, W=w, D=d, F0=f0, TF=tf, BN=BN, BD=BD,
            num_warps=num_warps,
        )
        return o
else:
    dwconv3x3x3_tile = None


def _spatial_tile(sp, xb, f0, tf, F, H, W, D, space_mask, bi, T):
    if getattr(sp, "skip", False):
        return torch.zeros((1, T, D), device=xb.device, dtype=xb.dtype)
    if dwconv3x3x3_tile is None or int(sp.cfg.kernel) != 3:
        # 回退：整段 spatial 再切片（保持正确性，不走流式）
        full = sp(xb, space_mask=None, grid=(F, H, W))
        a = f0 * H * W
        return full[:, a:a + T, :]
    wt = sp.dwconv.weight[:, 0].contiguous()
    o = dwconv3x3x3_tile(xb, wt, f0, tf, F, H, W, D)
    y = sp.out(o)
    if space_mask is not None:
        m = space_mask
        if m.ndim == 4:
            m = m.unsqueeze(-1)
        mt = m[bi:bi + 1, f0:f0 + tf].reshape(1, T, -1)
        y = y * mt.to(y.dtype)
    return y


def install_tile_stream(chunk=None):
    """把 SXPLCore.forward 替换为 tile streaming 版；返回标识 dict。"""
    import sxpl_core as SC
    if getattr(SC.SXPLCore, "_tile_stream_installed", False):
        return {"installed": True, "already": True}
    prev = SC.SXPLCore.forward  # 可能是 core_native（Native Fusion）或原实现

    def core_stream(self, x, cond=None, space_mask=None, grid=None,
                    query_idx=None, kv_idx=None, step=0):
        if os.environ.get("PYRAGATE_TILE_STREAM", "1") == "0" or cond is not None or query_idx is not None:
            return prev(self, x, cond=cond, space_mask=space_mask, grid=grid,
                        query_idx=query_idx, kv_idx=kv_idx, step=step)
        if not self.enabled:
            return x
        flat = (x.ndim == 3)
        if flat:
            b, n, d = x.shape
            if grid is None:
                return prev(self, x, cond=cond, space_mask=space_mask, grid=grid,
                            query_idx=query_idx, kv_idx=kv_idx, step=step)
            f, h, w = grid
        else:
            b, f, h, w, d = x.shape
            n = f * h * w
        if not x.is_contiguous():
            x = x.contiguous()
        xf = x.reshape(b, n, d)
        HW = h * w
        TF = max(1, int(os.environ.get("PYRAGATE_STREAM_FRAMES", "4")))
        y = torch.empty_like(xf)
        sp = self.spatial
        fn = self.functional
        for bi in range(b):
            xb = xf[bi:bi + 1]
            yb = y[bi:bi + 1]
            for f0 in range(0, f, TF):
                tf = min(TF, f - f0)
                a = f0 * HW
                T = tf * HW
                bb = a + T
                p_s = _spatial_tile(sp, xb, f0, tf, f, h, w, d, space_mask, bi, T)
                p_f = fn(xb[:, a:bb, :], cond=None, query_idx=None, kv_idx=None)
                ps, pf, _tel = self.coupling(p_s, p_f, step=step)
                yb[:, a:bb, :] = self.update(xb[:, a:bb, :], ps + pf)
        if self.training and getattr(self, "capture_projections", True):
            self.last_p_s = ps
            self.last_p_f = pf
        else:
            self.last_p_s = None
            self.last_p_f = None
        return y.reshape(b, f, h, w, d) if not flat else y

    SC.SXPLCore.forward = core_stream
    SC.SXPLCore._tile_stream_installed = True
    return {"installed": True, "triton": _HAS_TRITON}
