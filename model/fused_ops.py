# -*- coding: utf-8 -*-
"""轻量融合算子（2026-12-02）。

目标：只压缩 kernel launch 与中间张量，不改任何参数形状 / ckpt key / 主干数学。

包含：
  1) fused_rmsnorm_modulate(x, weight, shift, scale, eps)
     等价于 modulate(F.rms_norm(x, (C,), weight, eps), shift, scale)
     = x * (1+scale) * rmsnorm + shift，一次 kernel 完成。
  2) fused_rope_apply(x, cos, sin)
     等价于 x*cos + rotate_half(x)*sin（相邻配对，不是 half-split）。
  3) local_bias_base / causal_mask 缓存辅助（纯张量构造，无 kernel）。

开关：
  SAKIKO_FUSED_OPS=1 时启用 Triton 前向；否则全部回退到 eager。
  fused ops 的 backward 目前用 eager 组合（公式与 autograd 等价），
  先保证正确性，再决定是否把 backward 也写成 Triton。

约束：
  * 关闭时与基线逐位一致（直接走原 eager 路径）。
  * 开启时允许 bf16 舍入级差异，由 tools/verify_fused_ops_20261202.py 给出实测 max|Δ|。
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover - 环境缺 Triton 时静默回退
    triton = None
    tl = None
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# 0) Triton 缓存清理 × WorkBuddy safe-delete shim 兼容兜底（2026-12-07）
# ---------------------------------------------------------------------------
# 现象：开 fused-ops 后，Triton JIT 首次编译在
#   triton/runtime/cache.py:142  os.removedirs(temp_dir)
# 被 WorkBuddy 注入的 sitecustomize.py::_safe_rmdir 拦截，trash 操作失败抛
#   OSError: [safe-delete] ... "Some operations were aborted"
# → 编译即崩，训练 rc=1（实测 2026-12-07 09:18 chain_to200.log）。
# 修法：只包 FileCacheManager.put，把 shim 导致的 OSError 吞掉。
#   os.replace 成功后缓存主体已落盘，removedirs 只清临时目录，失败不影响正确性；
#   若 os.replace 本身失败（缓存文件不存在）则照常抛错，绝不掩盖真错误。
# 2026-12-07 10:40 补丁 v2：shim 的报错文案不止一种——实测还有
#   OSError [Errno 53] 找不到网络路径（_get_short_path 抛 FormatError），
#   靠 "safe-delete"/"trash" 关键词匹配会漏，导致 Inductor 编译崩。
#   v2 改按 traceback 判定：只有异常栈里出现 sitecustomize.py 才吞。
# shim 全程保持开启；shell/工具层的删除防护完全不变。
# 回滚：PYRAGATE_TRITON_CACHE_GUARD=0 关闭本兜底。
_TRITON_CACHE_GUARD = False
if _HAS_TRITON and os.environ.get(
        "PYRAGATE_TRITON_CACHE_GUARD", "1").lower() not in ("0", "false", "no"):
    try:
        import triton.runtime.cache as _triton_cache
        _orig_fc_put = _triton_cache.FileCacheManager.put
        if not getattr(_orig_fc_put, "__pyragate_guarded__", False):
            def _guarded_fc_put(self, data, filename, binary=True):
                try:
                    return _orig_fc_put(self, data, filename, binary)
                except OSError as _e:
                    # v2：按 traceback 判定是否来自 WorkBuddy shim，不再靠报错文案。
                    # 文案实测有 "[safe-delete] ... trash" 与 "[Errno 53] 找不到网络路径"
                    # 两种，关键词匹配必漏后者。栈里有 sitecustomize.py 即判 shim。
                    import traceback as _tb
                    _stack = "".join(_tb.format_exception(
                        type(_e), _e, _e.__traceback__))
                    # 2026-12-08 补丁 v3：启动器会在子进程排除 safe-delete shim
                    # （避免冷编译刷屏），此时异常栈不含 sitecustomize.py，
                    # Windows 上 os.removedirs(tmp.pid_*) 直接抛 WinError 5。
                    # 临时目录清理失败不影响正确性，判定条件扩展为：
                    #   来自 shim，或来自 triton 的 removedirs 临时目录清理。
                    _is_shim = "sitecustomize.py" in _stack
                    _is_tmp_cleanup = ("removedirs" in _stack
                                       and "tmp.pid_" in _stack)
                    if not (_is_shim or _is_tmp_cleanup):
                        raise
                    _fp = self._make_path(filename)
                    # 仅当缓存主体确已落盘（os.replace 成功）才吞掉清理失败。
                    if os.path.isfile(_fp):
                        return _fp
                    raise
            _guarded_fc_put.__pyragate_guarded__ = True
            _triton_cache.FileCacheManager.put = _guarded_fc_put
        _TRITON_CACHE_GUARD = True
    except Exception as _e:  # pragma: no cover - 补丁失败不阻断训练
        print(f"[fused-ops][warn] Triton 缓存兜底安装失败，保持原行为: {_e}",
              flush=True)

print(f"[fused-ops] triton_cache_guard="
      f"{'ON' if _TRITON_CACHE_GUARD else 'OFF(rollback)'}", flush=True)


def triton_cache_guard() -> bool:
    return bool(_TRITON_CACHE_GUARD)


_ENABLED = os.environ.get("SAKIKO_FUSED_OPS", "0").lower() in ("1", "true", "yes")


def set_enabled(flag: bool) -> None:
    global _ENABLED
    _ENABLED = bool(flag) and _HAS_TRITON


def enabled() -> bool:
    return bool(_ENABLED and _HAS_TRITON)


# ---------------------------------------------------------------------------
# 1) RMSNorm + AdaLN modulate
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    @triton.jit
    def _rmsnorm_modulate_fwd(
        X, W, SH, SC, OUT, RSTD,
        N: tl.constexpr, C: tl.constexpr, eps: tl.constexpr,
        SH_B: tl.constexpr, SC_B: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // N
        cols = tl.arange(0, BLOCK)
        mask = cols < C
        x = tl.load(X + row * C + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        sh = tl.load(SH + b * SH_B + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(SC + b * SC_B + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / C
        rstd = 1.0 / tl.sqrt(var + eps)
        tl.store(RSTD + row, rstd)
        # 复刻 eager 的三次 bf16 舍入：rms_norm 出口、乘 (1+scale)、加 shift。
        # 这样与 F.rms_norm + modulate 的差异压到 ≤1 ULP，而不是单次大舍入。
        norm_dt = (x * rstd * w).to(OUT.dtype.element_ty)
        # eager 里 `1 + scale` 也是 bf16 加法，先舍入再乘，保持同口径。
        osc = (1.0 + sc).to(OUT.dtype.element_ty).to(tl.float32)
        t_dt = (norm_dt.to(tl.float32) * osc).to(OUT.dtype.element_ty)
        y = t_dt.to(tl.float32) + sh
        tl.store(OUT + row * C + cols, y.to(OUT.dtype.element_ty), mask=mask)


class _FusedRMSNormModulate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, shift, scale, eps):
        x = x.contiguous()
        b, n, c = x.shape
        out = torch.empty_like(x)
        rstd = torch.empty(b * n, device=x.device, dtype=torch.float32)
        block = triton.next_power_of_2(c)
        _rmsnorm_modulate_fwd[(b * n,)](
            x, weight, shift, scale, out, rstd,
            N=n, C=c, eps=float(eps),
            SH_B=shift.stride(0), SC_B=scale.stride(0), BLOCK=block,
            num_warps=8 if block >= 2048 else 4,
        )
        ctx.save_for_backward(x, weight, shift, scale, rstd)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, shift, scale, rstd = ctx.saved_tensors
        b, n, c = x.shape
        grad = grad_out.float()
        xf = x.float()
        wf = weight.float()
        scf = scale.float()
        r = rstd.view(b, n, 1)
        xhat = xf * r
        wsc = wf.view(1, 1, c) * (1.0 + scf.unsqueeze(1))
        dxhat = grad * wsc
        m = (dxhat * xhat).mean(dim=-1, keepdim=True)
        dx = r * (dxhat - xhat * m)
        # y = xhat * w * (1+scale) + shift  =>  dw 必须带 (1+scale)
        dw = (grad * xhat * (1.0 + scf.unsqueeze(1))).sum(dim=(0, 1))
        dsh = grad.sum(dim=1)
        dsc = (grad * xhat * wf.view(1, 1, c)).sum(dim=1)
        return (dx.to(x.dtype), dw.to(weight.dtype),
                dsh.to(shift.dtype), dsc.to(scale.dtype), None)


def fused_rmsnorm_modulate(x: torch.Tensor, weight: torch.Tensor,
                           shift: torch.Tensor, scale: torch.Tensor,
                           eps: float = 1e-6) -> torch.Tensor:
    """等价 modulate(F.rms_norm(x), shift, scale)；关闭时走 eager。"""
    if not enabled():
        return F.rms_norm(x, (x.shape[-1],), weight, eps=eps) * (
            1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
    return _FusedRMSNormModulate.apply(x, weight, shift, scale, eps)


# ---------------------------------------------------------------------------
# 1b) 门控残差 x + y * gate（gate: [B,C]）
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    @triton.jit
    def _residual_gate_fwd(
        X, Y, G, OUT, N: tl.constexpr, C: tl.constexpr,
        G_B: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // N
        cols = tl.arange(0, BLOCK)
        mask = cols < C
        x = tl.load(X + row * C + cols, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(Y + row * C + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(G + b * G_B + cols, mask=mask, other=0.0).to(tl.float32)
        p = (y * g).to(OUT.dtype.element_ty).to(tl.float32)
        tl.store(OUT + row * C + cols, (x + p).to(OUT.dtype.element_ty), mask=mask)


class _FusedResidualGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, gate):
        x = x.contiguous()
        y = y.contiguous()
        b, n, c = x.shape
        out = torch.empty_like(x)
        block = triton.next_power_of_2(c)
        _residual_gate_fwd[(b * n,)](x, y, gate, out, N=n, C=c,
                                     G_B=gate.stride(0), BLOCK=block,
                                     num_warps=8 if block >= 2048 else 4)
        ctx.save_for_backward(y, gate)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        y, gate = ctx.saved_tensors
        dx = grad_out
        dy = (grad_out.float() * gate.unsqueeze(1).float()).to(y.dtype)
        dgate = (grad_out.float() * y.float()).sum(dim=1).to(gate.dtype)
        return dx, dy, dgate


def fused_residual_gate(x: torch.Tensor, y: torch.Tensor,
                        gate: torch.Tensor) -> torch.Tensor:
    """等价 x + y * gate.unsqueeze(1)；关闭时走 eager。"""
    if not enabled():
        return x + y * gate.unsqueeze(1)
    return _FusedResidualGate.apply(x, y, gate)


# ---------------------------------------------------------------------------
# 2) RoPE apply（相邻配对）
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    @triton.jit
    def _rope_apply_fwd(
        X, COS, SIN, OUT,
        N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
        BLOCK: tl.constexpr, BWD: tl.constexpr,
    ):
        row = tl.program_id(0)
        # row = ((b * N) + n) * H + h
        n = (row // H) % N
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        pair = tl.where(cols % 2 == 0, cols + 1, cols - 1)
        pmask = mask & (pair < D) & (pair >= 0)
        x = tl.load(X + row * D + cols, mask=mask, other=0.0).to(tl.float32)
        xp = tl.load(X + row * D + pair, mask=pmask, other=0.0).to(tl.float32)
        cos = tl.load(COS + n * D + cols, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(SIN + n * D + cols, mask=mask, other=0.0).to(tl.float32)
        sign = tl.where(cols % 2 == 0, -1.0, 1.0)
        rot = sign * xp
        # 复刻 eager 的 bf16 逐 op 舍入：两个乘积各自 round，再相加/相减 round。
        if BWD:
            # 反向的交叉项要用“配对元素自己的 sin”。实际 RoPE 表按 pair 重复，
            # sin 与 sin_pair 相同；这里仍按一般表写法，避免测试/复用踩错。
            sinp = tl.load(SIN + n * D + pair, mask=pmask, other=0.0).to(tl.float32)
            p1 = (x * cos).to(OUT.dtype.element_ty).to(tl.float32)
            p2 = (rot * sinp).to(OUT.dtype.element_ty).to(tl.float32)
            y = p1 - p2
        else:
            p1 = (x * cos).to(OUT.dtype.element_ty).to(tl.float32)
            p2 = (rot * sin).to(OUT.dtype.element_ty).to(tl.float32)
            y = p1 + p2
        tl.store(OUT + row * D + cols, y.to(OUT.dtype.element_ty), mask=mask)


class _FusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        x = x.contiguous()
        b, n, h, d = x.shape
        out = torch.empty_like(x)
        block = triton.next_power_of_2(d)
        _rope_apply_fwd[(b * n * h,)](
            x, cos, sin, out,
            N=n, H=h, D=d, BLOCK=block, BWD=False,
            num_warps=4,
        )
        ctx.save_for_backward(cos, sin)
        ctx.shape = (b, n, h, d)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        cos, sin = ctx.saved_tensors
        b, n, h, d = ctx.shape
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(grad_out)
        block = triton.next_power_of_2(d)
        _rope_apply_fwd[(b * n * h,)](
            grad_out, cos, sin, dx,
            N=n, H=h, D=d, BLOCK=block, BWD=True,
            num_warps=4,
        )
        return dx, None, None


def fused_rope_apply(x: torch.Tensor, cos: torch.Tensor,
                     sin: torch.Tensor) -> torch.Tensor:
    """等价 x*cos + rotate_half(x)*sin；关闭时走 eager。"""
    if not enabled():
        xf = x.to(cos.dtype) if x.dtype in (torch.bfloat16, torch.float16) else x.float()
        xr = xf.reshape(*xf.shape[:-1], -1, 2)
        rot = torch.stack((-xr[..., 1], xr[..., 0]), dim=-1).flatten(-2)
        return (xf * cos + rot * sin).to(x.dtype)
    return _FusedRoPE.apply(x, cos, sin)


# ---------------------------------------------------------------------------
# 3) 静态 [N,N] bias / causal mask 缓存
# ---------------------------------------------------------------------------

def _device_key(t: torch.Tensor) -> Tuple[str, int]:
    return (t.device.type, -1 if t.device.index is None else int(t.device.index))


@lru_cache(maxsize=32)
def _local_bias_base_cached(tv: int, th: int, tw: int, s_bias: float,
                            dtype_name: str, device_type: str,
                            device_index: int) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        device = torch.device(device_type) if device_index < 0 else torch.device(
            device_type, device_index)
        pos_t = torch.arange(tv, device=device).repeat_interleave(th * tw)
        pos_h = torch.arange(th, device=device).repeat_interleave(tw).repeat(tv)
        pos_w = torch.arange(tw, device=device).repeat(tv * th)
        dt = (pos_t[:, None] - pos_t[None, :]).float()
        dh = (pos_h[:, None] - pos_h[None, :]).float()
        dw = (pos_w[:, None] - pos_w[None, :]).float()
        bias = (-s_bias * (dt.pow(2) + dh.pow(2) + dw.pow(2))).to(
            getattr(torch, dtype_name))
        return bias.view(1, 1, tv * th * tw, tv * th * tw)


def local_bias_base(tv: int, th: int, tw: int, s_bias: float,
                    ref: torch.Tensor) -> torch.Tensor:
    device_type, device_index = _device_key(ref)
    return _local_bias_base_cached(
        int(tv), int(th), int(tw), float(s_bias),
        str(ref.dtype).replace("torch.", ""), device_type, device_index)


@lru_cache(maxsize=16)
def _causal_mask_cached(n: int, dtype_name: str, device_type: str,
                        device_index: int) -> torch.Tensor:
    with torch.inference_mode(False), torch.no_grad():
        device = torch.device(device_type) if device_index < 0 else torch.device(
            device_type, device_index)
        m = torch.triu(torch.full((n, n), float("-inf"), device=device,
                                  dtype=getattr(torch, dtype_name)), diagonal=1)
        return m.view(1, 1, n, n)


def causal_mask(n: int, ref: torch.Tensor) -> torch.Tensor:
    device_type, device_index = _device_key(ref)
    return _causal_mask_cached(
        int(n), str(ref.dtype).replace("torch.", ""), device_type, device_index)


@lru_cache(maxsize=16)
def _local_window_bias_cached(tv: int, th: int, tw: int, win: int,
                              dtype_name: str, device_type: str,
                              device_index: int) -> torch.Tensor:
    # local_window 只挂在 spatial head（T=1）；tv>1 的联合网格原实现本身
    # 就无法 reshape 成 [T*H*W, T*H*W]，这里保持只缓存 T=1，其他情况调用方回退。
    if tv != 1:
        raise ValueError("local_window cache only supports tv=1")
    with torch.inference_mode(False), torch.no_grad():
        device = torch.device(device_type) if device_index < 0 else torch.device(
            device_type, device_index)
        ph = torch.arange(th, device=device)
        pw = torch.arange(tw, device=device)
        dh = (ph[:, None] - ph[None, :]).abs()
        dw = (pw[:, None] - pw[None, :]).abs()
        ah = (ph % max(win, 1) == 0)
        aw = (pw % max(win, 1) == 0)
        anchor = ah[:, None] & aw[None, :]
        anchor_flat = anchor.reshape(-1)
        allowed = (dh[:, None, :, None] <= win // 2) & \
                  (dw[None, :, None, :] <= win // 2)
        allowed = allowed.reshape(th * tw, th * tw) | anchor_flat[:, None]
        wb = torch.where(allowed, torch.zeros((), device=device,
                                              dtype=getattr(torch, dtype_name)),
                         torch.full((), -1e9, device=device,
                                    dtype=getattr(torch, dtype_name)))
        return wb.view(1, 1, th * tw, th * tw)


def local_window_bias(tv: int, th: int, tw: int, win: int,
                      ref: torch.Tensor) -> torch.Tensor:
    device_type, device_index = _device_key(ref)
    return _local_window_bias_cached(
        int(tv), int(th), int(tw), int(win),
        str(ref.dtype).replace("torch.", ""), device_type, device_index)
