# -*- coding: utf-8 -*-
"""FWHT 专用 Triton kernel：head_dim=128 正交归一化 Walsh-Hadamard 变换。

替代 fwht_last 的 7 轮 reshape/stack/add/sub（每轮物化 2~3 份完整张量）。
寄存器内 7 轮 butterfly，一次 load/store，零中间张量，零新增参数。
FP32 累加后按 BF16 舍入，为原版逐轮 BF16 舍入的更精确真值实现。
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
    def _fwht128(Y, O, R: tl.constexpr, HD: tl.constexpr, BT: tl.constexpr):
        pid = tl.program_id(0)
        r = pid * BT + tl.arange(0, BT)
        d = tl.arange(0, HD)
        mask = r[:, None] < R
        base = r[:, None] * HD
        x = tl.load(Y + base + d[None, :], mask=mask, other=0.0).to(tl.float32)
        h = 1
        while h < HD:
            partner = tl.broadcast_to((d ^ h)[None, :], (BT, HD))
            other = tl.gather(x, partner, axis=1)
            s = tl.where((d & h) == 0, 1.0, -1.0)[None, :]
            x = other + s * x
            h *= 2
        x = x * (HD ** -0.5)
        tl.store(O + base + d[None, :], x.to(tl.bfloat16), mask=mask)
else:
    # 无 Triton 时必须显式置 None，否则 fwht_headwise_kernel 引用 _fwht128 触发 NameError
    _fwht128 = None


def fwht_headwise_kernel(y, num_heads, head_dim, BT=16):
    """y:[...,num_heads*head_dim] -> 同形，逐头 FWHT。"""
    if _fwht128 is None or head_dim != 128:
        return _fwht_orig(y, num_heads, head_dim)
    shape = y.shape
    flat = y.contiguous().view(-1, head_dim)
    R = flat.shape[0]
    o = torch.empty_like(flat)
    _fwht128[(triton.cdiv(R, BT),)](flat, o, R=R, HD=head_dim, BT=BT, num_warps=4)
    return o.view(shape)


def _fwht_orig(y, num_heads, head_dim):
    *prefix, d = y.shape
    n = head_dim
    x = y.view(*prefix, num_heads, n)
    h = 1
    while h < n:
        x = x.reshape(*prefix, num_heads, n // (2 * h), 2, h)
        a = x[..., 0, :]
        b = x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2).reshape(*prefix, num_heads, n)
        h *= 2
    return (x * (n ** -0.5)).reshape(y.shape)


def install_fwht_fusion():
    import asp_x2 as A
    A.fwht_headwise = fwht_headwise_kernel
    return {"fwht_kernel": _HAS_TRITON}


def _fp32_ref(y, nh=24, hd=128):
    pre = y.shape[:-1]
    x = y.float().view(*pre, nh, hd)
    h = 1
    while h < hd:
        x = x.reshape(*pre, nh, hd // (2*h), 2, h)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a+b, a-b), dim=-2).reshape(*pre, nh, hd)
        h *= 2
    return (x * (hd ** -0.5)).reshape(y.shape)

if __name__ == "__main__":
    torch.cuda.is_available()
    dev = torch.device("cuda", 0); dt = torch.bfloat16
    torch.manual_seed(3)
    for shape in [(2, 19320, 3072), (1, 1024, 3072)]:
        y = torch.randn(shape, device=dev, dtype=dt)
        ref = _fwht_orig(y, 24, 128)
        out = fwht_headwise_kernel(y, 24, 128)
        d = (out.float() - ref.float()).abs()
        rel = (d.norm() / ref.float().norm()).item()
        print(f"[fwht] {shape}: maxdiff={d.max().item():.6f} rel={rel:.3e} exact={(d==0).float().mean().item():.5f}", flush=True)
    y = torch.randn((2, 19320, 3072), device=dev, dtype=dt)
    for name, fn in (("orig", lambda: _fwht_orig(y, 24, 128)), ("triton", lambda: fwht_headwise_kernel(y, 24, 128))):
        for _ in range(3): fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(True); e = torch.cuda.Event(True); s.record()
        for _ in range(10): fn()
        e.record(); torch.cuda.synchronize()
        print(f"[fwht] {name}: {s.elapsed_time(e)/10:.2f}ms/iter", flush=True)
    y = torch.randn((1, 512, 3072), device=dev, dtype=dt)
    ref32 = _fp32_ref(y).to(dt)
    o32 = fwht_headwise_kernel(y, 24, 128)
    d32 = (o32.float() - ref32.float()).abs()
    print(f"[fwht] vs FP32-quant: maxdiff={d32.max().item():.6f} exact={(d32==0).float().mean().item():.5f}", flush=True)
    print("[fwht] DONE", flush=True)

