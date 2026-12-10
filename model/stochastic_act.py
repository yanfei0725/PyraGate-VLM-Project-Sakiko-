#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ActNN 式随机量化激活压缩（自研，适配 ROCm torch2.x）。

原理（与已失败的 INSTANT 随机投影本质不同）：
  - 随机**投影**：x_hat = (x@U)@U^T，方差 = ||x_perp||²，与压缩率强相关，
    实测单次 grad_w 相对误差 = sqrt(1/ratio-1)，ratio=0.25 时 173% → 毁训练。
  - 随机**量化**：q = floor(x/s) + Bernoulli(frac(x/s))，x_hat = q*s。
    E[x_hat] = x（严格无偏），方差 <= s²/4 且 s 由激活动态范围决定。
    对 bf16 激活（本身仅 8 位有效精度），int8 量化几乎无损。

本模块做一件事：**把 checkpoint 保存的块输入激活 z 换成量化版本**。
  - 前向：func(z) 全维计算，逐位等价原 checkpoint 路径；
  - 保存：int8 q + per-group bf16 scale（不是 bf16 z）→ 省约 50%；
  - 反向：z_hat = dequant(q,s).requires_grad_()，重算 func 并把梯度回传给 z。
    对线性算子 grad_z 与 z 无关 → 精确；对归一化/非线性一阶无偏（E[z_hat]=z）。

不做（论文红线）：
  - 不碰 loss / 有效 batch / optimizer.step 次数；
  - 不压缩 sigma / AdaLN / SXPL 传播状态等敏感量（仍按原 checkpoint 保存）；
  - 量化只在训练 + grad_enabled 时生效；eval / no_grad 逐位等价。

开关：
  PYRAGATE_SQACT=1       实验开启；**默认关**（实测负收益，见下）
  PYRAGATE_SQACT_BITS=8  量化位宽（生产只认 8；4bit 实测 18% 梯度误差，不可用）
  PYRAGATE_SQACT_GROUP=256  每组元素数（scale 粒度）

★ 2026-12-10 实测结论（tools/selftest_sqact.py + 20步端到端 A/B）：
  - 数值：前向逐位等价；8bit 梯度误差 0.6%~1.1%；开关两臂 step1 loss
    逐位相同（10869.92676，RNG 用 fork_rng 严格隔离）。
  - 但性能双负：micro=1/accum=4 20步 11.86→12.50s（慢5.4%），
    峰值 15.88→16.18GB（反增0.30GB）；b=4 allocated 17.27→17.95GB（+678MB）、
    仍 OOM。根因是量化临时量（fp32 scaled/frac/rand + dequant 重建）比省下的
    bf16 z 更多，且 autograd 路径变长。
  → 默认关。只有换成真正的 bit-packing + 避免 fp32 物化才可能翻正。
"""
from __future__ import annotations

import os
import torch

__all__ = ["sqact_enabled", "sq_bits", "sq_group", "sq_quantize",
           "sq_dequantize", "quant_checkpoint", "SQActStats"]


def _flag(name: str, default: bool) -> bool:
    return str(os.environ.get(name, "1" if default else "0")).strip().lower() \
        not in ("0", "false", "no", "off")


def sqact_enabled() -> bool:
    # ★ 2026-12-10 实测：默认关。micro=1/accum=4 20步稳态 11.86→12.50s（慢5.4%）、
    # 峰值 15.88→16.18GB（反增0.30GB）；b=4 时 allocated 17.27→17.95GB（多占678MB），
    # 仍 OOM。原因：量化省下的 bf16 z（~0.5GB）被 fp32 scaled/frac/rand 临时量 +
    # dequant 重建 + 更长 autograd 路径吃光还倒亏。
    # PYRAGATE_SQACT=1 可实验开启；自测 tools/selftest_sqact.py 仍全过。
    return _flag("PYRAGATE_SQACT", False)


def sq_bits() -> int:
    try:
        v = int(os.environ.get("PYRAGATE_SQACT_BITS", "8"))
    except ValueError:
        v = 8
    return max(1, min(8, v))


def sq_group() -> int:
    try:
        v = int(os.environ.get("PYRAGATE_SQACT_GROUP", "256"))
    except ValueError:
        v = 256
    return max(16, v)


class SQActStats:
    """累计统计（打印用，不影响数值）。"""
    blocks = 0
    raw_bytes = 0
    quant_bytes = 0

    @classmethod
    def add(cls, raw: int, quant: int):
        cls.blocks += 1
        cls.raw_bytes += int(raw)
        cls.quant_bytes += int(quant)

    @classmethod
    def reset(cls):
        cls.blocks = cls.raw_bytes = cls.quant_bytes = 0

    @classmethod
    def summary(cls) -> str:
        if not cls.blocks:
            return "n=0"
        r = max(1, cls.raw_bytes)
        return (f"blocks={cls.blocks} raw={cls.raw_bytes/2**20:.1f}MiB "
                f"quant={cls.quant_bytes/2**20:.1f}MiB "
                f"ratio={cls.raw_bytes/max(1, cls.quant_bytes):.2f}x")


class _SQMeta:
    """反量化需要的形状信息（不进 GPU）。"""
    __slots__ = ("shape", "dtype", "width", "group", "n_group")

    def __init__(self, shape, dtype, width, group, n_group):
        self.shape, self.dtype = shape, dtype
        self.width, self.group, self.n_group = width, group, n_group


def sq_quantize(x: torch.Tensor, bits: int | None = None,
                group: int | None = None):
    """随机舍入量化。返回 (q:int8, scale:同dtype, meta)。

    E[dequant(q,s)] == x（逐元素期望），无条件无偏。
    """
    b = sq_bits() if bits is None else max(1, min(8, int(bits)))
    g = sq_group() if group is None else max(16, int(group))
    shape, dtype = tuple(x.shape), x.dtype
    level = float(2 ** (b - 1) - 1)
    low = -float(2 ** (b - 1))

    xf = x.detach().reshape(-1, shape[-1]) if len(shape) > 1 else x.detach().reshape(-1, 1)
    width = xf.shape[1]
    grp = min(g, width)
    n_group = (width + grp - 1) // grp
    if width % grp:
        xf = torch.nn.functional.pad(xf, (0, grp * n_group - width))
    xg = xf.reshape(-1, n_group, grp)

    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / level).to(dtype)
    scaled = xg.float() / scale.float()
    fl = torch.floor(scaled)
    frac = scaled - fl
    # 随机舍入：Bernoulli(frac)，保证期望等于 scaled
    q = fl + torch.rand_like(frac).lt(frac).to(frac.dtype)
    q = q.clamp(low, level).to(torch.int8)
    meta = _SQMeta(shape, dtype, width, grp, n_group)
    raw = x.numel() * x.element_size()
    quant = q.numel() + scale.numel() * scale.element_size()
    SQActStats.add(raw, quant)
    return q, scale, meta


def sq_dequantize(q: torch.Tensor, scale: torch.Tensor, meta: _SQMeta) -> torch.Tensor:
    xg = q.float() * scale.float()   # scale 已是 (rows, groups, 1)
    xf = xg.reshape(-1, meta.n_group * meta.group)[:, :meta.width]
    return xf.reshape(meta.shape).to(meta.dtype)


class _QuantBlockCheckpoint(torch.autograd.Function):
    """自定义 checkpoint：只量化 z 的保存值，其余张量原样保存。

    前向 func(z) 全维；反向用 z_hat 重算，梯度经 autograd.grad 回传。
    与 torch.utils.checkpoint 一样，RNG 状态在重算时恢复（dropout 等）。
    """

    @staticmethod
    def forward(ctx, func, z, n_tensors, non_tensors, bits, group, *tensors):
        # tensors 必须展开成独立 apply 输入，backward 才能逐个返回梯度。
        # n_tensors 是 Python int（非 Variable），bits/group 同理。
        #
        # ★ RNG 隔离（实测血泪，两处坑）：
        #   坑1: sq_quantize 的 rand_like 消耗主 RNG → 后续 micro 的 σ 采样改变，
        #        step1 loss 从 10869.93 掉到 6005.71，A/B 不可比。
        #   坑2: backward 里把 RNG 倒退到 forward 前状态后若不还原，16 个块
        #        反传累积倒退，下一步数据采样全乱（zero_avg 也变了）。
        # 正确做法：全程用 torch.random.fork_rng 作用域，退出自动还原。
        try:
            ctx.cpu_rng = torch.get_rng_state()
            ctx.gpu_rng = torch.cuda.get_rng_state(z.device)
        except Exception:
            ctx.cpu_rng, ctx.gpu_rng = None, None
        out = func(z, tensors, non_tensors)
        # 量化自己的随机性隔离，主随机流逐位不变
        with torch.random.fork_rng(devices=[z.device]):
            q, scale, meta = sq_quantize(z, bits, group)
        ctx.func = func
        ctx.non_tensors = non_tensors
        ctx.n_tensors = int(n_tensors)
        ctx.has_tensor = tuple(t is not None for t in tensors)
        ctx.meta = meta
        # ★ 与 torch.utils.checkpoint 一致：保存 detach 的叶子副本用于重算。
        # 若直接保存原张量（非叶、带 grad_fn），重算时 autograd.backward 会
        # 沿旧图再次反传 → "Trying to backward through the graph a second time"。
        # 梯度经本 Function.backward 的返回位回传，不靠旧图。
        det = tuple(t.detach().requires_grad_(bool(t.requires_grad))
                    if t is not None else None for t in tensors)
        # save_for_backward 不接受 None：仅保存非 None 张量
        ctx.save_for_backward(q, scale, *[t for t in det if t is not None])
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, scale, *saved = ctx.saved_tensors
        z_hat = sq_dequantize(q, scale, ctx.meta).detach().requires_grad_(True)
        tensors = []
        it = iter(saved)
        for has in ctx.has_tensor:
            tensors.append(next(it) if has else None)
        # tensors 已是 detach 的叶子副本 → 重算不会回溯旧图。
        # ★ fork_rng：进入时恢复前向 RNG（重算随机掩码一致），退出自动还原，
        #   不污染后续 micro / 下一步的 σ 采样。
        try:
            _rng_ctx = torch.random.fork_rng(devices=[z_hat.device])
        except Exception:
            _rng_ctx = None
        try:
            if _rng_ctx is not None:
                _rng_ctx.__enter__()
                if ctx.cpu_rng is not None:
                    torch.set_rng_state(ctx.cpu_rng)
                if ctx.gpu_rng is not None:
                    torch.cuda.set_rng_state(ctx.gpu_rng, z_hat.device)
            # tensors 已是 detach 的叶子副本 → 重算不会回溯旧图。
            # 用 autograd.backward 让闭包里的模型参数梯度累加到 .grad
            # （autograd.grad 做不到，因为闭包参数不在本 Function 输入表里）；
            # z_hat / tensors 的梯度则经返回位交给上游，不靠 .grad 累加。
            with torch.enable_grad():
                out = ctx.func(z_hat, tuple(tensors), ctx.non_tensors)
                torch.autograd.backward(out, grad_out)
            gz = z_hat.grad
            tg = [t.grad if (t is not None and t.requires_grad) else None
                  for t in tensors]
        finally:
            if _rng_ctx is not None:
                _rng_ctx.__exit__(None, None, None)   # ★ 必须还原，否则污染后续采样
        # 顺序: func, z, n_tensors, non_tensors, bits, group, *tensors
        return None, gz, None, None, None, None, *tg


def quant_checkpoint(func, z, tensors=(), non_tensors=None,
                     bits=None, group=None):
    """受控入口。func(z, tensors, non_tensors) -> output。

    仅在训练 + grad_enabled + sqact_enabled() 时走量化路径，否则直接 func。
    tensors 里的 None 原样透传，其梯度位返回 None。
    """
    if not (sqact_enabled() and z.requires_grad and torch.is_grad_enabled()
            and z.is_cuda):
        return func(z, tuple(tensors), non_tensors)
    b = sq_bits() if bits is None else bits
    g = sq_group() if group is None else group
    ts = tuple(tensors)
    return _QuantBlockCheckpoint.apply(func, z, len(ts), non_tensors, b, g, *ts)
