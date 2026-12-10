#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""INSTANT 激活压缩（ICLR 2026 口径 + 线性算子无偏压缩论文）。

核心：前向**全维**计算（逐位等价），只把「需要为反向保存的线性算子激活」
投影成低秩；反向时用低秩投影重建激活算梯度。对**线性算子**，若投影是
无偏的（E[P^T P] = I），则 E[grad] 无偏 —— 这是论文「线性算子无偏压缩
保梯度无偏」的严格成立条件。

明确不做（论文红线）：
  - 非线性 / 归一化 / 敏感状态（sigma、AdaLN、残差主路径）保留全精度；
  - 可逆状态不做「压缩后近似逆恢复」；
  - 不碰 SXPL/DPL 语义链路（它们的梯度路径由 activation_policy PROTECTED）。

因此本模块只暴露一个受控接口 `instant_linear(x, weight, bias, rank)`：
  forward: y = x @ W^T + b（全维、逐位等价）
  save:    只存 proj = x @ U  (U 为固定的、正交缩放的低秩投影，shape [D,R])
  backward: x_hat = proj @ U^T（E[x_hat]=x 无偏）, grad_w = gy^T @ x_hat,
            grad_x = gy @ W。

默认 rank 由 PYRAGATE_INSTANT_RANK 控制（0 = 关闭，因实测见下）。
开关：PYRAGATE_INSTANT_ACT=0 全局回滚。

★ 2026-12-10 实测结论（tools/selftest_instant.py + _tmp_inst_sweep.py）：
  随机半正交投影的 grad_w 单次相对误差 = sqrt(1/ratio - 1)，与激活是否低秩
  无关（固定随机基不对齐激活子空间）：ratio=0.25→173%、0.5→100%、0.75→58%。
  虽然 24 样本平均后误差下降（确认期望无偏），但单次梯度噪声会毁掉训练。
  → 论文报告的"精度差 ~1%"依赖**自适应/结构化**投影（对齐激活主子空间），
    不是这里实现的固定随机投影。故随机投影版**默认关闭**（rank=0）。
  要做成正收益需改为自适应基（如 EMA 激活协方差 top-R 特征向量），
  代价是每步 SVD/PCA，且要与 checkpoint 重算配合 —— 未在本轮实现。
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F

__all__ = ["instant_act_enabled", "instant_linear", "build_basis",
           "INSTANTLinearity"]


def instant_act_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_INSTANT_ACT", "1")).strip().lower() \
        not in ("0", "false", "no", "off")


def _rank() -> int:
    try:
        return int(os.environ.get("PYRAGATE_INSTANT_RANK", "0"))
    except ValueError:
        return 0


def build_basis(dim: int, rank: int, device, dtype=torch.float32):
    """生成无偏低秩投影 U ∈ R^{dim×rank}，E[U U^T] = I。

    用半正交随机矩阵乘 sqrt(dim/rank)：U = Q * sqrt(dim/rank)，
    其中 Q 的列正交（QR of Gaussian）。则 E[U U^T] = I_dim。
    rank>=dim 时返回 None（不压缩）。
    """
    if rank <= 0 or rank >= dim:
        return None
    g = torch.randn(dim, rank, device=device, dtype=torch.float32)
    q, _ = torch.linalg.qr(g, mode="reduced")   # (dim,rank) 列正交
    u = q * (float(dim) / float(rank)) ** 0.5
    return u.to(dtype)


class _INSTANTLinear(torch.autograd.Function):
    """线性算子的无偏低秩激活压缩（前向全维、反向投影重建）。"""

    @staticmethod
    def forward(ctx, x, weight, bias, basis):
        # 前向全维，逐位等价 F.linear
        y = F.linear(x, weight, bias)
        ctx.has_bias = bias is not None
        if basis is not None:
            bd = basis.to(dtype=x.dtype)   # basis 与激活同 dtype（bf16）
            proj = x @ bd
        else:
            bd, proj = None, x
        # 只保存低秩投影（不是完整激活）—— 这是 INSTANT 省显存的关键
        ctx.save_for_backward(weight, proj, bd)
        return y

    @staticmethod
    def backward(ctx, gy):
        weight, saved, basis = ctx.saved_tensors
        if basis is None:
            x_hat = saved
        else:
            # E[x_hat] = x（basis 半正交缩放）→ grad_w 无偏
            x_hat = saved @ basis.T
        grad_x = gy @ weight
        # grad_w = gy^T @ x_hat，按 batch/seq 展平
        g2 = gy.reshape(-1, gy.shape[-1])
        x2 = x_hat.reshape(-1, x_hat.shape[-1])
        grad_w = g2.T @ x2
        grad_b = g2.sum(0) if ctx.has_bias else None
        return grad_x, grad_w, grad_b, None


def instant_linear(x: torch.Tensor, weight: torch.Tensor,
                   bias: torch.Tensor | None, basis: torch.Tensor | None):
    """受控入口。basis=None 表示不压缩（走标准 autograd 的 F.linear）。"""
    if basis is None:
        return F.linear(x, weight, bias)
    return _INSTANTLinear.apply(x, weight, bias, basis)


class INSTANTLinearity(torch.nn.Module):
    """可插拔的 INSTANT 线性层：包住一个 nn.Linear，保持参数结构不变。

    只在 training + grad_enabled + 启用时走压缩；eval / no_grad 逐位等价原层。
    """

    def __init__(self, linear: torch.nn.Module, rank: int | None = None):
        super().__init__()
        self.linear = linear
        self.rank = int(_rank() if rank is None else rank)
        self._basis = None
        self.enabled = bool(instant_act_enabled() and self.rank > 0)

    def forward(self, x):
        if not (self.enabled and self.training and torch.is_grad_enabled()):
            return self.linear(x)
        D = self.linear.in_features
        if self._basis is None:
            self._basis = build_basis(D, self.rank, x.device, x.dtype)
        if self._basis is None:
            return self.linear(x)
        return instant_linear(x, self.linear.weight, self.linear.bias, self._basis)
