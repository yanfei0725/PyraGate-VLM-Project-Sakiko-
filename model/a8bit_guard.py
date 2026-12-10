#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Adafactor8Bit 二阶矩状态的安全阀（修复 + 方差下限）。

背景（2026-12-09 实测确认的死代码）：
    train_staged.py 里的 `--opt-var-floor` 与 `SAKIKO_ADAFACTOR_FINITE_GUARD`
    只查 state["row_var"] / state["col_var"]。但 Adafactor8Bit 在
    quantize=True + v_quant_type='al8' 时，状态键是
        row_var_q (uint8) / row_var_scale (fp32) / row_var_min_log (fp32)
    —— 根本没有 fp32 的 "row_var" 这个键。
    实测 ckpt(step2968) 的 1778 个有状态张量全部只有 *_q/*_scale/*_min_log，
    所以那两道保护对它们 **完全失效**，只对 <min_8bit_size(4096) 的未量化小
    张量生效。step2286 的 NaN 事故修复在切到 8bit 后就不再起作用。

反量化公式（库 _log_dequantize_nonneg）：
    v = 2 ** ((q - 1) * scale / (qmax - 1) + min_log)，q==0 时 v=0
    ⇒ v 恒 >= 0，非有限只可能来自 scale 或 min_log 非有限。

修复动作：
    * 非有限块：scale ← 1.0，min_log ← log2(eps2)，q 保持不变。
      于是该块方差落在 [eps2, 2*eps2]，即退回到 Adafactor 的 eps2 下限语义，
      既不会 NaN/Inf，也不会让更新爆炸（分母被抬大 → 更新变小）。
    * 方差下限（可选，--opt-var-floor>0 时）：按 **块** 抬 min_log 到
      log2(var_floor)。只抬不降。
      ⚠ 明确声明：这是「块级」下限，不是原实现「逐元素 clamp」的数学等价物。
        块内高于下限的元素也会被一起抬高。原实现对 8bit 状态根本无法逐元素
        clamp（那需要 dequant→clamp→requant，正是要避免的逐张量开销）。

★ 性能约束（2026-12-09 实测踩过的坑）：
    第一版用 `int(bad.sum())` 统计修复数 → 每个张量一次 GPU→CPU 同步，
    2113 张量 × 5 前缀 = 上万次同步，把 opt 段前的 varfloor 区从 0.048s
    顶到 0.57s。现在改为 **零同步**：只做 masked_fill_（GPU 原地写），
    计数累加进一个 GPU 标量，由调用方在需要打印时才 .item()。

回滚：
    SAKIKO_ADAFACTOR_8BIT_GUARD=0  → 完全跳过本模块（回到旧的两道死循环）。
"""

from __future__ import annotations

import math

import torch

__all__ = ["sanitize_a8bit_state", "sanitize_optimizer", "QUANT_PREFIXES"]

# Adafactor8Bit 会用到 log 量化 v-state 的全部前缀
QUANT_PREFIXES = ("row_var", "col_var", "variance", "conf_row", "conf_col")
# 未量化（fp32）路径的键，保留原有逐元素语义
FP32_PREFIXES = ("row_var", "col_var", "variance", "conf_row", "conf_col")


def _is_t(x) -> bool:
    return torch.is_tensor(x)


def sanitize_a8bit_state(state: dict, eps2: float, var_floor: float = 0.0,
                         log_floor: float = -126.0,
                         counter: torch.Tensor | None = None) -> None:
    """原地修复单个参数状态的二阶矩。**不做任何 GPU→CPU 同步**。

    counter: 可选的 1 元素 int64 CUDA 张量，累加 [修复块数, 抬升块数]。
             由调用方决定何时 .item() 读回。
    """
    safe_min_log = math.log2(float(eps2)) if eps2 > 0 else math.log2(1e-38)
    safe_min_log = max(safe_min_log, float(log_floor))
    floor_log = math.log2(float(var_floor)) if var_floor > 0 else None

    # --- 1) 未量化 fp32 路径：保持原有逐元素语义 ---
    for prefix in FP32_PREFIXES:
        v = state.get(prefix)
        if not _is_t(v) or v.numel() == 0:
            continue
        finite = torch.isfinite(v)
        bad = ~finite
        if counter is not None:
            counter[0] += bad.sum()
        v.masked_fill_(bad, 0.0)
        if floor_log is not None:
            low = v < float(var_floor)
            if counter is not None:
                counter[1] += low.sum()
            v.masked_fill_(low, float(var_floor))

    # --- 2) 8bit log 量化路径：修 scale / min_log（全部原地，零同步） ---
    for prefix in QUANT_PREFIXES:
        s = state.get(f"{prefix}_scale")
        ml = state.get(f"{prefix}_min_log")
        if not (_is_t(s) and _is_t(ml)) or s.numel() == 0:
            continue

        bad = ~torch.isfinite(s) | ~torch.isfinite(ml)
        if counter is not None:
            counter[0] += bad.sum()
        s.masked_fill_(bad, 1.0)
        ml.masked_fill_(bad, safe_min_log)

        if floor_log is not None:
            # 只对「已经有限但偏低」的块抬升
            low = (ml < floor_log) & ~bad
            if counter is not None:
                counter[1] += low.sum()
            ml.masked_fill_(low, floor_log)


def sanitize_optimizer(opt, eps2: float, var_floor: float = 0.0,
                       log_floor: float = -126.0,
                       counter: torch.Tensor | None = None) -> None:
    """遍历优化器全部参数组。零同步；计数写进 counter（若给出）。"""
    for g in opt.param_groups:
        for p in g["params"]:
            st = opt.state.get(p)
            if not st:
                continue
            sanitize_a8bit_state(st, eps2, var_floor, log_floor, counter)
