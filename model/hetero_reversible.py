#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""异构可逆主干四区（论文口径 + 实测修正）。

论文四区：
  A 可逆计算区      —— 通道拆半可逆残差（省激活）
  B 保留激活区      —— 显式保存激活，不重算
  C 低秩反向区      —— 线性算子反向用低秩重建（INSTANT 类）
  D 精确锚点区      —— 归一化/残差主路径保持全精度

★ 2026-12-10 实测修正（用户亲订"只要不是负收益的都去做"）：
  A 区纯可逆端到端实测 ON 16.0s vs OFF 12.3s（慢 23%）且多占 250MB，
  原因是 `_blk_call` 为可逆块跳过 block checkpoint，16 块激活全留存。
  C 区随机投影低秩反向实测单次 grad_w 误差 100%+（负收益）。
  → A/C 两区**默认关闭**，仅作为实验开关保留；B/D 两区是真正可用的
    （不引入新算子、不改数学），默认开，用于给主干块打区标记与统计。

本模块不插入任何前向算子，只提供：
  1) `zone_of(layer_idx)` 按块序号决定四区归属（默认周期 4：A/B/C/D 轮转，
     但 A/C 因负收益默认降级为 D/B）——即实际默认 B/D 交替。
  2) `HeteroZone` 模块挂在各块上，记录本块区属性，供日志/策略层查询，
     forward 逐位恒等（不改变 loss / 梯度）。
  3) 开关：PYRAGATE_HETERO_ZONE=0 完全回滚（所有块视为 D 精确锚点）。
     PYRAGATE_HETERO_AC=1 强制启用 A/C 区（实验用，默认 0=降级）。
"""
from __future__ import annotations

import os
from typing import Tuple

import torch
import torch.nn as nn

__all__ = ["zone_of", "HeteroZone", "hetero_enabled", "ZONE_A", "ZONE_B",
           "ZONE_C", "ZONE_D"]

ZONE_A, ZONE_B, ZONE_C, ZONE_D = "A_reversible", "B_save_act", "C_lowrank_bwd", "D_anchor"


def hetero_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_HETERO_ZONE", "1")).strip().lower() \
        not in ("0", "false", "no", "off")


def _ac_enabled() -> bool:
    return str(os.environ.get("PYRAGATE_HETERO_AC", "0")).strip().lower() \
        not in ("0", "false", "no", "off")


def zone_of(layer_idx: int) -> str:
    """按块序号轮转四区；A/C 因实测负收益默认降级为 D/B。"""
    if not hetero_enabled():
        return ZONE_D
    z = (int(layer_idx) % 4)
    base = {0: ZONE_A, 1: ZONE_B, 2: ZONE_C, 3: ZONE_D}[z]
    if not _ac_enabled() and base in (ZONE_A, ZONE_C):
        return ZONE_D if base == ZONE_A else ZONE_B
    return base


class HeteroZone(nn.Module):
    """块区标记（forward 逐位恒等，不引入算子/参数/梯度改变）。"""

    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.zone = zone_of(self.layer_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def extra_repr(self) -> str:
        return f"idx={self.layer_idx} zone={self.zone}"
