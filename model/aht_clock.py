# -*- coding: utf-8 -*-
"""AHT-SDS-X 异步异构时钟调度（L1 脚手架，纯函数、无参数、不进训练目标）。

背景
----
传统流匹配给一个样本的全部 token 同一个噪声时刻 σ。AHT（Asynchronous
Heterogeneous Transport）让不同计算单元拥有各自的噪声时钟：Structure 保留
相对干净的上下文，Rendering 在更高噪声下重建细节，Temporal State 负责身份/
运动连续性。

本模块只负责**时钟张量的派生**，不构造第二条噪声潜空间、不改流匹配目标。
L2（双链各自噪声态 xt_S/xt_R 与各自目标）的扩展点见 ``aht_state.py`` 与
设计文档 `AHT_SDS_X_design_20261205.md`。

红线（与原则文档一致）
----------------------
- 基线冻结：未启用 AHT 时不调用本模块，前向逐 bit 等价现有 HELIOS 基线。
- 不改现有 I/O 参数化与训练目标；时钟在 L1 仅作为各单元的条件标签。
- 新机制不是孤立专家网络：时钟只喂给已有 SDS 双链 / 时序记忆等现有单元。

时钟映射（四层）
----------------
| 单元              | 键名             | 职责                 | 相对 base σ |
| ----------------- | ---------------- | -------------------- | ----------- |
| Structure         | ``struct``       | 全局布局/身份/关系   | 偏低（干净）|
| Render-Coarse     | ``render_coarse``| 局部几何/主体轮廓    | 居中        |
| Render-Fine       | ``render_fine`` | 纹理/边缘/细节       | 偏高（高噪）|
| Temporal State    | ``temporal``    | 跨帧身份/运动/连续性 | 跟随 Structure |
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

CLOCK_KEYS = ("struct", "render_coarse", "render_fine", "temporal")

# 各单元相对 base σ 的偏移系数（耦合偏移：S 低噪 / R 高噪）。
# 系数乘 delta；正值 = 更高噪声，负值 = 更干净。
_OFFSET = {
    "struct": -0.5,
    "render_coarse": 0.0,
    "render_fine": 0.5,
    "temporal": -0.25,
}


def _clamp01(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(min=0.0, max=1.0)


def coupled_offset_clocks(
    base_sigma: torch.Tensor,
    delta: float = 0.30,
    four: bool = True,
) -> Dict[str, torch.Tensor]:
    """由基础噪声级派生四个单元的耦合偏移时钟。

    Args:
        base_sigma: [B,1]（或可广播到 [B,1]）基础噪声级，训练侧即当前流匹配 σ。
        delta: 结构—渲染之间的噪声间隔（0~1）。0.30 为文档示例量级；
            0 时四个时钟退化为同一个 base σ。
        four: True=四层时钟；False=双链模式（struct/render 两档，其余别名对齐）。

    Returns:
        dict[str, Tensor]，四个键均为与 ``base_sigma`` 同 dtype/device 的 [B,1]。
        纯张量运算，不持参数、不记梯度依赖之外的状态。
    """
    if base_sigma.dim() == 0:
        base = base_sigma.reshape(1, 1)
    elif base_sigma.dim() == 1:
        base = base_sigma.unsqueeze(-1)
    else:
        base = base_sigma
    d = float(delta)
    clocks: Dict[str, torch.Tensor] = {}
    for key in CLOCK_KEYS:
        off = _OFFSET[key] if four else (
            _OFFSET["struct"] if key == "struct" else _OFFSET["render_fine"]
        )
        clocks[key] = _clamp01(base + d * off).to(base.dtype)
    return clocks


def strand_sigma(
    clocks: Optional[Dict[str, torch.Tensor]],
    strand: str,
    block_stage: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """取某条链在给定阶段应使用的时钟 σ。

    Args:
        clocks: ``coupled_offset_clocks`` 的结果；None（基线）时返回 None，
            调用方回退到共享 ``sigma``。
        strand: ``"s"``（Structure）或 ``"r"``（Rendering）。
        block_stage: 0~1，Rendering 链内阶段（早期=coarse，晚期=fine）；
            None 时 Rendering 取 render_coarse。

    Returns:
        [B,1] 时钟张量，或 None（基线回退）。
    """
    if clocks is None:
        return None
    if strand == "s":
        return clocks["struct"]
    if block_stage is None:
        return clocks["render_coarse"]
    return clocks["render_fine"] if block_stage >= 0.5 else clocks["render_coarse"]


def clocks_to_condition(clocks: Optional[Dict[str, torch.Tensor]]) -> Optional[torch.Tensor]:
    """把四个时钟堆成 [B,4] 条件向量（供后续 AdaLN/调制接入；当前脚手架不消费）。

    L1 阶段各单元仍直接吃各自 σ；此接口为 L2 分层条件预留，避免后续改签名。
    """
    if clocks is None:
        return None
    return torch.cat([clocks[k] for k in CLOCK_KEYS], dim=-1)
