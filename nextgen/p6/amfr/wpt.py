"""二维 Haar Wavelet Packet Transform（RLOT-Base 可逆包核心）。

文档依据（第24轮 SPRS / 第26轮 RLOT）：
- WPT 每层对子带继续分解；临界采样下每层总系数约 N，总 O(NJ)。
- 必须是可逆提升结构；学习能力放在少量有界残差，不引入大型网络。
- 节点必须携带坐标（基底/尺度/方向/区域），不能因形状相同就当同一频率空间。
- 本实现是 RLOT-Base（固定 Haar），不是可学习 lifting；O-LWT 只是执行后端。

实现：完整 2D Haar 包树到指定层，记录每层原始尺寸以便精确逆变换。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

from .lwt import lwt2, ilwt2


@dataclass
class WPTNode:
    """频率节点：系数 + 子节点 + 原始尺寸 + 坐标元数据。"""
    coeff: Optional[torch.Tensor] = None
    children: Dict[str, "WPTNode"] = field(default_factory=dict)
    orig_hw: Tuple[int, int] = (0, 0)
    level: int = 0
    band: str = ""          # L/V/H/D 路径，如 "LVD"
    shape: Tuple[int, ...] = ()


def wpt2_forward(x: torch.Tensor, levels: int = 2, band: str = "", lvl: int = 0) -> WPTNode:
    """递归分解；叶子保存系数，内部节点保存子节点与原始尺寸。"""
    oh, ow = x.shape[-2], x.shape[-1]
    node = WPTNode(orig_hw=(oh, ow), level=lvl, band=band, shape=tuple(x.shape))
    if lvl >= levels or oh < 2 or ow < 2:
        node.coeff = x.contiguous()
        return node
    ll, lh, hl, hh = lwt2(x)
    node.children = {
        "L": wpt2_forward(ll, levels, band + "L", lvl + 1),
        "V": wpt2_forward(lh, levels, band + "V", lvl + 1),
        "H": wpt2_forward(hl, levels, band + "H", lvl + 1),
        "D": wpt2_forward(hh, levels, band + "D", lvl + 1),
    }
    return node


def wpt2_inverse(node: WPTNode) -> torch.Tensor:
    """按树还原；叶子直接返回，内部节点用 ilwt2 合成。"""
    if not node.children:
        return node.coeff
    ll = wpt2_inverse(node.children["L"])
    lh = wpt2_inverse(node.children["V"])
    hl = wpt2_inverse(node.children["H"])
    hh = wpt2_inverse(node.children["D"])
    oh, ow = node.orig_hw
    return ilwt2(ll, lh, hl, hh, orig_h=oh, orig_w=ow)


def wpt2_roundtrip(x: torch.Tensor, levels: int = 2, atol: float = 1e-5) -> bool:
    tree = wpt2_forward(x, levels)
    y = wpt2_inverse(tree)
    return bool(torch.allclose(y, x, atol=atol))


def band_energy(node: WPTNode) -> Dict[str, float]:
    """带能量估计（Band Utility Estimator 的简化基线，只读，不下结论）。"""
    out: Dict[str, float] = {}
    if not node.children:
        out[node.band or "root"] = float(node.coeff.float().pow(2).mean().item())
    else:
        for k, ch in node.children.items():
            out.update(band_energy(ch))
    return out
