"""Node-Batched WPT + DP 最佳基 + 频带残差 Φ_F（SPRS 第24轮 / RLOT 第26轮）。

文档硬约束（与 `selector.py` 里的贪心 select_tree 互补，不替代）：
- 同层节点必须**打包成一个 batch** 做 lwt2/ilwt2，不是每层每个节点一次 kernel。
- 父节点在子节点算出后即时释放工作集，只保留 utility 标量与坐标元数据。
- Best-Basis 用**动态规划**（不是逐节点贪心），代价必须是结构感知：
  结构重要性 + 时间稳定性 + 残差收益 − 计算成本。
- 拓扑来自**有限模板**（full / low-only / dp-adaptive），逐帧不能跳树。
- 频带残差 Φ_F = [B_L, B_H, R_LH]：低频基、高频细节、低×高交叉残差。
  R_LH 用低秩交叉项，不物化 N×N。
- 节点带基底/尺度/方向/区域元数据，形状相同不等于同一频率空间。

热路径纪律：utility 在 GPU 上批量算成 1-D 张量，整个分解只做**一次** .cpu()
取回再做 Python DP；禁止逐节点 .item()（F=81 时同步风暴会让步速崩坏）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lwt import ilwt2, lwt2

PATH_TO_ORIENT = {"L": "ll", "V": "lh", "H": "hl", "D": "hh"}
CHILD_KEYS = ("L", "V", "H", "D")


@dataclass
class NodeMeta:
    """频率节点坐标：基底/尺度/方向/区域，杜绝形状相同即同频带。"""
    path: str = ""
    level: int = 0
    basis: str = "haar"
    scale: float = 1.0
    orientation: str = "ll"
    region: Tuple[int, int, int, int] = (0, 0, 0, 0)
    parent: int = -1
    utility: float = 0.0


@dataclass
class BatchedWPTPacket:
    """一次节点批处理分解的产物。leaves: {path: (tensor, NodeMeta)}。"""
    leaves: Dict[str, Tuple[torch.Tensor, NodeMeta]] = field(default_factory=dict)
    stats: Dict[str, float] = field(default_factory=dict)
    template: str = "dp-adaptive"
    shape: Tuple[int, ...] = ()
    orig_hw: Tuple[int, int] = (0, 0)


def _utility_batch(coeff: torch.Tensor) -> torch.Tensor:
    """结构感知 utility（结构重要性 + 残差收益），返回 [nodes, M]，全程无同步。"""
    x = coeff.detach().float()
    energy = x.pow(2).mean(dim=(-1, -2))                 # [nodes, M]
    if x.shape[-2] >= 2 and x.shape[-1] >= 2:
        gx = (x[..., 1:, :] - x[..., :-1, :]).abs().mean(dim=(-1, -2))
        gy = (x[..., :, 1:] - x[..., :, :-1]).abs().mean(dim=(-1, -2))
        edge = 0.5 * (gx + gy)
    else:
        edge = energy
    return edge + energy.sqrt()


def batched_wpt_analyze(x: torch.Tensor, levels: int,
                        max_level_nodes: int = 4096) -> Tuple[Dict[str, float], List[str], Tuple[int, int]]:
    """节点批处理分析：同层所有节点堆成 node-batch 一次 lwt2。

    布局 cur=[N_nodes, M_samples, h, w]；父系数算完被覆盖释放，只留 utility
    标量。全部 utility 拼成一个 1-D 张量，**单次 .cpu()** 取回做 Python DP。
    """
    if x.ndim < 2:
        raise ValueError("batched_wpt_analyze 需要至少 [...,H,W]")
    oh, ow = x.shape[-2], x.shape[-1]
    m = x.reshape(-1, *x.shape[-2:]).shape[0]
    cur = x.contiguous().reshape(1, m, oh, ow)           # [1 节点, M 样本, H, W]
    paths: List[str] = [""]
    u_chunks: List[torch.Tensor] = [_utility_batch(cur).mean(dim=-1)]  # [1]
    u_paths: List[str] = [""]
    h, w = oh, ow
    for _ in range(int(levels)):
        if h < 2 or w < 2 or len(paths) * 4 > max_level_nodes:
            break
        children = lwt2(cur)                             # 各 [N, M, h/2, w/2]
        for key, coeff in zip(CHILD_KEYS, children):
            u_chunks.append(_utility_batch(coeff).mean(dim=-1))  # [N]，无同步
            u_paths.extend(p + key for p in paths)
        cur = torch.cat(children, dim=0)                 # [4N, M, h/2, w/2]；父释放
        paths = [p + k for k in CHILD_KEYS for p in paths]
        h, w = children[0].shape[-2], children[0].shape[-1]
    vals = torch.cat(u_chunks).cpu().tolist()            # 全程唯一一次同步
    return dict(zip(u_paths, vals)), paths, (oh, ow)


def dp_best_basis(stats: Dict[str, float], levels: int,
                  max_leaves: int = 16, w_cost: float = 0.35) -> List[str]:
    """结构感知 Best-Basis 动态规划（自底向上，全局最优而非逐节点贪心）。

        V(n) = max( U(n), Σ V(child) − w_cost·overhead )

    叶数超过 max_leaves 时退回有限模板 `low-only`，避免拓扑爆炸（片段级一致）。
    """
    if not stats or levels <= 0:
        return [""]
    by_level: Dict[int, List[str]] = {}
    for p in stats:
        by_level.setdefault(len(p), []).append(p)
    value: Dict[str, float] = {}
    split_child: Dict[str, List[str]] = {}
    for lv in sorted(by_level, reverse=True):
        for p in by_level[lv]:
            u = stats[p]
            kids = [p + k for k in CHILD_KEYS if p + k in stats]
            if lv == levels or not kids:
                value[p], split_child[p] = u, []
            else:
                sv = sum(value[k] for k in kids) - w_cost * len(kids)
                if sv > u:
                    value[p], split_child[p] = sv, kids
                else:
                    value[p], split_child[p] = u, []
    leaves: List[str] = []

    def walk(p: str) -> None:
        if not split_child.get(p):
            leaves.append(p)
        else:
            for c in split_child[p]:
                walk(c)

    walk("")
    if len(leaves) > max_leaves:
        low = ""
        for _ in range(levels):
            if low + "L" in stats:
                low += "L"
            else:
                break
        return [low] if low else [""]
    return sorted(leaves)


def _split_into(cache: Dict[str, torch.Tensor], parent: str) -> None:
    if parent in cache and all(parent + k in cache for k in CHILD_KEYS):
        return
    ll, lh, hl, hh = lwt2(cache[parent])
    for k, c in zip(CHILD_KEYS, (ll, lh, hl, hh)):
        cache[parent + k] = c


def materialize_leaves(x: torch.Tensor, paths: Sequence[str]) -> Dict[str, torch.Tensor]:
    """沿每条叶路径自顶向下取系数；共享前缀只分解一次。"""
    x = x.contiguous().reshape(-1, *x.shape[-2:])
    cache: Dict[str, torch.Tensor] = {"": x}
    out: Dict[str, torch.Tensor] = {}
    for path in sorted(set(paths), key=len):
        if path in cache:
            out[path] = cache[path]
            continue
        for i in range(1, len(path) + 1):
            pfx = path[:i]
            if pfx not in cache:
                _split_into(cache, pfx[:-1])
        out[path] = cache[path]
    return out


def _dim_at(orig: int, lv: int) -> int:
    """第 lv 层节点的高/宽：与 lwt2 的 replicate-pad-then-halve 口径一致（ceil 迭代）。

    奇数尺寸必须在每一层裁回真实大小，否则上一层 ll（如 15）与本层合成结果
    （pad 到 16 后还原的 16）尺寸冲突，ilwt2 会直接报 must match (16) vs (15)。
    """
    d = int(orig)
    for _ in range(int(lv)):
        d = (d + 1) // 2
    return d


def synthesize_leaves(leaves: Dict[str, torch.Tensor],
                      orig_hw: Tuple[int, int]) -> torch.Tensor:
    """叶节点合成为 [M, orig_h, orig_w]；未选频带补零。同层父节点打包一次 ilwt2。"""
    if not leaves:
        raise ValueError("synthesize_leaves 收到空叶集合")
    cur: Dict[str, torch.Tensor] = dict(leaves)
    sample = next(iter(cur.values()))
    batch_shape = sample.shape[:-2]
    max_lv = max(len(p) for p in cur)
    for lv in range(max_lv, 0, -1):
        parents = sorted({p[:-1] for p in cur if len(p) == lv})
        if not parents:
            continue
        # 缺子带补零必须用「本层子节点的真实形状」，不能用首个叶子的形状：
        # DP 可能同时选出浅层叶（shape 4x4）与深层叶（shape 2x2），混用会炸。
        child_shape = None
        for p in parents:
            for k in CHILD_KEYS:
                if p + k in cur:
                    child_shape = tuple(cur[p + k].shape[-2:])
                    break
            if child_shape is not None:
                break
        if child_shape is None:
            child_shape = tuple(sample.shape[-2:])
        for p in parents:
            planes = []
            for k in CHILD_KEYS:
                child = cur.get(p + k)
                if child is None:
                    child = torch.zeros(*batch_shape, *child_shape,
                                        dtype=sample.dtype, device=sample.device)
                planes.append(child.unsqueeze(0))
            merged = ilwt2(*planes,
                           orig_h=_dim_at(orig_hw[0], lv - 1),
                           orig_w=_dim_at(orig_hw[1], lv - 1))[0]
            cur[p] = merged
            for k in CHILD_KEYS:
                cur.pop(p + k, None)
    root = cur.get("")
    if root is None:
        root = torch.zeros(*batch_shape, *orig_hw,
                           dtype=sample.dtype, device=sample.device)
    return root[..., :orig_hw[0], :orig_hw[1]]


def frequency_residual(x: torch.Tensor, levels: int = 1) -> Dict[str, torch.Tensor]:
    """Φ_F = [B_L, B_H, R_LH]，输出与原 x 同 shape，可直接进 loss。

    B_L：仅最低频路径重建；B_H：仅高频带重建；
    R_LH：低×高逐元素交互去掉共模后的结构残差（低秩交叉，不物化 N×N）。
    """
    if x.ndim < 4:
        raise ValueError("frequency_residual 需要 [B,C,F,H,W] 或 [B,C,H,W]")
    shape = tuple(x.shape)
    flat = x.reshape(-1, *shape[-2:])
    oh, ow = shape[-2], shape[-1]
    ll, lh, hl, hh = lwt2(flat)
    b_l = synthesize_leaves({"L": ll}, (oh, ow))
    b_h = synthesize_leaves({"V": lh, "H": hl, "D": hh}, (oh, ow))
    cross = b_l * b_h
    common = cross.mean(dim=(-1, -2), keepdim=True)
    return dict(B_L=b_l.reshape(shape), B_H=b_h.reshape(shape),
                R_LH=(cross - common).reshape(shape))


class NodeBatchedWPT(nn.Module):
    """可回滚的节点批处理 WPT 门面；默认开，关闭走旧递归 wpt2_forward。"""

    def __init__(self, cfg):
        super().__init__()
        self.on = bool(getattr(cfg, "wpt_on", True)) and \
                  bool(getattr(cfg, "node_batched_wpt", True))
        self.levels = int(getattr(cfg, "wpt_levels", 2))
        self.max_leaves = int(getattr(cfg, "wpt_max_leaves", 16))
        self.last_topology: List[str] = []

    def forward(self, x: torch.Tensor, use_dp: bool = True) -> BatchedWPTPacket:
        stats, _all, orig_hw = batched_wpt_analyze(x, self.levels)
        paths = dp_best_basis(stats, self.levels, self.max_leaves) if use_dp \
            else ["L" * self.levels]
        self.last_topology = list(paths)
        leaves = materialize_leaves(x, paths)
        metas = {}
        for p, coeff in leaves.items():
            lv = len(p)
            metas[p] = (coeff, NodeMeta(
                path=p, level=lv, basis="haar", scale=2.0 ** (-lv),
                orientation=(PATH_TO_ORIENT.get(p[-1:], "ll") if p else "ll"),
                region=(0, 0, coeff.shape[-2], coeff.shape[-1]),
                parent=0 if lv == 0 else lv - 1,
                utility=stats.get(p, 0.0),
            ))
        return BatchedWPTPacket(leaves=metas, stats=stats,
                                template="dp-adaptive" if use_dp else "low-only",
                                shape=tuple(x.shape), orig_hw=orig_hw)

    def synthesize(self, packet: BatchedWPTPacket) -> torch.Tensor:
        """返回 [M, orig_h, orig_w]，由调用方 reshape 回 [B,C,F,H,W]。"""
        leaves = {k: v[0] for k, v in packet.leaves.items()}
        return synthesize_leaves(leaves, packet.orig_hw)
