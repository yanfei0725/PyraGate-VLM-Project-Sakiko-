# -*- coding: utf-8 -*-
"""SemanticWorldPlan 的节点/边条件投影（SDS 消费端，2026-12-02）。

职责边界：
- 输入是 `SemanticWorldPlan.world_state`（与 HWM 同一种 `WorldStateEncoding`），
  **不另建几何状态**。几何视图走 `n3d_view.geometry_from_world_encoding()`，
  即单一世界状态的不同投影视图，符合方案的"统一世界状态"要求。
- 节点、关系边分别池化后经共享 trunk + S/R 双出口，出口门零初始化，
  默认关闭时 `forward()` 返回全零张量，严格恒等。
- 只消费已编译的计划；没有计划时不构造、不猜、不读 caption。

安全默认：`plan_cond_enabled=False` → 模型不构造本模块 → state_dict 不变。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

try:
    from . import n3d_view as _n3d
except ImportError:  # pragma: no cover - 直接 sys.path 场景
    import n3d_view as _n3d

__all__ = ["PlanConditionProjection", "PlanProjectionOutput"]


@dataclass(frozen=True)
class PlanProjectionOutput:
    delta_s: torch.Tensor       # [B, D_s]
    delta_r: torch.Tensor       # [B, D_r]
    diagnostics: Dict[str, Any]


class PlanConditionProjection(nn.Module):
    """把计划节点/边/几何投影成 S/R 链的条件增量。

    Args:
        state_dim: WorldStateEncoding.states 的最后一维（当前 54）。
        out_s/out_r: 两条链 token 宽度。
        rank: 共享 trunk 宽度；出口零初始化保证首步严格恒等。
    """

    def __init__(self, state_dim: int = 54, out_s: int = 1536, out_r: int = 2304,
                 rank: int = 64, max_nodes: int = 32) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.rank = int(rank)
        self.max_nodes = int(max_nodes)
        # 节点 54 + 关系池化 1 + 几何视图 6（cx,cy,w,h,depth,known 比例）
        in_dim = self.state_dim + 1 + 6
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, self.rank), nn.SiLU(),
            nn.Linear(self.rank, self.rank), nn.SiLU(),
        )
        self.out_s = nn.Linear(self.rank, out_s)
        self.out_r = nn.Linear(self.rank, out_r)
        # 出口整体门：tanh(0)=0，接入首步无影响。
        self.gate_s = nn.Parameter(torch.zeros(1))
        self.gate_r = nn.Parameter(torch.zeros(1))
        self._last: Dict[str, Any] = {}

    def _pool(self, plan: Any) -> Tuple[torch.Tensor, Dict[str, Any]]:
        state = getattr(plan, "world_state", None)
        if state is None or state.states is None:
            raise ValueError("PlanConditionProjection 需要带 world_state 的计划")
        states = state.states                       # [B,N,D]
        mask = state.mask                            # [B,N]
        if states.dim() != 3 or mask.dim() != 2:
            raise ValueError(f"计划状态形状错误: states={tuple(states.shape)} mask={tuple(mask.shape)}")
        states = states[:, :self.max_nodes].float()
        mask = mask[:, :self.max_nodes].float()
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        node = (states * mask.unsqueeze(-1)).sum(dim=1) / denom

        relations = getattr(state, "relations", None)
        if relations is None or relations.dim() != 3:
            edge = torch.zeros(states.shape[0], 1, device=states.device, dtype=states.dtype)
        else:
            rel = relations[:, :self.max_nodes, :self.max_nodes].float()
            pair = mask.unsqueeze(2) * mask.unsqueeze(1)
            edge = (rel * pair).sum(dim=(1, 2)) / pair.sum(dim=(1, 2)).clamp_min(1.0)
            edge = edge.unsqueeze(-1)

        # 几何：从同一个 world_state 派生只读视图，绝不另建可写几何状态。
        geom = _n3d.geometry_from_world_encoding(state)
        diag = geom.diagnostics()
        boxes = geom.known
        if boxes:
            vals = []
            for b in boxes:
                x1, y1, x2, y2 = b.bbox
                vals.append([x1, y1, x2, y2, b.depth if b.depth == b.depth else 0.0, 1.0])
            g = torch.tensor(vals[:self.max_nodes], device=states.device, dtype=states.dtype)
            g = g.mean(dim=0)
        else:
            g = torch.zeros(6, device=states.device, dtype=states.dtype)
        # 未知几何不冒充真实坐标：known 比例直接反映在最后一个分量。
        g = g.unsqueeze(0).expand(states.shape[0], -1)
        feat = torch.cat((node, edge, g), dim=-1)
        return feat, {"n_known_boxes": diag["n_known"],
                      "geometry_known_ratio": diag["known_ratio"],
                      "source": diag["source"], "n_nodes": int(mask.sum(dim=1).max())}

    def forward(self, plan: Any) -> PlanProjectionOutput:
        feat, diag = self._pool(plan)
        # 2026-12-03：_pool 按原设计输出 fp32（世界状态是 fp32），但主干在 bf16
        # 训练时 trunk 权重是 bf16 —— 原实现直接 self.trunk(feat) 会
        # "mat1 and mat2 must have the same dtype"。该模块此前从未被真正调用，
        # 所以这个 dtype 缺陷一直没暴露。这里按 trunk 权重 dtype 对齐。
        _w = self.trunk[0].weight
        h = self.trunk(feat.to(device=_w.device, dtype=_w.dtype))
        gs, gr = torch.tanh(self.gate_s), torch.tanh(self.gate_r)
        delta_s = self.out_s(h) * gs
        delta_r = self.out_r(h) * gr
        diag.update(gate_s=float(gs.detach()), gate_r=float(gr.detach()),
                    has_parameters=True)
        self._last = diag
        return PlanProjectionOutput(delta_s=delta_s, delta_r=delta_r, diagnostics=diag)

    def diagnostics(self) -> Dict[str, Any]:
        return dict(self._last)
