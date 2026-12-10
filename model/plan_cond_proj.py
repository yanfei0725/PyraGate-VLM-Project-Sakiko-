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

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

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
        # 出口整体门：2026-12-04 由 zeros(1) 改为 1e-2（对齐 sds_hwm_bridge.gate）。
        # 旧值 tanh(0)=0 → 起步恒等，但实测 step91 才涨到 ~3e-6，90 步几乎没开，
        # 到 3000 步也约 1e-4，该分支等于白挂（nasr/sds_hwm 当时都修了初值，
        # 唯独这里漏修）。1e-2 让分支从首步就有可测梯度。
        # 注意：out_s/out_r 是默认随机初始化的 nn.Linear，故 delta 首步即有
        # 约 1e-2 量级非零输出 —— 起步不再严格恒等。该改动按 fresh 从零起跑
        # 设计（用户 2026-12-04 确认）；旧 ckpt 续训不在本次适用范围。
        self.gate_s = nn.Parameter(torch.tensor(1e-2))
        self.gate_r = nn.Parameter(torch.tensor(1e-2))
        # G9：out_s/out_r 共享同一 h，合并为一次投影；参数名/key 不变。
        # G9_PLAN_SPLIT_HEADS=1 回滚到两次独立 Linear。
        self._fuse_heads = (
            str(os.environ.get("G9_PLAN_SPLIT_HEADS", "0")).strip().lower()
            in ("0", "false", "no", "off"))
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
        if self._fuse_heads:
            # 单次 GEMM：cat([W_s;W_r]) 与 cat([b_s,b_r]) 后切分，严格等价。
            w = torch.cat([self.out_s.weight, self.out_r.weight], dim=0)
            b = torch.cat([self.out_s.bias, self.out_r.bias], dim=0)
            d = F.linear(h, w, b)
            ds = d[..., :self.out_s.out_features]
            dr = d[..., self.out_s.out_features:]
            delta_s, delta_r = ds * gs, dr * gr
        else:
            delta_s = self.out_s(h) * gs
            delta_r = self.out_r(h) * gr
        diag.update(gate_s=float(gs.detach()), gate_r=float(gr.detach()),
                    has_parameters=True)
        self._last = diag
        return PlanProjectionOutput(delta_s=delta_s, delta_r=delta_r, diagnostics=diag)

    def diagnostics(self) -> Dict[str, Any]:
        return dict(self._last)


# ---------------------------------------------------------------------------
# R2-G7 / OP_088：共享 trunk + 分链出口的显式 opt-in 变体
# ---------------------------------------------------------------------------
class SplitHeadPlanConditionProjection(PlanConditionProjection):
    """``h=P_shared(z), ΔS=P_S(h), ΔR=P_R(h)`` 的显式分链出口版本（默认不实例化）。

    为什么要分链：S 链（out_s=1536）与 R 链（out_r=2304）的通道空间不同，
    出口**不合并、不共享参数、不做 cat-GEMM 融合**；只有上游 trunk 是共享的。
    这里把基类 ``G9_PLAN_SPLIT_HEADS`` 的执行层融合强制关掉，并把 ``h`` 暴露
    为 ``last_h`` 便于审计。相对 R2BASE 默认路径零改动：老代码不引用本类，
    state_dict key / 构造签名 / forward 签名全部继承基类。
    回滚：不使用本类即可（或继续用 ``PlanConditionProjection``）。
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._fuse_heads = False
        self.last_h: Optional[torch.Tensor] = None

    def forward(self, plan: Any) -> PlanProjectionOutput:
        feat, diag = self._pool(plan)
        _w = self.trunk[0].weight
        h = self.trunk(feat.to(device=_w.device, dtype=_w.dtype))
        gs, gr = torch.tanh(self.gate_s), torch.tanh(self.gate_r)
        delta_s = self.out_s(h) * gs
        delta_r = self.out_r(h) * gr
        diag.update(gate_s=float(gs.detach()), gate_r=float(gr.detach()),
                    has_parameters=True)
        self._last = diag
        self.last_h = h.detach()
        return PlanProjectionOutput(delta_s=delta_s, delta_r=delta_r, diagnostics=diag)

    @property
    def head_spaces(self) -> Dict[str, int]:
        """S/R 出口维度不同 —— 合并出口在数学上不成立，仅此一处显式记录。"""
        return {"S": self.out_s.out_features, "R": self.out_r.out_features}
