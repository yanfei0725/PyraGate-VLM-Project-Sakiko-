"""结构化因果转移 + 因果影响场（CIF）。

方案 20s §五/§八：
  * ``CausalEventGraph``：实体/动作/状态变化为节点，作用关系与先后依赖为边；
  * ``StructuredCausalTransition``：动作不仅影响执行对象，也影响被作用对象
    及相关空间关系；输出状态增量与"受影响实体"概率；
  * ``CausalInfluenceField``：把因果影响映射到 (T,H,W) 区域，供 MRSE /
    RasterTile-X 决定重算范围；同时保留一条低成本全局检查路径，避免
    运动/阴影/反射等远程依赖被局部更新漏掉。

注意：视频观察本身不能证明真实因果，这里输出的是"因果假设/影响范围"，
不是物理真值；反事实必须通过配对干预评估。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CausalEvent:
    eid: str
    action: str
    actor: Optional[str] = None
    objects: List[str] = field(default_factory=list)
    t: float = 0.0
    effects: Dict[str, str] = field(default_factory=dict)


class CausalEventGraph:
    def __init__(self):
        self.events: List[CausalEvent] = []
        self.deps: List[Tuple[str, str, str]] = []   # (cause, effect, relation)

    def add(self, event: CausalEvent) -> None:
        self.events.append(event)
        for obj in event.objects:
            self.deps.append((event.eid, obj, "affects"))
        if event.actor:
            self.deps.append((event.actor, event.eid, "executes"))

    def sorted_events(self) -> List[CausalEvent]:
        return sorted(self.events, key=lambda e: e.t)

    @classmethod
    def from_scene_ast(cls, ast) -> "CausalEventGraph":
        g = cls()
        for i, a in enumerate(ast.actions):
            refs = list(a.refs)
            g.add(CausalEvent(
                eid=a.nid, action=a.name,
                actor=refs[0] if refs else None,
                objects=refs[1:] if len(refs) > 1 else [],
                t=float(a.attrs.get("t", a.attrs.get("time", i))),
            ))
        return g

    def impact_entities(self) -> List[str]:
        out = []
        for e in self.events:
            out.extend(e.objects)
        return list(dict.fromkeys(out))


class StructuredCausalTransition(nn.Module):
    def __init__(self, state_dim: int = 16, n_actions: int = 32,
                 hidden: int = 128):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_emb = nn.Embedding(int(n_actions), int(hidden))
        self.state_proj = nn.Linear(self.state_dim, int(hidden))
        self.net = nn.Sequential(nn.SiLU(), nn.Linear(int(hidden), self.state_dim))
        self.affect = nn.Linear(int(hidden), 1)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, state: torch.Tensor, action_ids: torch.Tensor
                ) -> Dict[str, torch.Tensor]:
        """state [E,F]；action_ids [A] -> delta [E,F], affected [E], gate [A]。"""
        E = state.shape[0]
        if E == 0 or action_ids.numel() == 0:
            return {"delta": torch.zeros_like(state),
                    "affected": torch.zeros(E, device=state.device),
                    "gate": torch.zeros(0, device=state.device)}
        # 状态特征上游固定产 fp32，主干投影权重 bf16；入口对齐到投影权重 dtype。
        wdt = self.state_proj.weight.dtype
        state = state.to(wdt)
        e = self.state_proj(state)                       # [E,H]
        a = self.action_emb(action_ids.long())           # [A,H]
        scores = torch.matmul(a, e.transpose(0, 1)) / (e.shape[-1] ** 0.5)
        attn = scores.softmax(dim=-1)                    # [A,E]
        ctx = torch.matmul(attn, e)                      # [A,H]
        # 每个动作对每个实体给一个增量，再按动作取平均（可解释、无爆炸）。
        pair = e.unsqueeze(0) + ctx.unsqueeze(1)         # [A,E,H]
        delta = self.net(pair).mean(dim=0)               # [E,F]
        affected = torch.sigmoid(self.affect(e + ctx.mean(dim=0))).squeeze(-1)
        gate = attn.amax(dim=-1)                         # [A]
        return {"delta": delta, "affected": affected, "gate": gate}


class CausalInfluenceField(nn.Module):
    def __init__(self, sigma: float = 0.18, global_floor: float = 0.05):
        super().__init__()
        self.sigma = float(sigma)
        self.global_floor = float(global_floor)

    def forward(self, positions: torch.Tensor, affected: torch.Tensor,
                regions: Optional[Sequence[Sequence[float]]] = None,
                grid: Tuple[int, int, int] = (4, 7, 12),
                device=None) -> torch.Tensor:
        """positions [E,3] 归一化 (x,y,t)；affected [E]；regions [[t,x1,y1,x2,y2],...]。

        返回 [1,1,T,H,W] 的影响场，值域 [0,1]；global_floor 保证任何区域
        都保留一条低成本全局检查通路。
        """
        T, H, W = int(grid[0]), int(grid[1]), int(grid[2])
        device = device or (positions.device if positions.numel() else torch.device("cpu"))
        mask = torch.full((T, H, W), self.global_floor, device=device)
        if positions.numel() and affected.numel():
            tt = torch.linspace(0, 1, T, device=device).view(T, 1, 1)
            hh = torch.linspace(0, 1, H, device=device).view(1, H, 1)
            ww = torch.linspace(0, 1, W, device=device).view(1, 1, W)
            for i in range(positions.shape[0]):
                x, y, t = [float(v) for v in positions[i][:3]]
                d2 = (ww - x) ** 2 + (hh - y) ** 2 + (tt - t) ** 2
                mask = mask + float(affected[i]) * torch.exp(
                    -d2 / (2 * self.sigma ** 2))
        for r in regions or []:
            if len(r) == 4:
                t0, t1, x1, y1 = 0.0, 1.0, r[0], r[1]
                x2, y2 = r[2], r[3]
            else:
                t0, x1, y1, x2, y2 = [float(v) for v in r[:5]]
                t1 = float(r[5]) if len(r) > 5 else 1.0
            tb = (tt >= t0) & (tt <= t1)
            hb = (hh >= y1) & (hh <= y2)
            wb = (ww >= x1) & (ww <= x2)
            box = (tb & hb & wb).float()
            mask = torch.maximum(mask, box * 0.8)
        return mask.clamp(0.0, 1.0).view(1, 1, T, H, W)

    @staticmethod
    def to_tile_mask(mask: torch.Tensor, tile_hw: Tuple[int, int] = (4, 4)
                     ) -> torch.Tensor:
        """[1,1,T,H,W] -> [1,1,T,Th,Tw] 的 tile 级掩码（平均池化后二值化）。"""
        T, H, W = mask.shape[-3:]
        th, tw = tile_hw
        m = F.adaptive_avg_pool3d(mask, (T, max(1, H // th), max(1, W // tw)))
        return (m > 0.25).float()
