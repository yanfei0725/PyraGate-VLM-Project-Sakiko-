"""Persistent World State Graph：持续世界状态。

方案 20s §四：不仅记录"谁和谁有关系"，而是持续维护每个实体在时间上的
状态，并且把三种状态分开：
  * Observed  ：模型当前观察到的内容；
  * Predicted ：模型预测未来会发生的变化；
  * Target    ：根据 AST / 用户条件需要实现的状态。

三者混在一起会导致"暂时看不见就把身份丢了"的主体漂移。这里用独立快照
保存，并提供一致性度量供 USCC 编译控制预算。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_DIM = 16


@dataclass
class EntityState:
    eid: str
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    visible: float = 1.0
    confidence: float = 1.0
    attrs: Dict[str, object] = field(default_factory=dict)

    def features(self, dim: int = STATE_DIM) -> List[float]:
        v = list(self.pos) + list(self.rot) + list(self.vel) + [
            float(self.visible), float(self.confidence),
            float(self.attrs.get("held", 0.0)),
            float(self.attrs.get("graspable", 1.0)),
        ]
        if len(v) < dim:
            v += [0.0] * (dim - len(v))
        return v[:dim]

    def moved(self, dp=(0, 0, 0), dv=(0, 0, 0), **kw) -> "EntityState":
        return replace(
            self,
            pos=tuple(float(a) + float(b) for a, b in zip(self.pos, dp)),
            vel=tuple(float(a) + float(b) for a, b in zip(self.vel, dv)),
            attrs={**self.attrs, **kw.pop("attrs", {})},
            **kw,
        )


@dataclass
class WorldSnapshot:
    entities: Dict[str, EntityState] = field(default_factory=dict)
    relations: set = field(default_factory=set)   # (a, b, rel)

    def get(self, eid: str) -> Optional[EntityState]:
        return self.entities.get(eid)

    def to_features(self, dim: int = STATE_DIM) -> torch.Tensor:
        if not self.entities:
            return torch.zeros(0, dim)
        return torch.tensor([e.features(dim) for e in self.entities.values()],
                            dtype=torch.float32)


class PersistentWorldStateGraph:
    def __init__(self):
        self.observed = WorldSnapshot()
        self.predicted = WorldSnapshot()
        self.target = WorldSnapshot()

    # ---- 写入 ----
    def observe(self, eid: str, **kw) -> EntityState:
        cur = self.observed.entities.get(eid, EntityState(eid=eid))
        ent = replace(cur, **kw) if kw else cur
        self.observed.entities[eid] = ent
        return ent

    def predict(self, eid: str, **kw) -> EntityState:
        cur = self.predicted.entities.get(eid) or self.observed.entities.get(eid) \
            or EntityState(eid=eid)
        ent = replace(cur, **kw) if kw else cur
        self.predicted.entities[eid] = ent
        return ent

    def set_target(self, eid: str, **kw) -> EntityState:
        cur = self.target.entities.get(eid) or self.observed.entities.get(eid) \
            or EntityState(eid=eid)
        ent = replace(cur, **kw) if kw else cur
        self.target.entities[eid] = ent
        return ent

    def add_relation(self, a: str, b: str, rel: str,
                     snapshot: str = "observed") -> None:
        getattr(self, snapshot).relations.add((str(a), str(b), str(rel)))

    def has_relation(self, a: str, b: str, rel: str,
                     snapshot: str = "observed") -> bool:
        snap = getattr(self, snapshot)
        return (str(a), str(b), str(rel)) in snap.relations or \
               (str(b), str(a), str(rel)) in snap.relations

    def get(self, eid: str) -> Optional[EntityState]:
        return self.observed.entities.get(eid)

    # ---- 一致性 ----
    def identity_consistency(self) -> float:
        """observed 与 predicted/target 的身份集合重合度。"""
        o = set(self.observed.entities)
        p = set(self.predicted.entities)
        t = set(self.target.entities)
        if not o:
            return 1.0
        score = 1.0
        if p:
            score *= len(o & p) / max(1, len(o | p))
        if t:
            score *= len(o & t) / max(1, len(o | t))
        return float(score)

    def position_consistency(self) -> float:
        """同名实体 observed vs predicted 的位置一致性（1=完全一致）。"""
        diffs = []
        for eid, a in self.observed.entities.items():
            b = self.predicted.entities.get(eid)
            if b is None:
                continue
            d = sum((float(x) - float(y)) ** 2 for x, y in zip(a.pos, b.pos)) ** 0.5
            diffs.append(d)
        if not diffs:
            return 1.0
        return float(max(0.0, 1.0 - sum(diffs) / len(diffs)))

    def consistency(self) -> dict:
        return {
            "identity": self.identity_consistency(),
            "position": self.position_consistency(),
            "n_observed": len(self.observed.entities),
            "n_predicted": len(self.predicted.entities),
            "n_target": len(self.target.entities),
        }

    # ---- 构造 ----
    @classmethod
    def from_scene_ast(cls, ast) -> "PersistentWorldStateGraph":
        w = cls()
        for n in ast.entities:
            box = n.attrs.get("region")
            pos = (0.5, 0.5, 0.0)
            if box and len(box) == 4:
                x1, y1, x2, y2 = [float(x) for x in box]
                pos = ((x1 + x2) / 2, (y1 + y2) / 2, 0.0)
            w.observe(n.nid, pos=pos, confidence=float(n.confidence),
                      attrs={"name": n.name, **n.attrs})
            w.predict(n.nid, pos=pos, confidence=float(n.confidence))
            w.set_target(n.nid, pos=pos)
        for a, b, rel in ast.edges:
            w.add_relation(a, b, rel)
        return w

    def to_features(self, which: str = "observed",
                    dim: int = STATE_DIM) -> torch.Tensor:
        return getattr(self, which).to_features(dim)

    def entity_ids(self) -> List[str]:
        return list(self.observed.entities.keys())


class WorldStateUpdater(nn.Module):
    """用类型化信息包更新世界状态（学习式，零初始化增量）。"""

    def __init__(self, state_dim: int = STATE_DIM, packet_rank: int = 256,
                 hidden: int = 128):
        super().__init__()
        self.state_dim = int(state_dim)
        self.entity_proj = nn.Linear(self.state_dim, hidden)
        self.packet_proj = nn.Linear(int(packet_rank), hidden)
        self.net = nn.Sequential(nn.SiLU(), nn.Linear(hidden, self.state_dim))
        self.affect = nn.Linear(hidden, 1)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, entity_feat: torch.Tensor,
                packets: Iterable) -> tuple[torch.Tensor, torch.Tensor]:
        """entity_feat [E,F]；packets 为 TypedPacket 列表。返回 (delta [E,F], affected [E])。"""
        packets = list(packets)
        if entity_feat.numel() == 0 or not packets:
            return (torch.zeros_like(entity_feat),
                    torch.zeros(entity_feat.shape[0], device=entity_feat.device))
        # 世界特征由 to_features 固定产 fp32，而主干在 bf16 下构建、投影权重 bf16；
        # 入口统一 cast 到投影权重 dtype，避免 Linear 输入/权重 dtype 错配。
        wdt = self.entity_proj.weight.dtype
        entity_feat = entity_feat.to(wdt)
        content = torch.cat([p.content for p in packets], dim=1)  # [1,T,rank]
        content = content.mean(dim=0).to(wdt)                     # [T,rank]
        e = self.entity_proj(entity_feat)                        # [E,H]
        k = self.packet_proj(content)                            # [T,H]
        scores = torch.matmul(e, k.transpose(0, 1)) / (e.shape[-1] ** 0.5)
        attn = scores.softmax(dim=-1)
        ctx = torch.matmul(attn, k)                              # [E,H]
        delta = self.net(e + ctx)
        affected = torch.sigmoid(self.affect(e + ctx)).squeeze(-1)
        return delta, affected
