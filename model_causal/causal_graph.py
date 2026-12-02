"""HELIOS-X Causal Scene Graph + Execution Dependency Graph.

来源：架构总设计 docx §2（Causal Scene Graph）与 §4.2（ExecutionNode 接口）。
独立分支：纯 Python 标准库，不 import torch，不进主干 forward，不改 ckpt/冻结基线。

设计边界（严格遵守 docx）：
- CausalEdge 是显式因果语义边，区别于普通空间/相邻关系边。
- PRECEDES 只表示时间先后，不自动等同于因果。
- Execution Dependency Graph 是 AST -> Causal Scene Graph -> EDG -> Scheduler -> FTOE
  链条中的第三层；本模块只产出图与拓扑序，不直接控制 GPU Kernel。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import hashlib
import json

# ---------------------------------------------------------------------------
# docx §2.1：11 种因果边类型
# ---------------------------------------------------------------------------
CAUSES = "CAUSES"
ENABLES = "ENABLES"
PREVENTS = "PREVENTS"
DEPENDS_ON = "DEPENDS_ON"
PRECEDES = "PRECEDES"
CONTACTS = "CONTACTS"
OCCLUDES = "OCCLUDES"
ATTACHED_TO = "ATTACHED_TO"
SHARES_MOTION = "SHARES_MOTION"
CONTRADICTS = "CONTRADICTS"
INTERACTS = "INTERACTS"  # 与现有 ast_compiler_adapter 的 interacts 对齐

CAUSAL_RELATIONS: Tuple[str, ...] = (
    CAUSES, ENABLES, PREVENTS, DEPENDS_ON, PRECEDES, CONTACTS,
    OCCLUDES, ATTACHED_TO, SHARES_MOTION, CONTRADICTS, INTERACTS,
)

# 真正"会改变下游物理状态"的边；PRECEDES/CONTRADICTS 不计入直接影响
_DIRECT_CAUSAL = frozenset({CAUSES, ENABLES, PREVENTS, CONTACTS, SHARES_MOTION})

_RELATION_DOC = {
    CAUSES: "直接因果：人推动箱子，箱子开始移动",
    ENABLES: "使能：门打开，使人物能够通过",
    PREVENTS: "阻止：墙阻止物体继续移动",
    DEPENDS_ON: "状态依赖：手的位置依赖手臂姿态",
    PRECEDES: "时间先后：人先抬手，再挥手（不等于因果）",
    CONTACTS: "接触：手接触杯子",
    OCCLUDES: "遮挡：人物遮挡背景",
    ATTACHED_TO: "结构约束：车轮连接车身",
    SHARES_MOTION: "共同运动：人物与衣物部分区域",
    CONTRADICTS: "约束冲突：人物仍握着杯子，但杯子已在桌上",
    INTERACTS: "一般交互（兼容现有 SceneGraph 的 interacts）",
}


def stable_causal_id(tier: str, name: str, role: str = "object") -> str:
    """与 ast_compiler_adapter.stable_node_id 同规则的稳定 ID（无 torch 依赖）。"""
    raw = f"{tier}|{name.strip().lower()}|{role}".encode("utf-8")
    return f"{tier}:{hashlib.sha1(raw).hexdigest()[:10]}"


@dataclass
class CausalNode:
    """Causal Scene Graph 节点：在现有 GraphNode 契约上增加因果调度所需字段。"""
    node_id: str
    name: str
    tier: str = "actor"                  # scene/actor/part/pixel（对齐现有 _TIER_NAMES）
    role: str = "object"                 # scene/object/relation/action/event/region
    region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    time_range: Tuple[float, float] = (0.0, 1.0)
    confidence: float = 1.0
    semantic_importance: float = 0.5     # docx §3.1 的 M_i：Prompt 核心语义重要性
    uncertainty: float = 0.1             # docx §3.1 的 U_i
    object_state: str = ""               # 用于缓存失效的状态指纹（如 "contact/hold"）

    def validate(self) -> List[str]:
        errs: List[str] = []
        x1, y1, x2, y2 = self.region
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            errs.append(f"node {self.node_id}: 非法 region {self.region}")
        lo, hi = self.time_range
        if not (0.0 <= lo <= hi <= 1.0):
            errs.append(f"node {self.node_id}: 非法 time_range {self.time_range}")
        for k in ("confidence", "semantic_importance", "uncertainty"):
            v = getattr(self, k)
            if not (0.0 <= v <= 1.0):
                errs.append(f"node {self.node_id}: {k}={v} 越界")
        return errs


@dataclass
class CausalEdge:
    """docx §2.1 的统一因果边结构。"""
    src_id: str
    dst_id: str
    relation_type: str
    temporal_order: int = 0             # >0 表示 dst 发生在 src 之后
    confidence: float = 1.0
    strength: float = 1.0               # 因果影响强度
    spatial_scope: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    affected_frames: Tuple[int, int] = (0, 0)
    dependency_type: str = "physical"   # physical / semantic / camera / event

    def validate(self) -> List[str]:
        errs: List[str] = []
        if self.relation_type not in CAUSAL_RELATIONS:
            errs.append(f"edge {self.src_id}->{self.dst_id}: 未知关系 {self.relation_type}")
        if not (0.0 <= self.confidence <= 1.0):
            errs.append(f"edge {self.src_id}->{self.dst_id}: confidence 越界")
        if self.strength < 0.0:
            errs.append(f"edge {self.src_id}->{self.dst_id}: strength<0")
        return errs

    def is_direct_causal(self) -> bool:
        return self.relation_type in _DIRECT_CAUSAL


@dataclass
class CausalSceneGraph:
    """Causal Scene Graph：节点 + 显式因果边，纯 CPU，可序列化。"""
    nodes: List[CausalNode] = field(default_factory=list)
    edges: List[CausalEdge] = field(default_factory=list)
    prompt: str = ""

    def node_index(self) -> Dict[str, int]:
        return {n.node_id: i for i, n in enumerate(self.nodes)}

    def has_node(self, node_id: str) -> bool:
        return node_id in self.node_index()

    def get(self, node_id: str) -> Optional[CausalNode]:
        i = self.node_index().get(node_id)
        return self.nodes[i] if i is not None else None

    def validate(self) -> List[str]:
        errs: List[str] = []
        idx = self.node_index()
        for n in self.nodes:
            errs.extend(n.validate())
        for e in self.edges:
            errs.extend(e.validate())
            if e.src_id not in idx:
                errs.append(f"edge 悬空 src={e.src_id}")
            if e.dst_id not in idx:
                errs.append(f"edge 悬空 dst={e.dst_id}")
        # docx §2.1：CONTRADICTS 必须成对出现，且不得与 CONTACTS 同时指向同一对节点
        pairs = {(e.src_id, e.dst_id) for e in self.edges}
        for e in self.edges:
            if e.relation_type == CONTRADICTS:
                if (e.dst_id, e.src_id) not in pairs:
                    errs.append(f"CONTRADICTS 缺少反向约束：{e.src_id}->{e.dst_id}")
        return errs

    # ---- 因果传播（docx §3.2）------------------------------------------
    def successors(self, node_id: str) -> List[CausalEdge]:
        return [e for e in self.edges if e.src_id == node_id]

    def predecessors(self, node_id: str) -> List[CausalEdge]:
        return [e for e in self.edges if e.dst_id == node_id]

    def downstream(self, node_id: str, max_depth: int = 8,
                   direct_only: bool = False) -> List[Tuple[str, int, str]]:
        """BFS 求因果后继闭包，返回 (node_id, depth, relation_type)。
        direct_only=True 时只沿"会改变物理状态"的边传播（排除 PRECEDES/CONTRADICTS）。
        """
        seen: Set[str] = {node_id}
        out: List[Tuple[str, int, str]] = []
        frontier = [node_id]
        for depth in range(1, max(1, max_depth) + 1):
            nxt: List[str] = []
            for cur in frontier:
                for e in self.successors(cur):
                    if direct_only and not e.is_direct_causal():
                        continue
                    if e.dst_id in seen:
                        continue
                    seen.add(e.dst_id)
                    out.append((e.dst_id, depth, e.relation_type))
                    nxt.append(e.dst_id)
            if not nxt:
                break
            frontier = nxt
        return out

    def affected_by_change(self, node_id: str, max_depth: int = 8) -> Dict[str, Any]:
        """docx §3.2：某节点变化后，标记需要重算的对象/事件/Tile 与失效边。"""
        ds = self.downstream(node_id, max_depth=max_depth, direct_only=False)
        direct = self.downstream(node_id, max_depth=max_depth, direct_only=True)
        return {
            "changed_node": node_id,
            "downstream_all": [x[0] for x in ds],
            "downstream_physical": [x[0] for x in direct],
            "affected_edges": [{"src": e.src_id, "dst": e.dst_id,
                                "relation": e.relation_type}
                               for e in self.edges if e.src_id == node_id],
            "affected_frames": self._union_frames(node_id, ds),
            "requires_recompute": [x[0] for x in direct] or [x[0] for x in ds],
        }

    def _union_frames(self, node_id: str,
                      ds: Sequence[Tuple[str, int, str]]) -> List[int]:
        frames: Set[int] = set()
        for e in self.edges:
            if e.src_id == node_id or e.dst_id == node_id:
                a, b = e.affected_frames
                frames.update(range(int(a), int(b) + 1))
        for nid, _, _ in ds:
            n = self.get(nid)
            if n is None:
                continue
            a, b = n.time_range
            frames.update(range(int(a * 100), int(b * 100) + 1))
        return sorted(frames)

    def contradictions(self) -> List[Tuple[str, str]]:
        return [(e.src_id, e.dst_id) for e in self.edges
                if e.relation_type == CONTRADICTS]

    # ---- 兼容现有 AST 编译器 ---------------------------------------------
    @classmethod
    def from_ast_scene_graph(cls, sg: Any, prompt: str = "") -> "CausalSceneGraph":
        """从现有 ast_compiler_adapter.SceneGraph 导入（duck-typed，无 torch 依赖）。
        现有边只有 contains/left_of/... 等空间/时序关系，不自动升级为因果边：
        除 follows -> PRECEDES 外，其余映射为 INTERACTS，并保留 confidence。
        """
        out = cls(prompt=prompt)
        for n in getattr(sg, "nodes", []):
            out.nodes.append(CausalNode(
                node_id=n.node_id, name=n.name, tier=n.tier, role=n.role,
                region=tuple(n.region), time_range=tuple(n.time_range),
                confidence=float(n.confidence),
            ))
        for e in getattr(sg, "edges", []):
            rel = "PRECEDES" if e.relation == "follows" else "INTERACTS"
            out.edges.append(CausalEdge(
                src_id=e.src_id, dst_id=e.dst_id, relation_type=rel,
                confidence=float(e.confidence),
            ))
        return out

    def to_json(self) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "nodes": [vars(n) for n in self.nodes],
            "edges": [vars(e) for e in self.edges],
        }

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "CausalSceneGraph":
        return cls(
            prompt=d.get("prompt", ""),
            nodes=[CausalNode(**n) for n in d.get("nodes", [])],
            edges=[CausalEdge(**e) for e in d.get("edges", [])],
        )


# ---------------------------------------------------------------------------
# docx §4.2 ExecutionNode / Execution Dependency Graph
# ---------------------------------------------------------------------------
@dataclass
class ExecutionNode:
    """docx §4.2 的统一接口：因果图 -> 调度器的唯一交接结构。"""
    node_id: str
    object_id: str = ""
    event_id: str = ""
    spatial_region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    temporal_range: Tuple[float, float] = (0.0, 1.0)
    causal_importance: float = 0.0
    semantic_importance: float = 0.0
    uncertainty: float = 0.0
    parent_dependencies: List[str] = field(default_factory=list)
    downstream_dependencies: List[str] = field(default_factory=list)
    sigma_range: Tuple[float, float] = (0.0, 1.0)
    cache_key: str = ""
    compute_priority: float = 0.0

    def to_json(self) -> Dict[str, Any]:
        return vars(self).copy()


@dataclass
class ExecutionDependencyGraph:
    """执行依赖 DAG：只描述依赖与拓扑序，不做 Kernel 决策。"""
    nodes: List[ExecutionNode] = field(default_factory=list)

    def node_index(self) -> Dict[str, int]:
        return {n.node_id: i for i, n in enumerate(self.nodes)}

    def add(self, node: ExecutionNode) -> None:
        if node.node_id in self.node_index():
            raise ValueError(f"重复 ExecutionNode: {node.node_id}")
        self.nodes.append(node)

    def validate(self) -> List[str]:
        errs: List[str] = []
        idx = self.node_index()
        for n in self.nodes:
            for dep in n.parent_dependencies:
                if dep not in idx:
                    errs.append(f"ExecutionNode {n.node_id}: 父依赖悬空 {dep}")
            for dep in n.downstream_dependencies:
                if dep not in idx:
                    errs.append(f"ExecutionNode {n.node_id}: 下游依赖悬空 {dep}")
        return errs

    def topo_order(self) -> List[str]:
        """Kahn 拓扑排序。有环时抛 ValueError（EDG 必须是 DAG）。"""
        idx = self.node_index()
        indeg = {nid: 0 for nid in idx}
        for n in self.nodes:
            for d in n.parent_dependencies:
                if d in indeg:
                    indeg[n.node_id] += 1
        ready = [nid for nid, v in indeg.items() if v == 0]
        ready.sort()
        order: List[str] = []
        while ready:
            cur = ready.pop(0)
            order.append(cur)
            for n in self.nodes:
                if cur in n.parent_dependencies:
                    indeg[n.node_id] -= 1
                    if indeg[n.node_id] == 0:
                        ready.append(n.node_id)
                        ready.sort()
        if len(order) != len(idx):
            cycle = sorted(set(idx) - set(order))
            raise ValueError(f"ExecutionDependencyGraph 存在环: {cycle}")
        return order

    @classmethod
    def from_causal_scene_graph(cls, csg: CausalSceneGraph) -> "ExecutionDependencyGraph":
        """编译：CausalNode/CausalEdge -> ExecutionNode（依赖边直接继承）。"""
        edg = cls()
        idx = csg.node_index()
        for n in csg.nodes:
            parents = [e.src_id for e in csg.edges
                       if e.dst_id == n.node_id and e.src_id in idx]
            downs = [e.dst_id for e in csg.edges
                     if e.src_id == n.node_id and e.dst_id in idx]
            edg.add(ExecutionNode(
                node_id=n.node_id,
                object_id=n.node_id if n.role == "object" else "",
                event_id=n.node_id if n.role == "event" else "",
                spatial_region=tuple(n.region),
                temporal_range=tuple(n.time_range),
                semantic_importance=n.semantic_importance,
                uncertainty=n.uncertainty,
                parent_dependencies=sorted(set(parents)),
                downstream_dependencies=sorted(set(downs)),
                cache_key=n.object_state,
            ))
        return edg

    def to_json(self) -> Dict[str, Any]:
        return {"nodes": [n.to_json() for n in self.nodes]}


__all__ = [
    "CAUSAL_RELATIONS", "CAUSES", "ENABLES", "PREVENTS", "DEPENDS_ON",
    "PRECEDES", "CONTACTS", "OCCLUDES", "ATTACHED_TO", "SHARES_MOTION",
    "CONTRADICTS", "INTERACTS", "_RELATION_DOC",
    "stable_causal_id", "CausalNode", "CausalEdge", "CausalSceneGraph",
    "ExecutionNode", "ExecutionDependencyGraph",
]
