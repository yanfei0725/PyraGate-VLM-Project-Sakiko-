"""Scene AST：把用户意图编译成可执行、可检查的场景程序。

方案 20s §二：AST 不再只是 prompt token，而是带层级、引用和依赖的场景程序。
节点类型固定为 8 类，既覆盖静态场景，也覆盖事件序列与跨帧引用。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Tuple


class NodeType(str, Enum):
    ENTITY = "entity"
    ATTRIBUTE = "attribute"
    RELATION = "relation"
    ACTION = "action"
    TEMPORAL = "temporal"
    REGION = "region"
    CONSTRAINT = "constraint"
    REFERENCE = "reference"


@dataclass
class SceneNode:
    nid: str
    ntype: NodeType
    name: str = ""
    attrs: Dict[str, Any] = field(default_factory=dict)
    refs: List[str] = field(default_factory=list)
    confidence: float = 1.0

    def validate(self) -> List[str]:
        errs = []
        if not self.nid:
            errs.append("SceneNode 缺 nid")
        if not (0.0 <= float(self.confidence) <= 1.0):
            errs.append(f"{self.nid}: confidence={self.confidence} 越界")
        for r in self.refs:
            if not isinstance(r, str) or not r:
                errs.append(f"{self.nid}: 非法引用 {r!r}")
        return errs


@dataclass
class SceneAST:
    nodes: Dict[str, SceneNode] = field(default_factory=dict)
    edges: List[Tuple[str, str, str]] = field(default_factory=list)
    raw_text: str = ""

    # ---- 查询 ----
    def by_type(self, ntype: NodeType) -> List[SceneNode]:
        return [n for n in self.nodes.values() if n.ntype == ntype]

    @property
    def entities(self) -> List[SceneNode]:
        return self.by_type(NodeType.ENTITY)

    @property
    def actions(self) -> List[SceneNode]:
        return self.by_type(NodeType.ACTION)

    @property
    def relations(self) -> List[SceneNode]:
        return self.by_type(NodeType.RELATION)

    @property
    def regions(self) -> List[SceneNode]:
        return self.by_type(NodeType.REGION)

    def counts(self) -> Dict[str, int]:
        return {t.value: len(self.by_type(t)) for t in NodeType}

    def validate(self) -> List[str]:
        errs: List[str] = []
        for n in self.nodes.values():
            errs.extend(n.validate())
        for a, b, rel in self.edges:
            if a not in self.nodes:
                errs.append(f"edge 悬空 src={a}")
            if b not in self.nodes:
                errs.append(f"edge 悬空 dst={b}")
            if not rel:
                errs.append(f"edge {a}->{b} 缺 relation")
        # 动作参数必须能解析到实体
        for act in self.actions:
            for r in act.refs:
                if r not in self.nodes:
                    errs.append(f"action {act.nid} 引用不存在的节点 {r}")
        return errs

    def summary(self) -> str:
        c = self.counts()
        return ("SceneAST(" + ", ".join(f"{k}={v}" for k, v in c.items() if v) + ")")

    # ---- 构造 ----
    @classmethod
    def from_dict(cls, data: Dict[str, Any], raw_text: str = "") -> "SceneAST":
        ast = cls(raw_text=raw_text)
        counter = {"entity": 0, "attribute": 0, "relation": 0, "action": 0,
                   "temporal": 0, "region": 0, "constraint": 0, "reference": 0}

        def _nid(prefix: str) -> str:
            counter[prefix] += 1
            return f"{prefix[:1].upper()}{counter[prefix]}"

        def _add(ntype: NodeType, item: Dict[str, Any]) -> str:
            nid = str(item.get("id") or item.get("nid") or _nid(ntype.value))
            refs = item.get("refs") or item.get("args") or []
            if isinstance(refs, str):
                refs = [refs]
            node = SceneNode(
                nid=nid, ntype=ntype,
                name=str(item.get("name") or item.get("type") or nid),
                attrs=dict(item.get("attrs") or {}),
                refs=[str(r) for r in refs],
                confidence=float(item.get("confidence", 1.0)),
            )
            ast.nodes[nid] = node
            return nid

        for item in data.get("entities", []) or []:
            _add(NodeType.ENTITY, item)
        for item in data.get("attributes", []) or []:
            _add(NodeType.ATTRIBUTE, item)
        for item in data.get("actions", []) or []:
            _add(NodeType.ACTION, item)
        for item in data.get("temporal", []) or []:
            _add(NodeType.TEMPORAL, item)
        for item in data.get("regions", []) or []:
            _add(NodeType.REGION, item)
        for item in data.get("constraints", []) or []:
            _add(NodeType.CONSTRAINT, item)
        for item in data.get("references", []) or []:
            _add(NodeType.REFERENCE, item)
        for item in data.get("relations", []) or []:
            src = str(item.get("src") or item.get("a") or "")
            dst = str(item.get("dst") or item.get("b") or "")
            rel = str(item.get("type") or item.get("relation") or "related")
            nid = _add(NodeType.RELATION, {**item, "refs": [src, dst]})
            if src and dst:
                ast.edges.append((src, dst, rel))
        for e in data.get("edges", []) or []:
            ast.edges.append((str(e[0]), str(e[1]), str(e[2])))
        return ast

    @classmethod
    def from_zs_record(cls, record: Dict[str, Any],
                       max_slots: int = 16, raw_text: str = "") -> "SceneAST":
        """S0 场景记录 dict -> SceneAST（采样期 USCC 的真实输入来源）。

        字段与 ``h2_runtime.zs_to_compiled_scene`` 读的完全一致，保证
        CompiledScene（老 ast_scene_inject 路）与 SceneAST（USCC 控制平面）
        看到的是同一份场景事实，不出现两套口径：

            record["objects"]:   [{object_id, class_name, bbox[4],
                                   importance, temporal_extent[2]}, ...]
            record["relations"]: [[src_id, dst_id, relation_type], ...]

        按 importance 降序取 top-N，与 CompiledScene 的取法一致。
        """
        ast = cls(raw_text=str(record.get("prompt") or raw_text))
        objs = sorted(record.get("objects", []) or [],
                      key=lambda o: float(o.get("importance", 0.5)),
                      reverse=True)[:int(max_slots)]
        for i, o in enumerate(objs):
            oid = str(o.get("object_id", f"o{i}"))
            cls_name = str(o.get("class_name", "object"))
            bb = list(o.get("bbox", [0.0, 0.0, 1.0, 1.0]))[:4]
            if len(bb) < 4:
                bb = bb + [1.0] * (4 - len(bb))
            te = list(o.get("temporal_extent", [0.0, 1.0]))[:2]
            if len(te) < 2:
                te = te + [1.0] * (2 - len(te))
            ast.nodes[oid] = SceneNode(
                nid=oid,
                ntype=NodeType.ENTITY,
                name=cls_name,
                attrs={"tier": "scene" if cls_name.lower() == "scene" else "actor",
                       "region": tuple(float(v) for v in bb),
                       "time_range": tuple(float(v) for v in te),
                       "pyramid_level": 0 if cls_name.lower() == "scene" else 1,
                       "class_name": cls_name},
                confidence=float(o.get("importance", 0.5)),
            )
        for i, rel in enumerate(record.get("relations", []) or []):
            if not isinstance(rel, (list, tuple)) or len(rel) < 3:
                continue
            src, dst, typ = str(rel[0]), str(rel[1]), str(rel[2])
            # 与 from_dict 一致：关系既是 edge（图结构），也是 RELATION 节点
            # （USCC 用 ast.relations 计 n_rel 来编译预算）。只加 edge 会让
            # n_relations 恒为 0，预算退化成"没有关系"的口径。
            rid = f"R{i + 1}"
            ast.nodes[rid] = SceneNode(
                nid=rid, ntype=NodeType.RELATION, name=typ,
                attrs={"src": src, "dst": dst}, refs=[src, dst],
                confidence=1.0)
            ast.edges.append((src, dst, typ))
            if src in ast.nodes:
                ast.nodes[src].refs.append(dst)
        return ast

    @classmethod
    def from_scene_graph(cls, graph, raw_text: str = "") -> "SceneAST":
        """适配现有 ``ast_compiler_adapter.SceneGraph``（鸭子类型，不反向依赖）。"""
        role_map = {
            "scene": NodeType.ENTITY, "object": NodeType.ENTITY,
            "background": NodeType.ENTITY, "relation": NodeType.RELATION,
            "action": NodeType.ACTION, "event": NodeType.TEMPORAL,
            "region": NodeType.REGION,
        }
        ast = cls(raw_text=raw_text)
        for n in getattr(graph, "nodes", []) or []:
            ntype = role_map.get(str(getattr(n, "role", "object")), NodeType.ENTITY)
            ast.nodes[n.node_id] = SceneNode(
                nid=n.node_id, ntype=ntype, name=str(getattr(n, "name", "")),
                attrs={"tier": getattr(n, "tier", ""),
                       "region": tuple(getattr(n, "region", (0, 0, 1, 1))),
                       "time_range": tuple(getattr(n, "time_range", (0, 1))),
                       "pyramid_level": getattr(n, "pyramid_level", 1)},
                confidence=float(getattr(n, "confidence", 1.0)),
            )
        for e in getattr(graph, "edges", []) or []:
            ast.edges.append((str(e.src_id), str(e.dst_id), str(e.relation)))
            if e.src_id in ast.nodes and e.dst_id in ast.nodes:
                ast.nodes[e.src_id].refs.append(str(e.dst_id))
        return ast
