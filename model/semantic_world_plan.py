"""请求内的语义计划、共享世界编码与两个确定性视图。"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch

from model_causal.causal_graph import (
    CAUSAL_RELATIONS, CAUSES, CONTACTS, CONTRADICTS, OCCLUDES, PRECEDES,
    CausalEdge, CausalNode, stable_causal_id,
)
from model_hwm.world_state import (
    WorldObjectState, WorldState, WorldStateEncoding, encode_world_state, field_slice,
)

if __package__:
    from .ast_compiler_adapter import (
        ASTCompilerAdapter, CompiledScene, SceneGraph, _REL_CODES, _ROLE_CODES,
    )
else:
    from ast_compiler_adapter import (
        ASTCompilerAdapter, CompiledScene, SceneGraph, _REL_CODES, _ROLE_CODES,
    )

N3D_FEATURE_DIM = 11
CDA_FEATURE_DIM = 8
_FULL_BOX = (0.0, 0.0, 1.0, 1.0)
_FULL_TIME = (0.0, 1.0)
_EVENTS = frozenset({"action", "event"})
_OBJECTS = frozenset({"object", "region", "background"})
_ALIAS = {"follows": PRECEDES, "occludes": OCCLUDES, "touches": CONTACTS}
_SPATIAL = ("contains", "left_of", "right_of", "above", "below", "interacts", "attached_to", "occludes")
_INVERSE = {"left_of": "right_of", "right_of": "left_of", "above": "below", "below": "above"}
_ENTITY_WORDS = re.compile(
    r"\b(?:man|men|woman|women|boy|girl|person|people|child|cat|dog|hand|ball|cup|bottle|"
    r"box|book|phone|chair|table|door|car|bag|camera|wheel|cart|robot|glass|floor)s?\b"
    r"|男孩|女孩|男人|女人|小孩|人物|猫|狗|手|杯子|瓶子|箱子|盒子|桌子|椅子|门|车轮|小车|球|书",
    re.I,
)
_ACTION_WORDS = re.compile(
    r"\b(?:mov(?:e|es|ed|ing)|roll\w*|fall\w*|fell|push\w*|pull\w*|drop\w*|throw\w*|"
    r"hit\w*|lift\w*|open\w*|clos[ei]\w*|break\w*|broke|walk\w*|run\w*|ran|jump\w*|"
    r"stop\w*|touch\w*|contact\w*|hold\w*|held|grab\w*|releas\w*|sit\w*|stand\w*|"
    r"turn\w*|spill\w*|shatter\w*|land\w*|bounce\w*)\b|推|拉|触碰|碰到|接触|按|抓|握|走|跑|跳|"
    r"滚|移动|打开|关闭|落|倒|碎|撞|拿|松开|转动",
    re.I,
)
_CONNECTOR = re.compile(
    r"\b(?P<reverse>because|due to|after)\b|\b(?P<cause>causing|causes?|therefore|as a result)\b"
    r"|\b(?P<then>and then|then|followed by|before)\b|(?P<zhcause>导致|致使|因此)|(?P<zhthen>然后|随后|接着)",
    re.I,
)
_CONTACT_WORDS = re.compile(r"\b(?:touch\w*|contact\w*|hold\w*|held|grab\w*)\b|触碰|碰到|接触|抓|握", re.I)
_UNCERTAIN = re.compile(r"\b(?:not|never|might|may|could|maybe|possibly)\b|可能|也许|没有|并未|未能", re.I)


@dataclass(frozen=True)
class PlanNode:
    node: CausalNode
    source: str
    geometry_known: bool = False


@dataclass(frozen=True)
class PlanEdge:
    edge: CausalEdge
    source: str
    time_range: tuple[float, float] = _FULL_TIME
    soft: bool = False


@dataclass(frozen=True)
class GeometryView:
    features: torch.Tensor
    mask: torch.Tensor
    geometry_known: torch.Tensor
    visibility_known: torch.Tensor
    node_ids: tuple[str, ...]


@dataclass(frozen=True)
class EventTransitionView:
    time: float
    features: torch.Tensor
    active_event_ids: tuple[str, ...]
    active_cause_pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SemanticWorldPlan:
    nodes: tuple[PlanNode, ...]
    edges: tuple[PlanEdge, ...]
    world_state: WorldStateEncoding
    warnings: tuple[str, ...] = ()

    def n3d_view(self) -> GeometryView:
        """从同一个 WorldStateEncoding 派生几何视图（单一状态，多视图）。

        几何张量仍按字段切片直接取，保证现有形状契约不变；n3d_view 模块的
        `geometry_from_world_encoding` 是它的只读对象版，供条件投影消费。
        这里不另存一份可写几何状态。
        """
        state = self.world_state
        geom_known = state.meta["geometry_known"]
        features = torch.cat(tuple(state.states[..., field_slice(k)] for k in ("geom", "depth", "pose")), dim=-1)
        return GeometryView(features * geom_known.unsqueeze(-1), state.mask, geom_known,
                            state.meta["visibility_known"], state.meta["node_ids"])

    def cda_view(self, *, time: float | None = None, frame_index: int | None = None,
                 num_frames: int | None = None) -> EventTransitionView:
        if time is None:
            if (not isinstance(frame_index, int) or not isinstance(num_frames, int)
                    or not 0 <= frame_index < num_frames):
                raise ValueError("请提供合法的 frame_index 和 num_frames")
            time = frame_index / max(1, num_frames - 1)
        elif frame_index is not None or num_frames is not None:
            raise ValueError("归一化时间与帧坐标只能提供一种")
        if not 0.0 <= time <= 1.0:
            raise ValueError("time 必须在 [0, 1] 内")

        by_id = {item.node.node_id: item.node for item in self.nodes}
        events = [node for node in by_id.values() if node.role in _EVENTS]
        # 开始、进行、完成、进度、因果、先后、接触、冲突。
        values = [0.0] * CDA_FEATURE_DIM
        active_ids = []
        active_causes = []
        for event in events:
            lo, hi = event.time_range
            conf = event.confidence
            if time < lo:
                continue
            if time == lo:
                values[0] = max(values[0], conf)
            if time <= hi:
                active_ids.append(event.node_id)
                values[1] = max(values[1], conf)
                values[3] = max(values[3], conf * ((time - lo) / (hi - lo) if hi > lo else 1.0))
            if time >= hi:
                values[2] = max(values[2], conf)
        for item in self.edges:
            edge = item.edge
            lo, hi = item.time_range
            src, dst = by_id[edge.src_id], by_id[edge.dst_id]
            if not lo <= time <= hi:
                continue
            strength = min(edge.confidence, src.confidence, dst.confidence)
            weight = strength * (0.25 if item.soft else 1.0)
            kind = edge.relation_type
            if kind == CAUSES and src.role in _EVENTS and dst.role in _EVENTS:
                if src.time_range[1] <= time and dst.time_range[0] <= time <= dst.time_range[1]:
                    values[4] = max(values[4], weight)
                    if not item.soft:
                        active_causes.append((edge.src_id, edge.dst_id))
            elif kind == PRECEDES and dst.time_range[0] <= time:
                values[5] = max(values[5], weight)
            elif kind == CONTACTS and all(n.time_range[0] <= time <= n.time_range[1] for n in (src, dst)):
                values[6] = max(values[6], weight)
            elif kind == CONTRADICTS:
                values[7] = max(values[7], weight)
        features = self.world_state.event.new_tensor([values])
        return EventTransitionView(time, features, tuple(active_ids), tuple(active_causes))

    def diagnostics(self) -> dict:
        return {
            "node_count": len(self.nodes),
            "object_count": self.world_state.meta["n_real"],
            "event_count": sum(item.node.role in _EVENTS for item in self.nodes),
            "edge_count": len(self.edges),
            "edge_types": sorted({item.edge.relation_type for item in self.edges}),
            "soft_edge_count": sum(item.soft for item in self.edges),
            "sources": sorted({item.source for item in self.nodes + self.edges}),
            "node_ids": list(self.world_state.meta["node_ids"]),
            "geometry_known_count": int(self.world_state.meta["geometry_known"].sum()),
            "visibility_known_count": int(self.world_state.meta["visibility_known"].sum()),
            "warnings": list(self.warnings),
        }


def _bounded_float(value: float, default: float = 0.0) -> float:
    value = float(value)
    return max(0.0, min(1.0, value)) if math.isfinite(value) else default


def _time_range(values) -> tuple[float, float]:
    lo, hi = values
    if not (0.0 <= lo <= hi <= 1.0):
        return _FULL_TIME
    return (float(lo), float(hi))


def _box(values) -> tuple[tuple[float, float, float, float], bool]:
    x1, y1, x2, y2 = map(float, values)
    box = (x1, y1, x2, y2)
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        return _FULL_BOX, False
    # AST 的默认全图框本身无法区分未定位与明确全图定位。
    return box, box != _FULL_BOX


def _typed_relation(relation: str) -> str:
    relation = relation.strip().replace("-", "_")
    if relation.upper() in CAUSAL_RELATIONS:
        return relation.upper()
    return _ALIAS.get(relation.lower(), relation.lower())


def _plan_edge(src: str, dst: str, relation: str, conf: float, source: str,
               window: tuple[float, float] = _FULL_TIME) -> PlanEdge:
    conf = _bounded_float(conf)
    edge = CausalEdge(src, dst, relation, temporal_order=int(relation in {CAUSES, PRECEDES}),
                      confidence=conf, dependency_type="event" if relation in {CAUSES, PRECEDES} else "semantic")
    return PlanEdge(edge, source, window, conf < 0.75 or relation == CONTRADICTS)


def _ast_items(graph: SceneGraph | None, scene: CompiledScene | None, max_nodes: int, max_edges: int):
    if graph is not None:
        if scene is None:
            scene = ASTCompilerAdapter(max_slots=max_nodes, max_edges=max_edges).compile(graph)
        index = {node.node_id: node for node in graph.nodes}
        ids = tuple(scene.node_ids[:max_nodes])
        nodes = []
        for node_id in ids:
            node = index.get(node_id)
            if node is None:
                continue
            region, known = _box(node.region)
            nodes.append(PlanNode(CausalNode(node.node_id, node.name, node.tier, node.role, region,
                                             _time_range(node.time_range), _bounded_float(node.confidence)),
                                  node.source or "ast", known))
        keep = set(ids)
        edges = [_plan_edge(e.src_id, e.dst_id, _typed_relation(e.relation), e.confidence, "ast",
                            _time_range(e.time_range)) for e in graph.edges[:max_edges]
                 if e.src_id in keep and e.dst_id in keep]
        return nodes, edges, tuple(scene.warnings[:max_edges])
    if scene is None:
        return [], [], ()
    ids = tuple(scene.node_ids[:max_nodes])
    region_rows = scene.slot_region[:len(ids)].detach().cpu().tolist()
    feature_rows = scene.slot_feat[:len(ids)].detach().cpu().tolist()
    confidences = scene.slot_conf[:len(ids)].detach().cpu().tolist()
    roles = {code: role for role, code in _ROLE_CODES.items()}
    nodes = []
    for node_id, row, features, conf in zip(ids, region_rows, feature_rows, confidences):
        role_code = max(roles, key=lambda code: features[code])
        region, known = _box(row)
        node = CausalNode(node_id, node_id, node_id.split(":", 1)[0], roles[role_code], region,
                          _time_range(features[8:10]), _bounded_float(conf))
        nodes.append(PlanNode(node, "compiled_scene", known))
    relations = {code: role for role, code in _REL_CODES.items()}
    edges = [_plan_edge(ids[i], ids[j], _typed_relation(relations[code]), 0.45, "compiled_scene")
             for row in scene.edges[:max_edges].detach().cpu().tolist()
             for i, j, code in [map(int, row)]
             if 0 <= i < len(ids) and 0 <= j < len(ids) and code in relations]
    return nodes, edges, tuple(scene.warnings[:max_edges])


def _prompt_items(prompt: str, nodes: list[PlanNode], capacity: int):
    text = prompt[:4096].lower()
    by_name = {item.node.name.casefold(): item.node.node_id for item in nodes if item.node.role in _OBJECTS}
    by_id = {item.node.node_id: item.node.node_id for item in nodes if item.node.role in _OBJECTS}
    object_ids = {}
    new_objects = []
    for match in _ENTITY_WORDS.finditer(text):
        name = match.group()
        if name not in object_ids:
            possible_ids = (stable_causal_id(tier, name, "object") for tier in ("actor", "part", "scene", "pixel"))
            identity = by_name.get(name) or next((by_id[i] for i in possible_ids if i in by_id), None)
            if identity is None:
                identity = stable_causal_id("actor", name, "object")
                node = CausalNode(identity, name, confidence=0.5, uncertainty=0.5)
                new_objects.append(PlanNode(node, "prompt_weak"))
            object_ids[name] = identity
    events = []
    edges = []
    for sentence in re.split(r"[.!?;。！？；]", text):
        connectors = list(_CONNECTOR.finditer(sentence))
        start = [0] + [m.end() for m in connectors]
        end = [m.start() for m in connectors] + [len(sentence)]
        clauses = [sentence[lo:hi] for lo, hi in zip(start, end)]
        sequence = list(range(len(clauses)))
        if len(connectors) == 1 and connectors[0].lastgroup == "reverse":
            sequence.reverse()
        ids = {}
        for phase, index in enumerate(sequence):
            if len(events) >= capacity:
                break
            clause = clauses[index].strip(" ,，")
            action = _ACTION_WORDS.search(clause)
            if not action:
                continue
            identity = stable_causal_id("part", f"{len(events)}:{clause}", "event")
            interval = (phase / len(clauses), (phase + 1) / len(clauses))
            conf = 0.25 if _UNCERTAIN.search(clause) else 0.55
            event = CausalNode(identity, clause[:120], "part", "event", time_range=interval,
                               confidence=conf, uncertainty=1.0 - conf)
            events.append(PlanNode(event, "prompt_weak"))
            ids[index] = identity
            names = list(dict.fromkeys(match.group() for match in _ENTITY_WORDS.finditer(clause)))
            if len(names) >= 2 and _CONTACT_WORDS.search(clause):
                edges.append(_plan_edge(object_ids[names[0]], object_ids[names[1]], CONTACTS, conf,
                                        "prompt_weak", interval))
        for index, connector in enumerate(connectors):
            if index not in ids or index + 1 not in ids:
                continue
            src, dst = ids[index], ids[index + 1]
            kind = connector.lastgroup
            if kind == "reverse":
                # 多连接词的逆向时序缺少明确作用域，保持未解析。
                if len(connectors) != 1:
                    continue
                src, dst = dst, src
            relation = (CAUSES if kind in {"cause", "zhcause"}
                        or connector.group().lower() in {"because", "due to"} else PRECEDES)
            if _UNCERTAIN.search(clauses[index] + " " + clauses[index + 1]):
                continue
            edges.append(_plan_edge(src, dst, relation, 0.55, "prompt_weak"))
    # 先保留事件预算，避免丰富对象列表裁掉全部时序。
    return events + new_objects[:max(0, capacity - len(events))], edges


def _soften_edges(edges: list[PlanEdge], nodes: dict[str, CausalNode]) -> tuple[PlanEdge, ...]:
    conflicts = {frozenset((e.edge.src_id, e.edge.dst_id)) for e in edges if e.edge.relation_type == CONTRADICTS}
    result = []
    for item in edges:
        edge = item.edge
        src, dst, kind = edge.src_id, edge.dst_id, edge.relation_type
        conflict = frozenset((src, dst)) in conflicts
        for candidate in edges:
            other = candidate.edge
            if max(item.time_range[0], candidate.time_range[0]) > min(item.time_range[1], candidate.time_range[1]):
                continue
            if (other.src_id, other.dst_id) == (src, dst) and _INVERSE.get(kind) == other.relation_type:
                conflict = True
            if ((other.src_id, other.dst_id) == (dst, src) and
                    (kind in _INVERSE or kind in {CAUSES, PRECEDES}) and kind == other.relation_type):
                conflict = True
        src_node, dst_node = nodes[src], nodes[dst]
        if kind == CAUSES:
            # 仅事件之间、且没有逆时序的声明才可进入明确转移。
            conflict |= (src_node.role not in _EVENTS or dst_node.role not in _EVENTS
                         or src_node.time_range[1] > dst_node.time_range[0])
        soft = item.soft or conflict or min(src_node.confidence, dst_node.confidence) < 0.75
        result.append(PlanEdge(edge, item.source, item.time_range, soft))
    return tuple(result)


def compile_semantic_world_plan(prompt: str, *, compiled_scene: CompiledScene | None = None,
                                scene_graph: SceneGraph | None = None, n_obj: int = 12,
                                max_nodes: int = 32, max_edges: int = 64) -> SemanticWorldPlan:
    """采样请求开始时编译一次，保留 AST 身份及弱提示文本证据。"""
    if not 1 <= n_obj <= max_nodes <= 128 or not 0 <= max_edges <= 256:
        raise ValueError("需要 1 <= n_obj <= max_nodes <= 128 且 0 <= max_edges <= 256")
    nodes, edges, warnings = _ast_items(scene_graph, compiled_scene, max_nodes, max_edges)
    weak_nodes, weak_edges = _prompt_items(prompt, nodes, max(0, max_nodes - len(nodes)))
    weak_nodes = [item for item in weak_nodes if item.node.role not in _EVENTS or
                  not any(n.node.role in _EVENTS for n in nodes)]
    by_id = {item.node.node_id: item for item in (*weak_nodes, *nodes)}
    items = tuple(by_id.values())
    edges = [item for item in (*edges, *weak_edges) if item.edge.src_id in by_id
             and item.edge.dst_id in by_id and item.edge.src_id != item.edge.dst_id][:max_edges]
    typed = _soften_edges(edges, {identity: item.node for identity, item in by_id.items()})
    objs = [item for item in items if item.node.role in _OBJECTS]
    objs.sort(key=lambda item: (-item.node.confidence, item.source == "prompt_weak"))
    objs = objs[:n_obj]
    ids = tuple(item.node.node_id for item in objs)
    slot = {identity: i for i, identity in enumerate(ids)}
    state = WorldState(source="semantic_world_plan", prompt=prompt[:4096])
    for item in objs:
        node = item.node
        x1, y1, x2, y2 = node.region if item.geometry_known else (0.0, 0.0, 0.0, 0.0)
        state.objects.append(WorldObjectState(
            node.node_id, class_name=node.name, bbox=(x1, y1, x2, y2), depth=(0.0, 1.0),
            pose=((x1 + x2) / 2, (y1 + y2) / 2, 0.0), appearance=node.name,
            confidence=node.confidence, temporal_extent=node.time_range,
        ))
    encoded = encode_world_state(state, n_obj=n_obj)
    # 世界编码使用同一排序后的 ID 映射，关系类别与邻接索引分别填入。
    for item in typed:
        e = item.edge
        i, j = slot.get(e.src_id), slot.get(e.dst_id)
        if i is None or j is None or e.relation_type == CONTRADICTS:
            continue
        weight = min(e.confidence, by_id[e.src_id].node.confidence, by_id[e.dst_id].node.confidence)
        weight *= 0.25 if item.soft else 1.0
        encoded.relations[0, i, j] = max(float(encoded.relations[0, i, j]), weight)
        kind = e.relation_type.lower()
        if kind in _SPATIAL:
            k = field_slice("rel").start + _SPATIAL.index(kind)
            encoded.states[0, i, k] = max(float(encoded.states[0, i, k]), weight)
    geometry_known = torch.zeros_like(encoded.mask, dtype=torch.bool)
    geometry_known[0, :len(objs)] = torch.tensor([item.geometry_known for item in objs], dtype=torch.bool)
    encoded.meta.update(node_ids=ids, geometry_known=geometry_known,
                        visibility_known=torch.zeros_like(geometry_known))
    return SemanticWorldPlan(items, typed, encoded, warnings)
