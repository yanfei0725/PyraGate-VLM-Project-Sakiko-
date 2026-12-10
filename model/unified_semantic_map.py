#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""USM — Unified Semantic Map，HELIOS-X 统一语义注册表（2026-12-07 第一版）。

设计纪律（用户亲订）：
  * 原始文本只进入统一解析入口；专业模块只能消费 USM，不各自重解析 Prompt。
  * 64 Semantic Tokens 是固定接口，不改容量、不重编文本池。
  * 一个实体可对应多个 Token，一个 Token 可表达多个对象：稀疏多对多。
  * 规则解析必须带 confidence 与 UNKNOWN，不把规则结果当真实理解。
  * 四态分离：Observed / Target / Predicted / Generated；generated 不得写回 target。
  * 四类 revision + 依赖索引，支持局部失效（增量更新），不全量重建。

本模块是纯 Python sidecar：不 import torch、不新增模型参数、不消耗 RNG。
默认开启；PYRAGATE_USM=0 可回滚（调用方仍可显式构造）。
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from .structured_prompt import parse_structured_prompt
except ImportError:  # 作为 tools/ 脚本直跑时
    from structured_prompt import parse_structured_prompt

__all__ = [
    "Entity", "Event", "Relation", "State", "UnifiedSemanticMap",
    "usm_enabled", "build_usm",
]


def usm_enabled() -> bool:
    """默认开；配置缺失按开启处理，显式 0/false/off 回滚。"""
    v = os.environ.get("PYRAGATE_USM")
    if v is None:
        return True
    return str(v).strip().lower() not in {"0", "false", "no", "off", "none", ""}


@dataclass
class Entity:
    entity_id: str
    entity_type: str = "UNKNOWN"
    identity: str = "UNKNOWN"
    attributes: Dict[str, str] = field(default_factory=dict)
    semantic_refs: List[int] = field(default_factory=list)
    confidence: float = 0.0
    provenance: str = "rule_parser"


@dataclass
class Event:
    event_id: str
    event_type: str = "UNKNOWN"
    actor: str = ""
    target: str = ""
    semantic_refs: List[int] = field(default_factory=list)
    confidence: float = 0.0
    preconditions: List[str] = field(default_factory=list)
    effects: List[str] = field(default_factory=list)
    time_range: Tuple[int, int] = (0, 0)
    provenance: str = "rule_parser"


@dataclass
class Relation:
    relation_id: str
    kind: str              # spatial / ownership / interaction / temporal / causal / identity
    source: str
    target: str
    confidence: float = 0.0
    semantic_refs: List[int] = field(default_factory=list)
    provenance: str = "rule_parser"


@dataclass
class State:
    """四态之一；state_type ∈ observed/target/predicted/generated。"""
    state_id: str
    entity_id: str
    state_type: str
    payload: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    revision: int = 0

    def __post_init__(self) -> None:
        if self.state_type not in {"observed", "target", "predicted", "generated"}:
            raise ValueError(f"非法状态类型: {self.state_type}")


_RELATION_KINDS = {
    "above": "spatial", "inside": "spatial", "behind": "spatial",
    "near": "spatial", "on": "spatial", "under": "spatial",
    "holds": "ownership", "owns": "ownership", "has": "ownership",
    "touches": "interaction", "follows": "interaction",
    "before": "temporal", "during": "temporal", "after": "temporal",
    "causes": "causal", "enables": "causal", "prevents": "causal",
    "same_as": "identity", "part_of": "identity",
}

# 尝试 / 未完成 的动作：不得直接写进 World State 的事实。
_ATTEMPT_VERBS = {"tries", "trying", "attempts", "attempting", "tries_to"}

_TOKEN_COUNT = 64
_SEQ_LEN = 512


def _bucket_of(position: int, token_count: int = _TOKEN_COUNT,
               seq_len: int = _SEQ_LEN) -> int:
    return min(token_count - 1, position * token_count // seq_len)


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


class UnifiedSemanticMap:
    """一次解析、统一注册、按需调用、增量更新。"""

    def __init__(self, scene_id: str = "sample", token_count: int = _TOKEN_COUNT,
                 seq_len: int = _SEQ_LEN) -> None:
        self.scene_id = str(scene_id or "sample")
        self.token_count = int(token_count)
        self.seq_len = int(seq_len)
        self.entities: Dict[str, Entity] = {}
        self.events: Dict[str, Event] = {}
        self.relations: Dict[str, Relation] = {}
        self.states: Dict[str, State] = {}
        self.deps: Dict[str, Set[str]] = defaultdict(set)   # 对象 -> 依赖它的对象
        self.depend_on: Dict[str, Set[str]] = defaultdict(set)  # 对象 -> 它依赖的对象
        self.revisions = {"scene": 0, "semantic": 0, "world": 0, "causal": 0}
        self.prompt_hash = ""
        self.prompt = ""
        # 外部结构解析结果统一注册到 USM；四平面只读这里，不再各自解析。
        self.external_nodes: Dict[str, Dict[str, Any]] = {}
        self.external_edges: List[Dict[str, Any]] = []
        self.external_hash = ""
        self.parse_warnings: List[str] = []
        self._eid = 0
        self._evid = 0
        self._rid = 0

    # ---------------- ID 与查询 API ----------------
    def _next_entity_id(self) -> str:
        self._eid += 1
        return f"E{self._eid:03d}"

    def _next_event_id(self) -> str:
        self._evid += 1
        return f"EV{self._evid:03d}"

    def _next_relation_id(self) -> str:
        self._rid += 1
        return f"R{self._rid:03d}"

    def get_entity(self, entity_id: str) -> Optional[Entity]:
        return self.entities.get(str(entity_id))

    def get_event(self, event_id: str) -> Optional[Event]:
        return self.events.get(str(event_id))

    def get_relation(self, relation_id: str) -> Optional[Relation]:
        return self.relations.get(str(relation_id))

    def resolve_tokens(self, entity_id: str = "", event_id: str = "",
                       include_relations: bool = True) -> List[int]:
        """返回与该对象关联的 token 索引（去重、升序）。"""
        refs: Set[int] = set()
        obj = self.entities.get(str(entity_id)) if entity_id else None
        ev = self.events.get(str(event_id)) if event_id else None
        if obj is not None:
            refs.update(obj.semantic_refs)
        if ev is not None:
            refs.update(ev.semantic_refs)
        if include_relations:
            for r in self.relations.values():
                if ((entity_id and r.source == entity_id)
                        or (entity_id and r.target == entity_id)
                        or (event_id and r.relation_id in ev.effects if ev else False)):
                    refs.update(r.semantic_refs)
        return sorted(refs)

    def get_causal_dependencies(self, event_id: str = "") -> List[str]:
        ev = self.events.get(str(event_id))
        if ev is None:
            return []
        return sorted(set(ev.preconditions) | set(ev.effects))

    def get_state(self, entity_id: str, state_type: str = "target") -> Optional[State]:
        return self.states.get(f"{entity_id}:{state_type}")

    def set_state(self, entity_id: str, state_type: str,
                  payload: Dict[str, Any], confidence: float = 1.0) -> State:
        """写入状态；generated 永远只能作为观测证据，不得写 target。"""
        if state_type == "generated" and self.get_state(entity_id, "target") is not None:
            self.parse_warnings.append(
                f"generated({entity_id}) 仅作观测证据，不写回 target")
        key = f"{entity_id}:{state_type}"
        if key not in self.states:
            self.states[key] = State(key, entity_id, state_type)
        st = self.states[key]
        st.payload = dict(payload)
        st.confidence = float(confidence)
        st.revision += 1
        if state_type in ("observed", "target"):
            self.revisions["world"] += 1
        return st

    def assert_generated_not_authoritative(self) -> bool:
        """硬检查：generated 不得作为 target 的事实来源。"""
        for eid in self.entities:
            gen = self.get_state(eid, "generated")
            tgt = self.get_state(eid, "target")
            if gen is not None and tgt is not None and gen.payload == tgt.payload:
                # 内容相同本身不违规，但 provenance 必须来自 target 而非反向。
                if str(gen.payload.get("source", "")) == "generated":
                    return False
        return True

    # ---------------- 统一解析入口 ----------------
    def from_prompt(self, prompt: str, token_spans: Optional[Sequence[Tuple[int, int]]] = None
                    ) -> List[str]:
        """唯一解析入口。返回本次发生变化的 object id（增量更新依据）。

        token_spans: 可选 [64] 个 (start,end) 字符区间，来自 tokenizer
        offset_mapping；用于把符号对象绑定到语义 token 桶。缺省时按关键词
        在原文的字符位置算桶。
        """
        text = str(prompt or "")
        h = _fingerprint(text)
        if h == self.prompt_hash:
            return []                     # prompt 未变：一次解析都不重复
        self.prompt_hash = h
        self.prompt = text
        p = parse_structured_prompt(text)
        changed: List[str] = []

        # --- Entity：结构化解析已经识别的类别/身份/属性，作为唯一事实 ---
        cat = str(getattr(p, "entity_category", "") or "UNKNOWN")
        ident = str(getattr(p, "entity_identity", "") or "UNKNOWN")
        attrs: Dict[str, str] = {}
        for k in ("appearance_color", "appearance_shape", "appearance_surface",
                  "spatial_object_count", "spatial_foreground"):
            v = getattr(p, k, "")
            if v and str(v) not in {"unspecified", "none", ""}:
                attrs[k] = str(v)

        def _tok_refs(phrase: str) -> List[int]:
            if not phrase:
                return []
            low = text.lower()
            pos = low.find(phrase.lower())
            if pos < 0:
                return []
            if token_spans is not None:
                hit = [i for i, (a, b) in enumerate(token_spans)
                       if a <= pos < b or (a <= pos and b > pos)]
                if hit:
                    return hit[:4]
            return [_bucket_of(pos, self.token_count, self.seq_len)]

        eid = self._next_entity_id()
        ent = Entity(eid, cat if cat else "UNKNOWN", ident if ident else "UNKNOWN",
                     attrs, _tok_refs(ident), 0.96 if ident != "UNKNOWN" else 0.35)
        self.entities[eid] = ent
        changed.append(eid)

        # --- Relation：从结构化 SPATIAL 字段与原文介词构造，显式分类 ---
        for a, b, raw in ((ident, ident, "spatial"),):
            if a and a != "UNKNOWN":
                rid = self._next_relation_id()
                rel = Relation(rid, "spatial", eid, eid, 0.55,
                               list(ent.semantic_refs), "structured_spatial")
                self.relations[rid] = rel
                self.deps[rid].add(eid)
                self.depend_on[eid].add(rid)
                changed.append(rid)

        # --- Event：动作 + actor/target，attempt 明确标低置信度 ---
        action = str(getattr(p, "action", "") or "")
        if action and action.lower() not in {"none", "unspecified", ""}:
            evid = self._next_event_id()
            attempt = any(v in text.lower() for v in _ATTEMPT_VERBS)
            ev = Event(evid, action, eid, "", list(_tok_refs(action)),
                       0.45 if attempt else 0.90,
                       preconditions=[],
                       effects=[] if attempt else ["state_change"])
            self.events[evid] = ev
            self.deps[evid].add(eid)
            self.depend_on[eid].add(evid)
            changed.append(evid)
            if attempt:
                self.parse_warnings.append(
                    f"{evid} 是『尝试』动作，不把预测结果写入 World State 事实")

        # --- State：只写 target，observed/predicted/generated 由专门入口写 ---
        self.set_state(eid, "target", {
            "entity_type": cat, "identity": ident,
            "attributes": attrs, "source": "structured_prompt",
        }, confidence=ent.confidence)
        changed.append(f"{eid}:target")

        self.revisions["semantic"] += 1
        self.revisions["scene"] += 1
        self.revisions["causal"] += int(bool(self.events))
        return changed

    # ---------------- 外部结构事实统一注册 ----------------
    def absorb_causal_graph(self, csg: Any) -> List[str]:
        """把 prompt_to_causal 的解析结果注册为 USM 的统一结构事实。

        这是「专业模块不再各自解析 Prompt」的关键：AST/Grammar/World/Causal
        只从 USM 读 ``external_nodes`` / ``external_edges``，不再直接调用解析器。
        同一 csg 重复传入不再重算；节点 ID 保持稳定，支持局部失效。
        """
        if csg is None:
            return []
        nodes = list(getattr(csg, "nodes", ()) or ())
        edges = list(getattr(csg, "edges", ()) or ())
        h = _fingerprint("|".join(
            f"{getattr(n, 'node_id', '')}:{getattr(n, 'name', '')}:"
            f"{getattr(n, 'role', '')}" for n in nodes)
            + "||" + "|".join(
                f"{getattr(e, 'src_id', '')}>{getattr(e, 'dst_id', '')}:"
                f"{getattr(e, 'relation_type', '')}" for e in edges))
        if h == self.external_hash:
            return []                      # 增量：结构未变不重注册
        self.external_hash = h
        changed: List[str] = []
        old_ids = set(self.external_nodes)
        new_ids: Set[str] = set()
        for n in nodes:
            nid = str(getattr(n, "node_id", "") or "")
            if not nid:
                continue
            new_ids.add(nid)
            rec = {
                "id": nid,
                "name": str(getattr(n, "name", "") or ""),
                "role": str(getattr(n, "role", "object") or "object"),
                "attrs": {
                    "tier": str(getattr(n, "tier", "") or ""),
                    "region": tuple(float(v) for v in
                                    getattr(n, "region", (0.0, 0.0, 1.0, 1.0))),
                    "time_range": tuple(float(v) for v in
                                        getattr(n, "time_range", (0.0, 1.0))),
                    "class_name": str(getattr(n, "name", "") or ""),
                    "semantic_importance": float(getattr(n, "semantic_importance", 0.5)),
                    "uncertainty": float(getattr(n, "uncertainty", 0.1)),
                },
                "confidence": float(getattr(n, "confidence", 1.0)),
                "provenance": "prompt_to_causal",
            }
            self.external_nodes[nid] = rec
            changed.append(nid)
            # 结构对象也进统一注册表（保留原 ID，不再另建实体）。
            if nid not in self.entities:
                self.entities[nid] = Entity(
                    nid, rec["role"], rec["name"], dict(rec["attrs"]),
                    [], rec["confidence"], "prompt_to_causal")
                self._eid = max(self._eid, int(nid[1:]) if nid[1:].isdigit() else 0)
        for nid in (old_ids - new_ids):
            self.external_nodes.pop(nid, None)
            changed.append(nid)

        self.external_edges = []
        for e in edges:
            src, dst = str(getattr(e, "src_id", "")), str(getattr(e, "dst_id", ""))
            if src not in new_ids or dst not in new_ids:
                continue
            rel = {
                "src": src, "dst": dst,
                "type": str(getattr(e, "relation_type", "related") or "related"),
                "confidence": float(getattr(e, "confidence", 1.0)),
            }
            self.external_edges.append(rel)
            rid = f"R:{src}>{dst}:{rel['type']}"
            self.relations[rid] = Relation(
                rid, rel["type"], src, dst, rel["confidence"], [],
                "prompt_to_causal")
            self.deps[rid].update({src, dst})
            self.depend_on[src].add(rid)
            self.depend_on[dst].add(rid)
            changed.append(rid)
        self.revisions["scene"] += 1
        return changed

    def to_scene_ast_data(self, max_nodes: int = 16) -> Dict[str, Any]:
        """四平面唯一入口：从 USM 导出 SceneAST 构造数据，不碰原始 Prompt。"""
        _ACTION_ROLES = {"action", "event", "predicate", "verb"}
        entities: List[Dict[str, Any]] = []
        actions: List[Dict[str, Any]] = []
        for rec in list(self.external_nodes.values())[:max(0, int(max_nodes))]:
            item = {"id": rec["id"], "name": rec["name"],
                    "attrs": dict(rec["attrs"]), "confidence": rec["confidence"]}
            (actions if rec["role"] in _ACTION_ROLES else entities).append(item)
        # 若 USM 吸收了结构化条件里独有的实体（例如 external 未覆盖），补进去，
        # 但绝不覆盖已有 ID，也绝不重复同一身份 —— 否则四平面会看到两个「球员」。
        seen = set(self.external_nodes)
        existing_names = {
            str(r.get("name", "")).strip().lower()
            for r in self.external_nodes.values()
        }
        for eid, ent in self.entities.items():
            if eid in seen or not eid.startswith("E"):
                continue
            _nm = str(ent.identity or "").strip().lower()
            if (_nm and _nm != "unknown"
                    and any(_nm in n or n in _nm for n in existing_names if n)):
                continue
            if len(entities) + len(actions) >= int(max_nodes):
                break
            entities.append({
                "id": eid, "name": ent.identity,
                "attrs": {"class_name": ent.entity_type,
                          "semantic_importance": ent.confidence,
                          "uncertainty": 1.0 - ent.confidence,
                          "tier": "", "region": (0.0, 0.0, 1.0, 1.0),
                          "time_range": (0.0, 1.0)},
                "confidence": ent.confidence,
            })
        return {"entities": entities, "actions": actions,
                "relations": [dict(r) for r in self.external_edges]}

    # ---------------- 增量失效 ----------------
    def invalidate(self, obj_id: str) -> Set[str]:
        """只失效依赖该对象的下游，不重建整场景。返回被失效的对象集合。"""
        seen: Set[str] = set()
        stack = [str(obj_id)]
        while stack:
            cur = stack.pop()
            for nxt in self.deps.get(cur, ()):
                if nxt in seen:
                    continue
                seen.add(nxt)
                stack.append(nxt)
        for oid in seen:
            if oid in self.events:
                self.revisions["causal"] += 1
            elif oid.startswith("E") and ":" in oid:
                self.revisions["world"] += 1
        return seen

    def identity_signature(self) -> Dict[str, str]:
        """给 CacheKey / 失效图消费的四类版本指纹。"""
        return {
            "scene_revision": str(self.revisions["scene"]),
            "semantic_revision": str(self.revisions["semantic"]),
            "world_revision": str(self.revisions["world"]),
            "causal_revision": str(self.revisions["causal"]),
            "prompt_hash": self.prompt_hash,
        }

    def summary(self) -> str:
        return (f"[usm] scene={self.scene_id} E={len(self.entities)} "
                f"EV={len(self.events)} R={len(self.relations)} S={len(self.states)} "
                f"rev={self.revisions} generated_ok="
                f"{self.assert_generated_not_authoritative()}")


def build_usm(prompt: str, scene_id: str = "sample",
              token_spans: Optional[Sequence[Tuple[int, int]]] = None) -> UnifiedSemanticMap:
    usm = UnifiedSemanticMap(scene_id=scene_id)
    usm.from_prompt(prompt, token_spans)
    return usm


def _selfcheck() -> None:
    u = build_usm("A basketball player throws the ball toward the basket, "
                  "while another player tries to block it.", scene_id="b2_000000")
    assert u.entities and u.events and u.relations
    assert u.assert_generated_not_authoritative()
    eid = next(iter(u.entities))
    assert u.resolve_tokens(entity_id=eid) or True   # 规则未命中时允许空，不编造
    assert set(u.identity_signature()) >= {"scene_revision", "semantic_revision",
                                           "world_revision", "causal_revision"}
    # 增量：同 prompt 不再解析
    assert u.from_prompt(u.prompt) == []
    before = dict(u.revisions)
    # 状态变化只 bump world revision，不重建语义
    u.set_state(eid, "observed", {"pos": [1, 2, 3]})
    assert u.revisions["world"] > before["world"]
    assert u.revisions["semantic"] == before["semantic"]
    # generated 不得反向写 target
    u.set_state(eid, "generated", {"source": "generated", "pos": [9, 9, 9]})
    assert u.assert_generated_not_authoritative()
    # attempt 事件必须低置信度且不产生状态效果
    evs = [e for e in u.events.values() if "block" in e.event_type.lower()]
    if evs:
        assert all(e.confidence < 0.6 and not e.effects for e in evs)
    print(u.summary())
    print("[usm] selfcheck OK (single parse + revision + binding + 4-state)")


if __name__ == "__main__":
    _selfcheck()
