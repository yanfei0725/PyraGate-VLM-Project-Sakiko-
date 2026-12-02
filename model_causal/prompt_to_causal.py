"""Prompt -> Causal Scene Graph 最小解析器（只读诊断用）。

重要边界（诚实声明）：
- 项目现状：没有本地 prompt->SemanticIntent 解析器；VLM 下发 SemanticIntent；
  ASTCompilerAdapter.compile_from_intent 的 entities 由调用方提供。
- 本模块不是生产级 NLP 解析器，仅为 Phase A 只读诊断提供确定的输入，
  用规则抽取名词/动词/接触关系构造因果图，输出可审计。
- 生产路径仍应是：Prompt/VLM -> AST -> Causal Scene Graph Compiler（docx §4）。
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from causal_graph import (CausalNode, CausalEdge, CausalSceneGraph,
                          stable_causal_id, CONTACTS, CAUSES, PRECEDES,
                          DEPENDS_ON, CONTRADICTS)

# 常见主体/物件词典（英文 caption 为主，中文 caption 也兼容）
_SUBJECTS = ("man", "woman", "boy", "girl", "person", "people", "child",
             "boy", "men", "women", "人", "男孩", "女孩", "男人", "女人", "小孩")
_OBJECTS = ("cup", "bottle", "box", "book", "phone", "chair", "table", "door",
            "car", "ball", "bag", "camera", "杯子", "瓶子", "盒子", "书", "门", "车", "球")
_VERB_CAUSE = ("push", "pull", "drop", "throw", "hit", "lift", "pick", "open",
               "break", "move", "推", "拉", "扔", "抬", "拿", "打开", "打破")
_VERB_CONTACT = ("hold", "grab", "touch", "carry", "握", "抓", "拿", "触摸", "拿着")
_VERB_MOTION = ("walk", "run", "sit", "stand", "drink", "eat", "jump", "走", "跑", "坐", "站", "喝")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _pick(text: str, words: Iterable[str]) -> List[str]:
    found: List[str] = []
    for w in words:
        if re.search(r"\b" + re.escape(w) + r"\b", text) or w in text:
            found.append(w)
    # 去重保序
    return list(dict.fromkeys(found))


def parse_prompt_to_causal(prompt: str, max_nodes: int = 12) -> CausalSceneGraph:
    """规则化解析：主体/物件为节点，动词决定因果/接触/时序边。

    输出的图带有语义重要性与不确定性估计，供 Influence Score 与调度消费。
    """
    p = _norm(prompt)
    csg = CausalSceneGraph(prompt=str(prompt))

    subs = _pick(p, _SUBJECTS)[:3]
    objs = _pick(p, _OBJECTS)[:5]
    if not subs and not objs:
        # 无词典命中：生成一个场景节点，保证图非空、可诊断
        n = CausalNode(node_id=stable_causal_id("scene", "unknown", "object"),
                       name="unknown", tier="scene", role="object",
                       semantic_importance=0.3, uncertainty=0.5)
        csg.nodes.append(n)
        return csg

    # 主体节点（语义重要性高）
    for i, s in enumerate(subs):
        csg.nodes.append(CausalNode(
            node_id=stable_causal_id("actor", s, "object"), name=s,
            tier="actor", role="object",
            region=(0.2 + 0.12 * i, 0.15, 0.45 + 0.12 * i, 0.9),
            semantic_importance=0.9, uncertainty=0.15,
            object_state="subject",
        ))
    # 物件节点（语义重要性中，状态可变）
    for i, o in enumerate(objs):
        csg.nodes.append(CausalNode(
            node_id=stable_causal_id("part", o, "object"), name=o,
            tier="part", role="object",
            region=(0.5 + 0.08 * i, 0.45, 0.68 + 0.08 * i, 0.8),
            semantic_importance=0.6, uncertainty=0.35,
            object_state="on_table",
        ))

    by_name = {n.name: n.node_id for n in csg.nodes}
    causes = _pick(p, _VERB_CAUSE)
    contacts = _pick(p, _VERB_CONTACT)
    motions = _pick(p, _VERB_MOTION)

    seq = 0
    # 接触边：主体 -> 物件（docx CONTACTS）
    for s in subs:
        for o in objs:
            if contacts:
                csg.edges.append(CausalEdge(
                    src_id=by_name[s], dst_id=by_name[o],
                    relation_type=CONTACTS, confidence=0.75, strength=1.0,
                    affected_frames=(0, 20), dependency_type="physical"))
                seq += 1
    # 因果边：主体 -> 物件（docx CAUSES）
    for s in subs:
        for o in objs:
            if causes:
                csg.edges.append(CausalEdge(
                    src_id=by_name[s], dst_id=by_name[o],
                    relation_type=CAUSES, confidence=0.7, strength=1.2,
                    affected_frames=(5, 40), dependency_type="physical"))
                seq += 1
    # 时序边：多个动作 -> PRECEDES（docx §2.1：只表时间先后，不自动因果）
    if len(motions) >= 2:
        for a, b in zip(motions[:-1], motions[1:]):
            na = CausalNode(node_id=stable_causal_id("part", a, "action"),
                            name=a, tier="part", role="event",
                            semantic_importance=0.4, uncertainty=0.4)
            nb = CausalNode(node_id=stable_causal_id("part", b, "action"),
                            name=b, tier="part", role="event",
                            semantic_importance=0.4, uncertainty=0.4)
            if na.node_id not in {n.node_id for n in csg.nodes}:
                csg.nodes.append(na)
            if nb.node_id not in {n.node_id for n in csg.nodes}:
                csg.nodes.append(nb)
            csg.edges.append(CausalEdge(
                src_id=na.node_id, dst_id=nb.node_id, relation_type=PRECEDES,
                confidence=0.6, temporal_order=1, dependency_type="event"))

    # 节点上限保护（保主体、保物件，裁事件）
    if len(csg.nodes) > max_nodes:
        keep = csg.nodes[:max_nodes]
        ids = {n.node_id for n in keep}
        csg.nodes = keep
        csg.edges = [e for e in csg.edges
                     if e.src_id in ids and e.dst_id in ids]
    return csg


def load_prompts(path: str, limit: int = 8) -> List[Tuple[str, str]]:
    """从 prompt JSON 读取 (id, prompt)。兼容多种现有格式。"""
    import json
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: List[Tuple[str, str]] = []
    if isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, dict):
                p = v.get("prompt") or v.get("caption") or ""
            else:
                p = str(v)
            if p:
                out.append((str(k), str(p)))
            if len(out) >= limit:
                break
    elif isinstance(data, list):
        for i, v in enumerate(data):
            if isinstance(v, dict):
                p = v.get("prompt") or v.get("caption") or ""
            else:
                p = str(v)
            if p:
                out.append((str(i), str(p)))
            if len(out) >= limit:
                break
    return out


__all__ = ["parse_prompt_to_causal", "load_prompts"]
