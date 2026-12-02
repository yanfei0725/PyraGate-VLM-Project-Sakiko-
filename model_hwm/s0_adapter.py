#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HWM S0 监督适配：复用 HSPF 的 caption→SceneState 解析器构造 WorldState。

S0 是弱监督近似：bbox 是确定性网格/因果解析代理，depth/vel 是稳定占位，
不声称真实 3D 几何或光流。第一版只验证机制，不验证几何正确性。

复用 model_hspf/s0_supervision.py（不修改它），把 SceneState 映射到 HWM 的
WorldState（ID/G/D/P/V/A/R/C）。
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

_HSPF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model_hspf")
if _HSPF not in sys.path:
    sys.path.insert(0, _HSPF)

from world_state import WorldObjectState, WorldState  # noqa: E402


def caption_to_world_state(caption: str, source: str = "S0") -> WorldState:
    """用 HSPF S0 解析器从 caption 构造 WorldState。"""
    from s0_supervision import build_zs_from_caption
    zs = build_zs_from_caption(caption)
    objs: List[WorldObjectState] = []
    for o in zs.objects:
        bbox = tuple(float(v) for v in o.bbox[:4])
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        objs.append(WorldObjectState(
            object_id=o.object_id, class_name=o.class_name, bbox=bbox,
            depth=(0.5, 0.25), pose=(cx, cy, 0.0), vel=tuple(float(v) for v in o.motion[:2]),
            appearance=o.class_name, relations=[], confidence=float(o.importance),
            temporal_extent=tuple(float(v) for v in o.temporal_extent[:2]),
        ))
    # 关系：把 HSPF 的 (src_id,dst_id,type) 映射到目标对象索引
    idx = {o.object_id: i for i, o in enumerate(objs)}
    for s, d, typ in zs.relations:
        if s in idx:
            objs[idx[s]].relations.append(idx.get(d, 0))
    event = zs.events[0] if zs.events else ("none", 0.0)
    return WorldState(objects=objs, camera=tuple(float(v) for v in zs.camera),
                      event=(str(event[0]), float(event[1])),
                      source=source, prompt=caption)


def world_state_from_dict(rec: Dict[str, object]) -> WorldState:
    """直接从 zs_dataset_s0_594 的一条记录构造 WorldState（免 caption 重解析）。"""
    objs = []
    for o in rec.get("objects", []):
        bbox = tuple(float(v) for v in o.get("bbox", [0, 0, 1, 1])[:4])
        cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        objs.append(WorldObjectState(
            object_id=str(o.get("object_id", "obj")), class_name=str(o.get("class_name", "object")),
            bbox=bbox, depth=(0.5, 0.25), pose=(cx, cy, 0.0),
            vel=tuple(float(v) for v in o.get("motion", [0, 0])[:2]),
            appearance=str(o.get("class_name", "object")),
            confidence=float(o.get("importance", 0.5)),
            temporal_extent=tuple(float(v) for v in o.get("temporal_extent", [0, 1])[:2]),
        ))
    idx = {o.object_id: i for i, o in enumerate(objs)}
    for s, d, typ in rec.get("relations", []):
        if str(s) in idx:
            objs[idx[str(s)]].relations.append(idx.get(str(d), 0))
    ev = rec.get("events", [])
    event = (str(ev[0][0]), float(ev[0][1])) if ev else ("none", 0.0)
    return WorldState(objects=objs, camera=tuple(float(v) for v in rec.get("camera", (0, 0, 0))),
                      event=event, source=str(rec.get("source", "S0")),
                      prompt=str(rec.get("prompt", "")))


__all__ = ["caption_to_world_state", "world_state_from_dict"]
