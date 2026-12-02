#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HWM 统一世界状态表示（GPT HWM 指导 §2）。

每个对象只保存一份紧凑状态：
    S_i^t = {ID, G, D, P, V, A, R, C}
场景级状态：
    S_world^t = {S_1^t, ..., S_n^t, C_camera, E_t}

字段维度（紧凑向量，第一版不用完整 Mesh / 3D 引擎）：
    ID  身份嵌入        dim_id   (确定性 hash 伪嵌入，跨帧稳定)
    G   几何与形状      dim_geom (bbox4 + 形状熵/尺度)
    D   相对深度        dim_depth(单标量 + 深度不确定性)
    P   位置与姿态      dim_pose (中心xy + 姿态角)
    V   速度与运动      dim_vel  (vx,vy)
    A   外观/材质       dim_app  (确定性伪嵌入)
    R   对象关系        dim_rel  (关系 one-hot + 邻接摘要)
    C   置信度          dim_conf (单标量)

设计红线：
- 纯 CPU torch 张量编解码，不 import 任何主干/冻结文件，不 cuda。
- S0 弱监督：几何/深度/运动是近似代理，不声称真实 3D/光流。
- 定长 padding + mask，对象按 importance 排序，支持 batch。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch

# 统一字段维度（单对象状态向量拼接顺序）
FIELD_DIMS: Dict[str, int] = {
    "id": 16, "geom": 6, "depth": 2, "pose": 3,
    "vel": 2, "app": 16, "rel": 8, "conf": 1,
}
FIELD_ORDER = ("id", "geom", "depth", "pose", "vel", "app", "rel", "conf")
STATE_DIM = sum(FIELD_DIMS[k] for k in FIELD_ORDER)


def _stable_embed(name: str, dim: int, salt: int = 0) -> torch.Tensor:
    """确定性伪嵌入（无需外部词表），同一 name 跨帧/跨进程稳定。

    P0 修复：绝不调用 torch.manual_seed()。全局 RNG 属于训练循环，
    前向里的确定性伪随机必须使用局部 Generator，否则会污染噪声/时间采样。
    """
    h = (salt & 0xFFFFFFFF)
    for ch in str(name):
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    gen = torch.Generator(device="cpu").manual_seed(h)
    return torch.randn(dim, generator=gen)


@dataclass
class WorldObjectState:
    """单个对象的统一状态 S_i^t。"""
    object_id: str
    class_name: str = "object"
    # G: 几何 bbox (x1,y1,x2,y2) + 形状标量(entropy, scale) 由 bbox 派生
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    # D: 相对深度 [depth, depth_uncertainty]
    depth: Tuple[float, float] = (0.5, 0.25)
    # P: 位置与姿态 [cx, cy, angle]
    pose: Tuple[float, float, float] = (0.5, 0.5, 0.0)
    # V: 速度与运动 [vx, vy]（S0 弱代理，非真实光流）
    vel: Tuple[float, float] = (0.0, 0.0)
    # A: 外观/材质标识（确定性嵌入源）
    appearance: str = "object"
    # R: 关系 one-hot 索引集合（到其它对象）
    relations: List[int] = field(default_factory=list)
    # C: 置信度
    confidence: float = 0.5
    # 事件/运动时间跨度（弱代理）
    temporal_extent: Tuple[float, float] = (0.0, 1.0)


@dataclass
class WorldState:
    """场景级状态 S_world^t = {objects, camera, event}。"""
    objects: List[WorldObjectState] = field(default_factory=list)
    # C_camera: 场景级相机/镜头粗状态
    camera: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # E_t: 当前事件状态（事件名 + 进度）
    event: Tuple[str, float] = ("none", 0.0)
    source: str = "S0"
    prompt: str = ""

    def n_obj(self) -> int:
        return len(self.objects)


@dataclass
class WorldStateEncoding:
    """编码后的定长张量（供 Shared Encoder / Predictor 消费）。"""
    # [B, N, STATE_DIM] 对象状态向量
    states: torch.Tensor
    # [B, N] 有效对象 mask
    mask: torch.Tensor
    # [B, N, N] 关系邻接
    relations: torch.Tensor
    # [B, 3] 相机状态
    camera: torch.Tensor
    # [B, 2] 事件（进度 + 有效标记）
    event: torch.Tensor
    meta: Dict[str, object] = field(default_factory=dict)


def _geom_from_bbox(bbox: Sequence[float]) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
    scale = math.sqrt(max(0.0, w * h))
    # 形状"熵"：宽高比的归一化偏离（1=方形，0=极端细长）
    ratio = w / (h + 1e-6)
    shape = 1.0 / (1.0 + abs(math.log(ratio + 1e-6)))
    return [x1, y1, x2, y2, shape, scale]


def encode_world_state(state: WorldState, n_obj: int = 16,
                       batch: int = 1, salt: int = 0) -> WorldStateEncoding:
    """把 WorldState 编码成定长张量。对象按 confidence 降序取 top-N。"""
    objs = sorted(state.objects, key=lambda o: float(o.confidence), reverse=True)[:n_obj]
    n = len(objs)
    states = torch.zeros(batch, n_obj, STATE_DIM)
    mask = torch.zeros(batch, n_obj)
    rel = torch.zeros(batch, n_obj, n_obj)
    id2i = {o.object_id: i for i, o in enumerate(objs)}

    for i, o in enumerate(objs):
        vec = torch.zeros(STATE_DIM)
        off = 0
        def _put(key: str, vals: Sequence[float]):
            nonlocal off
            d = FIELD_DIMS[key]
            v = list(vals)[:d]
            vec[off:off + len(v)] = torch.tensor(v, dtype=torch.float32)
            off += d
        # ID：身份用 object_id 确定性嵌入（跨帧稳定，不随位置变）
        vec[off:off + FIELD_DIMS["id"]] = _stable_embed(o.object_id, FIELD_DIMS["id"], salt)
        off += FIELD_DIMS["id"]
        _put("geom", _geom_from_bbox(o.bbox))
        _put("depth", o.depth)
        _put("pose", o.pose)
        _put("vel", o.vel)
        # A：外观确定性嵌入
        vec[off:off + FIELD_DIMS["app"]] = _stable_embed(o.appearance or o.class_name,
                                                         FIELD_DIMS["app"], salt + 1)
        off += FIELD_DIMS["app"]
        # R：关系 one-hot（最多 8 类，超出截断）
        rvec = [0.0] * FIELD_DIMS["rel"]
        for r in o.relations[:FIELD_DIMS["rel"]]:
            rvec[int(r) % FIELD_DIMS["rel"]] = 1.0
        _put("rel", rvec)
        _put("conf", [o.confidence])
        states[:, i, :] = vec
        mask[:, i] = 1.0

    for o in objs:
        si = id2i.get(o.object_id)
        if si is None:
            continue
        for r in o.relations:
            # 关系索引约定：0..n_obj-1 指向目标对象；>=n_obj 为类别码，忽略邻接
            if 0 <= int(r) < n:
                rel[:, si, int(r)] = 1.0

    camera = torch.tensor(state.camera, dtype=torch.float32).reshape(1, 3).expand(batch, -1)
    event = torch.tensor([state.event[1], 1.0 if state.event[0] != "none" else 0.0],
                         dtype=torch.float32).reshape(1, 2).expand(batch, -1)
    return WorldStateEncoding(
        states=states, mask=mask, relations=rel,
        camera=camera.contiguous(), event=event.contiguous(),
        meta={"n_real": n, "source": state.source, "state_dim": STATE_DIM,
              "field_dims": dict(FIELD_DIMS), "field_order": FIELD_ORDER},
    )


def field_slice(key: str) -> slice:
    """取某字段在状态向量中的切片（供损失/预测器按字段处理）。"""
    off = sum(FIELD_DIMS[k] for k in FIELD_ORDER[:FIELD_ORDER.index(key)])
    return slice(off, off + FIELD_DIMS[key])


__all__ = ["WorldObjectState", "WorldState", "WorldStateEncoding",
           "encode_world_state", "FIELD_DIMS", "FIELD_ORDER", "STATE_DIM", "field_slice"]
