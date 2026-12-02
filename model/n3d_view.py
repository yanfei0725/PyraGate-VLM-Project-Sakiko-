# -*- coding: utf-8 -*-
"""N3D 几何视图（2026-12-02）。

**这是视图，不是第二套状态。** 全仓审计已确认：没有独立 N3D 模块，
几何信息来自 `CompiledScene.slot_region/slot_feat` 与 HWM
`WorldState.objects[].bbox/depth`，两者同源单向派生。方案要求"统一世界状态"，
如果这里再存一份可写几何状态，就正好制造了方案要消除的双状态问题。

因此本模块的硬约束：
- 无参数（不是 nn.Module，不进 state_dict，旧 ckpt 完全不受影响）；
- 只读：所有方法接收现成状态，返回新的只读视图对象；
- 显式区分"已知"与"未知"：缺 bbox / 缺可见性时置 `*_known=False`，
  绝不用 0 或默认值冒充可信几何（这是方案 §7 的硬要求）。

用法::

    view = geometry_from_world_encoding(enc)      # enc: WorldStateEncoding
    view = geometry_from_compiled_scene(scene)    # scene: CompiledScene
    view.known.sum()                              # 可信几何数量
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:  # torch 只用于张量输入，纯列表输入时不强依赖
    import torch
except Exception:  # pragma: no cover - 环境无 torch 时保持可导入
    torch = None  # type: ignore

__all__ = [
    "GEOM_UNKNOWN",
    "GeometryBox",
    "N3DGeometryView",
    "geometry_from_compiled_scene",
    "geometry_from_world_encoding",
]

# 未标注 bbox 的哨兵值：调用方必须检查 known，不能直接当坐标用。
GEOM_UNKNOWN = float("nan")


@dataclass(frozen=True)
class GeometryBox:
    """单对象几何。`known=False` 表示坐标不可信（缺标注/被遮挡/越界）。"""

    object_id: str
    bbox: Tuple[float, float, float, float] = (GEOM_UNKNOWN,) * 4
    depth: float = GEOM_UNKNOWN
    depth_uncertainty: float = GEOM_UNKNOWN
    known: bool = False
    visibility_known: bool = False
    confidence: float = 0.0
    source: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            # NaN 不能进 JSON：用 None 表达"未知"，与 known=False 一致。
            "bbox": [None if _isnan(v) else v for v in self.bbox],
            "depth": None if _isnan(self.depth) else self.depth,
            "depth_uncertainty": (None if _isnan(self.depth_uncertainty)
                                  else self.depth_uncertainty),
            "known": bool(self.known),
            "visibility_known": bool(self.visibility_known),
            "confidence": float(self.confidence),
            "source": self.source,
        }


def _isnan(v: Any) -> bool:
    try:
        return v != v  # NaN 唯一自反不等的值
    except Exception:
        return False


@dataclass(frozen=True)
class N3DGeometryView:
    """只读几何视图。构造后不可变，不持有可写状态。"""

    boxes: Tuple[GeometryBox, ...] = ()
    frame_index: Optional[int] = None
    num_frames: Optional[int] = None
    source: str = "unknown"

    @property
    def n_objects(self) -> int:
        return len(self.boxes)

    @property
    def known(self) -> Tuple[GeometryBox, ...]:
        return tuple(b for b in self.boxes if b.known)

    @property
    def unknown(self) -> Tuple[GeometryBox, ...]:
        return tuple(b for b in self.boxes if not b.known)

    def known_ratio(self) -> float:
        if not self.boxes:
            return 0.0
        return len(self.known) / len(self.boxes)

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "n_objects": self.n_objects,
            "n_known": len(self.known),
            "known_ratio": round(self.known_ratio(), 4),
            "n_visibility_known": sum(1 for b in self.boxes if b.visibility_known),
            "frame_index": self.frame_index,
            "num_frames": self.num_frames,
            "has_parameters": False,   # 明确声明：不新增可训练参数/状态
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "diagnostics": self.diagnostics(),
            "boxes": [b.to_dict() for b in self.boxes],
        }


def _valid_bbox(b: Sequence[float]) -> bool:
    if len(b) < 4:
        return False
    x1, y1, x2, y2 = (float(v) for v in b[:4])
    if any(_isnan(v) for v in (x1, y1, x2, y2)):
        return False
    if not (-1e-6 <= x1 <= 1.0 + 1e-6 and -1e-6 <= y1 <= 1.0 + 1e-6):
        return False
    if not (-1e-6 <= x2 <= 1.0 + 1e-6 and -1e-6 <= y2 <= 1.0 + 1e-6):
        return False
    return x2 > x1 and y2 > y1


def geometry_from_compiled_scene(scene: Any) -> N3DGeometryView:
    """从 CompiledScene 派生。只读，不修改输入。

    契约（按 ast_compiler_adapter.CompiledScene 实测字段）：
        node_ids: List[str]
        slot_region: [N, 6]（前 4 维 bbox，若全 0 视为未标注）
        slot_feat:   [N, F]，F>=10 时 f[8]/f[9] 为 temporal_extent
        slot_conf:   [N]
    """
    if scene is None:
        return N3DGeometryView(source="compiled_scene:none")
    ids = list(getattr(scene, "node_ids", []) or [])
    region = getattr(scene, "slot_region", None)
    conf = getattr(scene, "slot_conf", None)

    boxes: List[GeometryBox] = []
    for i, oid in enumerate(ids):
        bbox_raw: List[float] = []
        if region is not None and i < len(region):
            row = region[i]
            bbox_raw = [float(v) for v in (row[:4].tolist() if hasattr(row, "tolist")
                                           else list(row)[:4])]
        c = 0.0
        if conf is not None and i < len(conf):
            v = conf[i]
            c = float(v.item() if hasattr(v, "item") else v)
        # 全 0 bbox 是 CompiledScene 的"未填充"约定，不是真实坐标。
        unset = all(abs(v) < 1e-9 for v in bbox_raw) if bbox_raw else True
        known = (not unset) and _valid_bbox(bbox_raw)
        boxes.append(GeometryBox(
            object_id=str(oid),
            bbox=tuple(bbox_raw) if known else (GEOM_UNKNOWN,) * 4,
            known=known,
            visibility_known=False,   # CompiledScene 无可见性字段，不猜
            confidence=c,
            source="compiled_scene",
        ))
    return N3DGeometryView(boxes=tuple(boxes), source="compiled_scene")


def geometry_from_world_encoding(enc: Any, frame_index: Optional[int] = None,
                                 num_frames: Optional[int] = None) -> N3DGeometryView:
    """从 HWM WorldStateEncoding 派生（states [B,N,54]，mask [B,N]）。

    只取 batch=0；批内其他样本的几何不混进来（避免把 batch 维度当对象维度）。
    """
    if enc is None or torch is None:
        return N3DGeometryView(source="world_encoding:none", frame_index=frame_index,
                               num_frames=num_frames)
    states = getattr(enc, "states", None)
    mask = getattr(enc, "mask", None)
    if states is None:
        return N3DGeometryView(source="world_encoding:no_states",
                               frame_index=frame_index, num_frames=num_frames)
    if states.dim() != 3:
        raise ValueError(f"states must be [B,N,D], got {tuple(states.shape)}")
    s = states[0].detach()
    m = mask[0].detach() if mask is not None else None
    if m is not None and m.dim() > 1:
        m = m.reshape(m.shape[0], -1)[:, 0]

    # 字段偏移必须与 world_state.FIELD_ORDER 一致：id(16) geom(6) depth(2) pose(3)
    geom_sl = slice(16, 22)
    depth_sl = slice(22, 24)
    conf_sl = slice(-1, None)

    boxes: List[GeometryBox] = []
    for i in range(s.shape[0]):
        valid = True if m is None else bool(float(m[i]) > 0.5)
        if not valid:
            continue
        g = s[i, geom_sl].float()
        # geom = [cx, cy, w, h, entropy, scale]；宽度/高度为 0 表示缺失。
        cx, cy, w, h = (float(g[0]), float(g[1]), float(g[2]), float(g[3]))
        known = w > 1e-6 and h > 1e-6 and not any(
            _isnan(v) for v in (cx, cy, w, h))
        bbox = ((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                if known else (GEOM_UNKNOWN,) * 4)
        d = s[i, depth_sl].float()
        known_depth = known and float(d[1]) < 0.5   # 不确定度过高则不采信
        boxes.append(GeometryBox(
            object_id=f"slot{i}",
            bbox=bbox,
            depth=float(d[0]) if known_depth else GEOM_UNKNOWN,
            depth_uncertainty=float(d[1]),
            known=known,
            visibility_known=False,
            confidence=float(s[i, conf_sl].float().mean()),
            source="hwm_state",
        ))
    return N3DGeometryView(boxes=tuple(boxes), frame_index=frame_index,
                           num_frames=num_frames, source="hwm_state")
