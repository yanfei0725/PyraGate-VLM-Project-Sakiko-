"""USCC 编译产物：ControlPlan。

控制平面不直接生成视频，只决定"怎样计算"：
  * direction_budget：S->R / R->S 的通信预算；
  * type_gain：四类信息包的发送增益（0=本步不发）；
  * compute_scale：两条流的计算强度（供 DAR/SLA/SSM 等执行层读取）；
  * region_mask / tile_mask：CIF 影响范围，供 MRSE / RasterTile-X 使用。

所有字段都是 batch 共享的控制量（与文本条件同粒度），不随 token 变化；
这样控制平面可以每个去噪步编译一次，而不是每层重算。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch

from ..config import PACKET_ORDER
from ..packets import PacketType

_DIR_INDEX = {"s2r": 0, "r2s": 1}


@dataclass
class ControlPlan:
    direction_budget: torch.Tensor          # [2]
    type_gain: torch.Tensor                 # [4]
    compute_scale: torch.Tensor             # [2]
    region_mask: Optional[torch.Tensor] = None   # [B,1,T,H,W] 或 None
    tile_mask: Optional[torch.Tensor] = None     # [B,1,Th,Tw] 或 None
    state_version: float = 0.0
    diagnostics: Dict[str, object] = field(default_factory=dict)

    # ---- 查询 ----
    def budget(self, direction: str) -> torch.Tensor:
        return self.direction_budget[_DIR_INDEX[direction]]

    def gain(self, ptype: PacketType | str) -> float:
        key = ptype.value if isinstance(ptype, PacketType) else str(ptype)
        return float(self.type_gain[PACKET_ORDER.index(key)])

    def enabled_types(self) -> list[PacketType]:
        return [PacketType(t) for t in PACKET_ORDER if self.gain(t) > 0.0]

    def to(self, device, dtype: Optional[torch.dtype] = None) -> "ControlPlan":
        self.direction_budget = self.direction_budget.to(device=device,
                                                         dtype=dtype or torch.float32)
        self.type_gain = self.type_gain.to(device=device, dtype=dtype or torch.float32)
        self.compute_scale = self.compute_scale.to(device=device,
                                                   dtype=dtype or torch.float32)
        if self.region_mask is not None:
            self.region_mask = self.region_mask.to(device=device)
        if self.tile_mask is not None:
            self.tile_mask = self.tile_mask.to(device=device)
        return self

    def describe(self) -> dict:
        return {
            "budget": {k: float(self.direction_budget[i])
                       for k, i in _DIR_INDEX.items()},
            "type_gain": {t: float(self.type_gain[i])
                          for i, t in enumerate(PACKET_ORDER)},
            "compute_scale": [float(x) for x in self.compute_scale],
            "state_version": float(self.state_version),
            "has_region_mask": self.region_mask is not None,
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def neutral(cls, batch: int = 1, device=None, dtype=torch.float32) -> "ControlPlan":
        """无 AST/世界状态时的中性计划：预算 1、四类包全开、计算强度 1。"""
        device = device or torch.device("cpu")
        return cls(
            direction_budget=torch.ones(2, device=device, dtype=dtype),
            type_gain=torch.ones(len(PACKET_ORDER), device=device, dtype=dtype),
            compute_scale=torch.ones(2, device=device, dtype=dtype),
            diagnostics={"mode": "neutral", "batch": int(batch)},
        )
