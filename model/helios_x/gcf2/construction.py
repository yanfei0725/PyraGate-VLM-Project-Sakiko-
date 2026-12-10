"""HX5 · GCF-2 / C —— Generative Construction Fabric（早期结构形成）。

三级结构状态：

    Global Low-Frequency State -> 构图/颜色分布/主体占位/布局
    Object / Shape State       -> 轮廓/大小/边界/空间分离
    Local Residual State       -> 纹理/表面细节/高频残差

直接修正主预测（不是"提供辅助特征希望主干自己学会用"）::

    v_hat = v_theta + Delta_v_GCF

Delta_v_GCF 由低维三级结构表示经可学习投影得到；投影零起步 => Delta_v=0 =>
v_hat == v_theta，接入不改老输出。

验收陷阱：低频色块 != 物体结构。必须同时监督空间占位、轮廓、主体可辨认性，
可通过 require_structure_supervision() 显式声明所需监督项。

import 无副作用，不实例化。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn

STRUCTURE_SUPERVISION: Tuple[str, ...] = (
    "spatial_occupancy",
    "contour",
    "subject_identifiability",
)


def require_structure_supervision(terms: Iterable[str]) -> bool:
    """强制校验三级结构所需监督项（防止用低频色块冒充结构能力）。"""
    have = set(terms)
    missing = [t for t in STRUCTURE_SUPERVISION if t not in have]
    if missing:
        raise ValueError(
            "结构监督不完整，禁止以低频色块冒充物体结构；缺少: " + ", ".join(missing)
        )
    return True


@dataclass
class ThreeLevelState:
    """三级结构状态容器：全局低频 / 物体形状 / 局部残差。"""

    global_low: torch.Tensor
    object_shape: torch.Tensor
    local_residual: torch.Tensor

    def as_tuple(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.global_low, self.object_shape, self.local_residual)

    def concatenate(self) -> torch.Tensor:
        return torch.cat(self.as_tuple(), dim=-1)

    def names(self) -> Tuple[str, str, str]:
        return ("global_low", "object_shape", "local_residual")


@dataclass
class ConstructionOutput:
    v_hat: torch.Tensor
    delta_v: torch.Tensor
    states: ThreeLevelState


def apply_delta_v(v_theta: torch.Tensor, delta_v: torch.Tensor) -> torch.Tensor:
    """纯函数形式的主预测直接修正：v_hat = v_theta + Delta_v_GCF。"""
    return v_theta + delta_v


class GenerativeConstructionFabric(nn.Module):
    """三级结构状态编码 + Delta_v 直接修正主预测。

    Args:
        latent_channels: 主预测/速度场通道数（v_theta 的最后一维）。
        cond_channels: 条件特征通道数（用于编码三级结构状态）。
        state_dim: 每级结构的低维表示维度。
    """

    def __init__(
        self,
        latent_channels: int,
        cond_channels: Optional[int] = None,
        state_dim: int = 32,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.cond_channels = int(cond_channels or latent_channels)
        self.state_dim = int(state_dim)

        self.global_enc = nn.Linear(self.cond_channels, self.state_dim, bias=False)
        self.object_enc = nn.Linear(self.cond_channels, self.state_dim, bias=False)
        self.local_enc = nn.Linear(self.cond_channels, self.state_dim, bias=False)
        self.delta_proj = nn.Linear(3 * self.state_dim, self.latent_channels, bias=False)

        # 零起步：所有投影为 0 -> states=0 -> delta_v=0 -> v_hat=v_theta。
        for p in self.parameters():
            nn.init.zeros_(p)

    def encode_state(self, cond: torch.Tensor) -> ThreeLevelState:
        """由条件特征生成三级结构状态（低频用全局均值，残差用去均值局部）。"""
        mean = cond.mean(dim=0, keepdim=True)
        g = self.global_enc(mean).expand(cond.shape[0], -1)
        o = self.object_enc(cond)
        r = self.local_enc(cond - mean)
        return ThreeLevelState(global_low=g, object_shape=o, local_residual=r)

    def delta_v(self, states: ThreeLevelState) -> torch.Tensor:
        return self.delta_proj(states.concatenate())

    def forward(
        self,
        v_theta: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        states: Optional[ThreeLevelState] = None,
    ) -> ConstructionOutput:
        if states is None:
            if cond is None:
                raise ValueError("需提供 states 或 cond")
            states = self.encode_state(cond)
        dv = self.delta_v(states)
        return ConstructionOutput(
            v_hat=apply_delta_v(v_theta, dv),
            delta_v=dv,
            states=states,
        )


__all__ = [
    "STRUCTURE_SUPERVISION",
    "require_structure_supervision",
    "ThreeLevelState",
    "ConstructionOutput",
    "apply_delta_v",
    "GenerativeConstructionFabric",
]
