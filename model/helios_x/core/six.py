"""HX3 · 六计算核心接口骨架（设计文档 §2 C1..C6）。

六个核心都是 nn.Module，可实例化、可前向、可训练，但：
  * 权重零/恒等起步（默认输出 == 输入，不产生状态增量）；
  * 不接老前向、不读环境变量、不自动接入生产链路；
  * 只通过 Core 契约的 state_in / compute / state_out 与 WorldState 交互。

职责按 §2.1 归属裁决固化：C1 是状态接口而非状态所有者；C6 只做生成读出。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Type

import torch
from torch import nn

from .base import Core, ComputeResult, StateView

__all__ = [
    "StructuralStateInterface",
    "HigherOrder",
    "Spatiotemporal",
    "MultiScale",
    "Semantic",
    "GenerativeReadout",
    "CORE_REGISTRY",
    "CORE_NAMES",
    "build_core",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
]


def _zero_params(module: nn.Module) -> None:
    """零初始化所有参数；保证 y = x + gate * f(x) 中 gate/权重均为 0。"""
    with torch.no_grad():
        for param in module.parameters():
            param.zero_()


class StructuralStateInterface(Core):
    """C1 · 结构状态接口：关系/因果/状态传播的统一计算入口。

    只读取 PersistentWorldStateGraph 的只读视图（实体、边、因果条件），
    输出结构耦合残差与状态增量；不持有 HWM/N3D 状态本体（§1.3 选项 A）。
    对应 J-01 Unified State Interaction。
    """

    core_id = "C1"
    responsibility = "世界状态的只读接口 + 结构关系/因果传播计算，不持有状态"

    def __init__(self, dim: int, *, rank: int = 4, enabled: bool = False) -> None:
        super().__init__(enabled=enabled)
        self.dim = int(dim)
        self.rank = int(rank)
        self.down = nn.Linear(self.dim, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.dim, bias=False)
        self.struct_gate = nn.Parameter(torch.zeros(()))
        _zero_params(self)

    def compute(
        self,
        x: torch.Tensor,
        *,
        state_in: Any = None,
        relations: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ComputeResult:
        view: StateView = self.state_in(state_in)
        # 只读结构视图：实体/关系从 view.get 获取，不缓存到 self。
        h = self.down(x)
        if relations is not None and relations.shape[-1] == self.dim:
            h = h + self.down(relations)
        delta = self.up(h) * self.struct_gate
        return ComputeResult(tensor=x + delta, state_delta=self.state_out())


class HigherOrder(Core):
    """C2 · 高阶计算：HOI(x, G, M) 结构条件高阶交互（§5 J-02）。

    G 为结构关系条件，M 为时空状态条件；二者可缺省。默认门控为 0，
    因此接入后输出恒等于主干输入，不改变老前向。
    """

    core_id = "C2"
    responsibility = "带结构条件 G 与时空状态 M 的高阶因子化交互"

    def __init__(self, dim: int, *, enabled: bool = False) -> None:
        super().__init__(enabled=enabled)
        self.dim = int(dim)
        self.proj = nn.Linear(self.dim, self.dim, bias=False)
        self.hoi_gate = nn.Parameter(torch.zeros(()))
        _zero_params(self)

    def compute(
        self,
        x: torch.Tensor,
        *,
        state_in: Any = None,
        G: Optional[torch.Tensor] = None,
        M: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ComputeResult:
        self.state_in(state_in)
        features = x
        if G is not None and G.shape == x.shape:
            features = features * G
        if M is not None and M.shape == x.shape:
            features = features + M
        delta = self.proj(features) * self.hoi_gate
        return ComputeResult(tensor=x + delta, state_delta=self.state_out())


class Spatiotemporal(Core):
    """C3 · 时空核心：全局记忆 + 局部精确 + 稀疏检索三路（§5 J-03）。

    对外暴露局部精算路与全局记忆路；稀疏检索为接口占位（恒等），
    不引入新的注意力实现，也不替换主干。
    """

    core_id = "C3"
    responsibility = "时空注意力/记忆混合：全局记忆、局部精确、稀疏检索"

    def __init__(self, dim: int, *, memory_dim: Optional[int] = None, enabled: bool = False) -> None:
        super().__init__(enabled=enabled)
        self.dim = int(dim)
        self.memory_dim = int(memory_dim) if memory_dim is not None else self.dim
        self.local = nn.Linear(self.dim, self.dim, bias=False)
        self.global_proj = nn.Linear(self.memory_dim, self.dim, bias=False)
        self.local_gate = nn.Parameter(torch.zeros(()))
        self.global_gate = nn.Parameter(torch.zeros(()))
        _zero_params(self)

    def sparse_retrieve(self, x: torch.Tensor, indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        """稀疏检索接口占位：默认恒等；indices 仅作语义标注，不参与计算。"""
        return x

    def compute(
        self,
        x: torch.Tensor,
        *,
        state_in: Any = None,
        memory: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ComputeResult:
        self.state_in(state_in)
        local = self.local(self.sparse_retrieve(x))
        mem = memory if memory is not None else x
        if mem.shape[-1] != self.memory_dim:
            mem = x
        glob = self.global_proj(mem)
        delta = self.local_gate * local + self.global_gate * glob
        return ComputeResult(tensor=x + delta, state_delta=self.state_out())


class MultiScale(Core):
    """C4 · 多尺度重建：decompose / exchange / reconstruct 三阶段（§5 J-05）。

    跨尺度交换由零初始化低秩通路承载，默认 reconstruct 返回原输入。
    """

    core_id = "C4"
    responsibility = "多尺度分解、跨尺度交换与重建，含可靠性感知协议占位"

    def __init__(self, dim: int, *, rank: int = 4, enabled: bool = False) -> None:
        super().__init__(enabled=enabled)
        self.dim = int(dim)
        self.rank = int(rank)
        self.down = nn.Linear(self.dim, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.dim, bias=False)
        self.exchange_gate = nn.Parameter(torch.zeros(()))
        _zero_params(self)

    def decompose(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (细尺度, 粗尺度)；粗尺度零起步。"""
        return x, self.down(x)

    def exchange(self, scales: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """跨尺度信息交换接口；默认不交换。"""
        return scales

    def reconstruct(self, scales: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        fine, coarse = scales
        return fine + self.exchange_gate * self.up(coarse)

    def compute(
        self,
        x: torch.Tensor,
        *,
        state_in: Any = None,
        **kwargs: Any,
    ) -> ComputeResult:
        self.state_in(state_in)
        y = self.reconstruct(self.exchange(self.decompose(x)))
        return ComputeResult(tensor=y, state_delta=self.state_out())


class Semantic(Core):
    """C5 · 语义计算：单条件路径 C_sem → C_struct → C_world → C_S/R（§5 J-06）。

    条件 cond 可缺省；语义投影零起步，默认不改主干输出。
    """

    core_id = "C5"
    responsibility = "语义条件投影与结构化条件统一注入（单一条件路径）"

    def __init__(
        self,
        dim: int,
        *,
        cond_dim: Optional[int] = None,
        enabled: bool = False,
    ) -> None:
        super().__init__(enabled=enabled)
        self.dim = int(dim)
        self.cond_dim = int(cond_dim) if cond_dim is not None else self.dim
        self.sem_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.cond_proj = nn.Linear(self.cond_dim, self.dim, bias=False)
        self.sem_gate = nn.Parameter(torch.zeros(()))
        _zero_params(self)

    def compute(
        self,
        x: torch.Tensor,
        *,
        state_in: Any = None,
        cond: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> ComputeResult:
        self.state_in(state_in)
        delta = self.sem_gate * self.sem_proj(x)
        if cond is not None and cond.shape[-1] == self.cond_dim:
            delta = delta + self.sem_gate * self.cond_proj(cond)
        return ComputeResult(tensor=x + delta, state_delta=self.state_out())


class GenerativeReadout(Core):
    """C6 · 生成读出：输出头/运动头/潜变量精修的统一读出残差（§2 C6）。

    只做读出，不做结构状态更新；读出门零起步，默认输出恒等于主干。
    """

    core_id = "C6"
    responsibility = "生成结果的读出头：输出/运动/潜变量精修残差，不持有状态"

    def __init__(self, dim: int, *, enabled: bool = False) -> None:
        super().__init__(enabled=enabled)
        self.dim = int(dim)
        self.head = nn.Linear(self.dim, self.dim, bias=False)
        self.readout_gate = nn.Parameter(torch.zeros(()))
        _zero_params(self)

    def compute(
        self,
        x: torch.Tensor,
        *,
        state_in: Any = None,
        **kwargs: Any,
    ) -> ComputeResult:
        self.state_in(state_in)
        delta = self.readout_gate * self.head(x)
        return ComputeResult(tensor=x + delta, state_delta=self.state_out())


CORE_REGISTRY: Dict[str, Type[Core]] = {
    "C1": StructuralStateInterface,
    "C2": HigherOrder,
    "C3": Spatiotemporal,
    "C4": MultiScale,
    "C5": Semantic,
    "C6": GenerativeReadout,
}
CORE_NAMES: Tuple[str, ...] = tuple(CORE_REGISTRY.keys())


def build_core(core_id: str, dim: int, **kwargs: Any) -> Core:
    """按编号构造核心；未知编号抛 ValueError。"""
    key = str(core_id).upper()
    if key not in CORE_REGISTRY:
        raise ValueError(f"未知核心 {core_id!r}，可选 {CORE_NAMES}")
    return CORE_REGISTRY[key](dim, **kwargs)


# 编号别名，便于按 §2 的 C1..C6 直接引用。
C1 = StructuralStateInterface
C2 = HigherOrder
C3 = Spatiotemporal
C4 = MultiScale
C5 = Semantic
C6 = GenerativeReadout
