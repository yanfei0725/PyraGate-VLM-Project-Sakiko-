"""HELIOS-X HX3 · 六计算核心（§2）。

公共 API 全量导出；import 无副作用（不读环境变量、不写文件、不建权重）。
默认不接入任何生产链路。核心不持有状态，state_out 只产出增量。
"""

from .base import (
    ComputeResult,
    Core,
    StateDelta,
    StateDeltaBatch,
    StateView,
    as_state_view,
    commit_state_delta,
    iter_deltas,
)
from .six import (
    C1,
    C2,
    C3,
    C4,
    C5,
    C6,
    CORE_NAMES,
    CORE_REGISTRY,
    GenerativeReadout,
    HigherOrder,
    MultiScale,
    Semantic,
    Spatiotemporal,
    StructuralStateInterface,
    build_core,
)

__all__ = [
    "StateDelta", "StateDeltaBatch", "iter_deltas", "StateView",
    "as_state_view", "ComputeResult", "Core", "commit_state_delta",
    "StructuralStateInterface", "HigherOrder", "Spatiotemporal", "MultiScale",
    "Semantic", "GenerativeReadout", "CORE_REGISTRY", "CORE_NAMES", "build_core",
    "C1", "C2", "C3", "C4", "C5", "C6",
]

__version__ = "1.0.0-hx3-core"
