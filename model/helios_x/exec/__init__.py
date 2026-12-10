"""HELIOS-X HX3 · 执行系统（设计文档 §4）。

- Shared Tensor Execution System：六原语 + 统一 ExecutionContext 缓存。
- Unified Memory & Backward Scheduler：四策略 + schedule_backward。

公共 API 全量导出；import 无副作用（不建全局上下文、不读环境变量、不写文件），
默认不接入任何生产链路。
"""

from .shared import (
    CacheKey,
    ExecutionContext,
    GateSpec,
    JointSpec,
    LAYOUT_REGISTRY,
    MAX_CACHE_ENTRIES,
    NormMode,
    fused_reduce,
    get_default_context,
    joint_contract,
    make_cache_key,
    reset_default_context,
    shared_project,
    structured_layout,
    unified_gate,
    unified_norm,
)
from .backward import (
    ALL_STRATEGIES,
    BACKWARD_ACTIONS,
    CHECKPOINT_STRATEGIES,
    DEFAULT_STRATEGY,
    SAVE_ACTIONS,
    BackwardPlan,
    Strategy,
    StrategyDecision,
    describe_plan,
    schedule_backward,
)

__all__ = [
    # §4.1 Shared Tensor Execution System
    "CacheKey", "make_cache_key", "MAX_CACHE_ENTRIES", "ExecutionContext",
    "get_default_context", "reset_default_context",
    "shared_project", "NormMode", "unified_norm", "GateSpec", "unified_gate",
    "LAYOUT_REGISTRY", "structured_layout", "fused_reduce", "JointSpec", "joint_contract",
    # §4.2 Unified Memory & Backward Scheduler
    "Strategy", "ALL_STRATEGIES", "CHECKPOINT_STRATEGIES", "DEFAULT_STRATEGY",
    "SAVE_ACTIONS", "BACKWARD_ACTIONS", "StrategyDecision", "BackwardPlan",
    "schedule_backward", "describe_plan",
]

__version__ = "1.0.0-hx3-exec"
