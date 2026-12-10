"""HELIOS-X HX5 · GCF-2 知识分解稀疏生成计算架构。

公共 API 全量导出；import 无副作用（不读环境变量、不写文件、不实例化权重）。
所有模块默认零/恒等起步、不接入老前向；不提供任何真实预训练生成权重。
"""

from .knowledge import (
    MIGRATION_NOTICE,
    NO_PRETRAINED_WEIGHTS,
    STRUCTURE_TRANSFER_ITEMS,
    CompatibilityReport,
    FINEKnowledgeFabric,
    KnowledgeFabric,
    MigrationPlan,
    MigrationShapeError,
    TargetSpec,
    WeightSourceSpec,
    apply_migrated_weights,
    build_migration_plan,
    validate_weight_source,
)
from .compute import (
    ComputationalFabric,
    CrossDepthStateReuse,
    LocalStateUpdate,
    MultiScaleBasis,
    NeuralRegister,
    RouteDecision,
    SharedBasisCompute,
    SparseDepthExecutor,
    SparseDepthRouter,
    StructuredNonlinearity,
    cross_depth_step,
)
from .construction import (
    STRUCTURE_SUPERVISION,
    ConstructionOutput,
    GenerativeConstructionFabric,
    ThreeLevelState,
    apply_delta_v,
    require_structure_supervision,
)
from .partition import (
    ActivationPartitioner,
    BackwardCostProbe,
    LowCostStateCache,
    PartitionConfig,
    assert_backward_reaches_frozen,
    partitioned_checkpoint,
)
from .budget import (
    ActivationProfiler,
    BudgetLimits,
    BudgetReport,
    ParamStats,
    benchmark_step,
    check_budget,
    estimate_weight_file_bytes,
    format_bytes,
    measure_params,
    numel_bytes,
    profile_activation_bytes,
    sync_if_cuda,
)

__all__ = [
    # knowledge
    "NO_PRETRAINED_WEIGHTS",
    "MIGRATION_NOTICE",
    "STRUCTURE_TRANSFER_ITEMS",
    "MigrationShapeError",
    "TargetSpec",
    "WeightSourceSpec",
    "CompatibilityReport",
    "MigrationPlan",
    "FINEKnowledgeFabric",
    "KnowledgeFabric",
    "validate_weight_source",
    "build_migration_plan",
    "apply_migrated_weights",
    # compute
    "MultiScaleBasis",
    "LocalStateUpdate",
    "StructuredNonlinearity",
    "SharedBasisCompute",
    "RouteDecision",
    "SparseDepthRouter",
    "SparseDepthExecutor",
    "NeuralRegister",
    "cross_depth_step",
    "CrossDepthStateReuse",
    "ComputationalFabric",
    # construction
    "STRUCTURE_SUPERVISION",
    "require_structure_supervision",
    "ThreeLevelState",
    "ConstructionOutput",
    "apply_delta_v",
    "GenerativeConstructionFabric",
    # partition
    "PartitionConfig",
    "LowCostStateCache",
    "ActivationPartitioner",
    "partitioned_checkpoint",
    "BackwardCostProbe",
    "assert_backward_reaches_frozen",
    # budget
    "BudgetLimits",
    "ParamStats",
    "BudgetReport",
    "measure_params",
    "estimate_weight_file_bytes",
    "check_budget",
    "numel_bytes",
    "format_bytes",
    "ActivationProfiler",
    "profile_activation_bytes",
    "sync_if_cuda",
    "benchmark_step",
]

__version__ = "1.0.0-hx5-gcf2"
