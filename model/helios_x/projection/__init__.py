"""HELIOS-X HX7 · Functional Projection + Pretrained Compute Inheritance。

把 GCF 核心技术从 Knowledge Distillation 改为：
  解析投影（SVD/Sinkhorn）+ 冻结外部计算块继承 + 零初始化原生残差。

Layer 1 alignment.py       功能对齐：正交 Procrustes / OT / 跨深度匹配 / 质量裁决
Layer 2 interface          （含于 inherited.py）P_in/P_out + 尺度适配
Layer 3 inherited.py       冻结继承计算块
Layer 4 inherited.py       零初始化原生残差 + 低秩扩展
Layer 5 scheduler.py       选择性调用 / 跨深度复用 / 预算控制
入口    gcf_projection.py  五层统一 API

硬边界：
  * 不是蒸馏、不搬运/重训外部权重、不需要教师生成样本。
  * 无配对校准输入 → 无法推断语义对应 → 拒绝迁移。
  * import 无副作用、默认 stage=IDENTITY 不改老输出、不提供伪造权重。
  * 论文收益（THESEUS/Ariadne/A4A/OT/MuDSC）均为外部报告未实测。
"""
from .alignment import (
    AlignmentResult,
    orthogonal_procrustes,
    ridge_projection,
    sinkhorn_transport,
    channel_cost,
    project_from_transport,
    alignment_quality,
    cross_depth_pair,
    align_functional_spaces,
)
from .inherited import (
    ProjectionStage,
    InheritedForward,
    NativeResidualUnit,
    InheritedComputeBlock,
)
from .scheduler import (
    CallDecision,
    ScheduleReport,
    ComputeScheduler,
)
from .gcf_projection import (
    InheritancePlan,
    build_inheritance_plan,
    GCFProjection,
)

RESEARCH_NOTICE = (
    "论文核实：THESEUS（Rinaldi et al. 2026, orthogonal Procrustes task-vector "
    "transport）、Ariadne（arXiv 2610.32581, training-free 局部功能效应迁移, "
    "B=1 即超 THESEUS B=10）、A4A（CVPR 2025, all-for-all 跨架构 adapter）、"
    "MuDSC（CVPR 2024！非 2026, 双空间约束 training-free merging）、"
    "OTFusion/OT（ICLR 2026 MOT）。均为外部报告，未在本模型实测。"
)

__all__ = [
    # L1
    "AlignmentResult", "orthogonal_procrustes", "ridge_projection", "sinkhorn_transport",
    "channel_cost", "project_from_transport", "alignment_quality",
    "cross_depth_pair", "align_functional_spaces",
    # L2-L4
    "ProjectionStage", "InheritedForward", "NativeResidualUnit",
    "InheritedComputeBlock",
    # L5
    "CallDecision", "ScheduleReport", "ComputeScheduler",
    # 入口
    "InheritancePlan", "build_inheritance_plan", "GCFProjection",
    "RESEARCH_NOTICE",
]

__version__ = "1.0.0-hx7"
