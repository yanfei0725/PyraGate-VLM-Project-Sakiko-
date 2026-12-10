"""HX7 · GCF Projection-Based Knowledge Inheritance 五层统一入口。

用户方案固化（Layer 1..5）：
  L1 Functional Alignment : 正交 Procrustes / OT / 跨深度特征匹配
  L2 Projection Interface : P_in / P_out / 尺度归一化适配
  L3 Inherited Compute Bank: 冻结的预训练计算块（原始权重直接保留）
  L4 Native Expansion      : 零初始化残差 + 低秩扩展
  L5 Compute Scheduler     : 选择性调用 / 跨深度复用 / 预算控制

最终公式：y = x + α · P_out F_s(P_in x) + NativeRes(x)

诚实边界（写进代码，不伪造）：
  * 这是 Functional Projection + Pretrained Compute Inheritance，不是蒸馏。
  * 投影解析求解（SVD/Sinkhorn），不训练；外部块冻结，不重训。
  * 没有配对校准输入 → 无法推断语义对应 → 拒绝迁移（alignment.accepted=False）。
  * 同类视频模型优先；图像模型只迁外观/纹理单元；跨域无法对齐不迁。
  * 论文收益（THESEUS/Ariadne/A4A/OT）均为外部报告，未在本模型实测。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from .alignment import (
    AlignmentResult, align_functional_spaces, cross_depth_pair,
)
from .inherited import (
    InheritedComputeBlock, InheritedForward, NativeResidualUnit, ProjectionStage,
)
from .scheduler import ComputeScheduler, ScheduleReport


@dataclass
class InheritancePlan:
    """构建计划：哪些层继承哪些源块，对齐质量证据。"""

    num_layers: int
    source_depth: int
    pair_map: Dict[int, int]           # target_layer -> source_layer
    alignments: List[Optional[AlignmentResult]]
    accepted_layers: List[int]
    rejected_layers: List[int]
    notice: str = field(default_factory=lambda: (
        "Functional Projection 非蒸馏：投影解析求解、外部块冻结；"
        "无配对校准输入或对齐残差超阈值时拒绝迁移。"
    ))

    def as_dict(self) -> dict:
        return {
            "num_layers": self.num_layers,
            "source_depth": self.source_depth,
            "pair_map": self.pair_map,
            "accepted_layers": self.accepted_layers,
            "rejected_layers": self.rejected_layers,
            "residuals": {
                j: (a.residual if a is not None else None)
                for j, a in enumerate(self.alignments)
            },
            "notice": self.notice,
        }


def build_inheritance_plan(
    *,
    target_depth: int,
    source_depth: int,
    calibration_pairs: List[tuple[torch.Tensor, torch.Tensor]],
    method: str = "procrustes",
    max_residual: float = 0.75,
) -> InheritancePlan:
    """L1+L5：按相对深度配对，对每层做解析对齐并裁决能否迁移。

    calibration_pairs[j] = (x_j, y_j)，x_j 是目标层激活 [N,d_p]，
    y_j 是配对源层激活 [N,d_s]。没有配对输入就无法对齐（这是硬边界）。
    """
    pair_map = {
        j: cross_depth_pair(j, source_depth, target_depth)
        for j in range(int(target_depth))
    }
    alignments: List[Optional[AlignmentResult]] = []
    accepted: List[int] = []
    rejected: List[int] = []
    for j in range(int(target_depth)):
        if j >= len(calibration_pairs):
            alignments.append(None)
            rejected.append(j)
            continue
        x, y = calibration_pairs[j]
        al = align_functional_spaces(x, y, method=method, max_residual=max_residual)
        alignments.append(al)
        (accepted if al.accepted else rejected).append(j)
    return InheritancePlan(
        num_layers=int(target_depth),
        source_depth=int(source_depth),
        pair_map=pair_map,
        alignments=alignments,
        accepted_layers=accepted,
        rejected_layers=rejected,
    )


class GCFProjection(nn.Module):
    """五层入口：按计划装载继承块，默认 stage=IDENTITY（不改老输出）。

    source_blocks: List[callable|nn.Module]，长度 = source_depth。
    只有 plan.accepted_layers 里的层会真正装载 InheritedComputeBlock，
    其余层输出恒等（不迁，不为凑参数硬接）。
    """

    def __init__(
        self,
        plan: InheritancePlan,
        source_blocks: List[Any],
        *,
        dim: int,
        residual_rank: int = 16,
        budget_ratio: float = 0.5,
    ):
        super().__init__()
        self.plan = plan
        self.dim = int(dim)
        self.blocks = nn.ModuleDict()
        for j in plan.accepted_layers:
            src_idx = plan.pair_map[j]
            if src_idx >= len(source_blocks):
                continue
            al = plan.alignments[j]
            if al is None or not al.accepted:
                continue
            self.blocks[str(j)] = InheritedComputeBlock(
                source_blocks[src_idx], al,
                dim=dim, residual_rank=residual_rank,
            )
        self.scheduler = ComputeScheduler(budget_ratio=budget_ratio)
        self._stage = ProjectionStage.IDENTITY

    # ---------- 阶段控制（解决 α=0 梯度饿死）----------
    def set_stage(self, stage: ProjectionStage | str) -> dict:
        self._stage = ProjectionStage(stage)
        for b in self.blocks.values():
            b.set_stage(self._stage)
        return self.stage_status()

    def stage_status(self) -> dict:
        return {
            "stage": self._stage.value,
            "loaded_layers": sorted(int(k) for k in self.blocks.keys()),
            "blocks": {k: b.stage_status() for k, b in self.blocks.items()},
        }

    def forward(
        self,
        x: torch.Tensor,
        *,
        layer: int,
        importance: Optional[torch.Tensor] = None,
        hard_keep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """单层前向：未装载/被拒层恒等；装载层按 stage 输出继承残差。

        x: [N, dim] token-first。
        """
        key = str(layer)
        if key not in self.blocks:
            return x
        b = self.blocks[key]
        decision = self.scheduler.decide(
            layer=layer,
            alignment=b.alignment_report and self.plan.alignments[layer],
            importance=importance,
            hard_keep=hard_keep,
            num_tokens=x.shape[0],
        )
        if not decision.invoke:
            return x
        out: InheritedForward = b(x)
        # 稀疏作用：只把调用结果写到被选 token（重要 token 硬保留）
        idx = decision.token_indices.to(device=x.device, dtype=torch.long)
        if idx.numel() == x.shape[0] and torch.equal(idx, torch.arange(x.shape[0], device=x.device)):
            return out.y
        y = x.clone()
        if idx.numel() > 0:
            y = y.index_copy(0, idx, out.y.index_select(0, idx))
        return y

    def schedule_report(self) -> ScheduleReport:
        return self.scheduler.schedule(
            num_layers=self.plan.num_layers,
            alignments=self.plan.alignments,
        )

    def extra_repr(self) -> str:
        return (f"dim={self.dim} stage={self._stage.value} "
                f"loaded={len(self.blocks)}/{self.plan.num_layers}")


__all__ = [
    "InheritancePlan", "build_inheritance_plan", "GCFProjection",
]
