"""HX7 · Layer 2/3/4 Projection Interface + Inherited Compute + Native Residual。

核心公式（用户方案）：
    y = x + α · P_out · F_s(P_in x)

  P_in       : PyraGate 特征 → 外部模型输入空间（解析求得，冻结）
  F_s        : 外部已训练计算块（原始权重直接保留，冻结，不蒸馏不重训）
  P_out      : 外部输出 → PyraGate 空间（解析求得，冻结）
  α          : 残差门控，初始化 0 → 接入时不改老输出
  NativeRes  : 学习外部块未覆盖的能力，零初始化

★ α=0 梯度饿死问题（用户点出，这里给出正确解法）：
  α 初始化为 0 时，∂L/∂P_in, ∂L/∂F_s, ∂L/∂P_out 全部为 0（门控乘零），
  直接训练投影/残差会梯度饿死。分三阶段：
    stage 0 "identity"   : α=0，纯恒等，仅装载，不改老输出
    stage 1 "projection" : α 提到 1，先验冻结外部块，只校准/微调投影（此时有梯度）
    stage 2 "residual"   : 冻结投影与外部块，放开 NativeRes + α 联合训练
  不直接忽略这个问题，也不假装 α=0 能训。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .alignment import AlignmentResult


class ProjectionStage(str, Enum):
    """分阶段初始化/训练（解决 α=0 梯度饿死）。"""

    IDENTITY = "identity"      # α=0，纯恒等
    PROJECTION = "projection"  # α=1，校准/训投影，外部块冻结
    RESIDUAL = "residual"      # 冻结投影+外部块，训 NativeRes + α


@dataclass
class InheritedForward:
    """前向输出 + 可审计中间量。"""

    y: torch.Tensor
    inherited: torch.Tensor   # P_out F_s(P_in x)
    residual: torch.Tensor    # NativeRes(x)
    alpha: float
    stage: str
    extra: dict = field(default_factory=dict)


class NativeResidualUnit(nn.Module):
    """Layer 4：低秩原生残差，补外部块未覆盖的能力。零初始化。

    低秩而非全秩：外部块已提供主能力，原生单元只补边角，避免参数浪费。
    零初始化保证 stage 0/1 恒等，不干扰投影校准。
    """

    def __init__(self, dim: int, rank: int = 16):
        super().__init__()
        r = max(1, min(int(rank), int(dim)))
        self.down = nn.Linear(dim, r, bias=False)
        self.up = nn.Linear(r, dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))  # 门控本身零起步
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.up.weight)
        with torch.no_grad():
            self.gate.fill_(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.gate) * self.up(F.silu(self.down(x)))


class InheritedComputeBlock(nn.Module):
    """可插拔继承计算单元：y = x + α P_out F_s(P_in x) + NativeRes(x)。

    F_s 通过构造注入（callable 或 nn.Module），本模块**不复制其权重**，
    只持有引用并冻结；P_in/P_out 来自 AlignmentResult（解析求得）。
    """

    def __init__(
        self,
        source_block: Any,
        alignment: AlignmentResult,
        *,
        dim: int,
        residual_rank: int = 16,
        alpha_init: float = 0.0,
        scale_match: bool = True,
    ):
        super().__init__()
        self.dim = int(dim)
        self.method = alignment.method
        self.alignment_report = alignment.as_dict()

        # 投影作为 buffer：可加载/保存，但不进 optimizer（解析求得，冻结）。
        self.register_buffer("pin", alignment.pin.detach().clone())
        self.register_buffer("pout", alignment.pout.detach().clone())

        # 外部计算块：持有引用 + 冻结。支持 nn.Module 或 callable。
        self.source_block = source_block if isinstance(source_block, nn.Module) else None
        self._source_callable = source_block if not isinstance(source_block, nn.Module) else None
        self._freeze_source()

        # 尺度适配（可选）：P_in 前后做 RMS 归一，缓解两侧激活尺度差异。
        self.scale_match = bool(scale_match)

        # α 门控：logit 参数化，alpha=sigmoid(logit)；stage0 冻结为 0。
        init_a = min(1.0, max(0.0, float(alpha_init)))
        import math
        logit0 = math.log(init_a / (1.0 - init_a)) if 0.0 < init_a < 1.0 else (
            20.0 if init_a >= 1.0 else -20.0
        )
        self.alpha_logit = nn.Parameter(torch.tensor(float(logit0)))

        self.native = NativeResidualUnit(dim, residual_rank)
        self.stage = ProjectionStage.IDENTITY
        self._apply_stage()

    # ---------- 冻结控制 ----------
    def _freeze_source(self) -> None:
        if self.source_block is not None:
            for p in self.source_block.parameters():
                p.requires_grad_(False)
            self.source_block.eval()

    def _set_proj_trainable(self, trainable: bool) -> None:
        # buffer 不参与梯度；如需微调投影，转为 Parameter（stage1 显式调用）。
        for name in ("pin", "pout"):
            t = getattr(self, name)
            if trainable and not isinstance(t, nn.Parameter):
                setattr(self, name, nn.Parameter(t.detach().clone()))
                # 同步删除同名 buffer
                if name in self._buffers:
                    del self._buffers[name]
            elif not trainable and isinstance(t, nn.Parameter):
                with torch.no_grad():
                    newb = t.detach().clone()
                delattr(self, name)
                self.register_buffer(name, newb)

    def set_stage(self, stage: ProjectionStage | str) -> dict:
        """切换训练阶段，返回该阶段的梯度开关状态（审计用）。"""
        self.stage = ProjectionStage(stage)
        self._apply_stage()
        return self.stage_status()

    def _apply_stage(self) -> None:
        if self.stage is ProjectionStage.IDENTITY:
            self._set_proj_trainable(False)
            self._freeze_source()
            self.alpha_logit.requires_grad_(False)
            with torch.no_grad():
                self.alpha_logit.fill_(-20.0)  # sigmoid≈0
            self.native.requires_grad_(False)
        elif self.stage is ProjectionStage.PROJECTION:
            # stage1：α≈1，投影转 Parameter 可学，外部块仍冻结，残差关。
            self._set_proj_trainable(True)
            self._freeze_source()
            self.alpha_logit.requires_grad_(False)
            with torch.no_grad():
                self.alpha_logit.fill_(20.0)  # sigmoid≈1
            self.native.requires_grad_(False)
        elif self.stage is ProjectionStage.RESIDUAL:
            # stage2：投影冻结回 buffer，外部块冻结，放开残差 + α。
            self._set_proj_trainable(False)
            self._freeze_source()
            self.alpha_logit.requires_grad_(True)
            self.native.requires_grad_(True)

    def stage_status(self) -> dict:
        return {
            "stage": self.stage.value,
            "alpha": self.alpha,
            "proj_trainable": isinstance(self.pin, nn.Parameter),
            "source_frozen": (
                all(not p.requires_grad for p in self.source_block.parameters())
                if self.source_block is not None else True
            ),
            "native_trainable": any(p.requires_grad for p in self.native.parameters()),
        }

    @property
    def alpha(self) -> float:
        return float(torch.sigmoid(self.alpha_logit.detach()).item())

    # ---------- 前向 ----------
    def _source_forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.source_block is not None:
            return self.source_block(z)
        if self._source_callable is not None:
            return self._source_callable(z)
        # 无外部块：继承项为零，只剩原生残差（Native-First 降级）
        return torch.zeros_like(z)

    def forward(self, x: torch.Tensor) -> InheritedForward:
        d_p = self.pin.shape[0]
        d_s = self.pin.shape[1]
        if x.shape[-1] != d_p:
            raise ValueError(f"输入末维 {x.shape[-1]} != PyraGate 维 {d_p}")
        z = x @ self.pin  # [..., d_s]
        if self.scale_match:
            z = F.rms_norm(z, (d_s,))
        s = self._source_forward(z)
        if s.shape[-1] != d_s:
            raise ValueError(f"外部块输出末维 {s.shape[-1]} != {d_s}")
        inherited = s @ self.pout  # [..., d_p]
        residual = self.native(x)
        a = float(torch.sigmoid(self.alpha_logit).item())
        y = x + a * inherited + residual
        return InheritedForward(
            y=y, inherited=inherited, residual=residual,
            alpha=a, stage=self.stage.value,
        )

    def extra_repr(self) -> str:
        return (f"dim={self.dim} method={self.method} stage={self.stage.value} "
                f"alpha={self.alpha:.4g} accepted={self.alignment_report.get('accepted')}")


__all__ = [
    "ProjectionStage", "InheritedForward", "NativeResidualUnit",
    "InheritedComputeBlock",
]
