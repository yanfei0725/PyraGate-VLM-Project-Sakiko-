"""HX5 · GCF-2 / A —— Knowledge Fabric（预训练知识基底，FINE 风格）。

核心公式（跨层共享 U_*/V_*，层级轻量系数 Sigma_l，可含多个尺度/功能基底 bank）::

    z_b     = V_b^top x                      # [..., r]
    W_l x   = sum_b U_b (Sigma_{l,b} odot z_b)

即 ``W_l = U_* (Sigma_l odot (V_*^top x))``。U_*/V_* 在所有层共享；每层只训练
一个轻量对角系数 Sigma_l。默认零起步：Sigma_l = 0 => W_l x = 0，作为残差支路
接入时不改老输出。

冻结/分阶段解冻：basis（U/V）与 coefficients（Sigma）分开控制，支持按层冻结
Sigma（通过梯度掩码），以及 stage 0/1/2 的渐进式解冻。

权重迁移入口：本交付 **不提供任何真实预训练权重**。这里只给出接口、形状/
分布/分辨率/任务兼容校验和迁移计划。明确禁止"照抄即生成"式的假承诺：
迁移权重必须经过目标 VAE/latent 分布/输入分辨率/生成任务适配，并在正式视频
训练前做表示预热；外部论文的倍数不可当 PyraGate 预期。

import 无副作用，不实例化任何权重，不接老前向。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 迁移边界声明（硬约束：不提供真权重、禁止不实承诺）
# ---------------------------------------------------------------------------
NO_PRETRAINED_WEIGHTS: bool = True

MIGRATION_NOTICE: str = (
    "本交付不提供任何真实预训练生成权重；Knowledge Fabric 的 U_*/V_*/Sigma_l "
    "默认零/恒等起步，接入不改老输出。权重迁移仅提供接口与形状兼容校验，"
    "必须经目标 VAE / latent 分布 / 输入分辨率 / 生成任务适配，并在正式训练前"
    "做 Masked-Latent-Modeling 表示预热。严禁'照抄即生成'的假承诺：外部报告的"
    "FINE/FRG/TREAD/USP/ERW 倍数来自不同数据集与模型，不可相乘，不作为 PyraGate 预期。"
)

STRUCTURE_TRANSFER_ITEMS: Tuple[str, ...] = (
    "multiscale_image_generation_basis",
    "low_to_high_frequency_transform",
    "vae_latent_generation_representation",
    "early_generation_layer_weights",
    "video_extendable_spatial_transform",
    "NOT_dino_understanding_features",
)


class MigrationShapeError(ValueError):
    """权重迁移源与目标 Knowledge Fabric 不兼容。"""


@dataclass
class TargetSpec:
    """目标生成栈的适配约束。迁移前必须逐项匹配。"""

    task: str = "video_generation"
    latent_channels: int = 4
    spatial_resolution: Tuple[int, int] = (256, 256)
    vae_version: str = "unknown"
    dtype: str = "bfloat16"

    def matches(self, other: "TargetSpec") -> bool:
        return (
            self.task == other.task
            and self.latent_channels == other.latent_channels
            and tuple(self.spatial_resolution) == tuple(other.spatial_resolution)
            and self.vae_version == other.vae_version
        )


@dataclass
class WeightSourceSpec:
    """外部预训练**生成**模型的迁移源描述（仅元数据与形状，不含权重数值）。"""

    name: str
    kind: str  # "full_weight" | "factored"
    shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    task: str = "image_generation"
    latent_channels: int = 4
    spatial_resolution: Tuple[int, int] = (256, 256)
    vae_version: str = "unknown"
    num_layers: int = 1

    def as_target(self) -> TargetSpec:
        return TargetSpec(
            task=self.task,
            latent_channels=self.latent_channels,
            spatial_resolution=tuple(self.spatial_resolution),
            vae_version=self.vae_version,
        )


@dataclass
class CompatibilityReport:
    ok: bool
    reasons: List[str] = field(default_factory=list)
    suggested_rank: Optional[int] = None
    source_kind: str = ""

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "reasons": list(self.reasons),
            "suggested_rank": self.suggested_rank,
            "source_kind": self.source_kind,
        }


@dataclass
class MigrationPlan:
    """仅描述迁移步骤，不携带也不写入任何权重。"""

    source_name: str
    target_rank: int
    target_layers: int
    steps: List[str] = field(default_factory=list)
    notice: str = MIGRATION_NOTICE
    validated: bool = False


# ---------------------------------------------------------------------------
# FINE 风格知识分解模块
# ---------------------------------------------------------------------------
class FINEKnowledgeFabric(nn.Module):
    """跨层共享基底 + 层级轻量系数的知识分解模块。

    Args:
        d_in: 输入通道（应与目标 latent channels 对齐）。
        d_out: 输出通道。
        rank: 共享基底秩 r（保留足够表达秩，可 >1 个 bank）。
        num_layers: 层数 L（每层一个 Sigma_l）。
        num_banks: 不同尺度/功能的共享基底数量 B。
        init_mode: ``"zero"``（默认，残差零起步）或 ``"identity"``（替换路径恒等起步）。
        target_spec: 迁移适配约束；仅用于迁移校验，不参与前向。
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        rank: int,
        num_layers: int = 1,
        num_banks: int = 1,
        init_mode: str = "zero",
        target_spec: Optional[TargetSpec] = None,
    ) -> None:
        super().__init__()
        if d_in <= 0 or d_out <= 0 or rank <= 0 or num_layers <= 0 or num_banks <= 0:
            raise ValueError("d_in/d_out/rank/num_layers/num_banks 必须为正整数")
        if init_mode not in ("zero", "identity"):
            raise ValueError("init_mode 只能是 'zero' 或 'identity'")

        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.rank = int(rank)
        self.num_layers = int(num_layers)
        self.num_banks = int(num_banks)
        self.init_mode = init_mode
        self.target_spec = target_spec or TargetSpec(latent_channels=d_in)

        self.U = nn.Parameter(torch.zeros(self.num_banks, self.d_out, self.rank))
        self.V = nn.Parameter(torch.zeros(self.num_banks, self.d_in, self.rank))
        self.sigma = nn.Parameter(torch.zeros(self.num_layers, self.num_banks, self.rank))

        self._frozen_layers: set = set()
        self._frozen_basis: bool = False
        self._frozen_coefficients: bool = False
        # 对 Sigma 施加按层梯度掩码，实现逐层冻结（sigma 是单一 Parameter）。
        self._register_sigma_grad_mask()

        self.reset_parameters(init_mode)

    # -------------------------- 初始化 --------------------------
    def reset_parameters(self, init_mode: Optional[str] = None) -> None:
        mode = init_mode or self.init_mode
        with torch.no_grad():
            self.U.zero_()
            self.V.zero_()
            self.sigma.zero_()
            if mode == "identity":
                # 构造确定性的（近似）恒等基：给 U/V 的对角前 r 维置 1，
                # Sigma=1 时 W_l x ≈ x（不足维度零填充）。
                k = min(self.d_in, self.d_out, self.rank)
                for b in range(self.num_banks):
                    for i in range(k):
                        self.V[b, i, i] = 1.0
                        self.U[b, i, i] = 1.0
                self.sigma.fill_(1.0)
        self.init_mode = mode

    # -------------------------- 前向 --------------------------
    def forward(self, x: torch.Tensor, layer: int = 0) -> torch.Tensor:
        """``W_l x = sum_b U_b (Sigma_{l,b} odot (V_b^top x))``。

        x: ``[..., d_in]`` -> out: ``[..., d_out]``。零起步时输出恒为 0。
        """
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer={layer} 超出 [0, {self.num_layers})")
        z = torch.einsum("...i,bir->...br", x, self.V)      # [..., B, r]
        z = z * self.sigma[layer]                            # [..., B, r]
        out = torch.einsum("...br,bor->...o", z, self.U)    # [..., d_out]
        return out

    def forward_layers(
        self, x: torch.Tensor, layers: Optional[Sequence[int]] = None
    ) -> List[torch.Tensor]:
        if layers is None:
            layers = range(self.num_layers)
        return [self.forward(x, int(l)) for l in layers]

    @torch.no_grad()
    def effective_weight(self, layer: int = 0) -> torch.Tensor:
        """返回该层等效稠密权重 ``[d_out, d_in]``（仅供检查，不用于前向）。"""
        w = torch.einsum("boa,bia->boia", self.U, self.V)    # [B, d_out, d_in, r]
        s = self.sigma[layer].reshape(self.num_banks, 1, 1, self.rank)
        return (w * s).sum(dim=(0, 3))

    # -------------------------- 冻结 / 解冻 --------------------------
    def _register_sigma_grad_mask(self) -> None:
        def _mask(grad: torch.Tensor) -> torch.Tensor:
            mask = torch.ones_like(grad)
            for l in self._frozen_layers:
                mask[l] = 0.0
            return grad * mask

        self.sigma.register_hook(_mask)

    def freeze_basis(self, freeze: bool = True) -> None:
        self._frozen_basis = bool(freeze)
        self.U.requires_grad_(not self._frozen_basis)
        self.V.requires_grad_(not self._frozen_basis)

    def freeze_coefficients(self, freeze: bool = True) -> None:
        self._frozen_coefficients = bool(freeze)
        # 逐层掩码优先；整体冻结时直接置 requires_grad=False。
        self.sigma.requires_grad_(not self._frozen_coefficients)

    def freeze_layers(self, layers: Iterable[int], freeze: bool = True) -> None:
        for l in layers:
            if not 0 <= l < self.num_layers:
                raise IndexError(f"layer={l} 超出 [0, {self.num_layers})")
            if freeze:
                self._frozen_layers.add(int(l))
            else:
                self._frozen_layers.discard(int(l))

    def freeze_all(self) -> None:
        self.freeze_basis(True)
        self.freeze_coefficients(True)
        self.freeze_layers(range(self.num_layers), True)

    def unfreeze_all(self) -> None:
        self.freeze_basis(False)
        self.freeze_coefficients(False)
        self.freeze_layers(range(self.num_layers), False)

    def set_stage(self, stage: int) -> dict:
        """分阶段解冻：0=全冻结；1=仅层级系数训练；2=基底+系数全训练。"""
        if stage == 0:
            self.freeze_all()
        elif stage == 1:
            self.freeze_basis(True)
            self.freeze_coefficients(False)
            self.freeze_layers(range(self.num_layers), False)
        elif stage == 2:
            self.unfreeze_all()
        else:
            raise ValueError("stage 只能是 0/1/2")
        return {
            "stage": int(stage),
            "basis_frozen": self._frozen_basis,
            "coefficients_frozen": self._frozen_coefficients,
            "frozen_layers": sorted(self._frozen_layers),
            "trainable": self.trainable_param_count(),
            "frozen": self.frozen_param_count(),
        }

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def frozen_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if not p.requires_grad]

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def frozen_param_count(self) -> int:
        return sum(p.numel() for p in self.frozen_parameters())

    @property
    def frozen_layers(self) -> Tuple[int, ...]:
        return tuple(sorted(self._frozen_layers))


# 兼容别名
KnowledgeFabric = FINEKnowledgeFabric


# ---------------------------------------------------------------------------
# 权重迁移入口：接口 + 校验 + 计划（不含真权重）
# ---------------------------------------------------------------------------
def validate_weight_source(
    fabric: FINEKnowledgeFabric, source: WeightSourceSpec
) -> CompatibilityReport:
    """对迁移源做形状 / 分布 / 分辨率 / 任务兼容性校验（不接触任何权重数值）。"""
    reasons: List[str] = []
    target = fabric.target_spec
    src = source.as_target()

    # 任务/VAE/latent/分辨率适配（"必须是生成知识，不是理解特征"）。
    if src.task != target.task:
        reasons.append(
            f"任务不匹配: source={src.task}, target={target.task}（禁止迁移理解特征冒充生成知识）"
        )
    if src.vae_version != target.vae_version:
        reasons.append(
            f"VAE 版本不匹配: source={src.vae_version}, target={target.vae_version}"
        )
    if src.latent_channels != fabric.d_in or target.latent_channels != fabric.d_in:
        reasons.append(
            f"latent 通道不匹配: source={src.latent_channels}, fabric.d_in={fabric.d_in}"
        )
    if tuple(src.spatial_resolution) != tuple(target.spatial_resolution):
        reasons.append(
            f"输入分辨率不匹配: source={src.spatial_resolution}, target={target.spatial_resolution}"
        )

    suggested_rank: Optional[int] = fabric.rank
    if source.kind == "full_weight":
        wshape = source.shapes.get("W")
        if wshape is None or len(wshape) not in (2, 3):
            reasons.append("full_weight 源必须提供 shapes['W']=(d_out,d_in) 或 (L,d_out,d_in)")
        else:
            if len(wshape) == 2:
                d_out, d_in = wshape
                layers = 1
            else:
                layers, d_out, d_in = wshape
            if d_out != fabric.d_out or d_in != fabric.d_in:
                reasons.append(
                    f"W 形状不匹配: 源 ({d_out},{d_in}) vs 目标 ({fabric.d_out},{fabric.d_in})"
                )
            if layers < fabric.num_layers:
                reasons.append(f"源层数 {layers} < 目标层数 {fabric.num_layers}")
            suggested_rank = min(fabric.rank, d_in, d_out)
    elif source.kind == "factored":
        ushape = source.shapes.get("U")
        vshape = source.shapes.get("V")
        if ushape is None or vshape is None:
            reasons.append("factored 源必须提供 shapes['U'] 与 shapes['V']")
        else:
            # 接受 (B,d_out,r)/(B,d_in,r) 或 (d_out,r)/(d_in,r)。
            u_rank = ushape[-1]
            v_rank = vshape[-1]
            if u_rank != fabric.rank or v_rank != fabric.rank:
                reasons.append(
                    f"基底秩不匹配: 源 U/V rank=({u_rank},{v_rank}), 目标 rank={fabric.rank}"
                )
            if ushape[-2] != fabric.d_out:
                reasons.append(f"U 输出维不匹配: {ushape[-2]} vs {fabric.d_out}")
            if vshape[-2] != fabric.d_in:
                reasons.append(f"V 输入维不匹配: {vshape[-2]} vs {fabric.d_in}")
    else:
        reasons.append(f"未知迁移源类型: {source.kind}（应为 full_weight/factored）")

    sshape = source.shapes.get("sigma")
    if sshape is not None and sshape[-1] != fabric.rank:
        reasons.append(f"Sigma 秩不匹配: {sshape[-1]} vs {fabric.rank}")

    return CompatibilityReport(
        ok=len(reasons) == 0,
        reasons=reasons,
        suggested_rank=suggested_rank,
        source_kind=source.kind,
    )


def build_migration_plan(
    fabric: FINEKnowledgeFabric, source: WeightSourceSpec
) -> MigrationPlan:
    """构建迁移计划（仅步骤描述，绝不生产或写入权重）。不兼容则抛错。"""
    report = validate_weight_source(fabric, source)
    if not report.ok:
        raise MigrationShapeError(
            "权重迁移形状/适配校验失败: " + "; ".join(report.reasons)
        )
    steps: List[str] = [
        "verify_source_is_generative_not_understanding_features",
        "adapt_to_target_vae_latent_distribution_and_input_resolution",
        "decompose_to_shared_basis_U_V_via_svd"
        if source.kind == "full_weight"
        else "map_factored_U_V_to_shared_basis",
        "map_source_layers_to_per_layer_sigma_l",
        "warmup_representation_with_masked_latent_modeling",
        "progressive_unfreeze_stage_0_to_2",
    ]
    return MigrationPlan(
        source_name=source.name,
        target_rank=report.suggested_rank or fabric.rank,
        target_layers=fabric.num_layers,
        steps=steps,
        validated=True,
    )


def apply_migrated_weights(*args, **kwargs):  # noqa: D401
    """显式不可用：本交付不提供真实预训练权重，拒绝"照抄即生成"。"""
    raise NotImplementedError(
        "HX5/GCF-2 不携带任何真实预训练生成权重。请先在外部完成权重来源审计、"
        "目标 VAE/latent/分辨率/任务适配与表示预热，再用你自己的权重加载器注入；"
        + MIGRATION_NOTICE
    )


__all__ = [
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
]
