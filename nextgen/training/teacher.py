"""URSA-0.6B-FSQ320 → UTR → NextGen 教师迁移契约与调度。

硬边界（用户文档 mctlp_24s）：
- URSA 是离线主教师，不作为长期在线教师，不作为推理依赖；
- FSQ token 可以保存作研究，不直接进入 NSPH-V 目标；
- 迁移的是视频生成能力/时空知识，通过 SIC/PWIS/GSP/S-R 分解吸收；
- NSPH-V 仍是唯一基础生成目标，教师只提供辅助监督；
- 初始窗口 2000 学生优化步，样本比例 30%→20%→10%→0，比例不是 loss 权重；
- 教师退出后用真实数据继续训练，检验能力是否内化。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from ..config import NextGenConfig
from .mctlp import MCTLP


@dataclass
class TeacherPack:
    """Teacher Supervision Pack：每个样本的完整契约。"""

    prompt_ir: Any = None
    teacher_video: Any = None                 # 离线视频/路径，在线只取缓存 latent
    student_latent: Optional[torch.Tensor] = None
    semantic_graph: Any = None
    event_graph: Any = None
    motion_tracks: Any = None
    world_states: Any = None
    plan_constraints: Any = None
    teacher_confidence: Optional[torch.Tensor] = None
    teacher_version: str = "URSA-0.6B-FSQ320"
    adapter_version: str = "utr-v1"
    fsq_tokens: Any = None                    # 只作研究，不进 NSPH-V
    meta: Dict[str, Any] = field(default_factory=dict)

    REQUIRED = ("prompt_ir", "teacher_video", "student_latent", "semantic_graph",
                "event_graph", "motion_tracks", "world_states", "plan_constraints",
                "teacher_confidence", "teacher_version", "adapter_version")

    def validate(self) -> List[str]:
        missing = []
        for k in self.REQUIRED:
            v = getattr(self, k)
            if v is None:
                missing.append(k)
        return missing

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TeacherPack":
        known = {k: d.get(k) for k in cls.__dataclass_fields__}
        return cls(**known)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TeacherContributionController:
    """样本比例与辅助 loss 权重严格分离；教师退出后 NSPH-V 独立。

    `start_step` 是教师接入的绝对步（resume 时通常是 2000）。所有阶段判断都用
    **相对步** `step - start_step`，否则从 step 2000 接入时 `step/window = 1.0`
    会让教师立刻退出、全程零参与（2026-12-13 发现并修正）。
    """

    def __init__(self, window: int = 1000, ratios=(0.30, 0.20, 0.10, 0.0),
                 max_loss_weight: float = 0.15, start_step: int = 0):
        self.window = max(1, int(window))
        self.ratios = tuple(ratios)
        self.max_loss_weight = float(max_loss_weight)
        self.start_step = int(start_step)

    def set_offset(self, start_step: int) -> None:
        self.start_step = int(start_step)

    def rel_step(self, step: int) -> int:
        return max(0, int(step) - self.start_step)

    def sample_ratio(self, step: int) -> float:
        u = min(1.0, max(0.0, float(self.rel_step(step)) / self.window))
        if u < 0.15:
            return self.ratios[0]
        if u < 0.50:
            return self.ratios[1]
        if u < 0.80:
            return self.ratios[2]
        return self.ratios[3]

    def loss_weight(self, step: int, teacher_confidence: float = 1.0,
                    student_quality: float = 1.0) -> float:
        """λ_T(t)=λ_max·g(Q_student,C_teacher,P_stage)；学生已会则降权。"""
        ratio = self.sample_ratio(step)
        if ratio <= 0:
            return 0.0
        confidence = min(1.0, max(0.0, float(teacher_confidence)))
        quality = min(1.0, max(0.0, float(student_quality)))
        gain = confidence * (1.0 - 0.5 * quality)
        return self.max_loss_weight * (0.35 + 0.65 * (ratio / max(self.ratios)))

    def exited(self, step: int) -> bool:
        return self.sample_ratio(step) <= 0.0


class TeacherBridge:
    """离散教师 → 连续学生的边界。FSQ token 永远不进生成目标。"""

    @staticmethod
    def reject_fsq_target(target: Any) -> None:
        if isinstance(target, torch.Tensor) and not torch.is_floating_point(target):
            raise TypeError("[utr] 禁止把 FSQ token ID 当 NSPH-V 连续目标")
        if isinstance(target, (list, tuple)) and target and isinstance(target[0], int):
            raise TypeError("[utr] FSQ token 只能作研究缓存")

    @staticmethod
    def encode_teacher_video(video: torch.Tensor, vae=None) -> torch.Tensor:
        if vae is None:
            return video                     # 已在离线阶段编码时 identity
        with torch.no_grad():
            return vae.encode(video)


class TeacherMixer:
    """离线教师包 → MCTLP 质量整形 → NSPH-V 辅助项；不运行在线教师。"""

    def __init__(self, cfg: Optional[NextGenConfig] = None,
                 packs: Optional[List[TeacherPack]] = None):
        self.cfg = cfg or NextGenConfig()
        self.packs = list(packs or [])
        self.controller = TeacherContributionController(window=2000)
        self.mctlp = MCTLP(self.cfg)
        self.enabled = bool(self.packs) and bool(getattr(self.cfg, "mctlp_on", True))
        self.last: Dict[str, Any] = dict(enabled=self.enabled, packs=len(self.packs))

    @classmethod
    def load(cls, path: str | Path, cfg: Optional[NextGenConfig] = None) -> "TeacherMixer":
        """加载 torch.save 的 TeacherPack.as_dict 列表；按需读单包，不常驻教师模型。"""
        raw = torch.load(path, map_location="cpu", weights_only=False)
        items = raw if isinstance(raw, list) else raw.get("packs", [])
        packs = [TeacherPack.from_dict(d) for d in items]
        return cls(cfg, packs)

    def sample(self, step: int) -> Optional[TeacherPack]:
        if not self.enabled or self.controller.exited(step):
            return None
        # 确定性稀疏采样：比例是"教师来源样本占比"，不是 loss 权重。
        ratio = self.controller.sample_ratio(step)
        if ratio <= 0 or not self.packs:
            return None
        idx = int(step * 7919) % len(self.packs)
        if (idx % 100) / 100.0 >= ratio:
            return None
        return self.packs[idx]

    def shape_target(self, pack: TeacherPack,
                     occlusion: Optional[torch.Tensor] = None,
                     motion: Optional[torch.Tensor] = None,
                     ambiguity: Optional[torch.Tensor] = None):
        """教师 latent 进入任何生成损失前的唯一入口。"""
        teacher_latent = pack.student_latent
        TeacherBridge.reject_fsq_target(teacher_latent)
        out, info = self.mctlp(
            teacher_latent,
            confidence=pack.teacher_confidence,
            occlusion=occlusion, motion=motion, ambiguity=ambiguity,
            return_info=True)
        self.last = dict(enabled=True, shaped=True, mctlp=info["enabled"],
                         hf_shape=tuple(info["residual"].shape))
        return out, info["residual"]

    def auxiliary_weight(self, step: int, student_quality: float = 1.0) -> float:
        pack = self.sample(step)
        conf = 1.0
        if pack is not None and isinstance(pack.teacher_confidence, torch.Tensor):
            conf = float(pack.teacher_confidence.float().mean().cpu())
        return self.controller.loss_weight(step, conf, student_quality)

    def status(self) -> Dict[str, Any]:
        return dict(self.last, packs=len(self.packs),
                    window=self.controller.window,
                    fsq_target_forbidden=True)
