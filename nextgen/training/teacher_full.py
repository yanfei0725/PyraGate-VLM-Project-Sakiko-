"""教师文档 `思考了24s.docx` 完整链路：UTR 四级监督 + 四 Adapter + 质量过滤 + 缓存版本 + Curriculum + Exit。

对应文档 §4.1/§4.3/§4.4：
- 教师 URSA-0.6B-FSQ320 离线、冻结；FSQ token 永不进 NSPH-V 连续目标。
- 四个 Adapter：Video / Semantic / Temporal / Representation（后者可选）。
- 四级辅助目标：L_sem= D(IR_S,IR_T) / L_temp= D(Δh_S,Δh_T) /
  L_world= D(G_S,G_T)+D(C_S,C_T) / L_video= D_latent(z_S,z_T)。
- 权重有界、随阶段/质量/状态变化；后期退出；NSPH-V 仍是唯一基础目标。
- S/R 双链各有独立教师监督目标，不能共用同一连续目标把两链拉成一条。
- Teacher Pack 可缓存复用，teacher_version/adapter_version 变化即失效。

硬规则：
- 热路径无 .item() / GPU→CPU 同步；所有 gate 是张量。
- 默认开 + 可回滚（PYRAGATE_NG_TEACHER_FULL=0 退回旧 TeacherMixer 单路 video 监督）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import NextGenConfig
from .teacher import TeacherPack, TeacherBridge, TeacherContributionController


# ---------------------------------------------------------------- 四 Adapter
class VideoAdapter(nn.Module):
    """教师视频/已编码 latent → 学生 latent 空间（学生 VAE 编码离线已做）。"""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, z_teacher: torch.Tensor) -> torch.Tensor:
        z = z_teacher.float()
        orig_shape = tuple(z.shape)
        target_dim = self.proj[0].in_features
        flat = z.reshape(-1, z.shape[-1])
        if flat.shape[-1] != target_dim:
            flat = F.adaptive_avg_pool1d(flat.unsqueeze(1), target_dim).squeeze(1)
        out = self.norm(self.proj(flat) + flat)
        return out.reshape(*orig_shape[:-1], out.shape[-1])


class SemanticAdapter(nn.Module):
    """实体/属性/空间关系/事件图 → 学生 IR 特征向量（不用 CLIP）。"""

    def __init__(self, dim: int, n_rel: int = 9):
        super().__init__()
        self.rel_emb = nn.Embedding(n_rel, 32)
        self.proj = nn.Sequential(nn.Linear(64 + 32, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, ir_features: torch.Tensor) -> torch.Tensor:
        """ir_features: [B, 64] 结构化特征；关系类型从末尾取索引。"""
        x = ir_features.float()
        if x.shape[-1] < 64:
            x = F.pad(x, (0, 64 - x.shape[-1]))
        x = x[..., :64]
        # 关系类型索引：从 IR 特征首维离散化；始终压成与 x 相同的维数
        rel_idx = (x[..., :1].abs() * 8).long().clamp(0, self.rel_emb.num_embeddings - 1)
        r = self.rel_emb(rel_idx)
        if r.dim() == x.dim() + 1:
            r = r.squeeze(-2)
        return self.proj(torch.cat([x, r], dim=-1))


class TemporalAdapter(nn.Module):
    """相邻帧一阶/二阶差分，D(Δh_S,Δh_T)，不强制逐像素复制。"""

    @staticmethod
    def forward(h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if h.shape[2] < 2:
            z = h.sum() * 0.0
            return z, z
        d1 = h[:, :, 1:] - h[:, :, :-1]
        d2 = (h[:, :, 2:] - 2 * h[:, :, 1:-1] + h[:, :, :-2]) if h.shape[2] >= 3 else d1
        return d1, d2


class RepresentationAdapter(nn.Module):
    """可选：教师内部特征 h_T^(k) → 学生特征空间 h_S^(j)。默认不用（无稳定接口）。"""

    def __init__(self, dim: int):
        super().__init__()
        self.enabled = False     # 文档明确：先视频+结构迁移，特征通道可选
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, h_teacher: torch.Tensor) -> torch.Tensor:
        return self.proj(h_teacher.float())


# ---------------------------------------------------------------- 质量过滤
class TeacherQualityFilter:
    """离线质量门：教师置信度低 / 世界状态不一致的样本不进 Pack。全程无同步。"""

    @staticmethod
    def score(confidence: torch.Tensor, world_ok: torch.Tensor) -> torch.Tensor:
        c = confidence.float().clamp(0.0, 1.0).mean()
        w = world_ok.float().clamp(0.0, 1.0).mean()
        return 0.7 * c + 0.3 * w

    @staticmethod
    def accept(score: torch.Tensor, threshold: float = 0.45) -> torch.Tensor:
        return (score >= float(threshold)).float()   # 1-d tensor，不做 .item()


# ---------------------------------------------------------------- 缓存/版本
class TeacherPackCache:
    """Teacher Pack 缓存；teacher_version/adapter_version 任一变化即全部失效。"""

    def __init__(self, teacher_version: str, adapter_version: str):
        self.key = (str(teacher_version), str(adapter_version))
        self._items: Dict[int, TeacherPack] = {}
        self._hits = 0
        self._misses = 0

    def valid_key(self, teacher_version: str, adapter_version: str) -> bool:
        return self.key == (str(teacher_version), str(adapter_version))

    def put(self, idx: int, pack: TeacherPack) -> None:
        self._items[int(idx)] = pack

    def get(self, idx: int) -> Optional[TeacherPack]:
        p = self._items.get(int(idx))
        if p is None:
            self._misses += 1
        else:
            self._hits += 1
        return p

    def invalidate(self) -> None:
        self._items.clear()

    def status(self) -> Dict[str, Any]:
        return dict(hits=self._hits, misses=self._misses, size=len(self._items), key=self.key)


# ---------------------------------------------------------------- Curriculum
@dataclass
class TeacherStage:
    start: int
    end: int
    sem: float
    temp: float
    world: float
    video: float
    ratio: float


class TeacherCurriculum:
    """四级监督分阶段引入，权重有界且后期退出。

    阶段边界按 `window` 的**相对步**生成，配合 `set_offset(start_step)` 使用。
    旧的绝对步 STAGES（0/500/1000/2000）在从 step 2000 续训时会让教师当场退出，
    这是 2026-12-13 定位到的静默失效点，已改为相对步。
    """

    def __init__(self, window: int = 1000):
        w = max(4, int(window))
        self.window = w
        self.start_step = 0
        self.STAGES = (
            TeacherStage(0,        w // 4, 0.10, 0.00, 0.00, 0.15, 0.30),
            TeacherStage(w // 4,   w // 2, 0.08, 0.05, 0.03, 0.12, 0.20),
            TeacherStage(w // 2,   w,      0.05, 0.04, 0.03, 0.08, 0.10),
            TeacherStage(w,    10**9,      0.0,  0.0,  0.0,  0.0,  0.0),
        )

    def set_offset(self, start_step: int) -> None:
        self.start_step = int(start_step)

    def rel_step(self, step: int) -> int:
        return max(0, int(step) - self.start_step)

    def stage(self, step: int) -> TeacherStage:
        r = self.rel_step(step)
        for s in self.STAGES:
            if s.start <= r < s.end:
                return s
        return self.STAGES[-1]

    @staticmethod
    def bounded(x: float) -> float:
        return max(0.0, min(0.2, float(x)))


# ---------------------------------------------------------------- Exit 诊断
class TeacherExitDiagnostic:
    """监测学生独立性：教师辅助贡献占比持续下降才允许彻底退出。"""

    def __init__(self, window: int = 50, threshold: float = 0.05):
        self.window = int(window)
        self.threshold = float(threshold)
        self.history: List[float] = []

    def update(self, aux_fraction: float) -> None:
        self.history.append(float(aux_fraction))
        if len(self.history) > self.window:
            self.history.pop(0)

    @property
    def independent(self) -> bool:
        if len(self.history) < self.window // 2:
            return False
        return sum(self.history[-self.window:]) / len(self.history[-self.window:]) < self.threshold

    def status(self) -> Dict[str, Any]:
        return dict(n=len(self.history), independent=self.independent,
                    mean=(sum(self.history) / len(self.history)) if self.history else 0.0)


# ---------------------------------------------------------------- 四级监督
class TeacherLosses(nn.Module):
    """L_sem / L_temp / L_world / L_video，全部有界；S/R 双链独立目标。"""

    def __init__(self, cfg, dim: int = 64):
        super().__init__()
        self.dim = int(dim)
        self.video_adapter = VideoAdapter(int(getattr(cfg, "hidden_dim", 2304)))
        self.sem_adapter = SemanticAdapter(self.dim)
        self.repr_adapter = RepresentationAdapter(self.dim)
        self.on = bool(getattr(cfg, "teacher_full_on", True))

    @staticmethod
    def _d(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        t = target.to(pred.device, pred.dtype).detach()
        return F.mse_loss(pred.float(), t.float())

    def forward(self, student: Dict[str, torch.Tensor], teacher: Dict[str, torch.Tensor],
                stage: TeacherStage, quality: torch.Tensor,
                strand: str = "s") -> Dict[str, torch.Tensor]:
        """student/teacher 各含 latent[z] / ir[f] / world[f] / causal[f]。

        strand='s' 用 structure 侧监督，'r' 用 appearance/motion 侧监督，
        两链目标独立，不共用同一连续目标。
        """
        if not self.on:
            zero = next(iter(student.values())).sum() * 0.0
            return dict(sem=zero, temp=zero, world=zero, video=zero, total=zero)
        gate = quality.float().clamp(0.0, 1.0).reshape(())
        z_s = student.get("latent")
        z_t = teacher.get("latent")
        out: Dict[str, torch.Tensor] = {}
        # L_video：教师 latent 经 Video Adapter 进学生空间
        if z_s is not None and z_t is not None:
            zt = self.video_adapter(z_t)
            if zt.shape == z_s.shape:
                out["video"] = self._d(z_s.float(), zt.float())
            else:
                # 形状不一致时各自全局池化到标量，不硬广播
                sp = z_s.float().mean()
                tp = zt.float().mean()
                out["video"] = self._d(sp.reshape(1, 1), tp.reshape(1, 1))
        else:
            out["video"] = (z_s.sum() * 0.0) if z_s is not None else torch.zeros(())
        # L_temp：一阶/二阶差分（S 链重结构、R 链重运动）
        if z_s is not None and z_t is not None and z_s.dim() >= 4 and z_s.shape[2] >= 2:
            d1s, d2s = TemporalAdapter.forward(z_s.float())
            d1t, d2t = TemporalAdapter.forward(z_t.float())
            w2 = 0.3 if strand == "s" else 0.7    # R 链更重运动
            out["temp"] = (1.0 - w2) * self._d(d1s, d1t) + w2 * self._d(d2s, d2t)
        else:
            out["temp"] = (z_s.sum() * 0.0) if z_s is not None else torch.zeros(())
        # L_sem：IR 结构（Semantic Adapter）
        if student.get("ir") is not None and teacher.get("ir") is not None:
            out["sem"] = self._d(self.sem_adapter(student["ir"]),
                                 self.sem_adapter(teacher["ir"]))
        else:
            out["sem"] = out["video"] * 0.0
        # L_world：对象/事件关系 + 因果约束
        if student.get("world") is not None and teacher.get("world") is not None:
            g = self._d(student["world"], teacher["world"])
        else:
            g = out["video"] * 0.0
        if student.get("causal") is not None and teacher.get("causal") is not None:
            c = self._d(student["causal"], teacher["causal"])
        else:
            c = out["video"] * 0.0
        out["world"] = 0.5 * (g + c)
        ws = dict(s=(stage.sem, stage.temp, stage.world, stage.video),
                  r=(stage.sem * 0.5, stage.temp * 1.5, stage.world, stage.video * 0.5))
        k = ws.get(strand, ws["s"])
        out["total"] = gate * (TeacherCurriculum.bounded(k[0]) * out["sem"]
                               + TeacherCurriculum.bounded(k[1]) * out["temp"]
                               + TeacherCurriculum.bounded(k[2]) * out["world"]
                               + TeacherCurriculum.bounded(k[3]) * out["video"])
        return out


# ---------------------------------------------------------------- 门面
class TeacherSystem(nn.Module):
    """UTR 完整门面：离线 Pack → 四 Adapter → 四监督 → curriculum → exit。"""

    def __init__(self, cfg: NextGenConfig, packs: Optional[List[TeacherPack]] = None,
                 window: int = 1000, start_step: int = 0):
        super().__init__()
        self.cfg = cfg
        self.packs = list(packs or [])
        self.window = max(4, int(window))
        self.start_step = int(start_step)
        self.controller = TeacherContributionController(
            window=self.window, start_step=self.start_step)
        self.curriculum = TeacherCurriculum(window=self.window)
        self.curriculum.set_offset(self.start_step)
        self.cache = TeacherPackCache("URSA-0.6B-FSQ320", "utr-v2")
        self.quality = TeacherQualityFilter()
        self.losses = TeacherLosses(cfg)
        self.exit_diag = TeacherExitDiagnostic()
        if self.packs:
            self.cache = TeacherPackCache(self.packs[0].teacher_version,
                                          self.packs[0].adapter_version)
            for i, p in enumerate(self.packs):
                self.cache.put(i, p)
        self.enabled = bool(self.packs) and bool(getattr(cfg, "teacher_full_on", True))
        self.last: Dict[str, Any] = dict(enabled=self.enabled, packs=len(self.packs))

    def load_packs(self, packs: List[TeacherPack]) -> None:
        self.packs = list(packs)
        self.enabled = bool(self.packs)
        for i, p in enumerate(self.packs):
            self.cache.put(i, p)

    def set_offset(self, start_step: int) -> None:
        """教师接入的绝对步；阶段与占比全部按相对步算。"""
        self.start_step = int(start_step)
        self.controller.set_offset(start_step)
        self.curriculum.set_offset(start_step)

    @classmethod
    def from_mixer(cls, mixer, cfg: NextGenConfig,
                   window: int = 1000, start_step: int = 0) -> "TeacherSystem":
        ts = cls(cfg, mixer.packs, window=window, start_step=start_step)
        if mixer.packs and not ts.cache.valid_key(
                mixer.packs[0].teacher_version, mixer.packs[0].adapter_version):
            ts.cache = TeacherPackCache(mixer.packs[0].teacher_version,
                                        mixer.packs[0].adapter_version)
        for i, p in enumerate(mixer.packs):
            ts.cache.put(i, p)
        return ts

    def sample(self, step: int) -> Optional[TeacherPack]:
        if not self.enabled or self.controller.exited(step) or self.exit_diag.independent:
            return None
        ratio = self.curriculum.stage(step).ratio
        idx = int(step * 7919) % max(1, len(self.packs))
        if (idx % 100) / 100.0 >= ratio:
            return None
        pack = self.cache.get(idx) or (self.packs[idx] if self.packs else None)
        if pack is None:
            return None
        if not self.cache.valid_key(pack.teacher_version, pack.adapter_version):
            self.cache.invalidate()
            return None
        return pack

    def quality_score(self, pack: TeacherPack, world_ok: Optional[torch.Tensor] = None) -> torch.Tensor:
        conf = pack.teacher_confidence if isinstance(pack.teacher_confidence, torch.Tensor) \
            else torch.ones(1)
        wok = world_ok if world_ok is not None else torch.ones(1)
        return self.quality.score(conf, wok)

    def supervise(self, student: Dict[str, torch.Tensor], pack: TeacherPack,
                  step: int, world_ok: Optional[torch.Tensor] = None,
                  strand: str = "s") -> Dict[str, torch.Tensor]:
        """教师监督唯一入口：FSQ target 先被拒，再走四 Adapter + 四级目标。"""
        TeacherBridge.reject_fsq_target(pack.student_latent)
        stage = self.curriculum.stage(step)
        q = self.quality_score(pack, world_ok)
        accept = self.quality.accept(q)
        # 非张量字段（dict/list/空）不送进 Adapter，按缺失处理（记 0）
        def t_or_none(v):
            return v if isinstance(v, torch.Tensor) else None

        teacher = dict(latent=t_or_none(pack.student_latent),
                       ir=t_or_none(pack.semantic_graph),
                       world=t_or_none(pack.world_states),
                       causal=t_or_none(pack.plan_constraints))
        out = self.losses(student, teacher, stage, q * accept, strand=strand)
        return out

    def exit_check(self, base_loss: torch.Tensor, aux_total: torch.Tensor) -> Dict[str, Any]:
        """每 step 一次合并同步取回占比，更新独立性诊断（不进热路径）。"""
        with torch.no_grad():
            frac = (aux_total.detach().float().abs().mean()
                    / base_loss.detach().float().abs().mean().clamp_min(1e-6))
            self.exit_diag.update(float(frac.cpu()))
        st = self.exit_diag.status()
        self.last = dict(self.last, curriculum=self.curriculum.stage(len(self.exit_diag.history)),
                         cache=self.cache.status(), exit=st)
        return st

    def status(self) -> Dict[str, Any]:
        return dict(self.last, packs=len(self.packs), enabled=self.enabled,
                    cache=self.cache.status(), exit=self.exit_diag.status(),
                    fsq_target_forbidden=True, four_adapters=True)
