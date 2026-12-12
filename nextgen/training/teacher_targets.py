"""离线教师 target 存储 + λ 退火蒸馏（残差旁支的训练侧实现）。

设计约束（2026-12-13 用户钦定）：
  1. **教师绝不在训练时进显存**：两个教师（WAN2.2-5B 出画面、URSA-0.6B 出语义）
     都只以预生成张量形式存在。训练进程里没有教师模型，显存增量≈0。
  2. **两个教师不同时叠加**：它们在不同离线阶段各自跑一次，产物落盘后互不影响。
  3. **必须按样本对齐**：旧 `TeacherPack` 用 `idx = step*7919 % len(packs)` 取包，
     和 sampler 当前 batch 毫无关系，蒸馏的是别的样本——这是"蒸馏从未跑成"的根因。
     这里改为按文件 stem 索引，`b2_000123.pt` 只对 `b2_000123` 的教师 target。
  4. **窗口 1000 步**（不是旧的 2000），且阶段/退火都按**相对接入步**算，
     否则从 step 2000 续训时 `step/window=1.0` 会让教师当场退出。

退火形式：λ(t) = λ_max · 0.5·(1 + cos(π·u))，u = (step-start)/window，1→0。
λ 只乘在**蒸馏项**上，NSPH-V 基础目标永远是学生自己学真值，梯度不被教师掐死。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F


class TeacherTargetStore:
    """按 stem 索引的离线教师 target；训练时零教师模型驻留。"""

    def __init__(self, root: str | Path, window: int = 1000, start_step: int = 0,
                 lam_max: float = 0.15, video_w: float = 1.0, sem_w: float = 0.3,
                 device: Optional[torch.device] = None):
        self.root = Path(root)
        self.video_dir = self.root / "video"
        self.sem_path = self.root / "semantic.pt"
        self.window = max(1, int(window))
        self.start_step = int(start_step)
        self.lam_max = float(lam_max)
        self.video_w = float(video_w)
        self.sem_w = float(sem_w)
        self.device = device
        self._sem_index: Optional[Dict[str, int]] = None
        self._sem_feat: Optional[torch.Tensor] = None
        self.stats = dict(video_hits=0, video_miss=0, sem_hits=0, sem_miss=0,
                          lam_calls=0)

    # ------------------------------------------------------------ 能力探测
    @property
    def has_video(self) -> bool:
        return self.video_dir.is_dir() and any(self.video_dir.glob("*.pt"))

    @property
    def has_semantic(self) -> bool:
        return self.sem_path.is_file()

    @property
    def enabled(self) -> bool:
        return self.has_video or self.has_semantic

    def set_offset(self, start_step: int) -> None:
        self.start_step = int(start_step)

    # ------------------------------------------------------------ 退火
    def rel_step(self, step: int) -> int:
        return max(0, int(step) - self.start_step)

    def lam(self, step: int) -> float:
        """余弦退火 λ_max → 0；窗口结束后恒 0（教师彻底退场）。"""
        u = min(1.0, max(0.0, float(self.rel_step(step)) / self.window))
        self.stats["lam_calls"] += 1
        return self.lam_max * 0.5 * (1.0 + math.cos(math.pi * u))

    # ------------------------------------------------------------ 取 target
    def _load_video_one(self, stem: str) -> Optional[torch.Tensor]:
        p = self.video_dir / f"{stem}.pt"
        if not p.is_file():
            self.stats["video_miss"] += 1
            return None
        obj = torch.load(p, map_location="cpu", weights_only=False)
        x0 = obj["x0"] if isinstance(obj, dict) else obj
        self.stats["video_hits"] += 1
        return x0

    def video_targets(self, stems: Sequence[str],
                      device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        """返回 [B, C, F, H, W] 教师 x0；缺任何一个就返回 None（不硬广播、不猜）。"""
        if not self.has_video:
            return None
        rows = []
        for s in stems:
            t = self._load_video_one(s)
            if t is None:
                return None
            rows.append(t if t.dim() == 5 else t.unsqueeze(0))
        return torch.cat(rows, dim=0).to(device=device, dtype=dtype)

    def _ensure_sem(self) -> None:
        if self._sem_index is not None:
            return
        obj = torch.load(self.sem_path, map_location="cpu", weights_only=False)
        stems = list(obj["stems"])
        self._sem_feat = obj["feat"].float()
        self._sem_index = {s: i for i, s in enumerate(stems)}

    def semantic_targets(self, stems: Sequence[str],
                         device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        """返回 [B, D] 教师语义特征；缺任何一个就返回 None。"""
        if not self.has_semantic:
            return None
        self._ensure_sem()
        idx = []
        for s in stems:
            i = self._sem_index.get(s)
            if i is None:
                self.stats["sem_miss"] += 1
                return None
            idx.append(i)
        self.stats["sem_hits"] += len(idx)
        sel = self._sem_feat[torch.tensor(idx, dtype=torch.long)]
        return sel.to(device=device, dtype=dtype)

    # ------------------------------------------------------------ 蒸馏项
    def distill_loss(self, step: int, x0_student: torch.Tensor,
                     video_t: Optional[torch.Tensor],
                     sem_s: Optional[torch.Tensor],
                     sem_t: Optional[torch.Tensor]) -> tuple[torch.Tensor, dict]:
        """返回 (loss, info)。λ 已乘进去；教师 target 一律 detach。"""
        lam = self.lam(step)
        zero = x0_student.sum() * 0.0
        info = dict(lam=lam, video=0.0, sem=0.0, active=False)
        if lam <= 0.0:
            return zero, info
        total = zero
        if video_t is not None and video_t.shape == x0_student.shape:
            lv = F.mse_loss(x0_student.float(), video_t.detach().float())
            total = total + lam * self.video_w * lv
            info["video"] = float(lv.detach())
            info["active"] = True
        if sem_t is not None and sem_s is not None:
            ts = sem_t.detach().float()
            ss = sem_s.float()
            if ss.shape == ts.shape:
                ls = F.mse_loss(ss, ts)
                total = total + lam * self.sem_w * ls
                info["sem"] = float(ls.detach())
                info["active"] = True
            elif ss.dim() >= 2 and ts.dim() == 2 and ss.shape[0] == ts.shape[0]:
                # 学生 IR 维度与教师语义维度不同：各自 L2 归一化后比方向，不硬对齐维度
                ss2 = F.normalize(ss.reshape(ss.shape[0], -1), dim=-1)
                ts2 = F.normalize(ts.reshape(ts.shape[0], -1), dim=-1)
                k = min(ss2.shape[-1], ts2.shape[-1])
                ls = F.mse_loss(ss2[..., :k], ts2[..., :k])
                total = total + lam * self.sem_w * ls
                info["sem"] = float(ls.detach())
                info["active"] = True
        return total, info
