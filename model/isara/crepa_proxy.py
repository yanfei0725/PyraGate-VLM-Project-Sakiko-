"""CREPA + GPA：跨帧表示对齐 与 生成步代理对齐。

设计原则
--------
1. **不改模型结构**：只在现有 iSARA 辅助损失上叠加项，学生主干/路由/BSA 不动。
2. **梯度局部化**：所有教师特征来自离线 detach 缓存；代理特征同样 detach，
   优化器永远看不到教师/代理图的梯度。
3. **可调度维度**：对齐路径（当前帧前向 / 生成步代理）由环境变量选择，
   与 BSA 门控、噪声调度共享"控制平面"语义。

CREPA (Cross-frame Representation Alignment, Hwang et al. 2025)
---------------------------------------------------------------
REPA* 只把第 t 帧学生隐藏状态对齐到第 t 帧教师特征，欠约束导致跨帧语义漂移。
CREPA 额外把 h_t 对齐到相邻帧 (t±d) 的教师特征。本实现：
  - 教师缓存 [F,P,D] 已含 F=3 帧（VAE 时间压缩 4×，d=1 对应 ≤4 帧）。
  - 从 tea_multi 取相邻帧，按 token 对齐后与 h_t 做 TRD。
  - 权重 λ_crepa，默认 0（关闭），显式开启才生效。

GPA (Generative-Path Proxy Alignment)
-------------------------------------
把对齐信号从"编码/前向表示"移到去噪轨迹中生成性更强的中间步骤：
  - 前向路径 (forward)：用浅层 tap 的隐藏状态（现状）。
  - 生成步代理 (generative)：用去噪后期（低噪声）步的学生特征作为代理。
    实现为对同一 micro-batch 的第二次前向，在 sigma 较低时取 tap；
    通过 detach 缓存把代理当固定 target，梯度只走学生当前步。
  - alignment_path=both 时按 proxy_mix 加权。

注意：GPA 是本框架内的设计，不宣称对应某篇已发表方法。
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .irepa_proj import align_tokens as _align
from .irepa_proj import spatial_zscore as _zscore
from .combined_loss import trd_loss as _trd


def _cfg(name: str, default: str) -> str:
    return os.environ.get(name, default).strip().lower()


def crepa_weight() -> float:
    """CREPA 跨帧项权重，默认 0（不启用）。"""
    return float(os.environ.get("ISARA_CREPA_WEIGHT", "0"))


def crepa_frame_step() -> int:
    """相邻帧步长 d（VAE 时间压缩 4×，d=1 通常对应 ≤4 原始帧）。"""
    return max(1, int(os.environ.get("ISARA_CREPA_D", "1")))


def alignment_path() -> str:
    """对齐路径：forward | generative | both。"""
    p = _cfg("ISARA_ALIGN_PATH", "forward")
    return p if p in ("forward", "generative", "both") else "forward"


def generative_proxy_mix() -> float:
    """both 模式下生成步代理占比，默认 0.5。"""
    return min(1.0, max(0.0,
                        float(os.environ.get("ISARA_PROXY_MIX", "0.5"))))


def proxy_noise_ceiling() -> float:
    """生成步代理只在 sigma <= 此值时取，默认 0.3（后期去噪步骤）。"""
    return float(os.environ.get("ISARA_PROXY_SIGMA_MAX", "0.3"))


def split_teacher_frames(tea: torch.Tensor, T: int) -> list[torch.Tensor]:
    """从 [F,P,D] 教师缓存按时间均分成 T 帧，返回每帧 [1,P,D]。

    F=3、T=4 时：帧 0/1/2 对应 latent 帧 0/2/3（中间重复末帧），
    这是 VAE 时间压缩下最保守的映射，不引入插值伪影。
    """
    if tea.ndim != 3:
        return [tea.unsqueeze(0)] if tea.ndim == 2 else [tea]
    F = int(tea.shape[0])
    if F <= 1:
        return [tea[0:1]]
    idx = [min(F - 1, int(round(i * (F - 1) / max(1, T - 1))))
           for i in range(T)]
    return [tea[i:i + 1] for i in idx]


def crepa_trd(student_z: torch.Tensor, tea_multi: torch.Tensor,
              x0: torch.Tensor, patch_size, T: int, W: torch.Tensor | None = None,
              d: int | None = None) -> torch.Tensor | None:
    """跨帧 TRD：学生第 t 帧 vs 教师 t±d 帧。

    student_z: [B,N,D] 已做空间 z-score（N = T*g*g）；
    tea_multi: [F,P,D] 教师多帧（每帧 P token）。
    学生/教师每帧 token 数不同，先在帧内插值对齐再算关系蒸馏。
    用均匀 OR 权重（CREPA 是独立正则项，不复用主 SARA 的 W）。
    返回 None 表示形状不兼容或帧数不足（优雅降级，不崩）。
    """
    d = d if d is not None else crepa_frame_step()
    B, N, D = student_z.shape
    g2 = N // max(1, T)
    g = int(round(g2 ** 0.5))
    if g * g != g2 or g < 1:
        return None
    frames = split_teacher_frames(tea_multi, T)
    if len(frames) <= d:
        return None

    # 学生 [B,N,D] -> [B,T,g,g,D] -> 插值到教师每帧 token 网格
    s4 = (student_z.reshape(B, T, g, g, D)
          .permute(0, 1, 4, 2, 3).reshape(B * T, D, g, g))
    P = int(frames[0].shape[1])
    pg = int(round(P ** 0.5))
    if pg * pg != P:
        return None
    if (g, g) != (pg, pg):
        s4 = F.interpolate(s4, size=(pg, pg), mode="bilinear",
                           align_corners=False)
    sf = (s4.reshape(B, T, D, pg, pg)
          .permute(0, 1, 3, 4, 2).reshape(B, T, P, D))   # [B,T,P,D]

    total = None
    n = 0
    for t in range(T):
        for dt in (-d, d):
            j = t + dt
            if j < 0 or j >= len(frames):
                continue
            tea_t = frames[j]                            # [1,P,D] detach
            tz = _zscore(tea_t).detach().expand(B, -1, -1)
            Wt = torch.ones(B, P, P, device=sf.device, dtype=sf.dtype)
            term = _trd(sf[:, t], tz, Wt)
            total = term if total is None else total + term
            n += 1
    return total / n if n else None


def proxy_align(student_proxy_z: torch.Tensor, tea_z: torch.Tensor,
                W: torch.Tensor) -> torch.Tensor:
    """生成步代理对齐：代理特征已 detach，梯度只走当前学生步。"""
    return _trd(student_proxy_z, tea_z.detach(), W)
