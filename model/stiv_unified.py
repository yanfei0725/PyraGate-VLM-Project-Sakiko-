#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""STIV 统一 T2V / TI2V / I2V（ICCV 2025）训练侧最小接线（2026-12-10）。

来源：用户对话 line 38361 提供的 STIV 方案全文 + Apple/UCLA ICCV2025 论文。

## 核心机制（为什么不需要新编码器）

现有 latent 池里每条样本已经是 VAE 编码后的干净视频 latent `x0 [B,C,T,H,W]`，
**首帧干净 latent 就是 `x0[:, :, 0]`**。STIV 的 Frame Replacement：

    Z_t[0]   <- Z_image  (= x0[:, :, 0]，干净首帧)
    Z_t[1:T] <- 正常加噪

推理时用户给一张图片，用**同一个 VAE**编码成 latent 放到首帧即可。
缺的从来不是编码器，而是训练侧的：①首帧替换 ②首帧 loss mask ③任务采样器。

## 三任务定义（严格区分，不混为一谈）

| 任务 | 图像条件 | 文本条件 | 首帧 | loss 帧 |
|---|---|---|---|---|
| T2V  | 无 | 有（按现有 text_dropout） | 正常加噪 | 全部 T |
| TI2V | 有（x0[:,:,0] 干净替换） | 有 | 替换 | 1..T-1 |
| I2V  | 有 | **强制清零**（任务定义，非 dropout） | 替换 | 1..T-1 |

任务采样决定"这条样本是什么任务"；条件 dropout 决定"模型是否过度依赖某个条件"，
两者正交。按 (seed, step, micro) 确定性分派，不消耗训练 RNG。

## 默认开 + 独立回滚

    --stiv / --no-stiv          （默认开）
    PYRAGATE_STIV=0             （环境级回滚，构造时读）
    --stiv-task-weights 50,40,10
    --stiv-image-dropout 0.05   （仅对 TI2V/I2V 生效；命中则退化为 T2V 语义）

## 诚实边界

* 首帧不参与 loss 会改变有效监督帧数：T2V 用 T 帧，I2V/TI2V 用 T-1 帧。
  统计上必须按帧数归一化（本模块 mask 交给现有 `_masked_mean_spatial`，
  它按有效权重求和/计数，天然是 per-frame 均值，不是 per-video）。
* 首帧替换是**训练目标口径变化**，不是与原 flow matching 数学等价的实现；
  必须由训练侧显式标注（日志打印每步任务分布）。
* 静态化风险（I2V 只复制首帧不产生运动）必须靠 P4 专项评估单独测。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from hashlib import blake2b
from typing import Optional, Tuple

import torch

__all__ = [
    "StivTask", "StivTaskSampler", "stiv_enabled",
    "apply_first_frame_replacement", "make_stiv_frame_valid",
    "force_i2v_no_text",
]


def stiv_enabled() -> bool:
    v = str(os.environ.get("PYRAGATE_STIV", "1")).strip().lower()
    return v not in ("0", "false", "no", "off", "")


class StivTask(str, Enum):
    T2V = "t2v"
    TI2V = "ti2v"
    I2V = "i2v"


@dataclass(frozen=True)
class StivTaskSampler:
    """按 (seed, step, micro) 确定性分派 T2V/TI2V/I2V，不消耗训练 RNG。

    weights = (T2V, TI2V, I2V) 正整数；默认 50/40/10（用户方案初始配比）。
    与现有 `TaskSampler`（full/partial/uncond）正交，可叠加。
    """

    seed: int
    weights: Tuple[int, int, int] = (50, 40, 10)

    def __post_init__(self):
        if len(self.weights) != 3 or any(w < 0 for w in self.weights):
            raise ValueError(f"STIV 权重需三个非负整数，得到 {self.weights}")
        if sum(self.weights) <= 0:
            raise ValueError("STIV 权重和必须 > 0")

    def task(self, step: int, micro: int = 0) -> StivTask:
        if step < 0 or micro < 0:
            raise ValueError("step/micro 必须非负")
        addr = f"stiv:{self.seed}:{step}:{micro}".encode("ascii")
        draw = int.from_bytes(blake2b(addr, digest_size=8).digest(), "big")
        ticket = (draw * sum(self.weights)) >> 64
        # 权重为 0 的任务自然落不到（ticket < 0 永假）
        w_t2v, w_ti2v, _ = self.weights
        if ticket < w_t2v:
            return StivTask.T2V
        if ticket < w_t2v + w_ti2v:
            return StivTask.TI2V
        return StivTask.I2V

    def image_drop(self, step: int, micro: int, prob: float) -> bool:
        """独立图像 dropout：用独立 hash 域，不与任务分派相关。"""
        if prob <= 0.0:
            return False
        addr = f"stiv-imgdrop:{self.seed}:{step}:{micro}".encode("ascii")
        draw = int.from_bytes(blake2b(addr, digest_size=8).digest(), "big") / float(2**64)
        return draw < float(prob)


def apply_first_frame_replacement(
    xt: torch.Tensor, x0: torch.Tensor, want_image_cond: bool,
) -> torch.Tensor:
    """STIV Frame Replacement：xt[:, :, 0] <- x0[:, :, 0]（干净首帧 latent）。

    * 输入 `xt` 为 `(1-t)*x0 + t*noise`，`x0` 为干净视频 latent。
    * 返回**新张量**（不改 xt 原对象，避免污染 ref_latent 等旁路）。
    * want_image_cond=False（T2V 或图像 dropout 命中）时逐位返回 xt.clone()。
    * x0/xt 形状必须一致且为 5D `[B,C,T,H,W]`，T>=2。
    """
    if xt.shape != x0.shape or xt.dim() != 5 or xt.shape[2] < 2:
        raise ValueError(f"xt/x0 形状不符或 T<2: xt={tuple(xt.shape)} x0={tuple(x0.shape)}")
    out = xt.clone()
    if bool(want_image_cond):
        out[:, :, 0:1] = x0[:, :, 0:1].to(out.dtype)
    return out


def make_stiv_frame_valid(
    frame_valid: Optional[torch.Tensor], shape, want_image_cond: bool,
    device=None,
) -> Optional[torch.Tensor]:
    """首帧 loss mask：I2V/TI2V 时首帧权重置 0，T2V 保持原 mask 不变。

    返回**新张量**。`frame_valid` 是 [B,1,T,1,1] 或 None；None 时构造全 1。
    与现有 padding mask 相乘（不是覆盖），保留 9f->13f 补齐帧的屏蔽。
    """
    if not bool(want_image_cond):
        return None if frame_valid is None else frame_valid.clone()
    B, C, T, H, W = shape
    dev = device or (frame_valid.device if frame_valid is not None else None)
    if frame_valid is None:
        out = torch.ones(B, 1, T, 1, 1, device=dev, dtype=torch.float32)
    else:
        if frame_valid.shape[:3] != (B, 1, T):
            raise ValueError(f"frame_valid 形状不符: {tuple(frame_valid.shape)} vs {(B,1,T)}")
        out = frame_valid.float().clone()
    out[:, :, 0:1] = 0.0
    return out


def force_i2v_no_text(
    text_emb: Optional[torch.Tensor],
    text_tokens: Optional[torch.Tensor],
    text_mask: Optional[torch.Tensor],
    semantic_tokens: Optional[torch.Tensor],
    semantic_token_mask: Optional[torch.Tensor],
    field_tokens: Optional[torch.Tensor],
    field_mask: Optional[torch.Tensor],
    text_valid: Optional[torch.Tensor],
):
    """I2V 的"无文本"是任务定义，必须把所有文本条件槽同步清零。

    与现有 text_dropout 同口径：zero token + 全 True mask（SDPA 不能全 False），
    semantic/field 掩码置 False，pooled text_emb 归零。
    返回与输入同序的元组（不改原对象）。
    """
    def z(t, mask_bool=False):
        return None if t is None else t.clone()

    n_text_emb = None if text_emb is None else torch.zeros_like(text_emb)
    n_text_tokens = None if text_tokens is None else torch.zeros_like(text_tokens)
    n_text_mask = None if text_mask is None else torch.ones_like(text_mask, dtype=torch.bool)
    n_sem = None if semantic_tokens is None else torch.zeros_like(semantic_tokens)
    n_sem_mask = None if semantic_token_mask is None else torch.zeros_like(
        semantic_token_mask, dtype=torch.bool)
    n_field = None if field_tokens is None else torch.zeros_like(field_tokens)
    n_field_mask = None if field_mask is None else torch.zeros_like(field_mask, dtype=torch.bool)
    n_valid = (None if text_valid is None
               else torch.zeros_like(text_valid))
    return (n_text_emb, n_text_tokens, n_text_mask, n_sem, n_sem_mask,
            n_field, n_field_mask, n_valid)
