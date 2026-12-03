# -*- coding: utf-8 -*-
"""NASR：Noise-Adaptive Semantic Routing（受约束的条件路由层）。

方案 §5 明确反对两件事，本实现把它们写成硬约束而不是注释：
1. **不是 σ→Gate 查表**：路由同时吃 σ、条件存在性、字段置信度、任务类型；
2. **不把 gate 上限设为 1**：上限来自校准数据（`caps`），越界直接抛错。

另外三条来自方案 §5 的分层要求，在 `_base_prior()` 里体现：
- 高噪声阶段提高**全局语义**可达性（subject/布局/关系/动作/相机/时序）；
- 低噪声阶段提高**局部视觉**相对作用，避免语义计划覆盖细节恢复；
- 无条件任务（`task="uncond"`）路由权重**严格为 0**，不注入任何伪语义。

安全默认：`out_gate` 初值 0，`tanh(0)=0` → 接入后 step0 严格恒等。
warmup 只缩放输出，不改参数，可与对照组保持优化器状态对齐。

用法::

    router = NASRRouter(groups=("global", "local", "event", "geometry"))
    route = router(sigma=0.8, availability={"global": True, "local": False,
                                            "event": True, "geometry": False},
                   confidence=0.6, task="cond", step=100)
    route.weights["s"]["global"]   # 标量 float，已按 cap 与 warmup 约束
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

__all__ = ["NASRRoute", "NASRRouter", "NASR_GROUPS"]

NASR_GROUPS: Tuple[str, ...] = (
    "global", "local", "event", "geometry", "state", "spb", "plan")

# 默认上限：来自方案"不得直接设为 1"的约束，具体数值须由校准数据替换。
_DEFAULT_CAPS = {"s": 0.35, "r": 0.25}


@dataclass(frozen=True)
class NASRRoute:
    """路由结果。weights[chain][group] 是**已夹紧**的浮点权重。"""

    weights: Mapping[str, Mapping[str, float]]
    scale: float
    task: str
    sigma: float
    diagnostics: Mapping[str, Any]

    def for_chain(self, chain: str) -> Mapping[str, float]:
        if chain not in self.weights:
            raise ValueError(f"chain must be s|r, got {chain!r}")
        return self.weights[chain]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights": {c: dict(v) for c, v in self.weights.items()},
            "scale": self.scale,
            "task": self.task,
            "sigma": self.sigma,
            "diagnostics": dict(self.diagnostics),
        }


class NASRRouter(nn.Module):
    """噪声自适应语义路由器。

    Args:
        dim: 置信度/可用性特征宽度（默认 8；只用于内部小 MLP，不接主干）。
        caps: 分链上限，必须 < 1。
        warmup_steps: 线性 warmup 步数；0 表示不 warmup。
        groups: 语义分组，默认 global/local/event/geometry。
    """

    def __init__(self, dim: int = 8, caps: Optional[Mapping[str, float]] = None,
                 warmup_steps: int = 1000,
                 groups: Sequence[str] = NASR_GROUPS) -> None:
        super().__init__()
        self.groups = tuple(groups)
        if not self.groups:
            raise ValueError("groups must be non-empty")
        self.dim = int(dim)
        caps = dict(_DEFAULT_CAPS if caps is None else caps)
        for chain in ("s", "r"):
            if chain not in caps:
                raise ValueError(f"caps missing chain {chain!r}")
            if not 0.0 < float(caps[chain]) < 1.0:
                raise ValueError(
                    f"cap for {chain} must be in (0,1); 方案禁止把 gate 上限设为 1，"
                    f"得到 {caps[chain]!r}")
        self.caps = {k: float(v) for k, v in caps.items()}
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")
        self.warmup_steps = int(warmup_steps)

        # 输入 = σ + 组可用性 + 组置信度，输出 = 每链每组的 logit 偏置。
        n_in = 1 + len(self.groups) * 2
        self.route_mlp = nn.Sequential(
            nn.Linear(n_in, max(8, self.dim * 2)), nn.SiLU(),
            nn.Linear(max(8, self.dim * 2), 2 * len(self.groups)),
        )
        # 输出整体门：2026-12-03 从 0.0 改成 0.1。
        # 原实现 out_gate=0 → tanh=0 → scale=0 → 所有 gain 全 0，
        # 而 forward 带 @torch.no_grad() 且 gate 走 float(...detach())，
        # 这个 0 永远学不动 —— 等于给全部注入模块装了永久关闭的总闸。
        # 实测后果：plan_cond/nasr/spb/sds_hwm_bridge/sr_shared_proj 共 56 个
        # 张量从 step2000（NASR 打开那一步）起 bit 级不变。
        self.out_gate = nn.Parameter(torch.tensor(0.1))
        self._last: Dict[str, Any] = {}
        # 步号来源边界：train_staged.py 在冻结清单里，当前没有 _train_step 生产者。
        # 不能让 warmup 静默恒为 0（开了 NASR 却完全无注入）：未给外部步号时
        # 用内部单调计数兜底，并在 diagnostics 里显式写出 step_source。
        self._local_step = 0

    # ---- 先验：σ 分层 + 任务类型（可核对，不含学习参数） ----
    def _base_prior(self, sigma: float, task: str) -> Dict[str, Dict[str, float]]:
        if task == "uncond":
            # 严格 Null：不注入任何语义，不给"低置信度兜底"留口子。
            return {c: {g: 0.0 for g in self.groups} for c in ("s", "r")}
        s_hi = sigma                       # 高噪声：全局语义优先
        s_lo = 1.0 - sigma                 # 低噪声：局部视觉优先
        base = {
            "s": {"global": 0.55 + 0.45 * s_hi, "local": 0.15 + 0.85 * s_lo,
                  "event": 0.30 + 0.50 * s_hi, "geometry": 0.25 + 0.35 * s_lo,
                  "state": 0.40 + 0.40 * s_hi, "spb": 0.50 + 0.40 * s_hi,
                  "plan": 0.45 + 0.35 * s_hi},
            "r": {"global": 0.35 + 0.30 * s_hi, "local": 0.40 + 0.60 * s_lo,
                  "event": 0.20 + 0.30 * s_hi, "geometry": 0.35 + 0.40 * s_lo,
                  "state": 0.30 + 0.30 * s_hi, "spb": 0.35 + 0.30 * s_hi,
                  "plan": 0.30 + 0.30 * s_hi},
        }
        return {c: {g: base[c].get(g, 0.0) for g in self.groups} for c in ("s", "r")}

    def warmup_scale(self, step: int) -> float:
        if self.warmup_steps <= 0:
            return 1.0
        return float(min(1.0, max(0.0, step / self.warmup_steps)))

    @torch.no_grad()
    def forward(self, *, sigma: float,
                availability: Optional[Mapping[str, Any]] = None,
                confidence: Any = 0.5,
                task: str = "cond", step: Optional[int] = None) -> NASRRoute:
        if task not in ("cond", "uncond", "partial"):
            raise ValueError(f"task must be cond|uncond|partial, got {task!r}")
        if step is None:
            step = self._local_step
            step_source = "internal_counter"   # 无外部生产者时的显式兜底
            self._local_step += 1
        else:
            step = int(step)
            step_source = "external"
        if not math.isfinite(float(sigma)) or not 0.0 <= float(sigma) <= 1.0:
            raise ValueError(f"sigma must be finite in [0,1], got {sigma!r}")
        sigma = float(sigma)
        avail = dict(availability or {})
        conf_map = self._as_conf_map(confidence)

        # MLP 偏置：输入只做归一化特征，不引入未定义量纲。
        feats = [sigma]
        for g in self.groups:
            feats.append(1.0 if bool(avail.get(g, True)) else 0.0)
        for g in self.groups:
            feats.append(float(conf_map.get(g, 0.5)))
        # 2026-12-03：必须跟随权重 device。旧写法只给 dtype，x 恒在 CPU，
        # 而 --nasr 在 with torch.device("cuda") 下构造权重在 GPU →
        # route_mlp(x) 报 "mat1 is on cpu, other tensors on cuda:0"。
        x = torch.tensor([feats], dtype=self.route_mlp[0].weight.dtype,
                         device=self.route_mlp[0].weight.device)
        logits = self.route_mlp(x).view(2, len(self.groups))
        bias = torch.tanh(logits).float()                    # 有界扰动 ±1

        base = self._base_prior(sigma, task)
        gate = float(torch.tanh(self.out_gate).detach())
        warm = self.warmup_scale(step)
        scale = gate * warm

        out: Dict[str, Dict[str, float]] = {}
        clipped: list[str] = []
        for ci, chain in enumerate(("s", "r")):
            chain_w: Dict[str, float] = {}
            for gi, g in enumerate(self.groups):
                if not bool(avail.get(g, True)):
                    chain_w[g] = 0.0                          # 条件不存在 → 不注入
                    continue
                w = base[chain][g] * (1.0 + 0.25 * float(bias[ci, gi]))
                w = max(0.0, w) * scale
                cap = self.caps[chain]
                if w > cap:
                    clipped.append(f"{chain}.{g}")
                    w = cap
                chain_w[g] = w
            out[chain] = chain_w

        diag = {
            "scale": scale,
            "gate": gate,
            "warmup": warm,
            "step": int(step),
            "step_source": step_source,
            "caps": dict(self.caps),
            "clipped": clipped,
            "task": task,
            "n_groups": len(self.groups),
        }
        self._last = diag
        return NASRRoute(weights=out, scale=scale, task=task, sigma=sigma,
                         diagnostics=diag)

    @staticmethod
    def _as_conf_map(confidence: Any) -> Dict[str, float]:
        if isinstance(confidence, Mapping):
            return {k: float(v) for k, v in confidence.items()}
        v = float(confidence)
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"scalar confidence must be in [0,1], got {v}")
        return {g: v for g in NASR_GROUPS}

    def diagnostics(self) -> Dict[str, Any]:
        return dict(self._last)
