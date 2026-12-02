"""共享去噪器的双先验实验：任务分派、条件隔离和训练统计。"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import blake2b
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


class PriorTask(str, Enum):
    FULL = "full"
    PARTIAL = "partial"
    UNCOND = "uncond"


@dataclass(frozen=True)
class TaskSampler:
    """按 (seed, step, micro) 分派整微批；不消耗训练 RNG。"""

    seed: int
    weights: tuple[int, int, int] = (2, 1, 1)

    def __post_init__(self) -> None:
        if (len(self.weights) != len(PriorTask)
                or any(type(w) is not int or w < 1 for w in self.weights)
                or sum(self.weights) > 2**32):
            raise ValueError("full/partial/uncond 需要三个正整数权重且总和不超过 2**32")

    def task(self, step: int, micro: int) -> PriorTask:
        if step < 0 or micro < 0:
            raise ValueError("step 和 micro 必须为非负整数")
        address = f"{self.seed}:{step}:{micro}".encode("ascii")
        draw = int.from_bytes(blake2b(address, digest_size=8).digest(), "big")
        ticket = (draw * sum(self.weights)) >> 64
        for task, weight in zip(PriorTask, self.weights):
            if ticket < weight:
                return task
            ticket -= weight
        raise AssertionError("任务权重映射越界")


@dataclass(frozen=True)
class PriorCondition:
    """按任务显式传递文本和可选的编译场景。"""

    text_emb: Tensor
    text_tokens: Tensor | None = None
    text_mask: Tensor | None = None
    text_valid: Tensor | None = None
    compiled_scene: object | None = None


def select_condition(
    task: PriorTask, full: PriorCondition, partial: PriorCondition | None = None,
) -> PriorCondition:
    if task is PriorTask.FULL:
        return full
    if task is PriorTask.PARTIAL:
        if partial is None:
            raise ValueError("partial 缺少独立提供的条件")
        if partial.text_emb.shape != full.text_emb.shape:
            raise ValueError("partial/full pooled text embedding 的形状必须一致")
        return partial
    if task is PriorTask.UNCOND:
        from torch import zeros_like

        return PriorCondition(
            text_emb=zeros_like(full.text_emb),
            text_valid=full.text_emb.new_zeros((full.text_emb.shape[0], 1)),
        )
    raise ValueError(f"未知双先验任务 {task!r}")


def denoise(model, xt: Tensor, t_emb: Tensor, sigma: Tensor,
            condition: PriorCondition, *, backbone_no_grad: bool = False) -> Tensor:
    """同一个 denoiser 及完全相同的非语义输入适用于三个训练任务。"""
    if condition.compiled_scene is not None and getattr(model, "ast_scene_inject", None) is None:
        raise ValueError("条件提供了 compiled_scene，但当前 SDS 没有对应场景入口")
    return model(
        xt, t_emb, condition.text_emb, sigma=sigma, return_aux=False,
        backbone_no_grad=backbone_no_grad,
        text_tokens=condition.text_tokens, text_mask=condition.text_mask,
        text_valid=condition.text_valid, compiled_scene=condition.compiled_scene,
    )


def assert_isolated_model(model) -> None:
    """阻止仅靠清空前向 kwargs 无法绕开的旧条件支路。"""
    if not bool(getattr(model, "sds", False)):
        raise ValueError("双先验实验要求使用共享 SDS 去噪器")
    incompatible = (
        "msp", "msm_encoder", "gspx", "syntax_compiler",
        "scene_prior", "hwm_state", "helios_struct_mem", "helios_ebm_gate",
    )
    enabled = [name for name in incompatible if getattr(model, name, None) is not None]
    if enabled:
        raise ValueError(f"双先验实验要求禁用未隔离条件支路: {', '.join(enabled)}")


SIGMA_INTERVALS = ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0))


class TaskStats:
    """按微批损失、样本数和真实 σ 记录已完成的反传。"""

    def __init__(self) -> None:
        self._batches = dict.fromkeys(PriorTask, 0)
        self._samples = dict.fromkeys(PriorTask, 0)
        self._loss_sum = dict.fromkeys(PriorTask, 0.0)
        self._sigma = {task: [0] * len(SIGMA_INTERVALS) for task in PriorTask}

    def record(self, task: PriorTask, loss: float, sigmas) -> None:
        sigmas = tuple(float(sigma) for sigma in sigmas)
        if (not isfinite(loss) or not sigmas
                or any(not 0.0 <= sigma <= 1.0 for sigma in sigmas)):
            raise ValueError("统计需要有限损失和至少一个 [0,1] 内的 sigma")
        self._batches[task] += 1
        self._samples[task] += len(sigmas)
        self._loss_sum[task] += loss
        for sigma in sigmas:
            index = sum(sigma >= lo for lo, _ in SIGMA_INTERVALS[1:])
            self._sigma[task][index] += 1

    def snapshot(self) -> dict:
        return {
            task.value: {
                "microbatches": self._batches[task],
                "samples": self._samples[task],
                "mean_microbatch_loss": (self._loss_sum[task] / self._batches[task]
                                         if self._batches[task] else None),
                "sigma_counts": {
                    f"[{lo:g},{hi:g}{']' if hi == 1.0 else ')'}": count
                    for (lo, hi), count in zip(SIGMA_INTERVALS, self._sigma[task])
                },
            }
            for task in PriorTask
        }


def gradient_conflict(loss_a: Tensor, loss_b: Tensor,
                      shared: tuple[Tensor, ...]) -> dict[str, float] | None:
    """在同一权重快照上比较两任务梯度，保留待反传图和 .grad。"""
    from torch import autograd

    if not shared or any(not p.requires_grad for p in shared):
        raise ValueError("梯度诊断要求显式提供可训练的共享参数子集")
    a = autograd.grad(loss_a, shared, retain_graph=True, allow_unused=True)
    b = autograd.grad(loss_b, shared, retain_graph=True, allow_unused=True)
    dot = aa = bb = 0.0
    for ga, gb in zip(a, b):
        fa = ga.detach().float().reshape(-1) if ga is not None else None
        fb = gb.detach().float().reshape(-1) if gb is not None else None
        if fa is not None:
            aa += float(fa.dot(fa))
        if fb is not None:
            bb += float(fb.dot(fb))
        if fa is not None and fb is not None:
            dot += float(fa.dot(fb))
    if not (aa > 0 and bb > 0 and all(map(isfinite, (aa, bb, dot)))):
        return None
    norm_a, norm_b = aa ** 0.5, bb ** 0.5
    return {"cosine": max(-1.0, min(1.0, dot / norm_a / norm_b)),
            "norm_a": norm_a, "norm_b": norm_b}
