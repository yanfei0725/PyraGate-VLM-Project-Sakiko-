"""HX5 · GCF-2 —— 三口径预算工具。

口径 1：权重文件（BF16 序列化）< 1GB。
口径 2：实际参与梯度更新的参数 50–100M（基底冻结、分阶段解冻）。
口径 3：训练激活/临时内存另行控制——冻结权重不等于零反向开销。

提供实测统计函数：参数量、字节、可训练/冻结分布、激活字节、同步计时。
import 无副作用，不实例化任何模型。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 预算数据结构
# ---------------------------------------------------------------------------
@dataclass
class BudgetLimits:
    weight_file_bytes_max: int = 1 << 30  # 1 GiB
    trainable_min: int = 50_000_000
    trainable_max: int = 100_000_000
    total_min: int = 350_000_000
    total_max: int = 480_000_000


@dataclass
class ParamStats:
    total: int
    trainable: int
    frozen: int
    num_tensors: int
    per_dtype: Dict[str, int]
    estimated_bf16_bytes: int
    estimated_fp32_bytes: int

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "trainable": self.trainable,
            "frozen": self.frozen,
            "num_tensors": self.num_tensors,
            "per_dtype": dict(self.per_dtype),
            "estimated_bf16_bytes": self.estimated_bf16_bytes,
            "estimated_fp32_bytes": self.estimated_fp32_bytes,
        }


@dataclass
class BudgetReport:
    stats: ParamStats
    limits: BudgetLimits
    weight_file_bytes: int
    weight_file_ok: bool
    trainable_ok: bool
    total_ok: bool
    all_ok: bool
    notes: List[str]

    def as_dict(self) -> dict:
        d = self.stats.as_dict()
        d.update(
            {
                "weight_file_bytes": self.weight_file_bytes,
                "weight_file_ok": self.weight_file_ok,
                "trainable_ok": self.trainable_ok,
                "total_ok": self.total_ok,
                "all_ok": self.all_ok,
                "notes": list(self.notes),
            }
        )
        return d


def numel_bytes(numel: int, dtype: torch.dtype = torch.bfloat16) -> int:
    return int(numel) * torch.empty((), dtype=dtype).element_size()


def format_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1024.0 or unit == "TB":
            return f"{value:.2f}{unit}"
        value /= 1024.0
    return f"{value:.2f}TB"


def measure_params(module: nn.Module, recurse: bool = True) -> ParamStats:
    """实测统计：总参数量 / 可训练 / 冻结 / dtype 分布 / BF16 与 FP32 字节。"""
    total = trainable = frozen = ntensors = 0
    per_dtype: Dict[str, int] = {}
    for _, p in module.named_parameters(recurse=recurse):
        n = p.numel()
        ntensors += 1
        total += n
        if p.requires_grad:
            trainable += n
        else:
            frozen += n
        key = str(p.dtype).replace("torch.", "")
        per_dtype[key] = per_dtype.get(key, 0) + n
    return ParamStats(
        total=total,
        trainable=trainable,
        frozen=frozen,
        num_tensors=ntensors,
        per_dtype=per_dtype,
        estimated_bf16_bytes=numel_bytes(total, torch.bfloat16),
        estimated_fp32_bytes=numel_bytes(total, torch.float32),
    )


def estimate_weight_file_bytes(
    module: nn.Module, dtype: torch.dtype = torch.bfloat16
) -> int:
    """按目标序列化 dtype 估算 BF16 权重文件大小（口径 1）。"""
    total = sum(p.numel() for p in module.parameters())
    return numel_bytes(total, dtype)


def check_budget(
    module: nn.Module,
    limits: Optional[BudgetLimits] = None,
    require_trainable_range: bool = True,
    require_total_range: bool = False,
) -> BudgetReport:
    """三口径检查：权重文件 <1GB / 可训练 50–100M / 激活另控。"""
    limits = limits or BudgetLimits()
    stats = measure_params(module)
    file_bytes = estimate_weight_file_bytes(module, torch.bfloat16)
    file_ok = file_bytes < limits.weight_file_bytes_max
    trainable_ok = (
        limits.trainable_min <= stats.trainable <= limits.trainable_max
        if require_trainable_range
        else True
    )
    total_ok = (
        limits.total_min <= stats.total <= limits.total_max
        if require_total_range
        else True
    )
    notes = [
        "激活/临时内存为第三口径：冻结权重不等于零反向开销，需单独测量；"
        "梯度穿过冻结基底时仍要保留/重算中间态"
    ]
    if require_trainable_range and not trainable_ok:
        notes.append(
            f"可训练参数 {stats.trainable} 不在 [{limits.trainable_min}, "
            f"{limits.trainable_max}]；零/恒等起步的未训练模块属预期，"
            "正式训练需按 stage 解冻补齐"
        )
    return BudgetReport(
        stats=stats,
        limits=limits,
        weight_file_bytes=file_bytes,
        weight_file_ok=file_ok,
        trainable_ok=trainable_ok,
        total_ok=total_ok,
        all_ok=file_ok and trainable_ok and total_ok,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 第三口径：激活字节与 GPU 同步计时
# ---------------------------------------------------------------------------
class ActivationProfiler:
    """用 forward hook 记录各模块输出张量字节数（激活口径）。"""

    def __init__(self) -> None:
        self.by_module: Dict[str, int] = {}
        self._handles: List[Any] = []

    def start(self, module: nn.Module) -> "ActivationProfiler":
        self.by_module.clear()

        def _make(name: str):
            def _hook(mod, inp, out):
                n = 0
                if isinstance(out, torch.Tensor):
                    n += out.numel() * out.element_size()
                elif isinstance(out, (tuple, list)):
                    for t in out:
                        if isinstance(t, torch.Tensor):
                            n += t.numel() * t.element_size()
                self.by_module[name] = self.by_module.get(name, 0) + int(n)

            return _hook

        for name, m in module.named_modules():
            key = name or type(m).__name__
            self._handles.append(m.register_forward_hook(_make(key)))
        return self

    def stop(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    @property
    def total_bytes(self) -> int:
        return sum(self.by_module.values())

    def __enter__(self) -> "ActivationProfiler":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.stop()
        return False


def profile_activation_bytes(module: nn.Module, *args, **kwargs) -> int:
    prof = ActivationProfiler()
    prof.start(module)
    try:
        with torch.no_grad():
            module(*args, **kwargs)
    finally:
        prof.stop()
    return prof.total_bytes


def sync_if_cuda(tensor_or_device=None) -> None:
    """GPU 计时前后调用本函数（torch.cuda.synchronize）。"""
    dev = None
    if isinstance(tensor_or_device, torch.Tensor):
        dev = tensor_or_device.device
    elif tensor_or_device is not None:
        try:
            dev = torch.device(tensor_or_device)
        except (TypeError, ValueError):
            dev = None
    if dev is None and torch.cuda.is_available():
        dev = torch.device("cuda")
    if (
        dev is not None
        and getattr(dev, "type", None) == "cuda"
        and torch.cuda.is_available()
    ):
        torch.cuda.synchronize()


def benchmark_step(
    fn: Callable[[], Any],
    sample: Optional[torch.Tensor] = None,
    iters: int = 10,
    warmup: int = 3,
) -> float:
    """返回单次耗时（毫秒）。GPU 计时前后都做 torch.cuda.synchronize()。"""
    sync_if_cuda(sample)
    for _ in range(max(0, warmup)):
        fn()
    sync_if_cuda(sample)
    t0 = time.perf_counter()
    for _ in range(max(1, iters)):
        fn()
    sync_if_cuda(sample)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / max(1, iters)


__all__ = [
    "BudgetLimits",
    "ParamStats",
    "BudgetReport",
    "measure_params",
    "estimate_weight_file_bytes",
    "check_budget",
    "numel_bytes",
    "format_bytes",
    "ActivationProfiler",
    "profile_activation_bytes",
    "sync_if_cuda",
    "benchmark_step",
]
