"""HX5 · GCF-2 —— 分区激活检查点 + 低成本状态缓存。

设计要点（文档强调）：**冻结权重 != 零反向开销**。即使 Knowledge Fabric 的基底
被冻结，梯度仍可能穿过冻结基底传回输入，因此中间激活依然需要保留/重算。
解决方案：分区激活检查点（torch.utils.checkpoint）+ 低成本瞬态状态缓存。

本模块只保存计算中间态（NeuralRegister 语义），不新增/不覆盖世界状态。
import 无副作用，不实例化。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


@dataclass
class PartitionConfig:
    partition_size: int = 2
    use_checkpoint: bool = True
    cache_states: bool = True
    max_cache_entries: int = 16

    def __post_init__(self) -> None:
        if self.partition_size <= 0:
            raise ValueError("partition_size 必须为正整数")


class LowCostStateCache:
    """低成本瞬态状态缓存（不是世界状态，不参与序列化/回滚）。"""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = int(max_entries)
        self._data: "Dict[Any, torch.Tensor]" = {}

    def put(self, key: Any, value: torch.Tensor) -> None:
        self._data[key] = value
        if len(self._data) > self.max_entries:
            # 丢弃最早插入的键（Python dict 保序）。
            oldest = next(iter(self._data))
            del self._data[oldest]

    def get(self, key: Any) -> Optional[torch.Tensor]:
        return self._data.get(key)

    def clear(self) -> None:
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)

    def keys(self):
        return tuple(self._data.keys())


class ActivationPartitioner(nn.Module):
    """把层列表按 partition_size 分组，逐组做激活检查点。

    前向数值与普通逐层执行一致；反传时通过重算分组激活降低峰值显存，
    但梯度仍完整回传（包括穿过被冻结的参数）。
    """

    def __init__(
        self,
        modules: Sequence[nn.Module],
        config: Optional[PartitionConfig] = None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(list(modules))
        self.config = config or PartitionConfig()
        self.cache = LowCostStateCache(self.config.max_cache_entries)
        self._groups: List[List[int]] = [
            list(range(i, min(i + self.config.partition_size, len(self.layers))))
            for i in range(0, len(self.layers), self.config.partition_size)
        ]

    def _run_group(self, group_idx: int, x: torch.Tensor) -> torch.Tensor:
        out = x
        for li in self._groups[group_idx]:
            out = self.layers[li](out)
        if self.config.cache_states:
            self.cache.put(("group", group_idx), out)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for gi in range(len(self._groups)):
            if self.config.use_checkpoint and self.training:
                out = checkpoint(self._run_group, gi, out, use_reentrant=False)
            else:
                out = self._run_group(gi, out)
        return out

    @property
    def num_partitions(self) -> int:
        return len(self._groups)


def partitioned_checkpoint(
    modules: Sequence[nn.Module],
    x: torch.Tensor,
    partition_size: int = 2,
    use_checkpoint: bool = True,
    cache: Optional[LowCostStateCache] = None,
) -> torch.Tensor:
    """函数式分区检查点入口；不修改传入模块，不写任何文件。"""
    cfg = PartitionConfig(
        partition_size=partition_size,
        use_checkpoint=use_checkpoint,
        cache_states=cache is not None,
    )
    partitioner = ActivationPartitioner(modules, cfg)
    if cache is not None:
        partitioner.cache = cache
    return partitioner(x)


class BackwardCostProbe:
    """统计反向传播是否确实穿过（含被冻结的）模块——证明"冻结!=零反向开销"。

    用法::

        with BackwardCostProbe([m1, m2]) as probe:
            out = model(x)
            out.sum().backward()
        print(probe.counts)
    """

    def __init__(self, modules: Sequence[nn.Module]) -> None:
        self.modules = list(modules)
        self.counts: Dict[str, int] = {}
        self._handles: List[Any] = []

    def __enter__(self) -> "BackwardCostProbe":
        for i, m in enumerate(self.modules):
            name = f"{type(m).__name__}_{i}"
            self.counts[name] = 0

            def _hook(mod, grad_in, grad_out, key=name):
                self.counts[key] += 1

            self._handles.append(m.register_full_backward_hook(_hook))
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


def assert_backward_reaches_frozen(module: nn.Module) -> bool:
    """构造一个最小反向检查：冻结参数仍产生非零输入梯度则返回 True。"""
    with torch.enable_grad():
        x = torch.randn(4, 8, requires_grad=True)
        m = module
        for p in m.parameters():
            p.requires_grad_(False)
        y = m(x)
        y.sum().backward()
        return bool(x.grad is not None and torch.count_nonzero(x.grad).item() > 0)


__all__ = [
    "PartitionConfig",
    "LowCostStateCache",
    "ActivationPartitioner",
    "partitioned_checkpoint",
    "BackwardCostProbe",
    "assert_backward_reaches_frozen",
]
