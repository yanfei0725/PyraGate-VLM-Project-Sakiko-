"""HX3 · Shared Tensor Execution System（设计文档 §4.1）。

六个原语统一入口：shared_project / unified_norm / unified_gate /
structured_layout / fused_reduce / joint_contract。

禁止六个各自持有 cache 的单例：所有缓存统一挂在 ExecutionContext 上，
按 (data_ptr, version, shape, dtype, device) 失效，上限 16 项，且不是
nn.Module / Parameter / buffer，绝不进入 state_dict。

纯 torch/stdlib，import 无副作用；默认不接入生产链路。
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Hashable, Iterable, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import torch

__all__ = [
    "CacheKey",
    "make_cache_key",
    "MAX_CACHE_ENTRIES",
    "ExecutionContext",
    "get_default_context",
    "reset_default_context",
    "shared_project",
    "NormMode",
    "unified_norm",
    "GateSpec",
    "unified_gate",
    "LAYOUT_REGISTRY",
    "structured_layout",
    "fused_reduce",
    "JointSpec",
    "joint_contract",
]


class CacheKey(NamedTuple):
    """§4.1 规定的五元失效协议。"""

    data_ptr: int
    version: int
    shape: Tuple[int, ...]
    dtype: torch.dtype
    device: torch.device


def make_cache_key(x: torch.Tensor) -> CacheKey:
    """张量身份键：指针 + 版本号 + 形状 + dtype + 设备。"""
    return CacheKey(x.data_ptr(), x._version, tuple(x.shape), x.dtype, x.device)


MAX_CACHE_ENTRIES: int = 16


def _mentions_ptr(key: Any, ptr: int) -> bool:
    if isinstance(key, CacheKey):
        return key.data_ptr == ptr
    if isinstance(key, (tuple, list)):
        return any(_mentions_ptr(item, ptr) for item in key)
    return False


class ExecutionContext:
    """六个原语共享的唯一缓存上下文（LRU，上限 16）。

    - key 来自 make_cache_key，覆盖 data_ptr/version/shape/dtype/device；
    - 普通对象而非 nn.Module，因此永远不会进入 state_dict；
    - resolve() 命中即 move_to_end，超限时淘汰最久未用项。
    """

    def __init__(self, max_entries: int = MAX_CACHE_ENTRIES) -> None:
        self.max_entries = max(1, int(max_entries))
        self._cache: "OrderedDict[Hashable, Any]" = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def key_for(self, x: torch.Tensor) -> CacheKey:
        return make_cache_key(x)

    def composite_key(
        self,
        tag: str,
        tensors: Iterable[Any],
        *,
        extras: Iterable[Any] = (),
    ) -> Tuple[Any, ...]:
        """多张量复合键：每张张量各取五元协议键，再附带原语参数。"""
        keys = tuple(make_cache_key(t) if isinstance(t, torch.Tensor) else t for t in tensors)
        return (tag, keys, tuple(extras))

    def resolve(self, key: Hashable, producer: Callable[[], Any]) -> Any:
        if key in self._cache:
            self._hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        self._misses += 1
        value = producer()
        self._cache[key] = value
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)
            self._evictions += 1
        return value

    def get(self, key: Hashable, default: Any = None) -> Any:
        return self._cache.get(key, default)

    def keys(self) -> Tuple[Hashable, ...]:
        return tuple(self._cache.keys())

    def invalidate(self, target: Any = None) -> int:
        """按张量 data_ptr 失效，或按精确 key 失效；target=None 清空。"""
        if target is None:
            n = len(self._cache)
            self._cache.clear()
            return n
        if isinstance(target, torch.Tensor):
            ptr = target.data_ptr()
            keys = [k for k in self._cache if _mentions_ptr(k, ptr)]
        else:
            keys = [k for k in self._cache if k == target]
        for key in keys:
            del self._cache[key]
        return len(keys)

    def clear(self) -> int:
        return self.invalidate()

    def stats(self) -> Dict[str, int]:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "size": len(self._cache),
            "max_entries": self.max_entries,
        }


_DEFAULT_CONTEXT: Optional[ExecutionContext] = None


def get_default_context() -> ExecutionContext:
    """惰性创建的全局唯一上下文（不在 import 时创建，无副作用）。"""
    global _DEFAULT_CONTEXT
    if _DEFAULT_CONTEXT is None:
        _DEFAULT_CONTEXT = ExecutionContext()
    return _DEFAULT_CONTEXT


def reset_default_context() -> None:
    global _DEFAULT_CONTEXT
    _DEFAULT_CONTEXT = None


# ----------------------------- 原语 1：共享投影 -----------------------------
def shared_project(
    x: torch.Tensor,
    W_shared: torch.Tensor,
    delta_w: Optional[torch.Tensor] = None,
    *,
    ctx: Optional[ExecutionContext] = None,
) -> torch.Tensor:
    """y = x @ (W_shared + ΔW)：共享基底 + 专属低秩残差。ΔW=0 时退化为共享投影。"""
    weight = W_shared if delta_w is None else W_shared + delta_w
    if ctx is None:
        return x @ weight
    tensors: Tuple[Any, ...] = (x, W_shared) if delta_w is None else (x, W_shared, delta_w)
    key = ctx.composite_key("shared_project", tensors)
    return ctx.resolve(key, lambda: x @ weight)


# ----------------------------- 原语 2：统一归一化 ---------------------------
class NormMode:
    IDENTITY = "identity"
    RMS = "rms"
    LAYER = "layer"
    COND_RMS = "cond_rms"
    COND_LAYER = "cond_layer"


def unified_norm(
    x: torch.Tensor,
    mode: str = NormMode.RMS,
    cond: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    ctx: Optional[ExecutionContext] = None,
) -> torch.Tensor:
    """RMS / LayerNorm / 条件归一化的单一调度入口。

    cond_* 模式以 (1 + cond) 逐元素调制归一化结果（cond 需可广播到 x）。
    """

    m = str(mode).lower()
    if m in ("identity", "none"):
        return x
    if m not in (NormMode.RMS, NormMode.LAYER, NormMode.COND_RMS, NormMode.COND_LAYER):
        raise ValueError(f"未知归一化模式 {mode!r}")

    conditional = m in (NormMode.COND_RMS, NormMode.COND_LAYER)
    if conditional and cond is None:
        raise ValueError("条件归一化模式必须提供 cond")

    def _compute() -> torch.Tensor:
        if m in (NormMode.RMS, NormMode.COND_RMS):
            scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
            y = x * scale
        else:
            mean = x.mean(dim=-1, keepdim=True)
            var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
            y = (x - mean) * torch.rsqrt(var + eps)
        if conditional:
            y = y * (1 + cond)
        return y

    if ctx is None:
        return _compute()
    tensors: Tuple[Any, ...] = (x,) if cond is None else (x, cond)
    key = ctx.composite_key("unified_norm", tensors, extras=(m, float(eps)))
    return ctx.resolve(key, _compute)


# ------------------------------- 原语 3：统一门控 ---------------------------
@dataclass(frozen=True)
class GateSpec:
    """门控/调制/残差系数的统一描述（dict 也可直接传给 unified_gate）。"""

    mode: str = "residual"  # residual | mul | add | none
    gate: Any = 0.0
    residual_scale: float = 1.0


def unified_gate(
    x: torch.Tensor,
    gate_spec: Union[GateSpec, Mapping[str, Any], torch.Tensor, float, int, None] = None,
    *,
    ctx: Optional[ExecutionContext] = None,
) -> torch.Tensor:
    """门控单入口：residual: x + s*g*x；mul: x*g；add: x+g；none: x。"""
    if isinstance(gate_spec, GateSpec):
        spec = gate_spec
    elif isinstance(gate_spec, Mapping):
        spec = GateSpec(**dict(gate_spec))
    elif isinstance(gate_spec, (torch.Tensor, float, int)):
        spec = GateSpec(gate=gate_spec)
    else:
        spec = GateSpec()
    mode = str(spec.mode).lower()
    if mode == "none":
        return x
    g = spec.gate
    if mode in ("residual", "mul") and g is None:
        g = 1.0

    def _compute() -> torch.Tensor:
        if mode == "residual":
            return x + float(spec.residual_scale) * g * x
        if mode == "mul":
            return x * g
        if mode == "add":
            return x + (0.0 if g is None else g)
        raise ValueError(f"未知门控模式 {spec.mode!r}")

    if ctx is None:
        return _compute()
    tensors: Tuple[Any, ...] = (x,) if not isinstance(g, torch.Tensor) else (x, g)
    key = ctx.composite_key("unified_gate", tensors, extras=(mode, spec.residual_scale))
    return ctx.resolve(key, _compute)


# --------------------------- 原语 4：结构化张量布局 -------------------------
# 相对 canonical NCHW(N,C,H,W) 的轴置换，NCHW/NHWC 转换只有这一个注册点。
LAYOUT_REGISTRY: Dict[str, Tuple[int, ...]] = {
    "NCHW": (0, 1, 2, 3),
    "NHWC": (0, 2, 3, 1),
    "NWHC": (0, 3, 2, 1),
    "identity": (0, 1, 2, 3),
}


def _inverse_perm(perm: Tuple[int, ...]) -> Tuple[int, ...]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return tuple(inv)


def _compose(outer: Tuple[int, ...], inner: Tuple[int, ...]) -> Tuple[int, ...]:
    """(x.permute(inner)).permute(outer) == x.permute(compose(outer, inner))。"""
    return tuple(outer[inner[i]] for i in range(len(inner)))


def layout_plan(target_layout: str, source_layout: Optional[str] = None) -> Tuple[int, ...]:
    """返回从 source_layout 到 target_layout 的置换（布局契约注册表）。"""
    tgt = str(target_layout)
    src = "NCHW" if source_layout is None else str(source_layout)
    if tgt not in LAYOUT_REGISTRY:
        raise ValueError(f"未知目标布局 {target_layout!r}")
    if src not in LAYOUT_REGISTRY:
        raise ValueError(f"未知源布局 {source_layout!r}")
    return _compose(_inverse_perm(LAYOUT_REGISTRY[src]), LAYOUT_REGISTRY[tgt])


def structured_layout(
    x: torch.Tensor,
    target_layout: str,
    *,
    source_layout: Optional[str] = None,
    ctx: Optional[ExecutionContext] = None,
) -> torch.Tensor:
    """按注册表执行 NCHW/NHWC 等布局转换；布局计划在 ctx 中缓存。"""
    def _get_plan() -> Tuple[int, ...]:
        return layout_plan(target_layout, source_layout)

    if ctx is None:
        perm = _get_plan()
    else:
        key = ctx.composite_key(
            "structured_layout", (x,),
            extras=(str(target_layout), None if source_layout is None else str(source_layout)),
        )
        perm = ctx.resolve(key, _get_plan)
    if x.dim() != len(perm):
        if perm == tuple(range(x.dim())):
            return x
        raise ValueError(f"布局 {target_layout!r} 需要 {len(perm)} 维张量，实际 {x.dim()} 维")
    return x.permute(perm)


# ----------------------------- 原语 5：融合归约 -----------------------------
_REDUCTION_FNS: Dict[str, Callable[..., torch.Tensor]] = {
    "mean": torch.mean,
    "sum": torch.sum,
    "var": torch.var,
    "std": torch.std,
    "min": torch.amin,
    "max": torch.amax,
}


def fused_reduce(
    *stats: torch.Tensor,
    reductions: Sequence[str] = ("mean", "sum"),
    dim: int = -1,
    keepdim: bool = False,
    ctx: Optional[ExecutionContext] = None,
) -> Tuple[torch.Tensor, ...]:
    """多统计量、多归约一次调度：按 stat-major 顺序返回 (stat0.mean, stat0.sum, ...)。"""
    names = tuple(str(r).lower() for r in reductions)
    for name in names:
        if name not in _REDUCTION_FNS:
            raise ValueError(f"未知归约 {name!r}")

    def _compute() -> Tuple[torch.Tensor, ...]:
        out: list = []
        for tensor in stats:
            for name in names:
                out.append(_REDUCTION_FNS[name](tensor, dim=dim, keepdim=keepdim))
        return tuple(out)

    if ctx is None:
        return _compute()
    key = ctx.composite_key("fused_reduce", stats, extras=(names, dim, keepdim))
    return ctx.resolve(key, _compute)


# ----------------------------- 原语 6：联合收缩 -----------------------------
@dataclass(frozen=True)
class JointSpec:
    """J-09 风格联合收缩契约：einsum 方程 + 说明。"""

    equation: str
    description: str = ""


def joint_contract(
    inputs: Sequence[torch.Tensor],
    spec: Union[JointSpec, str],
    *,
    ctx: Optional[ExecutionContext] = None,
) -> torch.Tensor:
    """多输入按统一 einsum 方程收缩；合并 GEMM 路径的契约入口。"""
    equation = spec.equation if isinstance(spec, JointSpec) else str(spec)
    tensors = tuple(inputs)

    def _compute() -> torch.Tensor:
        return torch.einsum(equation, *tensors)

    if ctx is None:
        return _compute()
    key = ctx.composite_key("joint_contract", tensors, extras=(equation,))
    return ctx.resolve(key, _compute)
