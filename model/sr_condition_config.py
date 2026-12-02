# -*- coding: utf-8 -*-
"""S/R 双链独立条件配置（2026-12-02）。

审计结论（事实，不是推测）：当前 SDS 双链只有**链宽**独立
（`sds_s_dim` / `sds_r_dim`），条件侧共享 `cond_proj` / plan 注入，
不存在"S 链收哪些条件、R 链收哪些条件"的独立配置。

本模块只做**配置与判定**，不产生任何张量、不改变旧行为：
- 默认 `mode="legacy"`：两条链接受全部条件，与原实现逐值等价；
- `mode="split"`：按字段独立开关，供 NASR / 后续门控消费；
- 校验拒绝"split 但两条链完全一致"这种无效配置，避免假装已分离。

字段含义对齐方案 §2（SPB 输出）与 §5（NASR 注入）：
    text     池化文本条件（全局语义）
    plan     SPB/AST 编译出的语义计划 token
    state    HWM 世界状态摘要
    event    CDA 事件转移条件
    geometry N3D 几何视图
    pooled   参考 latent 池化（局部视觉）
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Tuple

__all__ = [
    "CONDITION_KINDS",
    "ChainCondition",
    "SRConditionConfig",
    "resolve_sr_condition_config",
]

CONDITION_KINDS: Tuple[str, ...] = (
    "text", "plan", "state", "event", "geometry", "pooled",
)


@dataclass(frozen=True)
class ChainCondition:
    """单条链（S 或 R）接受哪些条件，以及各自的权重上限。"""

    accepts: Mapping[str, bool] = field(
        default_factory=lambda: {k: True for k in CONDITION_KINDS})
    weights: Mapping[str, float] = field(
        default_factory=lambda: {k: 1.0 for k in CONDITION_KINDS})

    def __post_init__(self) -> None:
        unknown = set(self.accepts) - set(CONDITION_KINDS)
        if unknown:
            raise ValueError(f"unknown condition kinds: {sorted(unknown)}")
        if set(self.accepts) != set(CONDITION_KINDS):
            missing = set(CONDITION_KINDS) - set(self.accepts)
            raise ValueError(f"missing condition kinds: {sorted(missing)}")
        for k, w in self.weights.items():
            if k not in CONDITION_KINDS:
                raise ValueError(f"unknown weight kind: {k}")
            if not isinstance(w, (int, float)) or w < 0:
                raise ValueError(f"weight {k} must be a non-negative number, got {w!r}")

    def allows(self, kind: str) -> bool:
        if kind not in CONDITION_KINDS:
            raise ValueError(f"unknown condition kind: {kind}")
        return bool(self.accepts[kind]) and float(self.weights.get(kind, 0.0)) > 0.0

    def weight(self, kind: str) -> float:
        if kind not in CONDITION_KINDS:
            raise ValueError(f"unknown condition kind: {kind}")
        return float(self.weights.get(kind, 0.0)) if self.accepts[kind] else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"accepts": dict(self.accepts), "weights": dict(self.weights)}


def _full_chain() -> ChainCondition:
    return ChainCondition()


@dataclass(frozen=True)
class SRConditionConfig:
    """S/R 条件配置。`legacy` 必须与旧行为完全一致，才允许作为默认。"""

    mode: str = "legacy"
    s: ChainCondition = field(default_factory=_full_chain)
    r: ChainCondition = field(default_factory=_full_chain)
    # 两条链共享同一个条件投影时，split 配置只能影响"用不用"，不能影响"投影形状"。
    shared_projection: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("legacy", "split"):
            raise ValueError(f"mode must be legacy|split, got {self.mode!r}")
        if self.mode == "legacy":
            # legacy 语义就是"两条链全收"，不接受半套配置混进来。
            if self.s != _full_chain() or self.r != _full_chain():
                raise ValueError("legacy mode requires both chains to accept all conditions")
        else:
            if self.s == self.r:
                raise ValueError(
                    "split mode requires S and R to differ; identical chains are legacy")

    def chain(self, name: str) -> ChainCondition:
        if name == "s":
            return self.s
        if name == "r":
            return self.r
        raise ValueError(f"chain must be 's' or 'r', got {name!r}")

    def allows(self, chain: str, kind: str) -> bool:
        return self.chain(chain).allows(kind)

    def weight(self, chain: str, kind: str) -> float:
        return self.chain(chain).weight(kind)

    def as_scale(self, chain: str) -> Dict[str, float]:
        """给注入端用的逐类缩放表；legacy 下全 1.0（严格等价旧路径）。"""
        c = self.chain(chain)
        return {k: c.weight(k) if c.accepts[k] else 0.0 for k in CONDITION_KINDS}

    def describe(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "shared_projection": bool(self.shared_projection),
            "s": self.s.to_dict(),
            "r": self.r.to_dict(),
            "s_only": sorted(k for k in CONDITION_KINDS
                             if self.s.allows(k) and not self.r.allows(k)),
            "r_only": sorted(k for k in CONDITION_KINDS
                             if self.r.allows(k) and not self.s.allows(k)),
        }


def _chain_from_cfg(cfg: Any, prefix: str) -> ChainCondition:
    accepts = {k: bool(getattr(cfg, f"{prefix}_accepts_{k}", True)) for k in CONDITION_KINDS}
    weights = {k: float(getattr(cfg, f"{prefix}_weight_{k}", 1.0)) for k in CONDITION_KINDS}
    return ChainCondition(accepts=accepts, weights=weights)


def resolve_sr_condition_config(cfg: Any) -> SRConditionConfig:
    """从模型 cfg 解析；缺字段一律回落 legacy，保证旧 ckpt/配置可用。"""
    mode = str(getattr(cfg, "sr_cond_mode", "legacy") or "legacy")
    if mode not in ("legacy", "split"):
        raise ValueError(f"cfg.sr_cond_mode must be legacy|split, got {mode!r}")
    if mode == "legacy":
        return SRConditionConfig(mode="legacy")
    return SRConditionConfig(
        mode="split",
        s=_chain_from_cfg(cfg, "sr_s"),
        r=_chain_from_cfg(cfg, "sr_r"),
        shared_projection=bool(getattr(cfg, "sr_shared_projection", True)),
    )


def with_split(
    cfg: SRConditionConfig,
    *,
    s_off: Tuple[str, ...] = (),
    r_off: Tuple[str, ...] = (),
) -> SRConditionConfig:
    """便利构造：在 legacy 全收基础上关掉指定链的指定条件。"""
    def _mk(off: Tuple[str, ...]) -> ChainCondition:
        acc = {k: (k not in off) for k in CONDITION_KINDS}
        return ChainCondition(accepts=acc)

    return replace(cfg, mode="split", s=_mk(s_off), r=_mk(r_off))
