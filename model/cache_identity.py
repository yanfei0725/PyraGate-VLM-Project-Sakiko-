# -*- coding: utf-8 -*-
"""CacheKey / 缓存复用判据 —— X3D-AR 的 L0 契约层（纯数据，不碰模型）。

来源：USPG / X3D-AR 方案调研 + 实现设计
      the X3D/AR audit note §1.2

职责边界
--------
1. 只有 frozen dataclass + 纯函数；无 torch、无 RNG、不进前向。
2. 统一管理"什么能复用"的身份契约，不强制统一张量格式。
   SP-MTP KV / SDS-X KV / Scene Memory / Diffusion Feature Cache 类型隔离。
3. 不适用字段用显式哨兵 ``-1`` / ``"n/a"``，**不填默认值冒充有效**——
   这是方案反复强调的点，防止"看起来匹配其实语义不同"的静默错误。
4. 收益判据是 Net Benefit，不是 Hit Rate。任何缓存路径接入前必须实测
   net_benefit > 0；且**禁止用 .item()/.cpu() 读 GPU 标量来算这些量**
   （会重新引入隐式同步，撞上刚修好的 ROCm 竞态防线）。

回滚开关：``PYRAGATE_CACHE_IDENTITY=0`` 时禁用校验（旧行为：不做身份比对）。
默认 1（开启）。
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple

# 不适用哨兵：比较时跳过该字段，而不是拿默认值去匹配
NA_INT = -1
NA_STR = "n/a"


def identity_enabled() -> bool:
    v = os.environ.get("PYRAGATE_CACHE_IDENTITY")
    if v is None:
        return True
    return str(v).strip().lower() not in {"0", "false", "no", "off", "none", ""}


@dataclass(frozen=True)
class CacheKey:
    """缓存条目身份。任一张量要复用，必须先过 identity 比对。

    关键字段对应本项目真实踩过的坑：
      weight_version      换 ckpt 后不得复用旧缓存（strict=False 静默丢权重事故）
      stream_id           S/R 双流不得混用 KV
      diffusion_timestep  去噪不同步不得复用 dynamic KV
      noise_regime        low/mid/high 四档口径不得串（low 是 stop_sigma 事故）
      scene_revision      场景状态变更后缓存必须失效
    """
    model_version: str = NA_STR
    weight_version: str = NA_STR
    branch_id: str = NA_STR            # s | r | spmtp | diffusion
    layer_id: int = NA_INT
    attention_type: str = NA_STR       # full | bsa | sdpa_flash
    head_group: int = NA_INT
    stream_id: str = NA_STR            # s | r
    token_or_tile_range: Tuple[int, int] = (NA_INT, NA_INT)
    position_version: int = NA_INT
    scene_revision: int = NA_INT
    condition_version: int = NA_INT
    causal_dependency_version: int = NA_INT
    diffusion_timestep: int = NA_INT
    noise_regime: str = NA_STR         # low | mid | high | pure_noise
    chunk_id: int = NA_INT
    dtype: str = NA_STR
    layout: str = NA_STR
    # 2026-12-08 P1-1：缓存代次。模型/缓存策略升级后 +1，使所有旧条目
    # fingerprint 变化而自动失效，防止回滚或架构更新后读到旧口径数据。
    # 默认 NA（不适用）→ compatible/fingerprint 对旧调用完全兼容，零行为变化。
    cache_generation: int = NA_INT

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def fingerprint(self) -> str:
        """稳定指纹，供 Cache Index 做 key。不适用字段用哨兵串，避免歧义。"""
        blob = "|".join(f"{k}={v}" for k, v in self.to_dict().items())
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def compatible(self, other: "CacheKey") -> Tuple[bool, str]:
        """逐字段比对。任一方为哨兵视为"不适用，跳过"；双方都有值且不等则不兼容。

        返回 (是否兼容, 首个不兼容字段名)；兼容时字段名为 ""。
        """
        if not identity_enabled():
            return True, "disabled"
        for f in self.to_dict().keys():
            a = getattr(self, f)
            b = getattr(other, f)
            if _is_na(a) or _is_na(b):
                continue
            if a != b:
                return False, f
        return True, ""

    def describe(self) -> str:
        parts = [f"{k}={v}" for k, v in self.to_dict().items()
                 if not _is_na(v)]
        return "CacheKey(" + ", ".join(parts) + ")"


def _is_na(v: Any) -> bool:
    if isinstance(v, str):
        return v in (NA_STR, "")
    if isinstance(v, tuple):
        return all(isinstance(x, int) and x == NA_INT for x in v)
    if isinstance(v, int):
        return v == NA_INT
    return False


def weight_version_from_sha256(digest: str) -> str:
    """从 ckpt SHA256 取 8 位版本串；空输入返回哨兵，不伪造版本。"""
    if not digest or not isinstance(digest, str):
        return NA_STR
    return digest.strip().lower()[:8] or NA_STR


@dataclass
class CacheVerdict:
    """一次缓存查询的判定结果。"""
    hit_type: str                       # exact | predictive | partial | miss | invalidated
    key: CacheKey
    reason: str = ""
    estimated_error: float = 0.0
    bypass: bool = False                # True 表示必须重算（Dense 回退）

    def describe(self) -> str:
        return (f"CacheVerdict({self.hit_type} key={self.key.fingerprint()} "
                f"err={self.estimated_error:.4g} bypass={self.bypass} "
                f"reason={self.reason})")


def net_benefit(recompute_saved_ms: float, manage_ms: float,
                transfer_ms: float, error_recovery_ms: float) -> float:
    """缓存真实收益 = 省下的重算 - 管理成本 - 搬运成本 - 误差恢复成本。

    命中率高但搬运/同步成本更高 = 负收益 = 不该启用。
    注意：调用方必须用异步 event + 一次性汇总来测这些量，
    不得用 .item()/.cpu()/float(tensor) 在热路径读 GPU 标量。
    """
    return float(recompute_saved_ms) - float(manage_ms) - float(transfer_ms) - float(error_recovery_ms)


def should_adopt(recompute_saved_ms: float, manage_ms: float,
                 transfer_ms: float, error_recovery_ms: float,
                 margin_ms: float = 0.0) -> bool:
    """是否采用缓存路径；net benefit 必须为正且超过裕度。"""
    return net_benefit(recompute_saved_ms, manage_ms,
                       transfer_ms, error_recovery_ms) > margin_ms


def dense_fallback_verdict(key: CacheKey, reason: str = "no cache / error") -> CacheVerdict:
    """保留 Dense Attention / 全量重算作为安全回退路径（方案硬要求）。"""
    return CacheVerdict(hit_type="miss", key=key, reason=reason, bypass=True)
