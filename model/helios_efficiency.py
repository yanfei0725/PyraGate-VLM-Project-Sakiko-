"""HELIOS-X 执行效率子系统：G/T/L 三层缓存 + Multi-Rate + EBM 跨链一致性 Gate。

对应蓝图 §9（X3D-inspired Execution Fabric）与 §10（EBM 双链一致性）。
独立模块，零门控起步。核心原则：所有缓存带版本/σ范围/强制刷新，
防止高σ激活被错误复用到低σ；EBM 只在训练期做能量监督，推理期只保留
轻量 gate（不做梯度下降式能量最小化，避免抵消速度收益）。

组件：
  - TierCache（G/T/L）：带 version/σ范围/阈值/强制刷新的缓存基类
  - MultiRateScheduler：三计算时钟（global<regional<local），按 step 决定是否更新
  - EnergyRegularizedCoupling：跨链一致性能量（layout/object/motion/appearance），
    推理期输出轻量 gate（tanh 零起步），训练期可算 energy loss。
"""

import os
from typing import Optional, Dict, Tuple
import torch
import torch.nn as nn

# OPT-IN 统一状态读写接口（C,S,R 联合更新）：默认关，能量/gate 行为逐值不变。
_G4_UNIFIED_STATE = os.environ.get("G4_HELIO_UNIFIED_STATE", "0") == "1"


def _pool_pair(s: torch.Tensor, r: torch.Tensor, need_pair: bool = False,
               keepdim: bool = False):
    """共享的跨链池化/配对/能量统计入口（helios_full 复用同一口径）。

    默认 ``x.mean(dim=1)`` 与原 ``EnergyRegularizedCoupling._pooled`` 一致；
    ``need_pair=True`` 时额外给出 ``cat([sp,rp])`` 供四个能量 MLP 共享一次配对。
    没有参数、没有数值口径变化，严格等价。
    """
    sp = s.mean(dim=1, keepdim=keepdim)
    rp = r.mean(dim=1, keepdim=keepdim)
    if need_pair:
        return sp, rp, torch.cat([sp, rp], dim=-1)
    return sp, rp


class TierCache:
    """带完整失效条件的分层缓存（G-Cache / T-Cache / L-Cache 通用）。

    失效条件：
      - version 不匹配（模型/上下文变了）
      - σ 超出适用范围 [sigma_lo, sigma_hi]
      - 强制刷新标记（关键层/新出现区域）
      - 特征漂移超阈值（复用前比对当前输入的轻量摘要）
    """
    def __init__(self, name: str, sigma_lo: float = 0.0, sigma_hi: float = 1.0,
                 drift_threshold: float = 0.5, version: str = "v0"):
        self.name = name
        self.sigma_lo = float(sigma_lo)
        self.sigma_hi = float(sigma_hi)
        self.drift_threshold = float(drift_threshold)
        self.version = version
        self.value: Optional[torch.Tensor] = None
        self.summary: Optional[torch.Tensor] = None   # 输入摘要（用于漂移检测）
        self.hits = 0
        self.misses = 0

    def _in_range(self, sigma: float) -> bool:
        return self.sigma_lo <= float(sigma) <= self.sigma_hi

    def _drift_ok(self, summary: torch.Tensor) -> bool:
        if self.summary is None or summary.shape != self.summary.shape:
            return False
        # 余弦距离作漂移度量：< threshold 视为稳定可复用
        a = summary.float().reshape(-1)
        b = self.summary.float().reshape(-1)
        cos = torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
        return cos >= self.drift_threshold

    def get(self, sigma: float, summary: torch.Tensor,
            version: str, force_refresh: bool = False) -> Optional[torch.Tensor]:
        if (self.value is None or force_refresh or version != self.version
                or not self._in_range(sigma) or not self._drift_ok(summary)):
            self.misses += 1
            return None
        self.hits += 1
        return self.value

    def put(self, sigma: float, summary: torch.Tensor, value: torch.Tensor,
            version: str) -> None:
        self.value = value.detach()
        self.summary = summary.detach()
        self.version = version

    def clear(self) -> None:
        self.value = None
        self.summary = None

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"name": self.name, "hits": self.hits, "misses": self.misses,
                "hit_rate": self.hits / total if total else 0.0}


class MultiRateScheduler:
    """三计算时钟：global<regional<local。返回某 step 是否该更新某级。

    例如 global_r=8 表示每 8 步更新一次全局结构，regional_r=4，local_r=1。
    高σ阶段可提高 global 频率、低σ阶段聚焦 local（S2PD 思想）。
    """
    def __init__(self, global_r: int = 8, regional_r: int = 4, local_r: int = 1):
        self.rates = {"global": max(1, int(global_r)),
                      "regional": max(1, int(regional_r)),
                      "local": max(1, int(local_r))}

    def should_update(self, tier: str, step: int) -> bool:
        r = self.rates.get(tier, 1)
        return step % r == 0


class EnergyRegularizedCoupling(nn.Module):
    """EBM 跨链一致性（§10）：layout/object/motion/appearance 四项能量。

    训练期：forward_energy() 返回各项能量，供 loss 做能量监督（需要正负样本）。
    推理期：forward_gate() 输出轻量一致性 gate（tanh 零起步 → 恒等），
    不做反复梯度下降式能量最小化。

    能量定义用简单的可学习投影 + 距离，避免复杂 EBM 采样开销。
    """

    # OPT-IN 类级开关（构造签名不变）
    _g4_unified_state = _G4_UNIFIED_STATE

    def __init__(self, dim: int, hidden: int = 256, with_energy: bool = False):
        super().__init__()
        # 2026-11-30 N1 修复：4 个 energy MLP 在主干无调用方，开启即白带 4.72M 死参数。
        # 默认不构造；只有显式 with_energy=True（真正接能量 loss）时才建。
        self.with_energy = bool(with_energy)
        for _name in ("layout", "object", "motion", "appearance"):
            if self.with_energy:
                setattr(self, f"{_name}_proj",
                        nn.Sequential(nn.Linear(dim * 2, hidden), nn.SiLU(),
                                      nn.Linear(hidden, 1)))
            else:
                setattr(self, f"{_name}_proj", None)
        # 零起步恒等；原 0.3 (tanh=0.291) 实测使 R 链整体替换 29%，非零门控。
        self.infer_gate = nn.Parameter(torch.tensor(0.0))

    def _pooled(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=1)  # [B,C]

    def forward_energy(self, s: torch.Tensor, r: torch.Tensor) -> Dict[str, torch.Tensor]:
        """训练期：结构链/渲染链的四项一致性能量。s,r: [B,N,C]。"""
        if not self.with_energy:
            raise RuntimeError(
                "EnergyRegularizedCoupling 构造时未开 with_energy，energy MLP 不存在；"
                "若需要能量监督请显式 with_energy=True 并接入训练 loss")
        # 四项能量共享一次池化 + 一次配对（原实现也是 pair 只算一次）。
        _, _, pair = _pool_pair(s, r, need_pair=True)
        return {
            "layout": self.layout_proj(pair).squeeze(-1),
            "object": self.object_proj(pair).squeeze(-1),
            "motion": self.motion_proj(pair).squeeze(-1),
            "appearance": self.appearance_proj(pair).squeeze(-1),
        }

    def forward_gate(self, s: torch.Tensor, r: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """推理期：轻量一致性 gate（零起步恒等）。不做能量最小化迭代。

        用结构/渲染池化差的投影作为一致性校正方向，乘 tanh(gate)（零起步）。
        gate 参数有真实梯度通路，不是死参数。
        """
        g = torch.tanh(self.infer_gate).to(s.dtype)
        sp, rp = _pool_pair(s, r)
        # 一致性校正：渲染应贴近结构规划；校正量 = (结构池化 - 渲染池化) 广播
        corr_s = (rp - sp).unsqueeze(1)  # [B,1,C]
        corr_r = (sp - rp).unsqueeze(1)
        return s + g * corr_s, r + g * corr_r

    def joint_energy_stats(self, s: torch.Tensor, r: torch.Tensor) -> Dict[str, torch.Tensor]:
        """OPT-IN（G4_HELIO_UNIFIED_STATE=1）：供 C/S/R 联合更新读取的统计量。

        默认不调用，不改变 forward_gate / forward_energy 的任何行为，也不新增参数。
        """
        if not self._g4_unified_state:
            raise RuntimeError(
                "统一状态读写接口为 opt-in；需显式置 G4_HELIO_UNIFIED_STATE=1"
                " 或设置实例属性 _g4_unified_state=True 后调用")
        sp, rp, pair = _pool_pair(s, r, need_pair=True)
        return {"s_pool": sp, "r_pool": rp, "pair": pair,
                "gate": torch.tanh(self.infer_gate).to(s.dtype)}
