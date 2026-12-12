"""FLC-300 配置与层位分配（设计文档：思考了 43s.docx）。

严格口径：
- 300M 是**设计预算**，不是已验证结果；真实参数量由 FLCSpec.param_target / 实测统计给出。
- ACR 只连镜像层 + 少量结构锚点，不连所有层；不保存全部历史激活。
- STR 复用已有并行仿射 scan（p5.scan.parallel_affine_scan），不新增第二套时序传播系统。
- DSG 是 P5 主干内部生成状态，不是第二个 PWIS。
- SGO / MFR 只在选定阶段执行，避免每层承担全部算子成本。
- 不使用未经 ROCm/HIP 验证的稀疏注意力内核；只用规则张量、低秩投影、移位算子和 scan。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

from ...config import NextGenConfig


@dataclass
class FLCSpec:
    """由全局配置推导的 FLC 层位与秩。tiny 配置下自动收缩，满宽下接近预算。"""

    d: int
    depth: int
    ds: int
    r_acr: int
    r_str: int
    r_sgo: int
    g_state: int
    anchor_layers: List[int] = field(default_factory=list)
    mirror_layers: List[int] = field(default_factory=list)
    acr_readers: Set[int] = field(default_factory=set)
    str_layers: Set[int] = field(default_factory=set)
    dsg_layers: Set[int] = field(default_factory=set)
    sgo_layers: Set[int] = field(default_factory=set)
    mfr_layers: Set[int] = field(default_factory=set)

    # 设计预算（M），仅作对照；实测由 count_params 给出
    budget_m: Dict[str, float] = field(default_factory=lambda: dict(
        acr=55.0, str=85.0, dsg=65.0, sgo=65.0, mfr=30.0, total=300.0))

    def stage(self, layer: int) -> str:
        if layer < self.depth // 3:
            return "structure"
        if layer < 2 * self.depth // 3:
            return "relational"
        return "detail"

    def summary(self) -> Dict[str, object]:
        return dict(
            d=self.d, depth=self.depth, r_acr=self.r_acr, r_str=self.r_str,
            r_sgo=self.r_sgo, g_state=self.g_state,
            anchors=list(self.anchor_layers), mirrors=list(self.mirror_layers),
            acr_readers=sorted(self.acr_readers), str_layers=sorted(self.str_layers),
            sgo_layers=sorted(self.sgo_layers), mfr_layers=sorted(self.mfr_layers),
            budget_m=dict(self.budget_m),
        )


def build_spec(cfg: NextGenConfig) -> FLCSpec:
    """按 hidden_dim / depth 推导秩与层位，保证小模型不 OOM、大模型接近 300M 预算。"""
    d = int(cfg.hidden_dim)
    depth = max(3, int(cfg.depth))
    ds = int(cfg.state_dim)
    r_acr = max(12, d // 8)
    r_str = max(12, d // 16)
    r_sgo = max(12, d // 8)
    # 4 组状态 × g_state。DSG 每层维护一份，g_state 控制组内核数：
    # 满宽 d=2304/ds=128 时取 ds//2=64，使 DSG 接近 65M 设计预算。
    g_state = max(8, ds // 2)

    # 结构锚点：浅/中层，少量。anchor 只保留 [B,F,r]，不保留 [B,F,N,d]。
    n_anchor = max(1, min(int(cfg.flc_anchor_count), 3))
    anchors = [0] + [max(1, round(k * depth / (n_anchor + 1)))
                     for k in range(1, n_anchor + 1)]
    anchors = sorted(set(a for a in anchors if 0 <= a < depth))
    mirrors = sorted(set(depth - 1 - a for a in anchors if 0 <= depth - 1 - a < depth))

    readers = set(mirrors)
    # 少量全局锚点读取：只在后 1/3 的每隔一层读取第 0 层锚点
    # 锚点层本身不做自检索（避免信息短路），从 reader 集合中排除
    for l in range(2 * depth // 3, depth, 2):
        if l not in anchors:
            readers.add(l)
    readers -= set(anchors)

    str_layers = set(range(depth // 3, depth))          # 关系阶段 + 细节阶段
    dsg_layers = set(range(depth))                      # 全程维护，浅层形成、深层精炼
    # SGO 重算子只在关系/细节阶段的一半层执行
    sgo_layers = set(range(depth // 3, depth, 2))
    # MFR 在细节阶段按分辨率阶段复用结构表示
    mfr_layers = set(range(2 * depth // 3, depth, 2))

    if not getattr(cfg, "acr_on", True):
        readers, anchors, mirrors = set(), [], []
    if not getattr(cfg, "str_on", True):
        str_layers = set()
    if not getattr(cfg, "dsg_on", True):
        dsg_layers = set()
    if not getattr(cfg, "sgo_on", True):
        sgo_layers = set()
    if not getattr(cfg, "mfr_on", True):
        mfr_layers = set()

    return FLCSpec(
        d=d, depth=depth, ds=ds, r_acr=r_acr, r_str=r_str, r_sgo=r_sgo,
        g_state=g_state, anchor_layers=anchors, mirror_layers=mirrors,
        acr_readers=readers, str_layers=str_layers, dsg_layers=dsg_layers,
        sgo_layers=sgo_layers, mfr_layers=mfr_layers,
    )
