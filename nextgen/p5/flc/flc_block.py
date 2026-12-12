"""FLCBlock：单个 block 内的 FLC 统一组合。

文档：思考了 43s.docx §二.4/.5/.7。
关键约束：不是每个 block 都跑满 300M 算子。
  - ACR 只连镜像层/锚点层；
  - STR 只在关系阶段之后运行，且复用已有 scan；
  - DSG 全程维护一份分组状态（浅层形成、深层精炼）；
  - SGO 只在选定阶段做较重空间计算；
  - MFR 只在细节阶段复用结构表示。
所有算子输出都进入主干残差（不是旁挂），可被梯度训练到。
cross-block 状态（锚点 bank / DSG state）显式传递，兼容 gradient checkpoint。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..ops import sanitize
from .cross_depth import CrossDepthRetrieval
from .dual_state import DualStrandGenerativeState
from .multiscale import MultiScaleFormation
from .spatial_ops import SpatialGenerativeOperators
from .spatiotemporal import SpatiotemporalRelationCore


class FLCBlock(nn.Module):
    def __init__(self, spec, layer: int):
        super().__init__()
        self.layer, self.spec = layer, spec
        d, ds = spec.d, spec.ds
        self.acr = CrossDepthRetrieval(spec, layer)
        self.str_core = SpatiotemporalRelationCore(spec) if layer in spec.str_layers else None
        self.dsg = DualStrandGenerativeState(spec, layer) if layer in spec.dsg_layers else None
        self.sgo = SpatialGenerativeOperators(spec) if layer in spec.sgo_layers else None
        self.mfr = MultiScaleFormation(spec) if layer in spec.mfr_layers else None
        # 当前层的压缩状态代理（[B,F,N,d] -> [B,ds]），供 STR/DSG 使用；
        # 不修改既有 DualStrandBlock 接口，也不引入 GPU->CPU 同步。
        self.s_proj = nn.Linear(d, ds, bias=False)
        self.r_proj = nn.Linear(d, ds, bias=False)

    @staticmethod
    def init_state(spec, b: int, f: int, device, dtype):
        bank = CrossDepthRetrieval.empty_bank(
            b, f, len(spec.anchor_layers), spec.r_acr, device, dtype)
        dsg = DualStrandGenerativeState.empty_state(b, spec.g_state, device, dtype)
        return bank, dsg

    def forward(self, z: torch.Tensor, cond: torch.Tensor,
                bank: torch.Tensor, dsg: torch.Tensor,
                amfr_vec: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 审查发现：旧写法 zeros_like(z) + 连续全尺寸 add，白写 446M 元素/步。
        # 改成收集 term、首个 term 起算，省一次清零和一次 add。
        # ACR：跨深度稀疏检索（写/读锚点）
        acr_delta, bank = self.acr.step(z, bank)
        _terms = [acr_delta]
        # 当前层压缩摘要（代理 S/R 状态），不做同步
        pooled = z.mean(dim=(1, 2))
        s_sum, r_sum = self.s_proj(pooled), self.r_proj(pooled)
        # STR：时空关系进入状态更新
        if self.str_core is not None:
            _terms.append(self.str_core(z, s_sum, r_sum))
        # DSG：双链生成状态（不是第二个 PWIS）
        if self.dsg is not None:
            dsg_delta, dsg = self.dsg(z, s_sum, r_sum, cond, dsg)
            _terms.append(dsg_delta)
        # SGO：选定阶段的空间算子
        if self.sgo is not None:
            _terms.append(self.sgo(z))
        # MFR：细节阶段多尺度形成，运动来自 DSG
        if self.mfr is not None:
            _terms.append(self.mfr(z, dsg, amfr_vec))
        delta = _terms[0]
        for t in _terms[1:]:
            delta = delta + t
        return sanitize(z + delta), bank, dsg
