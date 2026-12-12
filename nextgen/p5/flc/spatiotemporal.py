"""STR：Spatiotemporal Relational Core（时空关系核心）。

文档：思考了 43s.docx §二.2。
  H = H_structure + H_appearance + H_motion + H_interaction
四类不是四个独立 latent，而是同一表示的关系视图：先低秩投影到共享基底，
再用三类算子读取不同关系：
  - SpatialRelation：帧内空间结构（局部窗口关系，不做 N×N 全矩阵）
  - TemporalRelation：跨帧状态变化（直接复用 p5.scan.parallel_affine_scan，
    不新增第二套时序传播系统）
  - InteractionRelation：对象间接触/遮挡（用 S/R 压缩摘要的点积关系）
关系进入主干状态更新（本模块输出直接进残差），不是只存在于训练损失。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ops import RMSNorm, sanitize
from ..scan import parallel_affine_scan


class SpatiotemporalRelationCore(nn.Module):
    def __init__(self, spec):
        super().__init__()
        d, r, ds = spec.d, spec.r_str, spec.ds
        self.d, self.r, self.ds = d, r, ds
        self.norm = RMSNorm(d)
        # 共享低秩基底 -> 四个关系视图（不是四个独立 latent）
        self.to_views = nn.Linear(d, 4 * r, bias=False)
        self.view_norm = RMSNorm(4 * r)   # 先整体归一化，再 chunk 成四个关系视图
        # 空间关系：局部窗口内邻居关系，窗口=4（避免 N×N）
        self.spatial = nn.Linear(2 * r, r, bias=False)
        # 时间关系：仿射 scan 参数 a/b 由共享基预测；复用并行 scan
        self.to_ab = nn.Linear(r, 2 * r, bias=False)
        self.temporal_out = nn.Linear(r, r, bias=False)
        # 交互关系：S/R 压缩摘要 [B,ds] 的低秩双线性
        self.inter_s = nn.Linear(ds, r, bias=False)
        self.inter_r = nn.Linear(ds, r, bias=False)
        self.merge = nn.Linear(4 * r, d, bias=False)
        self.gain = nn.Parameter(torch.full((1,), 0.1))

    def forward(self, z: torch.Tensor, s_sum: torch.Tensor, r_sum: torch.Tensor) -> torch.Tensor:
        b, f, n, _ = z.shape
        u = self.view_norm(self.to_views(self.norm(z)))
        vs, va, vm, vi = u.chunk(4, dim=-1)
        # 1) 空间结构：当前 token 与窗口内邻居拼接 -> 局部关系
        left = torch.cat([vs[:, :, :1], vs[:, :, :-1]], dim=2)
        right = torch.cat([vs[:, :, 1:], vs[:, :, -1:]], dim=2)
        h_struct = self.spatial(torch.cat([left, right], dim=-1))
        # 2) 时间关系：对 motion 视图沿 F 做并行仿射 scan（复用 scan 基础设施）
        ab = self.to_ab(vm)
        a = torch.sigmoid(ab[..., :self.r])
        b_w = ab[..., self.r:]
        h_motion = self.temporal_out(parallel_affine_scan(a, b_w, dim=1))
        # 3) 交互关系：S/R 摘要双线性 -> [B,1,1,r] 广播
        h_inter = (self.inter_s(s_sum) * self.inter_r(r_sum)).view(b, 1, 1, self.r)
        # 4) appearance 直接来自共享基
        # 2026-12-12 低风险优化：原 torch.cat([...], dim=-1) 物化 [B,F,N,4r]
        # （满宽 b4a1、4r=576 时 ≈ 55.7MB/层 × 36 层 ≈ 2GB，也是隔层 CK 的 OOM 触发点之一）。
        # 由于后面紧跟 self.merge = Linear(4r, d)，等价改写为四路切片投影相加：
        #   merge(cat([a,b,c,d])) = a@W1 + b@W2 + c@W3 + d@W4，W = merge.weight 按列切 4 份。
        # 严格等价、不新增参数、state_dict 兼容；h_inter 以 [B,1,1,r] 广播，不 expand 物化。
        # 回滚：PYRAGATE_NG_STR_CAT=1 走旧 cat 路径（仅对照）。
        import os as _os
        if str(_os.environ.get("PYRAGATE_NG_STR_CAT", "0")).strip().lower() in {"1", "true", "yes", "on"}:
            views = torch.cat([h_struct, va, h_motion, h_inter.expand_as(va)], dim=-1)
            return sanitize(self.gain * self.merge(views))
        W1, W2, W3, W4 = self.merge.weight.chunk(4, dim=1)   # each [d, r]
        out = (F.linear(h_struct, W1)
               + F.linear(va, W2)
               + F.linear(h_motion, W3)
               + F.linear(h_inter.squeeze(1).squeeze(1), W4).view(b, 1, 1, -1))
        return sanitize(self.gain * out)
