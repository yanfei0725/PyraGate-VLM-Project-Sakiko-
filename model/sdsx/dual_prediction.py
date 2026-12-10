"""双流独立预测 + 联合校正（Dual Prediction）。

方案 27s §三：如果最终输出完全由 R 决定，S 即使有通信额度仍是辅助模块。
这里把输出拆成三条可分别测量的路径：

    eps_hat = D_S(S) + D_R(R) + D_J(S, R)

  * D_S：结构链独立出口（上采样到 fine 后投影）；
  * D_R：渲染链独立出口；
  * D_J：联合校正，只负责两条流确实需要协作的部分（零初始化增量）。

三条路径各自缓存，供 loss / 健康监控读取；不再用一个 Gate 同时控制
"通信是否发生"和"输出贡献是否有价值"。
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualStreamReadout(nn.Module):
    def __init__(self, s_dim: int, r_dim: int, dim: int,
                 joint_rank: int = 128):
        super().__init__()
        self.s_dim, self.r_dim, self.dim = int(s_dim), int(r_dim), int(dim)
        self.s_head = nn.Linear(self.s_dim, self.dim, bias=False)
        self.r_head = nn.Linear(self.r_dim, self.dim, bias=False)
        self.j_s = nn.Linear(self.s_dim, int(joint_rank), bias=False)
        self.j_r = nn.Linear(self.r_dim, int(joint_rank), bias=False)
        self.j_up = nn.Linear(int(joint_rank), self.dim, bias=False)
        nn.init.xavier_uniform_(self.s_head.weight)
        nn.init.xavier_uniform_(self.r_head.weight)
        nn.init.xavier_uniform_(self.j_s.weight)
        nn.init.xavier_uniform_(self.j_r.weight)
        nn.init.zeros_(self.j_up.weight)      # 联合校正是零初始化增量
        # 门初值 1.0（clamp 0..2）：配合权重迁移，step0 与旧 SDSUnify 等价。
        self.gate_s = nn.Parameter(torch.ones(1))
        self.gate_r = nn.Parameter(torch.ones(1))
        self.gate_j = nn.Parameter(torch.ones(1))
        self.norm = nn.LayerNorm(self.dim)
        # 与 SDSUnify 的存活损失接口兼容
        self._last_R_u = None
        self._last_S_u = None
        self._last_S_g = None
        self._last_g_comm = None
        self._last_coef_up = torch.tensor(1.0)
        self._last_coef_up_raw = torch.tensor(1.0)
        self._last_coef_comm = torch.tensor(1.0)
        self._last_parts: Dict[str, torch.Tensor] = {}

    def _upsample_s(self, s: torch.Tensor, grid, s_grid) -> torch.Tensor:
        B, Ns, _ = s.shape
        Tf, Hf, Wf = int(grid[0]), int(grid[1]), int(grid[2])
        Hc, Wc = int(s_grid[0]), int(s_grid[1])
        if Ns != Tf * Hc * Wc:
            raise ValueError(
                f"DualStreamReadout: s tokens={Ns} expected={Tf*Hc*Wc} "
                f"grid={grid} s_grid={s_grid}")
        sc = s.view(B, Tf, Hc, Wc, -1).permute(0, 4, 1, 2, 3).reshape(
            B * Tf, -1, Hc, Wc)
        sc = F.interpolate(sc, size=(Hf, Wf), mode="bilinear", align_corners=False)
        return sc.view(B, Tf, -1, Hf, Wf).permute(0, 2, 1, 3, 4).reshape(B, -1, s.shape[-1])

    def forward(self, s: torch.Tensor, r: torch.Tensor, grid, s_grid
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        sc = self._upsample_s(s, grid, s_grid)
        S = self.s_head(sc)
        R = self.r_head(r)
        J = self.j_up(self.j_s(sc) + self.j_r(r))
        gs = self.gate_s.clamp(0.0, 2.0)
        gr = self.gate_r.clamp(0.0, 2.0)
        gj = self.gate_j.clamp(0.0, 2.0)
        S_g = gs * S
        R_u = gr * R
        fused = S_g + R_u + gj * J
        # 兼容 SDSUnify 的缓存字段（s_branch_viability 直接 getattr 读）
        self._last_R_u = R
        self._last_S_u = S
        self._last_S_g = S_g
        self._last_g_comm = J
        self._last_parts = {"s": S, "r": R, "joint": J,
                            "gates": torch.cat([gs, gr, gj])}
        return self.norm(fused), self._last_parts

    # ---- 旧 ckpt 迁移：s_proj/r_proj -> s_head/r_head ----
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # 挂在 SDSUnify 下时 prefix 形如 "sds_unify.dual."，旧键在 "sds_unify."。
        base = prefix[:-5] if prefix.endswith("dual.") else prefix
        mapping = {
            "s_head.weight": base + "s_proj.weight",
            "r_head.weight": base + "r_proj.weight",
        }
        for new_key, old_key in mapping.items():
            dst = prefix + new_key
            if dst in state_dict or old_key not in state_dict:
                continue
            old = state_dict[old_key]
            mod_name = new_key.split(".")[0]
            target = getattr(self, mod_name).weight
            if tuple(old.shape) == tuple(target.shape):
                state_dict[dst] = old.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def last_parts(self) -> Dict[str, torch.Tensor]:
        return dict(self._last_parts)
