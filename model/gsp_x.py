# -*- coding: utf-8 -*-
"""GSP-X v0: 全局生成决策与世界状态控制层。

这是 HELIOS-X 的轻量规划层，不替换 SDS 双链：
- 由文本条件生成 16 个分组计划槽：scene / object / relation / motion；
- 训练期用干净 latent 编码出的连续槽作为 teacher target；
- 通过 sigma gate 把 scene/object/relation 主要送入 Structure，
  把 object/motion 逐步送入 Rendering；
- 输出是紧凑的条件增量，不把完整规划器重复塞进每个 SDS block。

默认关闭，由 cfg.gspx_enabled 控制。关闭时不构造参数，也不改变旧模型。
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_GROUPS = {"scene": 2, "object": 6, "relation": 4, "motion": 4}


class GSPXStateEncoder(nn.Module):
    """从真实干净 latent 提取**确定性的**世界状态槽，训练期作为 teacher。

    第一阶段没有可靠的对象框/事件标注，因此不伪造语义标签，也不使用随机冻结网络。
    这里把 latent 按时间槽做均值、幅度和变化摘要，作为可验证的全局布局/运动代理；
    后续接入真实对象/因果 teacher 时，只替换这个 encoder，不改 GSP-X 主干接口。
    """

    def __init__(self, in_ch: int, sem: int = 256, n_slots: int = 16):
        super().__init__()
        self.n_slots = int(n_slots)
        self.sem = int(sem)
        self.in_ch = int(in_ch)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        z = x0.float()
        # [B,C,K,1,1]：K 个时间/空间自适应槽，保留全局布局的粗粒度变化。
        pooled = F.adaptive_avg_pool3d(z, (self.n_slots, 1, 1)).squeeze(-1).squeeze(-1)
        pooled = pooled.transpose(1, 2).contiguous()  # [B,K,C]
        amp = F.adaptive_avg_pool3d(z.abs(), (self.n_slots, 1, 1)).squeeze(-1).squeeze(-1)
        amp = amp.transpose(1, 2).contiguous()
        delta = torch.zeros_like(pooled)
        if self.n_slots > 1:
            delta[:, 1:] = pooled[:, 1:] - pooled[:, :-1]
        feat = torch.cat((pooled, amp, delta), dim=-1)
        # sem 通常大于 3*in_ch；重复后截断，保持无参数、可复现的 teacher。
        rep = (self.sem + feat.shape[-1] - 1) // feat.shape[-1]
        feat = feat.repeat(1, 1, rep)[..., :self.sem]
        return F.layer_norm(feat, (self.sem,))


class GSPXController(nn.Module):
    """GSP-X 规划核心：分层计划 + 稀疏关系交互 + sigma 感知双链调度。"""

    def __init__(self, dim: int, in_ch: int, sem: int = 256,
                 n_slots: int = 16, rank: int = 64,
                 groups: Optional[Dict[str, int]] = None):
        super().__init__()
        self.dim = int(dim)
        self.sem = int(sem)
        self.n_slots = int(n_slots)
        self.groups = dict(groups or DEFAULT_GROUPS)
        if sum(self.groups.values()) != self.n_slots:
            raise ValueError("GSP-X groups 总数必须等于 n_slots")
        self.group_names = list(self.groups)
        self.group_sizes = [int(v) for v in self.groups.values()]
        self.group_index = self._make_group_index()

        self.cond_proj = nn.Linear(dim, sem)
        self.slot_emb = nn.Parameter(torch.randn(n_slots, sem) * 0.02)
        self.group_emb = nn.Parameter(torch.randn(len(self.groups), sem) * 0.02)
        self.relation_q = nn.Linear(sem, sem, bias=False)
        self.relation_k = nn.Linear(sem, sem, bias=False)
        self.relation_v = nn.Linear(sem, sem, bias=False)
        self.norm = nn.LayerNorm(sem)
        self.ffn = nn.Sequential(nn.Linear(sem, sem * 2), nn.SiLU(), nn.Linear(sem * 2, sem))

        # 目标编码器不参与主干反传，但随模型保存，供训练期生成统一 teacher。
        self.state_encoder = GSPXStateEncoder(in_ch, sem=sem, n_slots=n_slots)
        # teacher encoder 只产生监督目标，先冻结；后续可换成独立预训练权重。
        for p in self.state_encoder.parameters():
            p.requires_grad_(False)

        self.to_s = nn.Sequential(nn.Linear(sem, rank, bias=False), nn.SiLU(), nn.Linear(rank, dim // 2, bias=False))
        self.to_r = nn.Sequential(nn.Linear(sem, rank, bias=False), nn.SiLU(), nn.Linear(rank, int(dim * 0.75), bias=False))
        self.to_cond = nn.Sequential(nn.Linear(sem, rank, bias=False), nn.SiLU(), nn.Linear(rank, dim, bias=False))
        # 输出层正常初始化，gate 非零，避免“零投影 + 零 gate”双死锁。
        for seq in (self.to_s, self.to_r, self.to_cond):
            nn.init.normal_(seq[-1].weight, std=0.01)
        self.gate_s = nn.Parameter(torch.tensor(-2.0))
        self.gate_r = nn.Parameter(torch.tensor(-2.5))
        self.gate_cond = nn.Parameter(torch.tensor(-3.0))
        self._last_stats: Dict[str, torch.Tensor] = {}

    def _make_group_index(self) -> torch.Tensor:
        idx = []
        for gi, n in enumerate(self.group_sizes):
            idx.extend([gi] * n)
        return torch.tensor(idx, dtype=torch.long)

    def _mean_groups(self, plan: torch.Tensor, names) -> torch.Tensor:
        idx = self.group_index.to(plan.device)
        picks = []
        for name in names:
            gi = self.group_names.index(name)
            picks.append((idx == gi).nonzero(as_tuple=True)[0])
        return plan.index_select(1, torch.cat(picks)).mean(dim=1)

    def forward(self, cond: torch.Tensor, sigma: Optional[torch.Tensor] = None,
                targets: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        b = cond.shape[0]
        c = self.cond_proj(cond)
        idx = self.group_index.to(cond.device)
        plan = self.slot_emb.unsqueeze(0).expand(b, -1, -1)
        plan = plan + self.group_emb[idx].unsqueeze(0) + c.unsqueeze(1)
        q = self.relation_q(plan)
        k = self.relation_k(plan)
        v = self.relation_v(plan)
        # 仅做槽级关系交互，不构造视频 token 的 N×N 注意力。
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / (self.sem ** 0.5), dim=-1)
        plan = self.norm(plan + torch.matmul(attn, v))
        plan = plan + self.ffn(plan)

        aux = cond.new_zeros(())
        if targets is not None:
            aux = F.smooth_l1_loss(plan, targets.detach())

        if sigma is None:
            s = cond.new_full((b, 1), 0.5)
        else:
            s = sigma.to(device=cond.device, dtype=cond.dtype).reshape(-1, 1)
            if s.shape[0] == 1 and b != 1:
                s = s.expand(b, 1)
        # 高噪声先锁全局结构；噪声下降后逐步释放渲染与局部运动。
        high = s.clamp(0, 1)
        low = 1.0 - high
        gs = torch.sigmoid(self.gate_s).to(cond.dtype) * (0.35 + 0.65 * high)
        gr = torch.sigmoid(self.gate_r).to(cond.dtype) * (0.25 + 0.75 * low)
        gc = torch.sigmoid(self.gate_cond).to(cond.dtype) * (0.20 + 0.80 * high)

        p_s = self._mean_groups(plan, ("scene", "object", "relation"))
        p_r = self._mean_groups(plan, ("object", "motion"))
        d_s = self.to_s(p_s).to(cond.dtype) * gs
        d_r = self.to_r(p_r).to(cond.dtype) * gr
        d_c = self.to_cond(plan.mean(dim=1)).to(cond.dtype) * gc
        # 2026-12-03 通信优化：这些只是诊断遥测，原先每次 forward 做 5 次
        # GPU→CPU 同步（accum=2 时每步 10 次）。保留 GPU 标量，等真正打印时
        # 再由 f-string 的 __format__ 取回，不改变数值、不影响辅助 loss。
        self._last_stats = {
            "sigma_mean": s.detach().float().mean(),
            "gate_s": gs.detach().float().mean(),
            "gate_r": gr.detach().float().mean(),
            "plan_norm": plan.detach().float().norm(),
            "aux": aux.detach().float(),
        }
        return {"plan": plan, "d_s": d_s.unsqueeze(1), "d_r": d_r.unsqueeze(1),
                "d_cond": d_c.unsqueeze(1), "aux_loss": aux, "stats": self._last_stats}


__all__ = ["GSPXController", "GSPXStateEncoder", "DEFAULT_GROUPS"]
