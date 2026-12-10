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

import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_GROUPS = {"scene": 2, "object": 6, "relation": 4, "motion": 4}

# OPT-IN 功能增强：16 槽全 Softmax -> 分组稀疏/结构关系注意力。
# 默认 0，严格保持原来的全连接槽关系；置 1 才启用同组+相邻组稀疏掩码。
_G4_SPARSE_REL = os.environ.get("G4_GSPX_SPARSE_REL", "0") == "1"


def _slot_pool(z: torch.Tensor, n_slots: int, absolute: bool = False) -> torch.Tensor:
    """确定性槽摘要：adaptive_avg_pool3d -> squeeze -> [B,K,C]。

    GSPXStateEncoder 的 pooled / amp 两次调用共享同一归约实现（同一输出
    尺寸、同一 transpose/contiguous 口径），数学与原版逐值一致。
    """
    v = z.abs() if absolute else z
    v = F.adaptive_avg_pool3d(v, (n_slots, 1, 1)).squeeze(-1).squeeze(-1)
    return v.transpose(1, 2).contiguous()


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
        pooled = _slot_pool(z, self.n_slots)                 # [B,K,C]
        amp = _slot_pool(z, self.n_slots, absolute=True)     # [B,K,C]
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

    # 类级 opt-in 开关（构造签名不变）；默认关，等于原全 Softmax 行为。
    _g4_sparse_rel = _G4_SPARSE_REL

    def __init__(self, dim: int, in_ch: int, sem: int = 256,
                 n_slots: int = 16, rank: int = 64,
                 groups: Optional[Dict[str, int]] = None,
                 s_dim: Optional[int] = None,
                 r_dim: Optional[int] = None):
        """s_dim / r_dim：SDS 双链的**实际**宽度。

        2026-12-06 修复 GSPX-DIM：`d_s` / `d_r` 要直接加到 s_tok / r_tok 上，
        所以输出宽度必须等于**链的真实宽度**，不能再用 `dim//2` / `dim*0.75`。

        原来的写法与 `sakiko.py` 里 sds_s_dim / sds_r_dim 的计算
        （`int(dim*ratio)` 后再 64 对齐取整、下限 64）只在 dim 为 128 的倍数
        且 ≥256 时才碰巧相等。dim<256 时必然 shape mismatch：
            dim=64  -> to_s 出 32，链宽 64   ❌
            dim=96  -> to_s 出 48，链宽 64   ❌
            dim=128 -> to_r 出 96，链宽 64   ❌
        主配置 dim=3072 恰好对齐，所以这个 bug 从未在正式训练里暴露，
        但所有小 dim 消融/单测都会直接崩。

        为保持旧 ckpt 可加载：s_dim/r_dim 为 None 时**回退到原公式**
        （dim//2 / int(dim*0.75)），权重形状与旧版逐值一致。
        """
        super().__init__()
        self.dim = int(dim)
        self.sem = int(sem)
        self.n_slots = int(n_slots)
        self.s_dim = int(s_dim) if s_dim is not None else int(dim // 2)
        self.r_dim = int(r_dim) if r_dim is not None else int(dim * 0.75)
        self.groups = dict(groups or DEFAULT_GROUPS)
        if sum(self.groups.values()) != self.n_slots:
            raise ValueError("GSP-X groups 总数必须等于 n_slots")
        self.group_names = list(self.groups)
        self.group_sizes = [int(v) for v in self.groups.values()]
        self.group_index = self._make_group_index()

        # 严格等价改写：把原先每次 forward 的 (idx==gi).nonzero() 预计算为
        # 一条扁平索引 + 每组 [start,end)。persistent=False -> 不进 state_dict，
        # 老 ckpt 的 key 集合与逐值加载完全不变；.to(device) 随模块迁移。
        spans = {}
        picked = []
        cur = 0
        for name, n in zip(self.group_names, self.group_sizes):
            spans[name] = (cur, cur + n)
            picked.extend(range(cur, cur + n))
            cur += n
        self._g4_spans = spans
        self.register_buffer(
            "_g4_picks",
            torch.tensor(picked, dtype=torch.long),
            persistent=False,
        )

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

        # 2026-12-06 GSPX-DIM 修复：输出宽度用链的真实宽度 self.s_dim / self.r_dim，
        # 不再写死 dim//2 / dim*0.75。to_cond 仍为完整 dim（条件注入用）。
        self.to_s = nn.Sequential(nn.Linear(sem, rank, bias=False), nn.SiLU(), nn.Linear(rank, self.s_dim, bias=False))
        self.to_r = nn.Sequential(nn.Linear(sem, rank, bias=False), nn.SiLU(), nn.Linear(rank, self.r_dim, bias=False))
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
        # 与原始实现同样的索引顺序（names 顺序、组内升序），逐值严格等价；
        # 区别仅在于索引已预计算，不再做 nonzero() 设备同步。
        picks = self._g4_picks.to(plan.device)
        sel = torch.cat([picks[self._g4_spans[name][0]:self._g4_spans[name][1]]
                         for name in names])
        return plan.index_select(1, sel).mean(dim=1)

    def _relation_attn(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.sem ** 0.5)
        if self._g4_sparse_rel:
            # OPT-IN：只允许同组与相邻组互相关注（scene->object->relation->motion）。
            # 默认关时这段不执行，scores / softmax 与原版逐位一致。
            gidx = self.group_index.to(q.device)
            dist = (gidx[:, None] - gidx[None, :]).abs()
            scores = scores.masked_fill(dist > 1, float("-inf"))
        return torch.softmax(scores, dim=-1)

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
        attn = self._relation_attn(q, k)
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
