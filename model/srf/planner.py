"""MSP：Masked Semantic Planner（迭代掩码语义规划器）。

为什么不是"再加一个语义头"
--------------------------
``SemanticBoundaryDualHead`` 的 B 路现在是**输出端修正器**：

    v_final = v_base + tanh(g_semantic) · R_semantic(v_base)

它在 ``v`` 已经成型之后才动手，所以能改预测、但没法让主干在高 σ 建立结构。
文档 §三的判断是：把 16 个语义槽从输出端**移到中段**，让它变成"先规划、后渲染"
的中间状态，而不是又加一套参数。

做法
----
1. ``SemanticSlotEncoder``：从**干净 latent** 抽 16 个连续语义槽作为监督目标
   （只在训练期用，detach 后当 target，不向主干回传）。
2. ``MaskedSemanticPlanner``：从「文本条件 + 随机初始槽」出发，按
   scene → entity/relation → motion 的**分组**顺序，用共享权重的 block
   迭代预测被掩码的槽；每轮揭示置信度最高的一批（块状并行，非严格单链自回归，
   避免误差沿 16 步线性累积）。
3. 规划结果分三路注入：structure strand（scene+entity+relation）、
   rendering strand（entity+motion）、cond（全部）。

不用 VQ 码本
------------
文档明确"先不要采用严格离散的 VQ 码本"，理由是会引入码本坍塌、量化误差、
利用率塌陷三类新问题，而且与现有 16 槽在结构上兼容——先改职责，不加槽。
因此这里是**连续 embedding + 掩码预测**，不做量化。

零初始化
--------
三个注入投影末层全零 → step0 恒等；``conf_head`` 零初始化 → sigmoid 恒 0.5，
不构成双零点死锁（同 SRF 的理由）。
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# 16 槽的分组（与 dual_sem_slots=16 对齐：不增槽，只改职责）
DEFAULT_GROUPS = {"scene": 1, "entity": 6, "relation": 5, "motion": 4}


class SemanticSlotEncoder(nn.Module):
    """干净 latent → K 个连续语义槽（MSP 的监督目标来源）。

    [B, C, T, H, W] --conv3d(↓空间4×)--> [B, sem, T, h, w]
                   --空间均值--> [B, T, sem] --K 个查询 cross-attn--> [B, K, sem]

    注意 ``sem`` 是**紧凑语义宽度**（默认 512），不是主干 dim(3072)。
    语义状态本来就该比视觉 token 窄：文档要求"紧凑表示"，
    在 3072 宽度上做 16 槽规划会白付 ~150M 参数而语义容量并不会更大。
    """

    def __init__(self, in_ch: int, dim: int, n_slots: int = 16,
                 base: int = 64, sem: int = 512):
        super().__init__()
        self.sem = int(sem)
        self.conv1 = nn.Conv3d(in_ch, base, 3, stride=(1, 2, 2), padding=1)
        self.conv2 = nn.Conv3d(base, sem, 3, stride=(1, 2, 2), padding=1)
        self.act = nn.SiLU()
        self.slot_q = nn.Parameter(torch.randn(n_slots, sem) * 0.02)
        self.attn = nn.MultiheadAttention(sem, 8, batch_first=True)
        self.norm = nn.LayerNorm(sem)
        self.out = nn.Linear(sem, sem)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        h = self.act(self.conv1(x0))
        h = self.act(self.conv2(h))                     # [B,sem,T,h,w]
        h = h.mean(dim=(3, 4)).transpose(1, 2)          # [B,T,sem]
        q = self.slot_q.unsqueeze(0).expand(h.shape[0], -1, -1)
        y, _ = self.attn(q, h, h, need_weights=False)   # [B,K,sem]
        return self.out(self.norm(y + q))


class _Block(nn.Module):
    """条件 token + 槽 token 的共享自注意力块（跨轮复用同一套权重）。"""

    def __init__(self, dim: int, heads: int = 8, mlp_mult: float = 2.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_mult)), nn.SiLU(),
            nn.Linear(int(dim * mlp_mult), dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        y, _ = self.attn(self.n1(h), self.n1(h), self.n1(h), need_weights=False)
        h = h + y
        return h + self.mlp(self.n2(h))


class MaskedSemanticPlanner(nn.Module):
    """文本条件 → 迭代掩码补全 → 16 槽语义计划，并投影到双链/cond。

    全部计算在**紧凑语义空间** ``sem``（默认 512）内完成，plan 也是 [B,K,sem]。
    这样"语义状态"是比视觉 token 窄一个数量级的表示，符合文档对
    "紧凑表示"的要求；也避免在 3072 宽度上做 16 槽规划白付 ~150M 参数。

    参数（dim=3072, sem=512, rank=64, blocks=2）：
      cond_proj 3072×512 ≈ 1.57M；2 层 block ≈ 4.2M；out_proj 0.26M；
      三路注入 ≈ 0.2M；encoder ≈ 3.1M。合计约 **9.4M**。
      作为对照：被它"接管职责"的 dual_sem B 路约 44M —— 这是减参不是堆参。
    """

    def __init__(self, dim: int, grid_channels: int, s_dim: int, r_dim: int,
                 groups: Optional[Dict[str, int]] = None, rounds: int = 3,
                 rank: int = 64, heads: int = 8, n_blocks: int = 2,
                 mlp_mult: float = 2.0, sem: int = 512):
        super().__init__()
        g = dict(groups or DEFAULT_GROUPS)
        self.groups = g
        self.group_names = list(g.keys())
        self.group_sizes = [int(v) for v in g.values()]
        self.n_slots = int(sum(self.group_sizes))
        self.rounds = int(max(1, rounds))
        self.dim = int(dim)
        self.sem = int(sem)

        self.slot_emb = nn.Parameter(torch.randn(self.n_slots, sem) * 0.02)
        # 组内位置编码：同组槽共享段号，避免 planner 只按绝对槽号记忆
        self.group_emb = nn.Parameter(torch.randn(len(g), sem) * 0.02)
        self.cond_proj = nn.Linear(dim, sem)
        self.bias_tok = nn.Parameter(torch.zeros(1, 1, sem))   # 文本条件占位 token
        self.blocks = nn.ModuleList(
            [_Block(sem, heads=heads, mlp_mult=mlp_mult) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(sem)
        self.out_proj = nn.Linear(sem, sem)                    # 零初始化
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.conf_head = nn.Linear(sem, 1)                     # 零初始化
        nn.init.zeros_(self.conf_head.weight)
        nn.init.zeros_(self.conf_head.bias)

        # 三路注入（末层零初始化 → step0 恒等）
        self.to_s = nn.Sequential(nn.Linear(sem, rank, bias=False),
                                  nn.SiLU(),
                                  nn.Linear(rank, s_dim, bias=False))
        self.to_r = nn.Sequential(nn.Linear(sem, rank, bias=False),
                                  nn.SiLU(),
                                  nn.Linear(rank, r_dim, bias=False))
        self.to_cond = nn.Sequential(nn.Linear(sem, rank, bias=False),
                                     nn.SiLU(),
                                     nn.Linear(rank, dim, bias=False))
        for seq in (self.to_s, self.to_r, self.to_cond):
            nn.init.zeros_(seq[-1].weight)

        self._last_stats: Dict[str, float] = {}

    # ------------------------------------------------------------------
    def _group_index(self, device) -> torch.Tensor:
        idx = []
        for gi, n in enumerate(self.group_sizes):
            idx += [gi] * n
        return torch.tensor(idx, device=device, dtype=torch.long)

    def _group_mean(self, plan: torch.Tensor, names) -> torch.Tensor:
        """按组名取槽，返回组内均值 [B, dim]。"""
        gidx = self._group_index(plan.device)
        sel = []
        for nm in names:
            gi = self.group_names.index(nm)
            sel.append((gidx == gi).nonzero(as_tuple=True)[0])
        sel = torch.cat(sel)
        return plan.index_select(1, sel).mean(dim=1)

    def _schedule(self) -> int:
        """每轮揭示的槽数：块状并行，避免 16 步线性自回归的误差累积。"""
        return max(1, -(-self.n_slots // self.rounds))

    # ------------------------------------------------------------------
    def forward(self, cond: torch.Tensor, sigma: Optional[torch.Tensor] = None,
                targets: Optional[torch.Tensor] = None,
                inject_scale: float = 1.0,
                ) -> Dict[str, torch.Tensor]:
        """cond: [B,dim]；targets: [B,K,dim]（训练期 target encoder 产出，需 detach）。"""
        B = cond.shape[0]
        dev, dt = cond.device, cond.dtype
        gidx = self._group_index(dev)
        c_tok = self.cond_proj(cond) + self.bias_tok.squeeze(1)     # [B,sem]
        plan = (self.slot_emb.unsqueeze(0).expand(B, -1, -1)
                + self.group_emb[gidx].unsqueeze(0)
                + c_tok.unsqueeze(1))
        mask = torch.ones(B, self.n_slots, device=dev, dtype=torch.bool)

        aux = cond.new_zeros(())
        n_sup = 0
        for rd in range(self.rounds):
            # 训练期：已揭示位置用真值（teacher forcing）当上下文
            if targets is not None:
                ctx_plan = torch.where(mask.unsqueeze(-1), plan, targets)
            else:
                ctx_plan = plan
            h = torch.cat([c_tok.unsqueeze(1), ctx_plan], dim=1)
            for blk in self.blocks:
                h = blk(h)
            h = self.norm(h)[:, 1:]
            pred = self.out_proj(h)
            conf = self.conf_head(h).squeeze(-1)            # [B,K]

            if targets is not None and mask.any():
                # 只监督"当前仍被掩码"的槽：这是掩码建模，不是全槽回归
                tgt = targets.detach()
                aux = aux + F.mse_loss(pred[mask], tgt[mask])
                n_sup += 1

            plan = torch.where(mask.unsqueeze(-1), plan + pred, plan)

            # 揭示本轮最自信的 k 个（只在仍被掩码的槽里选）
            k = self._schedule()
            if mask.any() and rd < self.rounds - 1:
                score = conf.masked_fill(~mask, -1e4)
                topk = torch.topk(score, k=min(k, int(mask.sum(1).max())), dim=1).indices
                reveal = torch.zeros_like(mask)
                reveal.scatter_(1, topk, True)
                mask = mask & ~reveal

        if n_sup > 0:
            aux = aux / float(n_sup)

        g_s = self._group_mean(plan, ("scene", "entity", "relation"))
        g_r = self._group_mean(plan, ("entity", "motion"))
        d_s = self.to_s(g_s) * float(inject_scale)
        d_r = self.to_r(g_r) * float(inject_scale)
        d_cond = self.to_cond(plan.mean(dim=1)) * float(inject_scale)

        with torch.no_grad():
            # 诊断遥测留 GPU 标量：原先每 forward 5~7 次 GPU→CPU 同步。
            self._last_stats = {
                "plan_norm": plan.float().norm(),
                "d_cond_norm": d_cond.float().norm(),
                "d_s_norm": d_s.float().norm(),
                "d_r_norm": d_r.float().norm(),
                "aux": (aux.detach().float() if torch.is_tensor(aux)
                        else cond.new_full((), float(aux))),
                "n_sup_rounds": cond.new_full((), float(n_sup)),
                "n_masked_left": mask.sum().float(),
            }
        return {
            "plan": plan,
            "d_s": d_s.unsqueeze(1),
            "d_r": d_r.unsqueeze(1),
            "d_cond": d_cond.unsqueeze(1),
            "aux_loss": aux if n_sup > 0 else None,
            "stats": self._last_stats,
        }
