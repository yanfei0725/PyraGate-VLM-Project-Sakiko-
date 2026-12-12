"""P5 DualStrandBlock：SASO(S) + BMASD(R) + SCOB 联合通道 + HCSA-3 双缓冲。"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import NextGenConfig
from .ops import (
    RMSNorm, SASO, BMASD, HCSA, SCOB, CrossStrandComm, SpatialAttention, sanitize,
)

# FMA 形状融合（与 ops.py 共用 PYRAGATE_NG_FMA 开关）
_FMA_ON = str(__import__("os").environ.get("PYRAGATE_NG_FMA", "1")).strip().lower() \
    not in {"0", "false", "no", "off"}


class DualStrandBlock(nn.Module):
    """单个 SXPL-X 块。

    - S/R 异构状态，只交换压缩摘要。
    - SCOB 三路联合投影替代旁挂 FFN。
    - HCSA-3 块边界双缓冲提交：prev_a/prev_b 由 model 跨块传递。
    - 默认不使用标准 attention（文档红线）。
    """

    def __init__(self, cfg: NextGenConfig):
        super().__init__()
        d = cfg.hidden_dim
        ds = cfg.state_dim
        self.use_attn = cfg.use_attention
        self.norm_in = RMSNorm(d)
        self.cond_proj = nn.Sequential(nn.SiLU(), nn.Linear(d, d))
        self.scale = nn.Linear(d, d)
        self.shift = nn.Linear(d, d)

        self.saso = SASO(cfg)
        self.bmasd = BMASD(cfg)
        self.hcsa = HCSA(cfg)
        self.scob = SCOB(cfg)
        self.comm = CrossStrandComm(cfg)
        self.attn = SpatialAttention(cfg) if self.use_attn else None

        self.s_gain = nn.Parameter(torch.full((1,), 0.1))
        self.r_gain = nn.Parameter(torch.full((1,), 0.1))
        self.h_gain = nn.Parameter(torch.full((1,), 0.05))
        self.norm_out = RMSNorm(d)

        # HCSA-2 异构摘要（第13轮 §6）：S 链离散置换 + R 链 Möbius 非线性
        from .mobius import MobiusRiccatiCell, mobius_apply, mobius_scan
        from .discrete import DiscreteStructureState
        self.discrete_on = bool(getattr(cfg, "discrete_structure_on", True))
        self.mobius_on = bool(getattr(cfg, "mobius_on", True))
        self.disc = DiscreteStructureState(cfg) if self.discrete_on else None
        # Möbius 直接作用在 R 摘要向量上（ds 维，每维一个 2x2）
        self.mob = MobiusRiccatiCell(ds, ds) if self.mobius_on else None
        self.disc_id_read = nn.Linear(ds, d, bias=False) if self.discrete_on else None
        self.mob_gain = nn.Parameter(torch.full((1,), 0.05))
        self.disc_gain = nn.Parameter(torch.full((1,), 0.05))

        # 事件证据链 + 多速率 + Strang + 算子基（第13轮 §3-5）
        from .event_evidence import StructuredEventSubmit
        from .multirate import MultiRateState, StrangSplit, AxialCoupling
        from .operator_basis import SharedOperatorBasis
        self.event_on = bool(getattr(cfg, "event_evidence_on", True))
        self.multirate_on = bool(getattr(cfg, "multi_rate_on", True))
        self.strang_on = bool(getattr(cfg, "strang_on", True))
        self.coupling_on = bool(getattr(cfg, "axial_coupling_on", True))
        self.opbasis_on = bool(getattr(cfg, "operator_basis_on", True))
        self.event_submit = StructuredEventSubmit(cfg) if self.event_on else None
        self.event_read = nn.Linear(ds, d, bias=False) if self.event_on else None
        self.multirate = MultiRateState(cfg) if self.multirate_on else None
        self.strang = StrangSplit(cfg) if self.strang_on else None
        self.coupling = AxialCoupling(cfg) if self.coupling_on else None
        self.opbasis = SharedOperatorBasis(
            cfg, rank_ratio=float(getattr(cfg, "operator_basis_rank_ratio", 0.125))
        ) if self.opbasis_on else None
        self.event_gain = nn.Parameter(torch.full((1,), 0.05))
        self.mr_gain = nn.Parameter(torch.full((1,), 0.05))

    def forward(self, z, sigma, cond, prev_a, prev_b,
                h_event=None, mr_states=None, step=0):
        from .mobius import mobius_apply
        b, f, n, d = z.shape
        zn = self.norm_in(z)
        c = self.cond_proj(cond).view(b, 1, 1, d)
        scale = torch.tanh(self.scale(c))
        shift = self.shift(c)
        zn = sanitize(torch.addcmul(shift, zn, 1.0 + scale) if _FMA_ON
                      else zn * (1.0 + scale) + shift)

        # S 结构链 / R 时空链（异构）
        s_out, s_sum = self.saso(zn)
        r_out, r_sum = self.bmasd(zn)

        # 跨链压缩摘要交换 + 交叉调制
        s_sum, r_sum = self.comm(s_sum, r_sum)

        # HCSA-2 异构非线性摘要：R 链 Möbius（严格可组合），S 链离散置换
        # 都作用在压缩摘要 [B,ds] 上，不是新开一条状态链，不物化大矩阵。
        if self.mobius_on:
            # Möbius 增益保持有界；r_sum 是 [B,ds]，cell 产 [B,ds,4]
            m = self.mob(r_sum)
            r_nonlin = mobius_apply(m, r_sum) - r_sum     # 恒等锚点，未训练时≈0
            r_sum = sanitize(r_sum + torch.tanh(self.mob_gain) * r_nonlin)
        if self.discrete_on:
            # S 三分：用 prev_b 作连续记忆，id/rel 从当前摘要派生（非对称 rel）
            s_id = torch.tanh(s_sum)
            s_rel = torch.tanh(r_sum - s_sum)             # 非对称，不强对称化
            s_mem = prev_b
            (P, A_s, B_s), nid, nrel, nmem = self.disc(zn, s_id, s_rel, s_mem)
            # 置换摘要的连续部分调制 S 通路（离散 P 已在摘要组合里，诊断可查）
            s_sum = sanitize(s_sum + torch.tanh(self.disc_gain) * (A_s * s_sum + B_s))
            id_msg = self.disc_id_read(nid).view(b, 1, 1, d)     # ds -> d 读回
            s_out = s_out + torch.tanh(self.disc_gain) * id_msg * s_out

        # HCSA-3 块边界双缓冲提交
        h_msg, new_a, new_b = self.hcsa(zn, s_sum, r_sum, prev_a, prev_b)

        # 块内事件证据：R 提议，S 提交；H^event 跨块持续（不是新 WorldState）
        # 审查发现：旧写法先 zeros_like(zn) 再连加，白写 446M 元素/步（72 次 × 6.2M），
        # 且每个 term 多一次全尺寸 add。改成「首个 term 起算」，省一次清零 + 一次 add。
        _terms = []
        if self.event_on and h_event is not None:
            g_ev, h_event, _types = self.event_submit(r_sum, s_sum, s_sum, h_event)
            ev_msg = self.event_read(g_ev).view(b, 1, 1, d)
            _terms.append(torch.tanh(self.event_gain) * ev_msg * zn)
        # 多速率状态：fast/medium/slow 不同 cadence
        if self.multirate_on and mr_states is not None:
            mr_msg, mr_states = self.multirate(zn, mr_states, step)
            _terms.append(torch.tanh(self.mr_gain) * mr_msg)
        # Strang 对称分裂作用在 R 摘要，保持仿射族闭合
        if self.strang_on:
            r_sum = self.strang(r_sum)
        # 多轴交叉项 + 共享算子基
        if self.coupling_on:
            _cp = self.coupling(zn)
            # coupling 默认返回 [B,F,N,1] 的 scale，需乘 zn；回滚模式返回全尺寸已乘好
            _terms.append(_cp * zn if _cp.shape[-1] == 1 else _cp)
        if self.opbasis_on:
            _terms.append(self.opbasis(zn, s_sum, r_sum))
        extra = _terms[0] if _terms else None
        for t in _terms[1:]:
            extra = extra + t

        # SCOB 三路联合通道算子
        ffn = self.scob(zn, sigma, s_sum, r_sum)

        delta = ffn + self.s_gain * s_out + self.r_gain * r_out + self.h_gain * h_msg
        if extra is not None:
            delta = delta + extra
        if self.attn is not None:
            delta = delta + 0.1 * self.attn(zn)

        z = z + self.norm_out(sanitize(delta))
        return sanitize(z), new_a, new_b, h_event, mr_states
