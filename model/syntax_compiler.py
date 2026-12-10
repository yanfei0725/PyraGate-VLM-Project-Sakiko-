#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PAU-DiT 语法平面：SyntaxCompiler + 金字塔 tier 调度（默认全关，零门控恒等）。

设计契约（保 step3200 热启动）：
- 所有输出投影 **零初始化** + 主 gate 零初始化 → 起步输出严格为 0。
- 输出 0 时：skip_blocks=None / ffn_modulation=None / crossmodal_budget=None /
  tier_mod=None → 前向逐值等价 a2_v2 融合后的主线（已验证 maxdiff=0）。
- 不 reshape、不改任何现有权重；`strict=False` 直载 step3200 只补新参数。

三层信号：
1. skip_logits [B, n_blocks]：按块跳过调度（ASTree 在环的接口）。
2. ffn_mod    [B, n_blocks, dim]：VLM→VLM→FFN 逐块调制。
3. cross_budget [B, n_blocks]：跨模态非对称特权预算。
4. tier_mod   [B, n_tiers, dim]：金字塔层级（scene/actor/part/pixel）的 AdaLN 增量。

2026-12-10 G5 重构
------------------
- 新增 opt-in 编译缓存（cache_compile=True）：仅 eval 模式生效，避免缓存 detach
  张量破坏训练梯度；键覆盖 cond/sigma/vlm_intent/threshold 全部内容，输出语义不变。
- 批量化：sigma / vlm_intent 的广播归一化保持原语义，不引入 Python 逐样本循环。
- 不新增参数，state_dict key 与旧 ckpt 完全一致。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional, Tuple, Dict

_TIER_NAMES = ("scene", "actor", "part", "pixel")


class SyntaxCompiler(nn.Module):
    """把共享条件 + 噪声级 + VLM 意图编译成逐块/逐层调度信号。

    全部零初始化，forward 起步输出严格为 0（恒等）。
    """

    def __init__(self, dim: int, n_blocks: int, n_tiers: int = 4,
                 rank: int = 64, vlm_dim: int = 0, gate_init: float = 0.01,
                 cache_compile: bool = False):
        super().__init__()
        self.dim = int(dim)
        self.n_blocks = int(n_blocks)
        self.n_tiers = int(n_tiers)
        self.rank = int(rank)
        self.vlm_dim = int(vlm_dim)
        # opt-in eval 编译缓存；不新增参数/buffer。
        self.cache_compile = bool(cache_compile)
        self._compile_cache: Dict[tuple, Dict[str, torch.Tensor]] = {}
        in_dim = dim + 1 + (vlm_dim if vlm_dim > 0 else dim)
        self.intent = nn.Sequential(nn.Linear(in_dim, rank), nn.SiLU())
        # 四个头全部零初始化
        self.skip_head = nn.Linear(rank, n_blocks)
        self.ffn_head = nn.Linear(rank, n_blocks * dim)
        self.cross_head = nn.Linear(rank, n_blocks)
        self.tier_head = nn.Linear(rank, n_tiers * dim)
        for h in (self.skip_head, self.ffn_head, self.cross_head, self.tier_head):
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)
        # 主 gate 必须非零：heads 全零时输出仍严格为 0，但 head 梯度
        # = gate * h 非零，训练第一步就能解锁；gate=0+heads=0 会让
        # gate 与四个 head 互锁，数学上永远拿不到梯度（P2-B）。
        # 保持 shape=(1,)：旧 ckpt 的 syntax_compiler.gate 就是 (1,)，
        # 改成标量 () 会触发 train_staged 的形状守卫 fatal。
        self.gate = nn.Parameter(torch.tensor([float(gate_init)]))

    def clear_compile_cache(self):
        self._compile_cache.clear()

    def auxiliary_loss(self, cond: torch.Tensor, sigma: Optional[torch.Tensor],
                       h: torch.Tensor, skip: torch.Tensor, ffn: torch.Tensor,
                       cross: torch.Tensor, tier: torch.Tensor) -> torch.Tensor:
        """Detached-target auxiliary loss for the syntax plane.

        主干消费的是 detach 后的调度信号（保护主干），所以编译器必须有一条
        独立的监督路径。这里用四个自监督目标把所有头拉进图：
          * skip：低 σ 允许更稀疏（target 0.05~0.20），BCE 给 skip_head 梯度；
          * ffn：重建当前条件向量（detach），MSE 给 ffn_head/intent 梯度；
          * cross：目标为 σ（高噪多开跨模态），MSE 给 cross_head 梯度；
          * tier：重建当前条件向量（detach），MSE 给 tier_head 梯度；
          * gate/intent 轻量锚定，保证零初始化头在第一步也有非零梯度。
        所有 target 都 detach；aux 只回传编译器，不穿过主干。
        """
        B = cond.shape[0]
        # 不能直接用 layer_norm(cond) 当 target：初始化阶段共享条件 e 可能恰好
        # 为零，target 全零会让 ffn/tier 两个头 MSE 梯度也为零。加 0.02 正值
        # 锚点，既保持小调制（1+0.02~1.1），又保证两个头在 step0 见梯度。
        target = 0.02 + 0.10 * F.layer_norm(
            cond.detach().float(), (self.dim,)).to(dtype=ffn.dtype)
        ffn_t = target[:, None, :].expand_as(ffn)
        tier_t = target[:, None, :].expand_as(tier)
        loss_ffn = F.mse_loss(ffn.float(), ffn_t.float())
        loss_tier = F.mse_loss(tier.float(), tier_t.float())
        if sigma is None:
            s = cond.new_zeros(B, 1, dtype=torch.float32)
        else:
            s = sigma.detach().float().reshape(-1, 1)
            if s.shape[0] == 1 and B != 1:
                s = s.expand(B, 1)
            s = s[:B].clamp(0.0, 1.0)
        # 低 σ 更允许跳过；target 不取 0.5，避免 logits=0 时 BCE 梯度恰好为 0。
        skip_t = (0.05 + 0.15 * (1.0 - s)).clamp(0.02, 0.20)
        skip_t = skip_t.expand(B, self.n_blocks)
        loss_skip = F.binary_cross_entropy_with_logits(skip.float(), skip_t)
        cross_t = s.expand(B, self.n_blocks)
        loss_cross = F.mse_loss(cross.float(), cross_t)
        # gate 锚到 0.02（当前 init 0.01），intent 的均值锚到 1.0；给零初始化
        # 头之外的两个上游参数在 step0 就有梯度，避免“解锁要等第二步”。
        loss_gate = (self.gate.float() - 0.02).pow(2).mean()
        loss_intent = (h.float().mean(dim=-1) - 1.0).pow(2).mean()
        return (0.5 * (loss_skip + loss_ffn + loss_cross + loss_tier)
                + 0.01 * (loss_gate + loss_intent))

    def forward(self, cond: torch.Tensor, sigma: Optional[torch.Tensor] = None,
                vlm_intent: Optional[torch.Tensor] = None,
                threshold: float = 0.0) -> Dict[str, torch.Tensor]:
        """cond: [B,dim]；sigma: [B,1] 或 None；vlm_intent: [B,vlm_dim] 或 None。"""
        B = cond.shape[0]
        dev, dt = cond.device, cond.dtype
        if sigma is None:
            sigma = torch.zeros(B, 1, device=dev, dtype=dt)
        else:
            if not torch.is_tensor(sigma):
                sigma = torch.as_tensor(float(sigma), device=dev, dtype=dt).reshape(1, 1)
            else:
                sigma = sigma.to(device=dev, dtype=dt)
            if sigma.ndim == 1:
                sigma = sigma.unsqueeze(-1)
            elif sigma.ndim == 0:
                sigma = sigma.reshape(1, 1)
            if sigma.shape[0] == 1 and B != 1:
                sigma = sigma.expand(B, 1)
        if vlm_intent is None:
            vlm_intent = torch.zeros(B, self.vlm_dim if self.vlm_dim > 0 else self.dim,
                                     device=dev, dtype=dt)
        vlm_intent = vlm_intent.to(device=dev, dtype=dt)
        expected_intent_dim = self.vlm_dim if self.vlm_dim > 0 else self.dim
        # NorthBridge intentionally projects raw 4096-wide VLM states to model dim.
        # Pad that known output width to preserve the existing compiler checkpoint shape.
        if (self.vlm_dim > 0 and vlm_intent.shape[-1] == self.dim
                and self.dim < expected_intent_dim):
            vlm_intent = F.pad(vlm_intent, (0, expected_intent_dim - self.dim))
        if vlm_intent.shape[-1] != expected_intent_dim:
            # 维度不符时不进图：返回全零信号（严格恒等）
            z = torch.zeros(B, self.n_blocks, device=dev, dtype=dt)
            return {
                "skip_logits": z,
                "skip_blocks": None,
                "ffn_mod": torch.zeros(B, self.n_blocks, self.dim, device=dev, dtype=dt),
                "cross_budget": z,
                "tier_mod": torch.zeros(B, self.n_tiers, self.dim, device=dev, dtype=dt),
                "aux_loss": None,
            }
        if self.cache_compile and not self.training:
            # eval-only：训练模式缓存 detach 张量会破坏 aux_loss 梯度链，故禁用。
            key = (tuple(float(v) for v in cond.reshape(-1).tolist()),
                   tuple(float(v) for v in sigma.reshape(-1).tolist()),
                   tuple(float(v) for v in vlm_intent.reshape(-1).tolist()),
                   float(threshold), str(dt), str(dev))
            hit = self._compile_cache.get(key)
            if hit is not None:
                return {k: (v.detach().clone() if torch.is_tensor(v) else v)
                        for k, v in hit.items()}
        else:
            key = None
        h = self.intent(torch.cat([cond, sigma, vlm_intent], dim=-1))
        g = self.gate.to(dt)
        skip = self.skip_head(h) * g                       # [B,n_blocks]
        ffn = (self.ffn_head(h) * g).view(B, self.n_blocks, self.dim)
        cross = self.cross_head(h) * g                     # [B,n_blocks]
        tier = (self.tier_head(h) * g).view(B, self.n_tiers, self.dim)
        # 离散 skip 决策：仅当 batch 均值超过阈值才跳过（ASTree 在环接口）
        active = (skip.mean(dim=0) > float(threshold)).nonzero(as_tuple=False).flatten().tolist()
        result = {
            "skip_logits": skip,
            "skip_blocks": active if active else None,
            "ffn_mod": ffn,
            "cross_budget": cross,
            "tier_mod": tier,
            # train mode 才建 aux 图；eval/probe 不增加额外计算。
            "aux_loss": (self.auxiliary_loss(cond, sigma, h, skip, ffn, cross, tier)
                         if self.training else None),
        }
        if key is not None:
            # detach+clone：避免缓存非叶张量，且防止调用方原地修改污染缓存
            self._compile_cache[key] = {
                k: (v.detach().clone() if torch.is_tensor(v) else v)
                for k, v in result.items()
            }
        return result


def tier_index(gidx: int, n_blocks: int, n_tiers: int) -> int:
    """把全局 block 序号映射到金字塔 tier（等分，粗→细）。"""
    if n_tiers <= 1:
        return 0
    return min(n_tiers - 1, int(gidx * n_tiers) // max(1, n_blocks))




# =============================================================================
# J-21 Syntax-to-World State Compiler（opt-in，默认不进主干）
# -----------------------------------------------------------------------------
# 统一结构化数据包 P={E,R,T,C,M}：实体 / 关系 / 时间约束 / 置信度 / 有效性掩码。
# OP_131(编译器) → OP_129(语义槽) → OP_126(HWM 桥接) 职责分离，三者共享同一份
# 解析结果（实体 ID、关系索引、置信度、时间范围），只做一次状态投影，避免重复
# 解析投影。回滚：不要构造本类即可，SyntaxCompiler 默认路径完全不受影响。
# =============================================================================
@dataclass
class WorldStatePacket:
    """结构化世界状态包 P={E,R,T,C,M}。

    E: [B, N, e_dim]  实体特征（通道内含实体 ID，例如 STATE_DIM 的 id16）。
    R: [B, N, N]      关系邻接权重（关系索引由 argmax 得到，共享）。
    T: [B, N, 2]      时间范围 [t_start, t_end]（共享）。
    C: [B, N]         置信度（共享）。
    M: [B, N]         有效性掩码（padding 槽为 0，共享）。
    """

    E: torch.Tensor
    R: torch.Tensor
    T: torch.Tensor
    C: torch.Tensor
    M: torch.Tensor


class SyntaxWorldCompiler(nn.Module):
    """J-21：把 P={E,R,T,C,M} 一次解析、三段消费的联合算子。

    三段职责严格分离，且都读同一份 ``shared`` 解析结果：
      1) OP_131 ``SyntaxCompiler``：产出逐块/逐层调度信号（schedule）；
      2) OP_129 ``SemanticPlanningBottleneck``：产出语义槽 + 防坍缩诊断；
         ``targets=None`` 时不计算辅助损失（推理路径），不做强制正交
         （对象间可能强相关，正交正则会错误拆散相关槽）；
      3) OP_126 ``SDSHWMBridge``：产出 S/R 双链增量。

    opt-in：本类为独立类，主干默认不构造、不调用。回滚 = 不实例化即可。
    """

    def __init__(self, dim: int, n_blocks: int, e_dim: int = 16,
                 s_dim: int = 128, r_dim: int = 128, sem: int = 64,
                 n_slots: int = 8, rank: int = 64, state_dim: int = 54,
                 n_tiers: int = 4, gate_init: float = 0.01,
                 vlm_dim: int = 0) -> None:
        super().__init__()
        if min(dim, n_blocks, e_dim, s_dim, r_dim, sem, n_slots, rank, state_dim) <= 0:
            raise ValueError("all dims must be positive")
        self.dim = int(dim)
        self.n_blocks = int(n_blocks)
        self.e_dim = int(e_dim)
        self.state_dim = int(state_dim)
        self.vlm_dim = int(vlm_dim)

        # 唯一一次解析投影：E + T + C -> 共享状态向量 [B,N,state_dim]。
        self.shared_proj = nn.Linear(e_dim + 2 + 1, state_dim)

        h = int(max(sem, state_dim // 2))
        if h % 4:
            h += 4 - h % 4  # SPB.slot_mix 的 num_heads=4 要求 hidden 可被 4 整除

        # 延迟导入避免导入本模块时拉起整条依赖链；主干默认不构造本类。
        try:
            from spb import SemanticPlanningBottleneck
            from sds_hwm_bridge import SDSHWMBridge
        except ImportError:  # pragma: no cover
            from .spb import SemanticPlanningBottleneck
            from .sds_hwm_bridge import SDSHWMBridge

        self.compiler = SyntaxCompiler(
            state_dim, n_blocks, n_tiers=n_tiers, rank=rank,
            vlm_dim=vlm_dim, gate_init=gate_init)
        self.slots = SemanticPlanningBottleneck(
            dim=state_dim, sem=sem, n_slots=n_slots, hidden=h,
            use_tokens=False, s_dim=0, r_dim=0)
        self.hwm = SDSHWMBridge(
            s_dim=s_dim, r_dim=r_dim, state_dim=state_dim,
            hidden=h, rank=rank, zero_init=True)

    def _parse(self, packet: WorldStatePacket) -> Dict[str, torch.Tensor]:
        """只做一次：实体 ID / 关系索引 / 置信度 / 时间范围 + 共享状态投影。"""
        E, R, T, C, M = packet.E, packet.R, packet.T, packet.C, packet.M
        if E.dim() != 3:
            raise ValueError(f"E must be [B,N,e_dim], got {tuple(E.shape)}")
        B, N, _ = E.shape
        for name, x in (("R", R), ("T", T), ("C", C), ("M", M)):
            if tuple(x.shape[:2]) != (B, N):
                raise ValueError(
                    f"{name} leading dims {tuple(x.shape[:2])} != {(B, N)}")
        m = M.to(dtype=E.dtype).unsqueeze(-1)              # [B,N,1]
        denom = m.sum(dim=1).clamp_min(1.0)                # [B,1]
        # 共享解析结果（不再二次解析/投影）：
        R_idx = R.argmax(dim=-1)                           # [B,N] 关系索引
        conf = C                                           # [B,N] 置信度
        time_range = T                                     # [B,N,2] 时间范围
        x = torch.cat([E, T, C.unsqueeze(-1)], dim=-1)
        x = x.to(dtype=self.shared_proj.weight.dtype)
        states = self.shared_proj(x)                       # [B,N,state_dim] 唯一投影
        pooled = (states * m).sum(dim=1) / denom           # [B,state_dim]
        camera = (T * m).sum(dim=1) / denom                # [B,2]
        camera = F.pad(camera, (0, 1))                     # [B,3]
        event = (C.unsqueeze(-1) * m).sum(dim=1) / denom   # [B,1]
        event = event.expand(-1, 8)                        # [B,8]
        return {
            "E": E, "R_idx": R_idx, "conf": conf, "T": time_range,
            "states": states, "mask": m.squeeze(-1), "pooled": pooled,
            "camera": camera, "event": event,
        }

    def forward(self, packet: WorldStatePacket,
                targets: Optional[torch.Tensor] = None,
                threshold: float = 0.0) -> Dict[str, object]:
        """三段消费同一份共享解析；``targets=None`` 时 ``aux_loss`` 为 None。"""
        P = self._parse(packet)
        schedule = self.compiler(P["pooled"], sigma=None, vlm_intent=None,
                                 threshold=threshold)
        spb_out = self.slots(P["pooled"], targets=targets)
        enc = SimpleNamespace(states=P["states"], mask=P["mask"],
                              camera=P["camera"], event=P["event"])
        d_s, d_r = self.hwm(enc)
        return {
            "schedule": schedule,
            "slots": spb_out.tokens,
            "confidence": spb_out.confidence,
            "aux_loss": spb_out.loss,          # 无 target 时为 None（不算辅助损失）
            "slot_diag": spb_out.diagnostics,  # slot_cosine_mean / cross_sample_var
            "d_s": d_s,
            "d_r": d_r,
            "shared": {
                "E_id": P["E"], "R_idx": P["R_idx"],
                "C": P["conf"], "T": P["T"],
            },
        }


def _selfcheck():
    torch.manual_seed(0)
    c = SyntaxCompiler(64, 8, n_tiers=4, rank=16)
    out = c(torch.randn(2, 64), torch.rand(2, 1), torch.randn(2, 64))
    assert out["skip_blocks"] is None
    for k in ("skip_logits", "ffn_mod", "cross_budget", "tier_mod"):
        assert torch.count_nonzero(out[k]) == 0, k
    print("[syntax_compiler] zero-init identity OK")


if __name__ == "__main__":
    _selfcheck()
