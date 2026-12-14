"""多速率状态传播 + Strang 对称分裂（第13轮 §5.3/§5.4，FIN-24/R13-16/17）。

多速率（文档 §434-441 的分层耦合时间尺度）：
- fast：每步更新（局部运动、高频细节）
- medium：每 2 步（对象状态、短时关系）
- slow：每 4 步（身份、场景、长期结构）
  不同速率用同一个状态系统在不同 cadence 上更新，不是三套独立 SSM。

Strang 对称分裂（文档 §475-476）：
  G_R ≈ T^{1/2} S^{1/2} D S^{1/2} T^{1/2}
  时间/空间/深度算子顺序不交换；半步来自生成元合法离散化，
  不是简单把步长除以二。这里用可组合仿射半步实现（严格闭合）。

交叉项（§480）：L_coupling = L_tx + L_ty + L_tl + L_xy，
  用低秩双线性近似，不物化 N×N。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .ops import LayerNormFP32, sanitize

# FMA 形状融合（与 ops.py 共用 PYRAGATE_NG_FMA 开关）
_FMA_ON = str(__import__("os").environ.get("PYRAGATE_NG_FMA", "1")).strip().lower() \
    not in {"0", "false", "no", "off"}


class MultiRateState(nn.Module):
    """三速率状态容器。每个 block 调用 tick()，按 cadence 决定是否更新对应速率。"""

    CADENCE = {"fast": 1, "medium": 2, "slow": 4}

    def __init__(self, cfg):
        super().__init__()
        d, ds = cfg.hidden_dim, cfg.state_dim
        self.on = bool(getattr(cfg, "multi_rate_on", True))
        self.ds = ds
        self.norm = LayerNormFP32(d)
        # 每速率一个读回投影（ds -> d），共享状态系统、不同更新频率
        self.read = nn.ModuleDict({k: nn.Linear(ds, d, bias=False) for k in self.CADENCE})
        self.to_state = nn.Linear(d, ds, bias=False)   # d -> ds 状态写入
        self.gain = nn.Parameter(torch.zeros(1))   # 恒等初始化

    @staticmethod
    def empty(b: int, ds: int, device, dtype):
        return {k: torch.zeros(b, ds, device=device, dtype=dtype)
                for k in MultiRateState.CADENCE}

    def forward(self, z, states: dict, step: int):
        """返回当前层的多速率消息 [B,F,N,d] 和更新后的 states。"""
        if not self.on:
            return torch.zeros_like(z), states
        b, f, n, d = z.shape
        g = torch.tanh(self.gain)
        pooled = self.to_state(self.norm(z).mean(dim=(1, 2)))  # [B,ds]
        # 旧写法先 zeros 再连加：多一次全尺寸清零 + 一次全尺寸 add。
        # 改成从第一个 term 起算（msg 只被 3 个 cadence 累加）。
        msg = None
        states = dict(states)
        for k, cad in self.CADENCE.items():
            if step % cad == 0:
                update = torch.tanh(pooled)          # 真实更新：全量
                states[k] = (torch.addcmul(states[k], g, update) if _FMA_ON
                             else states[k] + g * update)
            # 每速率都读（即使本步未更新），保证持续影响
            _r = self.read[k](states[k]).view(b, 1, 1, d)
            msg = _r if msg is None else msg + _r
        if msg is None:
            msg = torch.zeros(b, f, n, d, device=z.device, dtype=z.dtype)
        return sanitize(g * msg), states


class StrangSplit(nn.Module):
    """二阶对称分裂 T^{1/2} S^{1/2} D S^{1/2} T^{1/2}（可组合仿射实现）。"""

    def __init__(self, cfg):
        super().__init__()
        ds = cfg.state_dim
        self.on = bool(getattr(cfg, "strang_on", True))
        # 每轴生成半步仿射参数 (a,b)，分组对角；组合由 compose_affine 完成
        self.to_t = nn.Linear(ds, 2 * ds, bias=False)   # time
        self.to_s = nn.Linear(ds, 2 * ds, bias=False)   # space (xy)
        self.to_d = nn.Linear(ds, 2 * ds, bias=False)   # depth
        self.gain = nn.Parameter(torch.zeros(1))

    def _half(self, x, proj):
        ab = proj(x)
        a = 1.0 + torch.tanh(self.gain) * torch.tanh(ab[..., :ab.shape[-1] // 2])
        b = torch.tanh(self.gain) * torch.tanh(ab[..., ab.shape[-1] // 2:])
        return a, b

    @staticmethod
    def _affine_apply(half, h):
        # 不能命名 _apply：会遮蔽 nn.Module._apply(fn)，导致 .to(device) 崩溃
        a, b = half
        return torch.addcmul(b, a, h) if _FMA_ON else a * h + b

    @staticmethod
    def _compose(h2, h1):
        a2, b2 = h2
        a1, b1 = h1
        return a2 * a1, (torch.addcmul(b2, a2, b1) if _FMA_ON else a2 * b1 + b2)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h: [B,ds] -> 对称分裂后的状态 [B,ds]。严格保持同一仿射族。"""
        if not self.on:
            return h
        T = self._half(h, self.to_t)         # T^{1/2}
        S = self._half(h, self.to_s)         # S^{1/2}
        D = self._half(h, self.to_d)         # D（整步）
        # 顺序组合 T^{1/2} S^{1/2} D S^{1/2} T^{1/2}
        comp = T
        comp = self._compose(S, comp)
        comp = self._compose(D, comp)
        comp = self._compose(S, comp)
        comp = self._compose(T, comp)
        return sanitize(self._affine_apply(comp, h))


class AxialCoupling(nn.Module):
    """多轴交叉项低秩双线性：L_tx+L_ty+L_tl+L_xy，不物化 N×N。"""

    def __init__(self, cfg, rank: int = 16):
        super().__init__()
        d = cfg.hidden_dim
        self.on = bool(getattr(cfg, "axial_coupling_on", True))
        self.rank = rank
        self.pairs = nn.ModuleDict({
            k: nn.Linear(d, 2 * rank, bias=False) for k in ("tx", "ty", "tl", "xy")})
        self.gain = nn.Parameter(torch.zeros(1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """返回 [B,F,N,1] 的逐 token 缩放因子（不是全尺寸 [B,F,N,d]）。

        2026-12-12（BEMA-X 2.4A/2.5）：原实现内部 `out = out + (u*v).mean*z`
        会做 K 次全尺寸 [B,F,N,d] 累加（满宽 4 个 pair 各 222.95MB）。本模块
        本质是 `g * (Σ_k scale_k) * z`，所以只累加 [B,F,N,1] 的 scale，由调用方
        乘一次 z。严格等价、省 K-1 次全尺寸临时张量。
        回滚 PYRAGATE_NG_COUPLING_SCALE=0 返回旧的 [B,F,N,d]。
        """
        if not self.on:
            return torch.zeros_like(z)
        g = torch.tanh(self.gain)
        import os as _os
        _scale_mode = str(_os.environ.get("PYRAGATE_NG_COUPLING_SCALE", "1")).strip().lower() not in {
            "0", "false", "no", "off"}
        if not _scale_mode:
            out = torch.zeros_like(z)
            for k, proj in self.pairs.items():
                p = proj(z)
                u, v = p.chunk(2, dim=-1)
                out = out + (u * v).mean(dim=-1, keepdim=True) * z
            return sanitize(g * out)
        scale = None
        for k, proj in self.pairs.items():
            p = proj(z)
            u, v = p.chunk(2, dim=-1)
            s = (u * v).mean(dim=-1, keepdim=True)          # [B,F,N,1]
            scale = s if scale is None else scale + s
        return g * scale                                     # caller multiplies by z
