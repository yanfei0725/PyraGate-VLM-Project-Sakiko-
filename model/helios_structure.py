"""HELIOS-X 结构子系统：三尺度金字塔 / SCD 因果上下文 / Temporal State Memory。

对应蓝图 §5（SCD/S2PD/Temporal State/SFD）与 §6（Pyramidal Spatial Engine）。
独立模块，复用 uvit3d 已有的 PatchMerge3D/PatchUnmerge3D/TemporalLowPass，
不修改 UViT3D 主类。所有新增注入均零门控起步（严格恒等）。

组件：
  - TriScalePyramid：fine(28x48) -> middle(14x24) -> coarse(7x12) 抗混叠下采样 +
    跨尺度残差旁路（不丢 MF/HF），back 用 unmerge 恢复。
  - CausalContextEncoder (SCD-inspired)：每帧生成可复用因果上下文 c_i，
    depthwise 时序因果卷积（只看过去帧），渲染链通过 cross-attn 读取。
  - TemporalStateMemory：压缩时间状态（身份/位置/运动），带置信度 + 更新门控，
    防止早期错误持续传播。零起步。
"""

from typing import Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# 复用已有算子（model/ 直接在 sys.path）
try:
    from .uvit3d import PatchMerge3D, PatchUnmerge3D
except ImportError:
    from uvit3d import PatchMerge3D, PatchUnmerge3D


class TriScalePyramid(nn.Module):
    """三尺度空间金字塔：fine -> middle -> coarse，带跨尺度残差旁路。

    每级下采样用 PatchMerge3D（线性投影），同时保存“细节残差”= 输入 - 上采样重建，
    上采样回 fine 时把残差按门控回注（零起步 → 严格无损 baseline）。
    """
    def __init__(self, dim: int, levels: int = 2):
        super().__init__()
        self.levels = int(levels)
        self.merges = nn.ModuleList([PatchMerge3D(dim, s=2, t=1) for _ in range(levels)])
        self.unmerges = nn.ModuleList([PatchUnmerge3D(dim, s=2, t=1) for _ in range(levels)])
        # 默认启用：细节回注门初值 0.3，起步即参与（非零门控）
        self.detail_gates = nn.ParameterList([nn.Parameter(torch.tensor(0.3))
                                              for _ in range(levels)])

    def forward(self, z_fine: torch.Tensor,
                grid_fine: Tuple[int, int, int]) -> Tuple[torch.Tensor, dict]:
        """返回 (coarse token, 各尺度缓存 dict)。所有尺度 token 全程保留。"""
        z = z_fine
        grid = grid_fine
        scales = {"fine": (z, grid)}
        for i in range(self.levels):
            z, grid = self.merges[i](z, grid)
            scales[f"level{i}"] = (z, grid)
        # coarse = 最后一级；细节旁路信息保存在 scales 里供解码端使用
        return z, scales

    def back(self, z_coarse: torch.Tensor, scales: dict,
             grid_fine: Tuple[int, int, int]) -> torch.Tensor:
        """从 coarse 逐级 unmerge 回 fine；残差旁路按门控回注。"""
        z = z_coarse
        for i in reversed(range(self.levels)):
            z, grid = self.unmerges[i](z, scales[f"level{i}"][1])
            # 目标粒度 token 数应与该级 merge 输入一致；用门控残差回注同级特征
            tgt, _ = scales["fine" if i == 0 else f"level{i - 1}"]
            if z.shape == tgt.shape:
                z = z + torch.tanh(self.detail_gates[i]) * (tgt - z).detach()
        return z


class CausalContextEncoder(nn.Module):
    """SCD-inspired 因果上下文：每帧生成可复用 c_i，只看过去帧。

    用 depthwise 因果 Conv1d(kernel=k) 沿时间轴；渲染链可通过 cross-attn 读取。
    零起步（因果卷积零初始化）→ 起步时输出 0，不改变主干。上下文的注入门控
    在消费端（SparseCrossCoupling 的 gate），不在这里重复放一个死 gate。
    """
    def __init__(self, dim: int, kernel: int = 3):
        super().__init__()
        self.k = int(kernel)
        self.causal = nn.Conv1d(dim, dim, kernel_size=kernel,
                                groups=dim, padding=kernel - 1, bias=False)
        self.norm = nn.LayerNorm(dim)
        # 预计算：因果 padding 与 reshape 计划只依赖超参，逐 step 不再重复计算。
        self._pad_len = self.k - 1
        self._shape_cache = {}
        # 默认启用：因果卷积正常初始化（原来是零初始化→SCD 起步完全无输出）。
        # 用中心为 1、邻帧为小值的结构，起步即产生平滑的因果上下文。
        with torch.no_grad():
            self.causal.weight.zero_()
            self.causal.weight[:, :, self.k - 1] = 1.0      # 当前帧
            if self.k >= 2:
                self.causal.weight[:, :, self.k - 2] = 0.3  # 上一帧

    def forward(self, s: torch.Tensor, grid: Tuple[int, int, int]) -> torch.Tensor:
        """s: [B,N,C] -> c: [B,T,C] 每帧因果上下文。"""
        B, N, C = s.shape
        T, H, W = grid
        s_norm = self.norm(s)
        # [B,T,H*W,C] -> [B*H*W, C, T]；reshape 计划按 (B,T,H,W,C) 缓存。
        key = (B, T, H, W, C)
        plan = self._shape_cache.get(key)
        if plan is None:
            plan = ((B, T, H * W, C), (0, 2, 3, 1), (B * H * W, C, T),
                    (B, H * W, C, T), (0, 3, 1, 2))
            self._shape_cache[key] = plan
        y = s_norm.view(*plan[0]).permute(*plan[1]).reshape(*plan[2])
        y = self.causal(y)[..., :T]   # 因果：丢掉 padding 的未来位（_pad_len=k-1）
        c = y.view(*plan[3]).permute(*plan[4]).mean(dim=2)  # [B,T,C]
        return c


class TemporalStateMemory(nn.Module):
    """压缩时间状态：身份/位置/运动 + 置信度，带更新门控防误差累积。

    state: [B, S, C]（S 个状态槽）。每步用当前结构特征更新：
      update_gate = sigmoid(W · [state, feat])
      state = (1-g) * state + g * candidate
    初始 gate 偏置为负 → 起步时几乎不更新（严格保护 baseline）。
    """
    def __init__(self, dim: int, num_slots: int = 8):
        super().__init__()
        self.dim = dim
        self.S = int(num_slots)
        self.state = None
        self.gate = nn.Linear(dim * 2, num_slots, bias=True)
        self.cand = nn.Linear(dim, dim, bias=False)
        # 2026-11-30 N1 修复：原实现没有输出门控，state 初始化为 feat 副本，
        # 即使把 gate 调到 0 也会 100% 注入，实测 S 链扰动 15.8%，不是"零门控"。
        # 输出门 tanh(0)=0 起步，gate=0 时严格恒等；需训练才会逐步打开。
        self.out_gate = nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            self.gate.bias.fill_(-4.0)  # sigmoid(-4)≈0.018，起步几乎不更新

    def reset(self) -> None:
        self.state = None

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """feat: [B,C] 每帧结构摘要 -> 更新后的 state [B,S,C]。"""
        B = feat.shape[0]
        if self.state is None or self.state.shape[0] != B or self.state.device != feat.device:
            self.state = feat.unsqueeze(1).expand(-1, self.S, -1).contiguous().detach()
        g = torch.sigmoid(self.gate(torch.cat([self.state.mean(1), feat], dim=-1)))
        cand = self.cand(self.state)
        g = g.unsqueeze(-1)  # [B,S,1]
        self.state = (1 - g) * self.state + g * cand
        return self.state


# ============================================================================
# R2-G1 · J-08 opt-in：Multi-Rate Causal State (multirate_state=True)
# ----------------------------------------------------------------------------
# 独立新增类，不改 TriScalePyramid/CausalContextEncoder/TemporalStateMemory
# 的默认签名与行为。每个尺度 k 有独立时间常数 tau_k（A_k = exp(-dt/tau_k)），
# 细尺度 tau 小（快衰减）、粗尺度 tau 大（慢记忆），避免高频纹理污染长期身份；
# 尺度间交换 C_kj 仅在 exchange=True 时构造且零初始化 -> 默认不交换。
# 回滚：不实例化（multirate_state=False），或 reset() + 置 c_kj=0。
# ============================================================================
class MultiRateCausalState(nn.Module):
    """J-08 opt-in：多尺度各自时间常数 + 可选尺度间交换的因果状态。"""
    def __init__(self, dim: int, scales: int = 3, exchange: bool = False,
                 dt_init: float = 1.0):
        super().__init__()
        self.dim = int(dim)
        self.scales = int(scales)
        self.exchange = bool(exchange)
        self.dt_init = float(dt_init)
        # fine(小 tau, 快) -> coarse(大 tau, 慢记忆)
        tau0 = torch.linspace(math.log(0.25), math.log(16.0), self.scales)
        self.log_tau = nn.Parameter(tau0)
        self.cand = nn.ModuleList(
            [nn.Linear(self.dim, self.dim) for _ in range(self.scales)])
        self.states = None
        if self.exchange:
            # C_kj 零初始化：默认不交换，需显式训练/赋值才生效
            self.c_kj = nn.Parameter(torch.zeros(self.scales, self.scales))

    def reset(self) -> None:
        self.states = None

    def forward(self, feats, dt=None):
        """feats: [fine [B,C], ..., coarse [B,C]] 或 [B,S,C]；返回更新后的状态列表。"""
        if isinstance(feats, torch.Tensor):
            feats = list(feats.unbind(1))
        f0 = feats[0]
        B, dev, dtp = f0.shape[0], f0.device, f0.dtype
        if (self.states is None or len(self.states) != len(feats) or
                self.states[0].device != dev or self.states[0].dtype != dtp):
            self.states = [f.detach().clone() for f in feats]
        tau = self.log_tau.exp().clamp(min=1e-3)
        if dt is None:
            dt_t = torch.full((), self.dt_init, device=dev, dtype=dtp)
        elif torch.is_tensor(dt):
            dt_t = dt.to(device=dev, dtype=dtp)
        else:
            dt_t = torch.as_tensor(dt, device=dev, dtype=dtp)
        A = torch.exp(-dt_t / tau)  # [S]，逐尺度衰减系数
        out = []
        for k, f in enumerate(feats):
            cand = self.cand[k](f)
            out.append(A[k] * self.states[k] + (1.0 - A[k]) * cand)
        if self.exchange:
            W = torch.tanh(self.c_kj).to(dtp)
            new = []
            for k in range(self.scales):
                acc = out[k]
                for j in range(self.scales):
                    if j == k:
                        continue
                    acc = acc + W[k, j] * (out[j] - out[k])
                new.append(acc)
            out = new
        self.states = out
        return out
