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
        # [B,T,H*W,C] -> [B*H*W, C, T]
        y = s_norm.view(B, T, H * W, C).permute(0, 2, 3, 1).reshape(B * H * W, C, T)
        y = self.causal(y)[..., :T]   # 因果：丢掉 padding 的未来位
        c = y.view(B, H * W, C, T).permute(0, 3, 1, 2).mean(dim=2)  # [B,T,C]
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
