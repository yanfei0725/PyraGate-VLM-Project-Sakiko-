"""HX5 · GCF-2 / B —— Computational Fabric（原生计算容量）。

包含：
1. 多尺度基函数 MultiScaleBasis（层级轻量 gate，零起步）；
2. 局部状态更新 LocalStateUpdate（s_new = a*s + b*f(x)，a=1/b=0 恒等起步）；
3. 结构化非线性 StructuredNonlinearity（残差 gate 零起步，y=x）；
4. SharedBasisCompute（共享基底 + 层级系数，非重复参数）；
5. Sparse Depth Execution（TREAD 风格 token 路由，重要/边界/运动 token 硬保留，
   不是 MoE、不粗暴丢 token——所有 token 都保留在输出里，浅层 token 走短路径）；
6. Cross-Depth State Reuse：s_{l+1} = alpha_l s_l + beta_l f_l(x_l)，
   复用 NeuralRegister 中的瞬态计算态，不新增独立世界状态。

所有参数零/恒等起步；import 无副作用，不实例化。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1. 多尺度基函数
# ---------------------------------------------------------------------------
class MultiScaleBasis(nn.Module):
    """多尺度基函数计算：每尺度一次共享低秩基投影，gate 零起步保证不改老输出。

    若给定 ``grid=(H, W)`` 且 N == H*W，则按 stride=scale 做平均池化后再上采样，
    得到真正的"多尺度"响应；否则各尺度退化为同一低秩投影（仍由 gate 控制）。
    """

    def __init__(
        self,
        dim: int,
        scales: Sequence[int] = (1, 2, 4),
        rank: int = 8,
        num_banks: int = 1,
    ) -> None:
        super().__init__()
        if not scales or any(int(s) <= 0 for s in scales):
            raise ValueError("scales 必须为非空正整数序列")
        self.dim = int(dim)
        self.scales = tuple(int(s) for s in scales)
        self.rank = int(rank)
        self.num_banks = int(num_banks)

        self.basis = nn.Parameter(torch.zeros(self.num_banks, self.dim, self.rank))
        self.head = nn.Parameter(torch.zeros(self.num_banks, self.rank, self.dim))
        self.scale_gate = nn.Parameter(torch.zeros(len(self.scales)))

    def _low_rank(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.einsum("...i,bir->...br", x, self.basis)
        return torch.einsum("...br,brd->...d", z, self.head)

    def forward(
        self, x: torch.Tensor, grid: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        # x: [N, C]
        out = torch.zeros_like(x)
        if grid is None:
            base = self._low_rank(x)
            for i, _ in enumerate(self.scales):
                out = out + self.scale_gate[i] * base
            return x + out  # 零起步恒等

        h, w = int(grid[0]), int(grid[1])
        if x.shape[0] != h * w:
            raise ValueError("grid=(H,W) 必须满足 N == H*W")
        ximg = x.view(1, h, w, self.dim).permute(0, 3, 1, 2)  # [1,C,H,W]
        for i, s in enumerate(self.scales):
            pooled = F.avg_pool2d(ximg, kernel_size=s, stride=s, ceil_mode=True)
            ph, pw = int(pooled.shape[-2]), int(pooled.shape[-1])
            pooled = pooled.squeeze(0).permute(1, 2, 0).reshape(-1, self.dim)
            resp = self._low_rank(pooled)  # [Ns, C]
            # 用 interpolate 恢复到 [H, W]（不依赖池化后形状严格整除）。
            resp_img = resp.view(1, ph, pw, self.dim).permute(0, 3, 1, 2)
            up = F.interpolate(
                resp_img, size=(h, w), mode="bilinear", align_corners=False
            )
            up = up.squeeze(0).permute(1, 2, 0).reshape(-1, self.dim)
            out = out + self.scale_gate[i] * up
        return x + out  # 零起步恒等


# ---------------------------------------------------------------------------
# 2. 局部状态更新
# ---------------------------------------------------------------------------
class LocalStateUpdate(nn.Module):
    """s_new = alpha * s + beta * f(x)；alpha=1、beta=0 恒等起步。"""

    def __init__(self, dim: int, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=bias)
        nn.init.zeros_(self.proj.weight)
        if bias:
            nn.init.zeros_(self.proj.bias)
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, state: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.alpha * state + self.beta * self.proj(x)

    def set_coefficients(self, alpha: float, beta: float) -> None:
        with torch.no_grad():
            self.alpha.fill_(float(alpha))
            self.beta.fill_(float(beta))


# ---------------------------------------------------------------------------
# 3. 结构化非线性
# ---------------------------------------------------------------------------
class StructuredNonlinearity(nn.Module):
    """结构化（通道保持、元素级门控）非线性：y = x + g * tanh(Wx)；g=0 起步。"""

    def __init__(self, dim: int, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=bias)
        nn.init.zeros_(self.proj.weight)
        if bias:
            nn.init.zeros_(self.proj.bias)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gate * torch.tanh(self.proj(x))

    def set_gate(self, value: float) -> None:
        with torch.no_grad():
            self.gate.fill_(float(value))


# ---------------------------------------------------------------------------
# 4. Shared Basis Compute
# ---------------------------------------------------------------------------
class SharedBasisCompute(nn.Module):
    """共享基底 + 层级系数：所有层复用同一组 U/V，每层仅一个轻量 Sigma_l。

    与直接放大 FFN 不同：参数随层数近似 O(1) 而非 O(L)，且基底可整体冻结。
    """

    def __init__(
        self, dim: int, rank: int, num_layers: int, num_banks: int = 1
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        self.num_layers = int(num_layers)
        self.num_banks = int(num_banks)
        self.V = nn.Parameter(torch.zeros(self.num_banks, self.dim, self.rank))
        self.U = nn.Parameter(torch.zeros(self.num_banks, self.rank, self.dim))
        self.coef = nn.Parameter(
            torch.zeros(self.num_layers, self.num_banks, self.rank)
        )

    def forward(self, x: torch.Tensor, layer: int = 0) -> torch.Tensor:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer={layer} 超出 [0, {self.num_layers})")
        z = torch.einsum("...i,bir->...br", x, self.V)
        z = z * self.coef[layer]
        return torch.einsum("...br,brd->...d", z, self.U)

    def freeze_basis(self, freeze: bool = True) -> None:
        self.V.requires_grad_(not freeze)
        self.U.requires_grad_(not freeze)

    def freeze_coefficients(self, freeze: bool = True) -> None:
        self.coef.requires_grad_(not freeze)


# ---------------------------------------------------------------------------
# 5. Sparse Depth Execution（TREAD 风格 token 路由；非 MoE、不丢 token）
# ---------------------------------------------------------------------------
@dataclass
class RouteDecision:
    """路由决策：deep/shallow 索引保留全部 token；hard_kept 为硬保留集合。"""

    num_tokens: int
    deep_indices: torch.Tensor
    shallow_indices: torch.Tensor
    hard_kept_indices: torch.Tensor
    tiers: Dict[int, torch.Tensor] = field(default_factory=dict)
    budget: int = 0

    def deep_mask(self, device: Optional[torch.device] = None) -> torch.Tensor:
        m = torch.zeros(self.num_tokens, dtype=torch.bool, device=device)
        m[self.deep_indices] = True
        return m


class SparseDepthRouter(nn.Module):
    """TREAD 风格稀疏深度路由器（确定性；可选零初始化 score_head）。

    - 全局语义 / 主体 / 边界 / 运动 token 通过 hard_keep（或 boundary/motion/
      structural 掩码）进入 tier 2（完整深度 + 专门路径）——**硬保留**。
    - 其余 token 按重要度分数取 top-k 进入 tier 1（中等深度）。
    - 剩余进入 tier 0（短路径），但仍保留在输出张量中，绝不粗暴丢弃。
    - 单一共享计算路径按深度门控执行，**不是 MoE**（无专家选择/负载均衡）。

    ★ 必须是 nn.Module：score_head 若挂普通对象上，`.to(device)` 不会迁移，
      在 GPU 上会抛 "mat2 is on cpu"（2026-12-10 新模块投影探针实测发现）。
    """

    def __init__(self, dim: Optional[int] = None) -> None:
        super().__init__()
        self.score_head: Optional[nn.Linear] = None
        if dim is not None:
            self.score_head = nn.Linear(dim, 1, bias=False)
            nn.init.zeros_(self.score_head.weight)

    def score(self, x: torch.Tensor) -> torch.Tensor:
        """若带 score_head，返回 [N] 分数（零起步为全 0）；否则由调用方提供分数。"""
        if self.score_head is None:
            raise RuntimeError("SparseDepthRouter 未配置 score_head，请显式传入 importance")
        return self.score_head(x).squeeze(-1)

    @staticmethod
    def route(
        importance: torch.Tensor,
        hard_keep: Optional[torch.Tensor] = None,
        boundary: Optional[torch.Tensor] = None,
        motion: Optional[torch.Tensor] = None,
        structural: Optional[torch.Tensor] = None,
        budget_ratio: float = 0.5,
        min_deep: int = 0,
    ) -> RouteDecision:
        imp = importance.reshape(-1).float()
        n = imp.numel()
        device = imp.device

        def _as_mask(m: Optional[torch.Tensor]) -> torch.Tensor:
            if m is None:
                return torch.zeros(n, dtype=torch.bool, device=device)
            m = m.reshape(-1).bool().to(device)
            if m.numel() != n:
                raise ValueError("hard_keep/boundary/motion/structural 长度必须等于 N")
            return m

        hard = (
            _as_mask(hard_keep)
            | _as_mask(boundary)
            | _as_mask(motion)
            | _as_mask(structural)
        )
        n_hard = int(hard.sum().item())
        budget = max(int(min_deep), int(torch.ceil(torch.tensor(n * budget_ratio)).item()), n_hard)
        budget = min(budget, n)
        k = max(0, budget - n_hard)

        candidates = ~hard
        # 分数优先，索引兜底，保证确定性且不被浮点相等打乱。
        order = torch.argsort(-imp, stable=True)
        selected = torch.zeros(n, dtype=torch.bool, device=device)
        taken = 0
        for idx in order.tolist():
            if taken >= k:
                break
            i = int(idx)
            if bool(candidates[i].item()):
                selected[i] = True
                taken += 1

        deep_mask = hard | selected
        deep = torch.nonzero(deep_mask, as_tuple=False).squeeze(-1)
        shallow = torch.nonzero(~deep_mask, as_tuple=False).squeeze(-1)
        hard_idx = torch.nonzero(hard, as_tuple=False).squeeze(-1)

        tiers: Dict[int, torch.Tensor] = {
            2: hard_idx,
            1: torch.nonzero(selected & ~hard, as_tuple=False).squeeze(-1),
            0: shallow,
        }
        return RouteDecision(
            num_tokens=n,
            deep_indices=deep,
            shallow_indices=shallow,
            hard_kept_indices=hard_idx,
            tiers=tiers,
            budget=budget,
        )


class SparseDepthExecutor(nn.Module):
    """按 RouteDecision 在 deep token 上执行共享基底计算；shallow token 原样保留。

    零起步（共享基底/系数为零）时输出严格等于输入，作为残差/替换支路都不改老输出。
    """

    def __init__(self, dim: int, rank: int, num_layers: int) -> None:
        super().__init__()
        self.compute = SharedBasisCompute(dim, rank, num_layers)

    def forward(
        self, x: torch.Tensor, layer: int, decision: RouteDecision
    ) -> torch.Tensor:
        if x.shape[0] != decision.num_tokens:
            raise ValueError("token 数与 RouteDecision 不一致")
        out = x.clone()
        idx = decision.deep_indices
        if idx.numel() > 0:
            deep_x = x.index_select(0, idx)
            # 残差式接入：零起步时 deep_out=0，输出严格等于输入。
            delta = self.compute(deep_x, layer)
            out = out.index_copy(0, idx, deep_x + delta)
        return out  # 所有 token 都在，浅层 token 走短路径（恒等）


# ---------------------------------------------------------------------------
# 6. Cross-Depth State Reuse（不新增独立世界状态）
# ---------------------------------------------------------------------------
@dataclass
class NeuralRegister:
    """瞬态计算寄存器：只存跨深度复用的中间态，不是 PersistentWorldStateGraph。"""

    states: Dict[str, torch.Tensor] = field(default_factory=dict)
    version: int = 0

    def write(self, key: str, value: torch.Tensor) -> None:
        self.states[key] = value
        self.version += 1

    def read(self, key: str) -> torch.Tensor:
        return self.states[key]

    def clear(self) -> None:
        self.states.clear()
        self.version += 1


def cross_depth_step(
    state: torch.Tensor,
    f_l_x: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """纯函数形式：s_{l+1} = alpha_l * s_l + beta_l * f_l(x_l)。"""
    return alpha * state + beta * f_l_x


class CrossDepthStateReuse(nn.Module):
    """层级 alpha/beta 参数化的跨深度状态复用；alpha=1、beta=0 恒等起步。"""

    def __init__(self, num_layers: int) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.alpha = nn.Parameter(torch.ones(self.num_layers))
        self.beta = nn.Parameter(torch.zeros(self.num_layers))

    def step(
        self,
        state: torch.Tensor,
        f_l_x: torch.Tensor,
        layer: int,
        f_l: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        x_l: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not 0 <= layer < self.num_layers:
            raise IndexError(f"layer={layer} 超出 [0, {self.num_layers})")
        if f_l_x is None:
            if f_l is None or x_l is None:
                raise ValueError("需提供 f_l_x 或 (f_l, x_l)")
            f_l_x = f_l(x_l)
        return cross_depth_step(state, f_l_x, self.alpha[layer], self.beta[layer])

    def set_coefficients(self, layer: int, alpha: float, beta: float) -> None:
        with torch.no_grad():
            self.alpha[layer] = float(alpha)
            self.beta[layer] = float(beta)


# ---------------------------------------------------------------------------
# 组合织构（可选，默认不实例化）
# ---------------------------------------------------------------------------
class ComputationalFabric(nn.Module):
    """以上原语的可选组合入口；不接老前向，默认零/恒等起步。"""

    def __init__(
        self,
        dim: int,
        rank: int = 8,
        num_layers: int = 4,
        num_banks: int = 1,
        scales: Sequence[int] = (1, 2, 4),
    ) -> None:
        super().__init__()
        self.multiscale = MultiScaleBasis(dim, scales, rank, num_banks)
        self.local_update = LocalStateUpdate(dim)
        self.nonlinear = StructuredNonlinearity(dim)
        self.shared = SharedBasisCompute(dim, rank, num_layers, num_banks)
        self.router = SparseDepthRouter(dim=dim)
        self.executor = SparseDepthExecutor(dim, rank, num_layers)
        self.reuse = CrossDepthStateReuse(num_layers)

    def forward(
        self,
        x: torch.Tensor,
        layer: int,
        grid: Optional[Tuple[int, int]] = None,
        hard_keep: Optional[torch.Tensor] = None,
        state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        decision = SparseDepthRouter.route(
            self.router.score(x), hard_keep=hard_keep
        )
        x = self.executor(x, layer, decision)
        x = self.nonlinear(self.multiscale(x, grid))
        if state is None:
            # 无外部状态时不引入新状态：零起步组合保持恒等，不改老输出。
            return x
        return self.reuse.step(state, self.shared(x, layer), layer)


__all__ = [
    "MultiScaleBasis",
    "LocalStateUpdate",
    "StructuredNonlinearity",
    "SharedBasisCompute",
    "RouteDecision",
    "SparseDepthRouter",
    "SparseDepthExecutor",
    "NeuralRegister",
    "cross_depth_step",
    "CrossDepthStateReuse",
    "ComputationalFabric",
]
