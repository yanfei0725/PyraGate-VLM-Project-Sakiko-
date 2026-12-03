"""Spectrum-HX: Chebyshev + Ridge 隐层特征预测器（推理加速子系统）。

来源：Spectrum: Adaptive Spectral Feature Forecasting for Diffusion Sampling
Acceleration。本模块只实现"隐层预测"，不修改训练目标、不修改 checkpoint 参数、
不改变 DTCWPT/DCT 定义。

约束（来自用户 2026-11-30 拍板与 GPT 方案）：
  1. 纯推理侧模块。S0 只读采集、S1 离线回放；S2 单步跳过/S3 自适应是后续阶段，
     必须等 S1 误差报告通过后再做，本模块不含跳步逻辑。
  2. 预测目标锚点：full_head._last_feat（输出头最后的 token 特征，
     [B*T,C,Ht,Wt]），之后只走 unpatchify + 轻量 band/latent 处理 + sampler，
     与 MiniMax-H3 "捕获最后 Block 后、FinalLayer 前"的锚点同构。
  3. 历史特征 fp16/bf16 存储；Ridge 拟合与系数 fp32；分块预测避免
     额外生成完整 fp32 隐层副本。
  4. 历史必须同一模型版本、同一条件上下文、同一采样轨迹。clear() 提供硬隔离。

数学：
  归一化噪声级  s = 2*(σ - σ_lo)/(σ_hi - σ_lo) - 1  ∈ [-1, 1]
  Chebyshev 基  T_0=1, T_1=s, T_{n+1}=2*s*T_n - T_{n-1}
  设计矩阵      Φ[i,j] = T_j(s_i)          (i=历史锚点, j=0..degree)
  Ridge 解      A = (ΦᵀΦ + λI)⁻¹ Φᵀ H     (H ∈ R^{k×D}, 展平的隐层)
  预测          Ĥ(s) = Σ_j a_j(s) T_j(s)   reshape 回隐层形状
"""

from typing import List, Optional, Tuple
import torch


def normalize_sigma(sigma: float, sigma_lo: float, sigma_hi: float) -> float:
    """σ ∈ [lo,hi] -> [-1,1]。"""
    if sigma_hi <= sigma_lo:
        return 0.0
    s = 2.0 * (float(sigma) - sigma_lo) / (sigma_hi - sigma_lo) - 1.0
    return max(-1.0, min(1.0, s))


def chebyshev_basis(s: float, degree: int, dtype=torch.float32,
                    device="cpu") -> torch.Tensor:
    """返回 [T_0(s), ..., T_degree(s)]，长度 degree+1。"""
    s_t = torch.tensor(float(s), dtype=dtype, device=device)
    basis = [torch.ones_like(s_t), s_t]
    for _ in range(2, degree + 1):
        basis.append(2.0 * s_t * basis[-1] - basis[-2])
    return torch.stack(basis[:degree + 1])


class HiddenStateBuffer:
    """对齐的 (σ, 隐层) 历史缓冲。隐层以低精度存储省显存/内存。"""

    def __init__(self, max_len: int = 16, store_dtype=torch.float16,
                 device: str = "cpu"):
        self.max_len = int(max_len)
        self.store_dtype = store_dtype
        self.device = device
        self.sigmas: List[float] = []
        self.hidden: List[torch.Tensor] = []  # 每个是原始形状的低精度副本
        self.model_version: Optional[str] = None
        self.context_id: Optional[str] = None

    def set_context(self, model_version: str, context_id: str) -> None:
        """绑定同一模型版本 + 同一条件上下文；不符时 clear。"""
        if (self.model_version is not None
                and (model_version != self.model_version
                     or context_id != self.context_id)):
            self.clear()
        self.model_version = model_version
        self.context_id = context_id

    def push(self, sigma: float, hidden: torch.Tensor) -> None:
        h = hidden.detach().to(device=self.device, dtype=self.store_dtype).contiguous()
        self.sigmas.append(float(sigma))
        self.hidden.append(h)
        if len(self.sigmas) > self.max_len:
            self.sigmas.pop(0)
            self.hidden.pop(0)

    def __len__(self) -> int:
        return len(self.sigmas)

    def clear(self) -> None:
        self.sigmas.clear()
        self.hidden.clear()
        # 不重置 context：clear 可能由外部在换上下文前主动调用

    def stack_flat(self) -> Tuple[torch.Tensor, Tuple[int, ...]]:
        """历史隐层展平成 [k, D]（fp32 供拟合），返回形状元数据。"""
        if not self.hidden:
            raise ValueError("HiddenStateBuffer 为空")
        shape = tuple(self.hidden[0].shape)
        flat = torch.stack([h.reshape(-1).float() for h in self.hidden], dim=0)
        return flat, shape


class ChebyshevRidgeForecaster:
    """Chebyshev 基 + Ridge Regression 隐层预测器。

    拟合一次后可对任意 σ 预测隐层；系数 fp32 常驻，预测时按块累加避免
    完整 fp32 隐层副本（block_elems 控制单块元素数）。
    """

    def __init__(self, degree: int = 4, ridge_lambda: float = 1e-3,
                 block_elems: int = 1 << 22):
        self.degree = int(degree)
        self.lam = float(ridge_lambda)
        self.block_elems = int(block_elems)
        self.coeff: Optional[torch.Tensor] = None   # [degree+1, D] fp32
        self.hidden_shape: Optional[Tuple[int, ...]] = None
        self.sigma_lo: float = 0.0
        self.sigma_hi: float = 1.0
        self.fit_residual: Optional[float] = None

    @torch.no_grad()
    def fit(self, buffer: HiddenStateBuffer,
            sigma_lo: float, sigma_hi: float,
            min_anchors: Optional[int] = None) -> bool:
        """用 buffer 里的历史拟合。样本不足返回 False（不修改状态）。"""
        need = max(self.degree + 1, min_anchors or (self.degree + 2))
        if len(buffer) < need:
            return False
        self.sigma_lo, self.sigma_hi = float(sigma_lo), float(sigma_hi)
        H, shape = buffer.stack_flat()           # [k, D] fp32
        k, D = H.shape
        # 设计矩阵 Φ [k, degree+1] fp32
        s_vals = [normalize_sigma(sg, self.sigma_lo, self.sigma_hi)
                  for sg in buffer.sigmas]
        Phi = torch.stack([
            chebyshev_basis(s, self.degree, torch.float32, H.device) for s in s_vals
        ], dim=0)
        # Ridge: A = (ΦᵀΦ + λI)⁻¹ Φᵀ H
        g = Phi.T @ Phi
        g = g + self.lam * torch.eye(g.shape[0], device=g.device, dtype=g.dtype)
        rhs = Phi.T @ H
        try:
            A = torch.linalg.solve(g, rhs)       # [degree+1, D]
        except torch.linalg.LinAlgError:
            A = torch.linalg.pinv(g) @ rhs
        # 拟合残差（相对 L2，供 S1 报告）
        Hhat = Phi @ A
        rel = (Hhat - H).norm() / (H.norm() + 1e-12)
        self.coeff = A.contiguous()
        self.hidden_shape = shape
        self.fit_residual = float(rel)
        return True

    @torch.no_grad()
    def predict(self, sigma: float, device: str, dtype=torch.bfloat16) -> torch.Tensor:
        """预测给定 σ 的隐层，返回 dtype 精度、原形状。分块避免 fp32 全副本。"""
        if self.coeff is None or self.hidden_shape is None:
            raise RuntimeError("预测器未拟合，先调用 fit()")
        s = normalize_sigma(sigma, self.sigma_lo, self.sigma_hi)
        basis = chebyshev_basis(s, self.degree, torch.float32, self.coeff.device)
        D = self.coeff.shape[1]
        parts = []
        for start in range(0, D, self.block_elems):
            end = min(start + self.block_elems, D)
            blk = self.coeff[:, start:end]                  # [deg+1, block]
            pred = torch.tensordot(basis, blk, dims=([0], [0]))  # [block]
            parts.append(pred.to(device=device, dtype=dtype))
        flat = torch.cat(parts)
        return flat.reshape(self.hidden_shape)


@torch.no_grad()
def hidden_error(pred: torch.Tensor, gt: torch.Tensor) -> dict:
    """S1 误差指标：相对 L2 / cosine / 逐元素绝对均值。三者都在 fp32 算。"""
    p = pred.float().reshape(-1)
    g = gt.float().reshape(-1)
    rel = (p - g).norm() / (g.norm() + 1e-12)
    cos = torch.nn.functional.cosine_similarity(p.unsqueeze(0), g.unsqueeze(0)).item()
    mae = (p - g).abs().mean().item()
    return {"relative_l2": float(rel), "cosine": float(cos), "mae": float(mae)}
