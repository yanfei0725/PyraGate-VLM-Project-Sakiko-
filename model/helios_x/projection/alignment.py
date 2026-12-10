"""HX7 · Layer 1 Functional Alignment（解析求解，不训练）。

把「外部预训练计算块」接进 PyraGate 的第一步：在**配对校准激活**上求两个
特征空间之间的解析映射，不用反向传播，不用蒸馏，不搬运外部权重。

三种解析对齐：
  1. Orthogonal Procrustes —— 几何对齐，thin-SVD 一行闭式解。
  2. Optimal Transport (Sinkhorn) —— 通道软匹配，非一一对应。
  3. Learned Projection —— 需要梯度，仅作为可选对照，默认不用。

再加跨深度块匹配 π(j)（Ariadne 相对深度配对）与对齐质量评估。
诚实边界（用户原话）：没有共同输入/已知对应关系，仅凭权重形状无法可靠
推断语义对应——所以所有求解都必须吃配对校准激活 X/Y，拒绝"形状一样就搬"。

数学（严格）：
  Procrustes: min_R ||X R - Y||_F,  X∈R^{N×d_p}, Y∈R^{N×d_s}
              C = XᵀY = U Σ Vᵀ  →  R* = U Vᵀ ∈ R^{d_p×d_s}
  Sinkhorn:   K = exp(-C/ε), T = diag(u) K diag(v), 行列边际约束
  π(j):       round(j·(D_s-1)/(D_t-1))
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

# 数值稳定性：SVD 在 bf16/fp16 下不可靠，统一升到 fp64 求解析解再转回。
_SOLVE_DTYPE = torch.float64


@dataclass
class AlignmentResult:
    """一次功能对齐的完整产物 + 质量证据。"""

    pin: torch.Tensor                    # [d_p, d_s] 输入投影 P_in
    pout: torch.Tensor                   # [d_s, d_p] 输出投影 P_out
    method: str
    residual: float                      # 归一化残差 ||X R - Y||/||Y||
    explained: float                     # 1 - residual，解释方差代理
    accepted: bool                       # 质量是否过阈值
    transport: Optional[torch.Tensor] = None  # OT 的 coupling T [d_p,d_s]
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "method": self.method,
            "residual": self.residual,
            "explained": self.explained,
            "accepted": self.accepted,
            "pin_shape": list(self.pin.shape),
            "pout_shape": list(self.pout.shape),
            **self.extra,
        }


def _as_float(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(dtype=_SOLVE_DTYPE)


def orthogonal_procrustes(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    center: bool = True,
    strict_orthogonal: bool = False,
) -> torch.Tensor:
    """正交 Procrustes：求 R 使 ||X R - Y||_F 最小。

    x: [N, d_p]  PyraGate 校准激活
    y: [N, d_s]  外部模型校准激活（同批配对输入）
    返回 R: [d_p, d_s]。

    ★ 数学陷阱（实测，不可忽略）：
      当 d_p == d_s（方阵），R 正交使 tr(RᵀXᵀXR)=tr(XᵀX) 为常数，
      故 C=XᵀY 的 thin-SVD 解 R=UVᵀ **严格最小残差**。
      当 d_p != d_s（瘦矩阵 R），RRᵀ≠I，tr(RᵀXᵀXR) 随 R 变化，
      单纯 UVᵀ 只最大化交叉项、**不等于最小残差**（实测 0.336 vs 真解 0.009）。
      因此默认在矩形情形改用闭式 ridge 投影（严格最小二乘），这也是
      Ariadne(arXiv 2610.32581) 用 closed-form ridge regression 的原因。
      只有 strict_orthogonal=True 才强制 UVᵀ（牺牲残差换正交约束）。

    中心化很关键：两个特征空间可能有不同均值，不中心化会把均值差误当成
    语义失配，抬高残差。Ariadne 也显式中心化。
    """
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(f"x/y 必须是 [N, d]，got {tuple(x.shape)}/{tuple(y.shape)}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"配对校准要求同样本数：x[N={x.shape[0]}] y[N={y.shape[0]}]；"
            "无配对输入时不能推断语义对应"
        )
    X, Y = _as_float(x), _as_float(y)
    if center:
        X = X - X.mean(0, keepdim=True)
        Y = Y - Y.mean(0, keepdim=True)
    d_p, d_s = X.shape[1], Y.shape[1]
    if d_p == d_s or strict_orthogonal:
        # 方阵：UVᵀ 严格最优；矩形且强制正交：Stiefel 约束下的 UVᵀ
        C = X.T @ Y
        U, _S, Vt = torch.linalg.svd(C, full_matrices=False)
        R = U @ Vt
    else:
        # 矩形：闭式 ridge 最小二乘（Ariadne 式），严格最小残差
        R = ridge_projection(X, Y, lam=1e-6, center=False)
    return R.to(dtype=x.dtype)


def ridge_projection(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    lam: float = 1e-6,
    center: bool = True,
) -> torch.Tensor:
    """闭式岭回归投影：P = (XᵀX + λI)⁻¹ XᵀY，严格最小 ||XP - Y||²。

    对任意 d_p/d_s 维度关系都成立；不是正交阵，但残差最小。
    正则 λ 防止 X 列不满秩时数值奇异（小样本校准常见）。
    """
    if x.shape[0] != y.shape[0]:
        raise ValueError("配对校准要求同样本数")
    X, Y = _as_float(x), _as_float(y)
    if center:
        X = X - X.mean(0, keepdim=True)
        Y = Y - Y.mean(0, keepdim=True)
    G = X.T @ X + float(lam) * torch.eye(X.shape[1], dtype=X.dtype, device=X.device)
    P = torch.linalg.solve(G, X.T @ Y)
    return P.to(dtype=x.dtype)


def sinkhorn_transport(
    cost: torch.Tensor,
    *,
    eps: float = 0.05,
    iters: int = 100,
    row_mass: Optional[torch.Tensor] = None,
    col_mass: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sinkhorn-Knopp 求最优传输耦合 T，最小 <T, cost>。

    cost: [n, m] 匹配代价（通道两两之间），非正非负有界即可。
    返回 T: [n, m]，行和 ≈ row_mass（默认均匀），列和 ≈ col_mass。
    用 log-domain 稳定版：logK = (-cost + max)/eps，logsumexp 迭代。
    """
    if cost.ndim != 2:
        raise ValueError(f"cost 必须是 [n,m]，got {tuple(cost.shape)}")
    C = _as_float(cost)
    n, m = C.shape
    if row_mass is None:
        row_mass = torch.full((n,), 1.0 / n, dtype=_SOLVE_DTYPE, device=C.device)
    else:
        row_mass = _as_float(row_mass).reshape(-1).to(C.device)
    if col_mass is None:
        col_mass = torch.full((m,), 1.0 / m, dtype=_SOLVE_DTYPE, device=C.device)
    else:
        col_mass = _as_float(col_mass).reshape(-1).to(C.device)
    logK = (-C + C.max()) / float(eps)
    logu = torch.zeros(n, dtype=_SOLVE_DTYPE, device=C.device)
    logv = torch.zeros(m, dtype=_SOLVE_DTYPE, device=C.device)
    log_r = torch.log(row_mass.clamp_min(1e-12))
    log_c = torch.log(col_mass.clamp_min(1e-12))
    for _ in range(int(iters)):
        logv = log_c - torch.logsumexp(logK + logu[:, None], dim=0)
        logu = log_r - torch.logsumexp(logK + logv[None, :], dim=1)
    T = torch.exp(logu[:, None] + logK + logv[None, :])
    return T.to(dtype=cost.dtype)


def channel_cost(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    metric: str = "cosine",
) -> torch.Tensor:
    """由配对激活构造通道级匹配代价 C[d_p, d_s]。

    x[:, i] 是 PyraGate 第 i 个通道的激活轨迹，y[:, j] 是外部第 j 通道。
    余弦距离捕捉"这两个通道是否对同一批输入有相似响应"。
    """
    X, Y = _as_float(x), _as_float(y)  # [N,d_p], [N,d_s]
    Xc = X - X.mean(0, keepdim=True)
    Yc = Y - Y.mean(0, keepdim=True)
    Xn = F.normalize(Xc, dim=0, eps=1e-12)
    Yn = F.normalize(Yc, dim=0, eps=1e-12)
    sim = Xn.T @ Yn  # [d_p, d_s] cosine similarity
    if metric == "cosine":
        return (1.0 - sim).clamp_min(0.0).to(dtype=x.dtype)
    if metric == "sqeuclid":
        # 每通道标准化后平方欧氏，等价 2-2cos
        return (2.0 - 2.0 * sim).clamp_min(0.0).to(dtype=x.dtype)
    raise ValueError(f"未知 metric={metric!r}，应为 cosine/sqeuclid")


def project_from_transport(
    x: torch.Tensor,
    y: torch.Tensor,
    T: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """由耦合矩阵 T[d_p,d_s] 用重心投影构建 P_in/P_out。

    P_in[i,:] = T[i,:] / Σ_j T[i,j]      （PyraGate 通道 i 在外部空间的软分布）
    P_out = P_inᵀ 归一化                （外部通道 j 投回 PyraGate）
    这是"一个通道对应多个通道"的软匹配，比线性维度缩放表达力强。
    """
    Tf = _as_float(T)
    row = Tf.sum(1, keepdim=True).clamp_min(1e-12)
    pin = (Tf / row).to(dtype=x.dtype)             # [d_p,d_s] 行随机
    col = Tf.sum(0, keepdim=True).clamp_min(1e-12)
    pout = (Tf / col).T.to(dtype=x.dtype)          # [d_s,d_p] 列归一化后转置
    return pin, pout


def alignment_quality(
    x: torch.Tensor,
    y: torch.Tensor,
    pin: torch.Tensor,
    *,
    center: bool = True,
) -> Tuple[float, float]:
    """对齐质量：归一化残差 + 解释方差代理。

    residual = ||X·P_in - Y||_F / (||Y||_F + eps)
    explained = 1 - residual
    这是"能否迁移"的硬证据：残差太大说明两个空间语义不通，必须拒绝。
    """
    X, Y, P = _as_float(x), _as_float(y), _as_float(pin)
    if center:
        X = X - X.mean(0, keepdim=True)
        Y = Y - Y.mean(0, keepdim=True)
    mapped = X @ P
    if mapped.shape != Y.shape:
        raise ValueError(f"投影后形状 {tuple(mapped.shape)} != 目标 {tuple(Y.shape)}")
    denom = Y.norm().clamp_min(1e-12)
    residual = float(((mapped - Y).norm() / denom).item())
    return residual, 1.0 - residual


def cross_depth_pair(
    target_layer: int,
    source_depth: int,
    target_depth: int,
) -> int:
    """Ariadne 相对深度配对 π(j)=round(j·(D_s-1)/(D_t-1))。

    允许源/目标深度不同；不要求一一对应，但尊重网络整体计算顺序。

    ★ target_depth==1 是合法用法（把单个外部块挂到单个新模块层），
      此时唯一目标层只能配源层 0，不能因除零而拒绝。
      （2026-12-10 新模块投影探针实测：旧实现对 target_depth=1 直接抛错。）
    """
    if target_depth <= 0 or source_depth <= 0:
        raise ValueError("target_depth>=1 且 source_depth>0")
    if not 0 <= target_layer < target_depth:
        raise ValueError(f"target_layer={target_layer} 越界 [0,{target_depth})")
    if target_depth == 1:
        return 0
    return int(round(target_layer * (source_depth - 1) / (target_depth - 1)))


def align_functional_spaces(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    method: str = "procrustes",
    max_residual: float = 0.75,
    sinkhorn_eps: float = 0.05,
    sinkhorn_iters: int = 100,
) -> AlignmentResult:
    """统一入口：在配对校准激活上解析求 P_in/P_out，并给出质量裁决。

    method: procrustes | ot (optimal transport)
    max_residual: 超过即拒绝迁移（无法对齐就不迁，不为凑参数硬接）。
    """
    if method == "procrustes":
        # ★ 2026-12-10 实测修正：即使方阵(d_p==d_s)，若两侧激活尺度差大，
        # 正交 Procrustes(保范数)残差会远高于 ridge。M85 FFN 实测 ‖x‖=736
        # vs ‖y‖=6231(8.5x)，Procrustes 0.68-0.87 vs ridge 0.17-0.21。
        # 因此默认全部走带尺度适配的 ridge；纯正交只在高维同尺度且显式要求时用。
        pin = ridge_projection(x, y)
        pout = ridge_projection(y, x)
        T = None
        extra = {"note": "procrustes method now uses scale-adaptive ridge (see probe report)"}
    elif method == "ridge":
        # 闭式岭回归：任意维度严格最小残差（Ariadne 式）
        pin = ridge_projection(x, y)
        pout = ridge_projection(y, x)
        T = None
        extra = {}
    elif method == "ot":
        C = channel_cost(x, y)
        T = sinkhorn_transport(C, eps=sinkhorn_eps, iters=sinkhorn_iters)
        pin, pout = project_from_transport(x, y, T)
        extra = {"eps": sinkhorn_eps, "iters": sinkhorn_iters}
    else:
        raise ValueError(f"未知 method={method!r}，应为 procrustes/ridge/ot")

    residual, explained = alignment_quality(x, y, pin)
    return AlignmentResult(
        pin=pin,
        pout=pout,
        method=method,
        residual=residual,
        explained=explained,
        accepted=residual <= float(max_residual),
        transport=T,
        extra=extra,
    )


__all__ = [
    "AlignmentResult",
    "orthogonal_procrustes",
    "ridge_projection",
    "sinkhorn_transport",
    "channel_cost",
    "project_from_transport",
    "alignment_quality",
    "cross_depth_pair",
    "align_functional_spaces",
]
