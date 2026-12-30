"""ASP-X²：Attention Shared-Subspace Operator Reconstruction（Attention 算子重构）。

依据文档《把研究重点彻底转到 Attention 算子重构》与只读架构方案
`ASP-X2_Attention算子重构_只读架构方案_20261223.md` 落地。

核心思想（与 SFA-Fast36「固定 36 槽近似教师输出特征」两代不同）：
  不再压缩注意力输出特征，而是把 Q/K/V/O 四个投影共同形成的注意力算子
  重构为「共享输入子空间 + 私有输出映射 + 结构化输出投影」，
  并通过动态残差槽 / 低秩跨头交互恢复头间差异。参数减少来自计算结构改变，
  不保留教师注意力旁路（文档 §6 接管纪律）。

参数化（采用文档 §5 自洽口径，修正 §4.1 的 A_m 维度笔误）：
  V_s ∈ R^{d×r}            本层 Q/K/V 共享输入基（Layer-Private，不跨层共享）
  A_m ∈ R^{r×d}            m∈{Q,K,V} 私有输出映射（r×d，非 r×r；Z 为 r 维需投到 d 维）
  d_m ∈ R^{d}              逐通道私有补偿
    Z = X @ V_s ;  Q = Z @ A_Q + X * d_q ;  K = Z @ A_K + X * d_k ;  V = Z @ A_V + X * d_v
    P_QKV = dr + 3rd + 3d                      （与文档 §5 的 dr+3dr+3d 一致）
  W_O = FWHT_headwise * g + V_O @ U_O^T + d_o （H 固定正交无参数，按 head_dim=128）
    P_O   = d + 2 r_o d + d
  合计（不含动态槽/跨头交互）≈ 4dr + 2 r_o d + 4d，r_o=r 时 = 6dr + 4d = 文档 boxed 式。

热启动（CARE 激活感知 + XSP 输出重构）：
  - V_s 由激活协方差加权的堆叠 [W_Q;W_K;W_V] 右奇异向量给出（非纯权重 SVD）
  - A_m / d_m 在共享子空间上对教师输出做正则最小二乘（XSP 输出重构）
  - W_O 的 g / V_O U_O / d_o 以同样方式拟合教师输出投影
  - 满秩 r=d 时精确复原教师（CPU 自检验证）；降秩时追求真实输入分布上的函数近似

硬约束：
  - d=3072=24×128，标准 FWHT 要求 2 的幂 → 按 head_dim=128 逐头做（128=2^7）
  - 动态残差槽 / 跨头交互均零初值 out_gate，step0 delta=0，不破坏热启动近似
  - 不保留教师旁路；教师权重仅用于初始化与（训练期）监督
  - 与 SakikoM85SelfAttention / SakikoM85CrossAttention 签名逐位兼容
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def fwht_last(x: torch.Tensor) -> torch.Tensor:
    """正交归一化 Walsh–Hadamard 快速变换，作用最后一维（长度须为 2 的幂）。

    归一化 1/sqrt(n) 使 H H^T = I，故 fwht_last(fwht_last(x)) == x（自检验证）。
    O(d log d)，零参数、不物化 [d,d] 稠密矩阵。
    """
    n = x.shape[-1]
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT 要求最后一维为 2 的幂，got {n}；"
                         f"d=3072 时请按 head_dim=128 逐头调用 fwht_headwise")
    prefix = x.shape[:-1]
    h = 1
    while h < n:
        x = x.reshape(*prefix, n // (2 * h), 2, h)
        a = x[..., 0, :]
        b = x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2).reshape(*prefix, n)
        h *= 2
    return x * (n ** -0.5)


def fwht_headwise(y: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """对 [...,d] 逐头在 head_dim 维做 FWHT，再拼回原形状（支持 2D 激活样本与 3D 特征）。"""
    *prefix, d = y.shape
    if d != num_heads * head_dim:
        raise ValueError(f"d={d} != num_heads*head_dim={num_heads * head_dim}")
    return fwht_last(y.view(*prefix, num_heads, head_dim)).reshape(y.shape)


def _care_shared_basis(X: torch.Tensor, Wq: torch.Tensor, Wk: torch.Tensor,
                       Wv: torch.Tensor, r: int, lam: float = 1e-4) -> torch.Tensor:
    """CARE 激活感知联合输入子空间 V_s ∈ R^{d×r}。

    X [N,d] 激活；Wm [d,d] 教师线性层权重（out = X @ Wm^T）。
    目标：min_{V_s,B} ||(M - V_s B) C^{1/2}||_F², M=[Wq;Wk;Wv] (3d×d), C=X^T X/N。
    对 C 做对称特征分解 C=U Λ U^T（数值上对半正定/病态协方差绝对稳定，
    不用 Cholesky——真实 M85 激活的 C 在 order~678 主子式非正定会炸 Cholesky）：
    M_c = M C^{1/2}，取 M_c 右奇异向量 top-r 为 Q_r，
    则 V_s = C^{-1/2} Q_r，满足 V_s^T C V_s = I（激活度量正交归一）。
    """
    d = X.shape[-1]
    Xf = X.float().reshape(-1, d)
    N = Xf.shape[0]
    C = (Xf.T @ Xf) / max(N, 1)
    # 无量纲岭正则：按平均对角缩放，避免 N<d 或量纲过小导致病态
    scale = C.diagonal().mean().clamp_min(1e-6)
    floor = lam * scale
    C = C + floor * torch.eye(d, device=X.device, dtype=torch.float32)
    evals, evecs = torch.linalg.eigh(C)                 # C = U diag(evals) U^T
    evals = evals.clamp_min(floor)
    C_sqrt = (evecs * evals.sqrt()) @ evecs.T           # C^{1/2}
    C_isqrt = (evecs * evals.rsqrt()) @ evecs.T         # C^{-1/2}
    M = torch.cat((Wq.float(), Wk.float(), Wv.float()), dim=0)  # [3d,d]
    M_c = M @ C_sqrt                                    # [3d,d]
    try:
        _, _, Vh = torch.linalg.svd(M_c, full_matrices=False)
        Q_r = Vh[:r].T                                 # [d,r]
    except torch.linalg.LinAlgError:
        eigvals, eigvecs = torch.linalg.eigh(M_c.T @ M_c)
        Q_r = eigvecs[:, torch.argsort(eigvals, descending=True)[:r]]
    Vs = C_isqrt @ Q_r                                  # C^{-1/2} Q_r
    return Vs


def _lsq_fit_A_d(X: torch.Tensor, Z: torch.Tensor, W: torch.Tensor,
                 lam: float = 1e-4):
    """XSP 输出重构：在子空间 Z=X@V_s 上对教师输出 X@W^T 做正则最小二乘。

    返回 A [r,d]（使 Z@A ≈ X@W^T）、d_comp [d]（逐通道补偿）。
    """
    r = Z.shape[-1]
    Zf = Z.float().reshape(-1, r)
    Xf = X.float().reshape(-1, X.shape[-1])
    Y = Xf @ W.float().T                               # [N,d] 教师输出
    G = Zf.T @ Zf
    G = G + (lam * G.diagonal().mean().clamp_min(1e-6)) * torch.eye(
        r, device=Z.device, dtype=torch.float32)
    A = torch.linalg.solve(G, Zf.T @ Y)                # [r,d]: (Z^T Z)^{-1} Z^T Y
    R = Y - Zf @ A                                     # [N,d] 残差
    x2 = (Xf * Xf).sum(dim=0).clamp_min(1e-8)
    d_comp = (R * Xf).sum(dim=0) / x2                  # [d] 逐通道最优标量
    return A, d_comp


def _xsp_fit_output(Y: torch.Tensor, H: torch.Tensor, Wo: torch.Tensor,
                    r_o: int, lam: float = 1e-4):
    """XSP 输出重构初始化 W_O：O = H*g + Y@V_O@U_O^T + Y*d_o ≈ Y@Wo^T。

    H=fwht_headwise(Y) 为固定正交基；g 逐通道闭式回归；残差做低秩 SVD。
    """
    d = Y.shape[-1]
    Yf = Y.float().reshape(-1, d)
    Hf = H.float().reshape(-1, d)
    T = Yf @ Wo.float().T                              # 教师输出投影
    h2 = (Hf * Hf).sum(dim=0).clamp_min(1e-8)
    g = (Hf * T).sum(dim=0) / h2                       # [d] 逐通道最优
    E = T - Hf * g                                     # 残差由低秩+对角承担
    Gy = Yf.T @ Yf
    Gy = Gy + (lam * Gy.diagonal().mean().clamp_min(1e-6)) * torch.eye(
        d, device=Y.device, dtype=torch.float32)
    B = torch.linalg.solve(Gy, Yf.T @ E)               # [d,d] 使 Y@B ≈ E
    U, S, Vh = torch.linalg.svd(B, full_matrices=False)
    sq = S[:r_o].sqrt()
    Vo = U[:, :r_o] * sq.unsqueeze(0)                  # [d,r_o]
    Uo = sq.unsqueeze(1) * Vh[:r_o]                    # [r_o,d]
    R2 = E - Yf @ (Vo @ Uo)
    y2 = (Yf * Yf).sum(dim=0).clamp_min(1e-8)
    d_o = (R2 * Yf).sum(dim=0) / y2                    # [d]
    return g, Vo, Uo, d_o


# --------------------------------------------------------------------------- #
# 复用 SakikoM85 的 RMSNorm / RoPE / SDPA（逐位对齐 ComfyUI），避免重复定义
# --------------------------------------------------------------------------- #
try:
    from sakiko_m85_attention import SakikoRMSNorm, _apply_rope1
    from sakiko_m85_attention import SakikoM85SelfAttention as _SA_BASE
except ImportError:
    SakikoRMSNorm = None
    _apply_rope1 = None
    _SA_BASE = None


class SharedInputSubspaceQKV(nn.Module):
    """Q/K/V 共享输入子空间：Z = X V_s；Q/K/V = Z A_m + X * d_m。

    share:
      "joint"  = Q/K/V 共用一套 V_s（文档主方案，参数最省）
      "qk_v"   = Q/K 共用 V_s_qk，V 用独立 V_s_v（消融：联合子空间不足时的退路）
    """

    def __init__(self, d: int, r: int, share: str = "joint"):
        super().__init__()
        if share not in ("joint", "qk_v"):
            raise ValueError(f"share 须为 'joint' 或 'qk_v', got {share}")
        self.d, self.r, self.share = int(d), int(r), str(share)
        self.Vs = nn.Parameter(torch.empty(d, r))
        if share == "qk_v":
            self.Vs_v = nn.Parameter(torch.empty(d, r))
            nn.init.normal_(self.Vs_v, std=0.02)
        self.Aq = nn.Parameter(torch.empty(r, d))
        self.Ak = nn.Parameter(torch.empty(r, d))
        self.Av = nn.Parameter(torch.empty(r, d))
        self.dq = nn.Parameter(torch.zeros(d))
        self.dk = nn.Parameter(torch.zeros(d))
        self.dv = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.Vs, std=0.02)
        for A in (self.Aq, self.Ak, self.Av):
            nn.init.normal_(A, std=0.02)

    @property
    def param_count(self):
        base = self.d * self.r + 3 * self.r * self.d + 3 * self.d
        return base + (self.d * self.r if self.share == "qk_v" else 0)

    def forward(self, x):
        Z = x @ self.Vs.to(x.dtype)
        q = Z @ self.Aq.to(x.dtype) + x * self.dq.to(x.dtype)
        k = Z @ self.Ak.to(x.dtype) + x * self.dk.to(x.dtype)
        if self.share == "qk_v":
            Zv = x @ self.Vs_v.to(x.dtype)
            v = Zv @ self.Av.to(x.dtype) + x * self.dv.to(x.dtype)
        else:
            v = Z @ self.Av.to(x.dtype) + x * self.dv.to(x.dtype)
        return q, k, v, Z

    def from_teacher(self, t_attn, X, lam=1e-4):
        """CARE + XSP 热启动（fp32 求解后 cast 回参数 dtype）。"""
        dt = self.Vs.dtype
        with torch.no_grad():
            Vs = _care_shared_basis(X, t_attn.q.weight, t_attn.k.weight,
                                    t_attn.v.weight, self.r, lam=lam)
            Z = X.float().reshape(-1, X.shape[-1]) @ Vs
            Aq, dq = _lsq_fit_A_d(X, Z, t_attn.q.weight, lam)
            Ak, dk = _lsq_fit_A_d(X, Z, t_attn.k.weight, lam)
            self.Vs.copy_(Vs.to(dt))
            self.Aq.copy_(Aq.to(dt)); self.Ak.copy_(Ak.to(dt))
            self.dq.copy_(dq.to(dt)); self.dk.copy_(dk.to(dt))
            if self.share == "qk_v":
                Vs_v = _care_shared_basis(X, t_attn.v.weight, t_attn.v.weight,
                                          t_attn.v.weight, self.r, lam=lam)
                Zv = X.float().reshape(-1, X.shape[-1]) @ Vs_v
                Av, dv = _lsq_fit_A_d(X, Zv, t_attn.v.weight, lam)
                self.Vs_v.copy_(Vs_v.to(dt)); self.Av.copy_(Av.to(dt))
                self.dv.copy_(dv.to(dt))
            else:
                Av, dv = _lsq_fit_A_d(X, Z, t_attn.v.weight, lam)
                self.Av.copy_(Av.to(dt)); self.dv.copy_(dv.to(dt))
        return self


class StructuredOutputProjection(nn.Module):
    """W_O = FWHT_headwise * g + V_O @ U_O^T + d_o（Hadamard 按 head_dim）。"""

    def __init__(self, d: int, num_heads: int, head_dim: int, r_o: int):
        super().__init__()
        self.d, self.num_heads, self.head_dim = d, num_heads, head_dim
        self.r_o = int(r_o)
        if head_dim < 1 or (head_dim & (head_dim - 1)) != 0:
            raise ValueError(f"head_dim 须为 2 的幂（FWHT 约束），got {head_dim}")
        self.g = nn.Parameter(torch.ones(d))
        self.Vo = nn.Parameter(torch.empty(d, r_o))   # [d,r_o]
        self.Uo = nn.Parameter(torch.empty(r_o, d))   # [r_o,d]; (y@Vo)@Uo ≈ 残差
        self.d_o = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.Vo, std=0.02)
        nn.init.normal_(self.Uo, std=0.02)

    @property
    def param_count(self):
        return self.d + 2 * self.d * self.r_o + self.d

    def forward(self, y):
        # V1.0.3：原地累加，避免 3 份完整 [B,N,D] 中间结果（H*g / +lowrank / +y*d_o），
        # 加法顺序与原实现一致（H*g -> +lowrank -> +y*d_o），逐位等价。
        H = fwht_headwise(y, self.num_heads, self.head_dim)
        H.mul_(self.g.to(y.dtype))
        H.add_((y @ self.Vo.to(y.dtype)) @ self.Uo.to(y.dtype))
        H.add_(y * self.d_o.to(y.dtype))
        return H

    def from_teacher(self, t_attn, Y, lam=1e-4):
        """XSP 输出重构热启动。"""
        dt = self.Vo.dtype
        with torch.no_grad():
            H = fwht_headwise(Y, self.num_heads, self.head_dim)
            g, Vo, Uo, d_o = _xsp_fit_output(Y, H, t_attn.o.weight, self.r_o, lam)
            self.g.copy_(g.to(dt))
            self.Vo.copy_(Vo.to(dt)); self.Uo.copy_(Uo.to(dt))
            self.d_o.copy_(d_o.to(dt))
        return self

    @torch.no_grad()
    def fit_to_target(self, y_sdpa, target_o, lam=1e-3):
        """在给定学生 SDPA 输出 y_sdpa 上，闭式拟合输出到目标 target_o 的映射（不增参数）。

        用于 Jacobian 子空间热启后适配新的注意力输出分布：
          min || y @ Vo @ Uo^T + fwht(y)*g + y*d_o - target_o ||²
        先对完整低秩+Hadamard 映射的 LSQ 解 B 取 top-r_o SVD 给 Vo/Uo，再对残差逐列解
        二变量最小二乘同时得到 g 与 d_o（比单分量回归残差更干净）。
        """
        Y = y_sdpa.float().reshape(-1, y_sdpa.shape[-1]).cpu()
        T = target_o.float().reshape(-1, target_o.shape[-1]).cpu()
        H = fwht_headwise(Y, self.num_heads, self.head_dim).cpu()
        d, r_o = Y.shape[1], self.r_o
        Gy = Y.T @ Y
        Gy = Gy + (lam * Gy.diagonal().mean().clamp_min(1e-6)) * torch.eye(d)
        B = torch.linalg.solve(Gy, Y.T @ T)
        U, S, Vh = torch.linalg.svd(B, full_matrices=False)
        sq = S[:r_o].sqrt()
        Vo = U[:, :r_o] * sq.unsqueeze(0)
        Uo = sq.unsqueeze(1) * Vh[:r_o]
        E = T - Y @ (Vo @ Uo)
        a11 = (H * H).sum(0); a22 = (Y * Y).sum(0); a12 = (H * Y).sum(0)
        b1 = (H * E).sum(0); b2 = (Y * E).sum(0)
        det = (a11 * a22 - a12 * a12).clamp_min(1e-12)
        g = (b1 * a22 - b2 * a12) / det
        d_o = (a11 * b2 - a12 * b1) / det
        self.g.copy_(g.to(self.g.dtype))
        self.d_o.copy_(d_o.to(self.d_o.dtype))
        self.Vo.copy_(Vo.to(self.Vo.dtype))
        self.Uo.copy_(Uo.to(self.Uo.dtype))
        return self


class DynamicResidualSlots(nn.Module):
    """SFA-Fast36 升级：输入条件化的动态残差槽（零初值 out_gate，step0 delta=0）。

    a_i = softmax((z_i @ slots^T) * scale + G(c_i))
    Δ   = U_o[ (Σ_s a_is * D_s) (V^T z_i) ] * tanh(out_gate)
    c_i 为可选结构上下文（复用 SXPL/DualStrand 状态，不新增大投影）。
    """

    def __init__(self, r: int, d: int, K: int = 36, c_dim: int = 0, s_rank: int = 16,
                 min_grad: float = 1e-3):
        super().__init__()
        self.r, self.d, self.K, self.c_dim, self.s_rank = r, d, K, c_dim, s_rank
        self.min_grad = float(min_grad)
        self.slots = nn.Parameter(torch.empty(K, r))
        nn.init.normal_(self.slots, std=0.02)
        self.assign_scale = nn.Parameter(torch.ones(()))
        self.Ds = nn.Parameter(torch.empty(K, s_rank))
        nn.init.normal_(self.Ds, std=0.02)
        self.V = nn.Parameter(torch.empty(r, s_rank))
        self.Uo = nn.Parameter(torch.empty(s_rank, d))
        nn.init.normal_(self.V, std=0.02)
        nn.init.normal_(self.Uo, std=0.02)
        self.out_gate = nn.Parameter(torch.zeros(()))   # tanh(0)=0 -> step0 delta=0
        self.G = nn.Linear(c_dim, K, bias=False) if c_dim > 0 else None
        if self.G is not None:
            nn.init.normal_(self.G.weight, std=0.02)

    @property
    def param_count(self):
        p = self.K * self.r + 1 + self.K * self.s_rank + self.r * self.s_rank \
            + self.s_rank * self.d + 1
        return p + (self.c_dim * self.K if self.G is not None else 0)

    def forward(self, z, c=None):
        dtype = z.dtype
        sc = (z @ self.slots.to(dtype).T) * (self.assign_scale.to(dtype)
                                             / math.sqrt(self.r))
        if self.G is not None and c is not None:
            sc = sc + self.G(c.to(dtype))
        a = torch.softmax(sc, dim=-1)                   # [B,L,K]
        # Σ_s a_is D_s -> [B,L,s_rank]，再与 (z @ V) 逐元素调制
        mod = a @ self.Ds.to(dtype)                     # [B,L,s_rank]
        base = z @ self.V.to(dtype)                     # [B,L,s_rank]
        delta = (mod * base) @ self.Uo.to(dtype)        # [B,L,d]
        gate = torch.tanh(self.out_gate.to(dtype))
        out = gate * delta
        if self.min_grad > 0 and self.training:
            # straight-through 解冻 (同 NBR 纪律): 前向恒 0, 反向给 slots/Ds/V/Uo/G 与
            # out_gate 一条最小梯度通路, 避免 out_gate=0 导致全支路死锁;
            # min_grad 很小, gate 一旦脱离 0 主梯度接管, 不改变收敛方向。
            mg = self.min_grad
            st = (delta - delta.detach()) * mg \
                + (self.out_gate - self.out_gate.detach()).to(dtype) * delta.detach() * mg
            out = out + st
        return out


class HeadInteraction(nn.Module):
    """低秩跨头交互：h'_a = h_a + Γ_ab(c) T_ab(h_b)，零初值 gate，默认关。"""

    def __init__(self, num_heads: int, head_dim: int, rank: int = 8):
        super().__init__()
        self.num_heads, self.head_dim, self.rank = num_heads, head_dim, rank
        self.Gamma = nn.Parameter(torch.zeros(num_heads, num_heads))
        self.T_down = nn.Parameter(torch.empty(head_dim, rank))
        self.T_up = nn.Parameter(torch.empty(rank, head_dim))
        nn.init.normal_(self.T_down, std=0.02)
        nn.init.normal_(self.T_up, std=0.02)

    @property
    def param_count(self):
        return self.num_heads ** 2 + 2 * self.head_dim * self.rank

    def forward(self, h):
        # h [B,L,H,hd]
        b, l, H, hd = h.shape
        T = self.T_down.to(h.dtype) @ self.T_up.to(h.dtype)  # [hd,hd] 低秩
        th = h @ T                                          # [B,L,H,hd]
        G = torch.tanh(self.Gamma.to(h.dtype))               # [H,H]
        # th [B,L,H,hd]; out[...,a,:] = Σ_b G[a,b] th[...,b,:]
        return h + torch.einsum("ab,clbd->clad", G, th)


class ASPX2Attention(nn.Module):
    """ASP-X² 自注意力：直接接管 blk.self_attn，签名逐位兼容 SakikoM85SelfAttention。

    不保留教师旁路；教师仅用于 from_teacher 初始化与训练期监督。
    """
    kind = "self"

    def __init__(self, dim=3072, num_heads=24, eps=1e-6, impl="fa2",
                 r_ratio=0.30, dynamic_slots=False, K=36, c_dim=0,
                 head_interaction=False, hi_rank=8, r_o_ratio=None,
                 qkv_share="joint"):
        super().__init__()
        if _SA_BASE is None:
            raise ImportError("ASPX2Attention 需 sakiko_m85_attention 提供逐位对齐的 "
                              "RMSNorm/RoPE/SDPA 核")
        self.dim, self.num_heads = int(dim), int(num_heads)
        self.head_dim = dim // num_heads
        self.eps, self.impl = float(eps), str(impl)
        self.r = max(8, int(round(dim * r_ratio)))
        self.r_o = self.r if r_o_ratio is None else max(8, int(round(dim * r_o_ratio)))
        self.dynamic_slots, self.K, self.c_dim = bool(dynamic_slots), int(K), int(c_dim)
        self.head_interaction, self.qkv_share = bool(head_interaction), str(qkv_share)

        self.norm_q = SakikoRMSNorm(dim, eps=eps)
        self.norm_k = SakikoRMSNorm(dim, eps=eps)
        self.qkv = SharedInputSubspaceQKV(dim, self.r, share=qkv_share)
        self.proj = StructuredOutputProjection(dim, num_heads, self.head_dim, self.r_o)
        self.slots = (DynamicResidualSlots(self.r, dim, K=K, c_dim=c_dim)
                      if self.dynamic_slots else None)
        self.hi = (HeadInteraction(num_heads, self.head_dim, rank=hi_rank)
                   if self.head_interaction else None)

    @property
    def param_count(self):
        p = self.qkv.param_count + self.proj.param_count \
            + sum(x.numel() for x in self.norm_q.parameters()) \
            + sum(x.numel() for x in self.norm_k.parameters())
        if self.slots is not None: p += self.slots.param_count
        if self.hi is not None: p += self.hi.param_count
        return p

    def state_dict_extra(self):
        return dict(dim=self.dim, num_heads=self.num_heads, r=self.r, r_o=self.r_o,
                    dynamic_slots=self.dynamic_slots, K=self.K, c_dim=self.c_dim,
                    head_interaction=self.head_interaction, qkv_share=self.qkv_share,
                    impl=self.impl)

    @classmethod
    def from_teacher(cls, t_attn, X_act=None, Y_act=None, impl="fa2",
                     r_ratio=0.30, dynamic_slots=False, K=36, c_dim=0,
                     head_interaction=False, hi_rank=8, r_o_ratio=None,
                     qkv_share="joint", lam=1e-4):
        """从教师 SakikoM85SelfAttention 热启动。

        X_act [N,d]：教师 attn 输入激活（CARE 协方差加权）；Y_act [N,d]：SDPA 输出激活（XSP）。
        二者缺一时退化为权重空间分解（仍可用，但失去激活感知）。
        """
        m = cls(dim=t_attn.dim, num_heads=t_attn.num_heads,
                eps=getattr(t_attn, "eps", 1e-6), impl=impl, r_ratio=r_ratio,
                dynamic_slots=dynamic_slots, K=K, c_dim=c_dim,
                head_interaction=head_interaction, hi_rank=hi_rank,
                r_o_ratio=r_o_ratio, qkv_share=qkv_share)
        d = t_attn.dim
        dev = t_attn.q.weight.device
        # CARE/XSP 拟合是一次性离线最小二乘 (eigh/solve/svd): 统一在 CPU 拟合,
        # 再 m.to(dev) 部署。原因: Intel XPU (Iris Xe/DG1 非官方支持) 上
        # linalg.solve 报 level_zero error 45 且大矩阵 op 大量 fallback CPU 反更慢;
        # CPU 拟合数值稳定、不占 4GB 显存, 且结果与设备无关 (fp32)。
        t_fit = t_attn
        X_fit = X_act.float().reshape(-1, d).cpu() if X_act is not None else None
        Y_fit = Y_act.float().reshape(-1, d).cpu() if Y_act is not None else None
        if dev.type != "cpu":
            _base = type(t_attn)(dim=t_attn.dim, num_heads=t_attn.num_heads,
                                 eps=getattr(t_attn, "eps", 1e-6), impl="math")
            with torch.no_grad():
                for kk in ("q", "k", "v", "o"):
                    getattr(_base, kk).weight.copy_(getattr(t_attn, kk).weight.detach().cpu())
                    if (getattr(t_attn, kk).bias is not None
                            and getattr(_base, kk).bias is not None):
                        getattr(_base, kk).bias.copy_(getattr(t_attn, kk).bias.detach().cpu())
                if not isinstance(t_attn.norm_q, nn.Identity):
                    _base.norm_q.weight.copy_(t_attn.norm_q.weight.detach().cpu())
                    _base.norm_k.weight.copy_(t_attn.norm_k.weight.detach().cpu())
                else:
                    _base.norm_q = nn.Identity(); _base.norm_k = nn.Identity()
            t_fit = _base
        with torch.no_grad():
            is_qk = not isinstance(t_fit.norm_q, nn.Identity)
            if is_qk:
                m.norm_q.weight.copy_(t_fit.norm_q.weight)
                m.norm_k.weight.copy_(t_fit.norm_k.weight)
            else:
                m.norm_q = nn.Identity(); m.norm_k = nn.Identity()
            X = (X_fit if X_fit is not None
                 else torch.eye(d, device="cpu", dtype=torch.float32))
            m.qkv.from_teacher(t_fit, X, lam=lam)
            if Y_fit is not None:
                Y = Y_fit
            else:
                # 无激活时以 X 经教师 QKV 的近似输出作代理
                q = X @ t_fit.q.weight.T; k = X @ t_fit.k.weight.T
                Y = 0.5 * (q + k) if q.shape == k.shape else X
            m.proj.from_teacher(t_fit, Y, lam=lam)
        return m.to(dev)

    @classmethod
    def from_jac_basis(cls, t_attn, Vs_jac, X_act, freqs, impl="math", r_ratio=0.30, lam=1e-3,
                       qkv_share="joint", dynamic_slots=False, K=36, c_dim=0,
                       head_interaction=False, hi_rank=8, act_fit=False, r_o_ratio=None):
        """Jacobian 最优子空间 + 算子投影热启（参数账与 from_teacher 完全一致）。

        Vs_jac: [d, r] 列正交基（由教师 J_T^T J_T 输入 Gram 的 top-r 特征向量给出，r 严格取
                int(round(dim*r_ratio))）。
        act_fit=True: 用教师捕获激活 X_act 在 Vs 坐标上做激活加权最小二乘 _lsq_fit_A_d
                （A_m=(Z^T Z)^{-1}Z^T Y，d_m=逐通道最优标量），替代各向同性裸权重投影
                A_m=Vs^T W_m^T。深层 V 无 RMSNorm 缓冲时，裸权重投影残差被 attention 放大，
                激活加权拟合可显著降误差（见 _diag_init.py）。
        qkv_share="qk_v": V 用独立激活最优子空间 Vs_v=CARE(v only)，不共享 Q/K 的 Vs_jac。
        proj 在学生自身 SDPA 输出上重拟合到教师输出 target_o。
        """
        r_expect = max(8, int(round(t_attn.dim * r_ratio)))
        if Vs_jac.shape[1] != r_expect:
            raise ValueError(f"Vs_jac 列数 {Vs_jac.shape[1]} != r_ratio={r_ratio} 对应 r={r_expect}")
        m = cls(dim=t_attn.dim, num_heads=t_attn.num_heads, eps=getattr(t_attn, "eps", 1e-6),
                impl=impl, r_ratio=r_ratio, dynamic_slots=dynamic_slots, K=K, c_dim=c_dim,
                head_interaction=head_interaction, hi_rank=hi_rank, qkv_share=qkv_share, r_o_ratio=r_o_ratio)
        dev = t_attn.q.weight.device if hasattr(t_attn, "q") else X_act.device
        Vs = Vs_jac.float().to(dev)
        Xf = X_act.float().to(dev)
        fr = freqs.float().to(dev)
        with torch.no_grad():
            is_qk = not isinstance(t_attn.norm_q, nn.Identity)
            if is_qk:
                m.norm_q.weight.copy_(t_attn.norm_q.weight.detach().to(dev))
                m.norm_k.weight.copy_(t_attn.norm_k.weight.detach().to(dev))
            else:
                m.norm_q = nn.Identity(); m.norm_k = nn.Identity()
            m.qkv.Vs.copy_(Vs)
            if act_fit:
                # CPU float32 拟合, 规避 ROCm linalg 不稳定; 参数名/形状不变
                Xc = X_act.float().reshape(-1, X_act.shape[-1]).cpu()
                Vsc = Vs_jac.float().cpu()
                Zc = Xc @ Vsc
                if qkv_share == "qk_v":
                    Vsv = _care_shared_basis(Xc, t_attn.v.weight.detach().float().cpu(),
                                             t_attn.v.weight.detach().float().cpu(),
                                             t_attn.v.weight.detach().float().cpu(),
                                             r_expect, lam=lam).cpu()
                    m.qkv.Vs_v.copy_(Vsv.to(dev))
                for Aname, dname, wname in (("Aq", "dq", "q"), ("Ak", "dk", "k")):
                    A, d = _lsq_fit_A_d(Xc, Zc, getattr(t_attn, wname).weight.detach().float().cpu(), lam=lam)
                    getattr(m.qkv, Aname).copy_(A.to(dev))
                    getattr(m.qkv, dname).copy_(d.to(dev))
                Zv_c = (Xc @ Vsv) if qkv_share == "qk_v" else Zc
                if act_fit == "v_exact":
                    from _vfit_exact import fit_v_exact
                    Av, dv = fit_v_exact(t_attn, Xc.to(dev), fr, Zv_c.to(dev), r_expect, lam=lam)
                    m.qkv.Av.copy_(Av.to(dev)); m.qkv.dv.copy_(dv.to(dev))
                else:
                    Av, dv = _lsq_fit_A_d(Xc, Zv_c, t_attn.v.weight.detach().float().cpu(), lam=lam)
                    m.qkv.Av.copy_(Av.to(dev)); m.qkv.dv.copy_(dv.to(dev))
            else:
                for Aname, dname, wname in (("Aq", "dq", "q"), ("Ak", "dk", "k"), ("Av", "dv", "v")):
                    M_op = getattr(t_attn, wname).weight.detach().float().T.to(dev).contiguous()
                    A = Vs.T @ M_op
                    getattr(m.qkv, Aname).copy_(A)
                    getattr(m.qkv, dname).copy_((M_op - Vs @ A).diagonal())
        m = m.to(dev)
        with torch.no_grad():
            x3 = Xf.unsqueeze(0)
            q_s, k_s, v_s, _ = m._qkv_full(x3, fr)
            y_sdpa_s = m._attn_core(q_s, k_s, v_s)
            target_o = t_attn(x3, fr)
        m.proj.fit_to_target(y_sdpa_s, target_o, lam=lam)
        return m.to(dev)

    def _attn_core(self, q, k, v):
        """attention 核, q/k/v 均为 [B,S,d] 扁平布局; 按 self.impl 选择后端:

        - "math" (默认): 手写 einsum+softmax, 逐位对齐 comfy attention_basic,
          不依赖本机 SDPA/FA2 后端 (本机 ROCm Flash/CUDNN SDPA kernel 被禁用)。
        - "fa2": flash_attn_func (本机为 Triton fa2 后端, 需 CUDA/GPU)。
        - "hip_fused": C++ HIP online-softmax 融合 kernel (换 A 卡/ROCm 启用,
          不物化 [B,nh,S,S] 大矩阵, 全量 S=2970 显存省 30x; 无 DLL 自动回退 math)。
        - "sdpa": 复用 SakikoM85SelfAttention._attn (兼容旧口径)。
        """
        import torch.nn.functional as _F
        b, s, _ = q.shape
        klen, vlen = k.shape[1], v.shape[1]
        nh, hd = self.num_heads, self.head_dim
        # hip_fused / fa2 后端要求 q/k/v 等长; 非对称(query 子采样, K/V 全量)走 math
        symmetric = (s == klen == vlen)
        if self.impl == "hip_fused" and q.is_cuda and symmetric:
            from asp_attn_ffi import fused_attn
            qh = q.view(b, s, nh, hd).contiguous()
            kh = k.view(b, klen, nh, hd).contiguous()
            vh = v.view(b, vlen, nh, hd).contiguous()
            return fused_attn(qh, kh, vh, use_ffi=True)
        if self.impl == "fa2" and q.is_cuda and symmetric:
            try:
                from flash_attn import flash_attn_func
                qh = q.view(b, s, nh, hd).contiguous()
                kh = k.view(b, klen, nh, hd).contiguous()
                vh = v.view(b, vlen, nh, hd).contiguous()
                out = flash_attn_func(qh, kh, vh, softmax_scale=hd ** -0.5)
                return out.reshape(b, s, nh * hd)
            except (ImportError, RuntimeError):
                pass  # fa2 不可用 -> 回退 math
        # "math" 或 fa2 回退: 手写 einsum+softmax
        if self.impl == "sdpa":
            return _SA_BASE._attn(self, q, k, v)
        # 默认 "math": 对齐 comfy attention_basic (fp32 sim, softmax, v.dtype 加权)
        scale = hd ** -0.5
        qh = q.view(b, s, nh, hd).permute(0, 2, 1, 3)   # [B,nh,S,hd]
        kh = k.view(b, k.shape[1], nh, hd).permute(0, 2, 1, 3)
        vh = v.view(b, v.shape[1], nh, hd).permute(0, 2, 1, 3)
        sim = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) * scale
        attn = _F.softmax(sim, dim=-1)
        out = torch.matmul(attn.to(vh.dtype), vh)
        return out.permute(0, 2, 1, 3).reshape(b, s, nh * hd)

    @staticmethod
    def _apply_id_rot(x4, phase):
        """V1.1/P2 PoCo 身份侧信息旋转 R_id：在 3D RoPE 之后逐 token 叠加身份相位。

        x4: [b,s,n,d]; phase: [b,s] 弧度（同身份同相位 -> 注意力按身份关系匹配）。
        块对角 2×2 旋转，零可训练参数；phase 全 0 时 R_id=I（逐位等价）。
        """
        if phase is None:
            return x4
        b, s, n, d = x4.shape
        ph = phase.to(x4.device, x4.dtype).view(b, s, 1, 1)
        idx = torch.arange(0, d, 2, device=x4.device, dtype=torch.float32)
        inv = 1.0 / (2.0 ** (idx * 2.0 / max(d, 2)))   # 成对频率，类 RoPE
        ang = (ph.float() * inv.view(1, 1, 1, -1))
        c = torch.cos(ang).to(x4.dtype); sn = torch.sin(ang).to(x4.dtype)
        even = x4[..., 0::2]; odd = x4[..., 1::2]
        rot = torch.stack([even * c - odd * sn, even * sn + odd * c], dim=-1).reshape(b, s, n, d)
        return rot

    def _qkv_full(self, x, freqs):
        """从全量 x 计算 q/k/v/z (含 norm/RoPE/head_interaction), 供全量与子采样前向共用。"""
        b, s = x.shape[:2]
        n, d = self.num_heads, self.head_dim
        q, k, v, z = self.qkv(x)
        q4 = _apply_rope1(self.norm_q(q).view(b, s, n, d), freqs)
        k4 = _apply_rope1(self.norm_k(k).view(b, s, n, d), freqs)
        # V1.1/P2：身份侧旋转（默认 SIDE.id_phase_tensor=None -> 逐位等价）
        try:
            import multi_ref as _MR
            idp = _MR.SIDE.id_phase_tensor if _MR.SIDE.enabled else None
        except Exception:
            idp = None
        if idp is not None:
            ph = idp if idp.shape[:2] == (b, s) else idp[:b, :s]
            q4 = self._apply_id_rot(q4, ph)
            k4 = self._apply_id_rot(k4, ph)
        q = q4.reshape(b, s, n * d)
        k = k4.reshape(b, s, n * d)
        v = v.view(b, s, n, d)
        if self.head_interaction and self.hi is not None:
            v = self.hi(v)
        return q, k, v.reshape(b, s, n * d), z

    def forward(self, x, freqs, transformer_options={}):
        q, k, v, z = self._qkv_full(x, freqs)
        # dynamic_slots=False 时 self.slots 为 None，z 不再被使用：提前释放
        # [B,N,r] 共享子空间激活，不等到 attention/proj 结束。
        if self.slots is None:
            z = None
        y = self._attn_core(q, k, v)  # [B,S,d]
        o = self.proj(y)
        if self.slots is not None:
            c = transformer_options.get("struct_context") if transformer_options else None
            o = o + self.slots(z, c)
        return o

    def forward_query_subset(self, x, freqs, q_idx, transformer_options={}):
        """对齐专用: K/V 见全量 x (全局 softmax), 仅 query 取 q_idx 子采样行。

        softmax 分母是全量 N, 故与真实全量推理在 q_idx 行上逐位一致;
        attention sim 仅 [B,nh,M,N] (M=|q_idx|<<N), 显存可控 (M=128,N=2970 -> ~36MB)。
        速度: Q 投影/norm_q/RoPE 只对 q_idx 行算 (省 ~23x Q 侧算力), 与先算全量
        再 q[:,q_idx,:] 逐位等价; K/V 及共享子空间 Z 必须全量 (softmax 分母)。
        q_idx: 1D LongTensor, 索引 token 维。返回 [B,M,d]。
        """
        b, s = x.shape[:2]
        n, d = self.num_heads, self.head_dim
        qkv = self.qkv
        # 对齐训练中 student 参数与 x 同 dtype (fp32), 免去逐参数 .to() 的
        # 十余次 dispatch 开销; 仅 dtype 不一致时统一转换局部张量 (不重建模块, 保梯度图)。
        Vs, Aq, Ak, Av = qkv.Vs, qkv.Aq, qkv.Ak, qkv.Av
        dq, dk, dv = qkv.dq, qkv.dk, qkv.dv
        Vs_v = getattr(qkv, "Vs_v", None)
        if Vs.dtype != x.dtype:
            Vs, Aq, Ak, Av = Vs.to(x.dtype), Aq.to(x.dtype), Ak.to(x.dtype), Av.to(x.dtype)
            dq, dk, dv = dq.to(x.dtype), dk.to(x.dtype), dv.to(x.dtype)
            if Vs_v is not None:
                Vs_v = Vs_v.to(x.dtype)
        Z = x @ Vs                                        # [B,N,r] 全量 (K/V 需要)
        k = Z @ Ak + x * dk
        if qkv.share == "qk_v":
            Zv = x @ Vs_v
            v = Zv @ Av + x * dv
        else:
            v = Z @ Av + x * dv
        x_q = x[:, q_idx, :]                              # [B,M,d]
        Z_q = Z[:, q_idx, :]                              # [B,M,r]
        q_sub = Z_q @ Aq + x_q * dq                       # [B,M,d]
        q_sub = _apply_rope1(self.norm_q(q_sub).view(b, -1, n, d),
                             freqs[:, q_idx]).reshape(b, -1, n * d)
        k = _apply_rope1(self.norm_k(k).view(b, s, n, d), freqs).reshape(b, s, n * d)
        v = v.view(b, s, n, d)
        if self.head_interaction and self.hi is not None:
            v = self.hi(v)
        y = self._attn_core(q_sub, k, v.reshape(b, s, n * d))  # [B,M,d]
        o = self.proj(y)
        if self.slots is not None:
            c = transformer_options.get("struct_context") if transformer_options else None
            if c is not None and c.shape[1] == x.shape[1]:
                c = c[:, q_idx, :]
            o = o + self.slots(Z_q, c)
        return o


class ASPX2CrossAttention(ASPX2Attention):
    """ASP-X² cross-attention：k/v 来自 context，签名兼容 SakikoM85CrossAttention。"""
    kind = "cross"

    def forward(self, x, context, transformer_options={}, **kwargs):
        b, s = x.shape[:2]
        n, d = self.num_heads, self.head_dim
        q, _, _, z = self.qkv(x)
        _, k, v, _ = self.qkv(context)
        q = self.norm_q(q)
        k = self.norm_k(k)
        if self.head_interaction and self.hi is not None:
            v = self.hi(v.view(b, -1, n, d)).reshape(b, -1, n * d)
        y = self._attn_core(q, k, v)                    # [B,S,d]
        o = self.proj(y)
        if self.slots is not None:
            c = transformer_options.get("struct_context") if transformer_options else None
            o = o + self.slots(z, c)
        return o


# --------------------------------------------------------------------------- #
# CPU 自检
# --------------------------------------------------------------------------- #
def _selftest():
    print("=" * 62)
    print("ASP-X² CPU SELFTEST")
    ok = True

    def ck(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")

    torch.manual_seed(0)
    B, L, d, H, hd = 1, 6, 128, 4, 32
    r = int(round(d * 0.30))

    # 1) FWHT 正交性 + 自逆
    x = torch.randn(B, L, H, hd)
    f1 = fwht_last(x)
    f2 = fwht_last(f1)                                 # 两次变换应回到 x
    ck("FWHT-self-inverse", (f2 - x).abs().max().item() < 1e-5,
       f"max|Δ|={(f2 - x).abs().max().item():.2e}")
    ip1 = (f1 * f1).sum().item(); ip2 = (x * x).sum().item()
    ck("FWHT-orthogonal", abs(ip1 - ip2) / ip2 < 1e-5,
       f"rel={abs(ip1 - ip2) / ip2:.2e}")
    y = torch.randn(B, L, d)
    ck("FWHT-headwise-roundtrip",
       (fwht_headwise(fwht_headwise(y, H, hd), H, hd) - y).abs().max().item() < 1e-5)
    try:
        fwht_last(torch.randn(1, 3))   # 3 不是 2 的幂
        ck("FWHT-nonpow2-reject", False)
    except ValueError:
        ck("FWHT-nonpow2-reject", True)

    # 2) 参数账自洽
    qkv = SharedInputSubspaceQKV(d, r)
    proj = StructuredOutputProjection(d, H, hd, r)
    want_qkv = d * r + 3 * r * d + 3 * d
    want_o = d + 2 * d * r + d
    ck("param-QKV", qkv.param_count == want_qkv, f"{qkv.param_count}={want_qkv}")
    ck("param-O", proj.param_count == want_o, f"{proj.param_count}={want_o}")
    # 4dr+3d (QKV) + 2dr+2d (O, 含 g 与 d_o) = 6dr + 5d
    # 文档 boxed 6dr+4d 未单列 d_o；此处如实计入，多 1d
    ck("param-total-formula", qkv.param_count + proj.param_count == 6 * d * r + 5 * d)

    # 3) 满秩精确复原教师（CARE + XSP 极限性质），N>=d 保证协方差满秩
    X = torch.randn(256, d)
    Wq, Wk, Wv, Wo = [torch.randn(d, d) * 0.1 for _ in range(4)]
    class _T:
        pass
    t = _T(); t.q = nn.Linear(d, d, bias=False); t.k = nn.Linear(d, d, bias=False)
    t.v = nn.Linear(d, d, bias=False); t.o = nn.Linear(d, d, bias=False)
    t.q.weight.data = Wq.clone(); t.k.weight.data = Wk.clone()
    t.v.weight.data = Wv.clone(); t.o.weight.data = Wo.clone()
    full = SharedInputSubspaceQKV(d, d)
    full.from_teacher(t, X, lam=1e-6)
    with torch.no_grad():
        z = X @ full.Vs
        eq = (z @ full.Aq + X * full.dq - X @ Wq.T).norm() / (X @ Wq.T).norm()
        ek = (z @ full.Ak + X * full.dk - X @ Wk.T).norm() / (X @ Wk.T).norm()
        ev = (z @ full.Av + X * full.dv - X @ Wv.T).norm() / (X @ Wv.T).norm()
    ck("CARE-fullrank-exact-QKV", max(eq.item(), ek.item(), ev.item()) < 1e-4,
       f"max rel={max(eq.item(), ek.item(), ev.item()):.2e}")

    Y = torch.randn(256, d)
    fullp = StructuredOutputProjection(d, H, hd, d)
    fullp.from_teacher(t, Y, lam=1e-6)
    with torch.no_grad():
        eo = (fullp(Y) - Y @ Wo.T).norm() / (Y @ Wo.T).norm()
    ck("XSP-fullrank-exact-O", eo.item() < 1e-3, f"rel={eo.item():.2e}")

    # 4) 降秩热启动优于随机初始化（激活感知有效性）
    low = SharedInputSubspaceQKV(d, r)
    low.from_teacher(t, X)
    with torch.no_grad():
        zl = X @ low.Vs
        e_low = (zl @ low.Aq + X * low.dq - X @ Wq.T).norm() / (X @ Wq.T).norm()
    rnd = SharedInputSubspaceQKV(d, r)
    with torch.no_grad():
        zr = X @ rnd.Vs
        e_rnd = (zr @ rnd.Aq + X * rnd.dq - X @ Wq.T).norm() / (X @ Wq.T).norm()
    ck("CARE-warmstart-beats-random", e_low.item() < e_rnd.item(),
       f"rel low={e_low.item():.4f} vs rnd={e_rnd.item():.4f}")

    # 5) 动态槽 step0 delta=0 + 梯度连通
    slots = DynamicResidualSlots(r, d, K=36, c_dim=8)
    with torch.no_grad():
        delta0 = slots(torch.randn(B, L, r), torch.randn(B, L, 8))
    ck("slots-step0-zero", delta0.abs().max().item() == 0.0,
       f"max|Δ|={delta0.abs().max().item():.1e}")
    z = torch.randn(B, L, r, requires_grad=True)
    c = torch.randn(B, L, 8, requires_grad=True)
    slots.train()
    slots(z, c).sum().backward()
    gs = [p.grad is not None and p.grad.abs().max().item() > 0
          for p in [slots.slots, slots.Ds, slots.Uo, slots.G.weight]]
    ck("slots-grad-connected", all(gs), f"{gs}")

    # 6) HeadInteraction step0 恒等 + 梯度连通
    hi = HeadInteraction(H, hd, rank=8)
    hh = torch.randn(B, L, H, hd)
    ck("HI-step0-identity", (hi(hh) - hh).abs().max().item() == 0.0)
    hi.train(); hi(hh).sum().backward()
    ck("HI-grad-connected", hi.Gamma.grad is not None
       and hi.Gamma.grad.abs().max().item() > 0)

    # 7) ASPX2Attention 签名兼容 + 前向/反向（CPU）
    from sakiko_m85_attention import SakikoM85SelfAttention, SakikoM85CrossAttention
    tsa = SakikoM85SelfAttention(dim=d, num_heads=H, impl="math")
    with torch.no_grad():
        tsa.q.weight.normal_(std=0.02); tsa.k.weight.normal_(std=0.02)
        tsa.v.weight.normal_(std=0.02); tsa.o.weight.normal_(std=0.02)
    # freqs 由教师抓样原样透传给 _apply_rope1 (ASPX2 不额外假设其形状);
    # 合法替身: [1,L,1,hd//2,2,2] -> _apply_rope1 输出 [B,L,H,hd]
    freqs = torch.ones(1, L, 1, hd // 2, 2, 2)
    asp = ASPX2Attention.from_teacher(tsa, X_act=X, Y_act=Y, r_ratio=0.30,
                                      dynamic_slots=True, K=36, c_dim=8,
                                      head_interaction=True)
    asp.train()
    xx = torch.randn(B, L, d)
    cc = torch.randn(B, L, 8)
    out = asp(xx, freqs, {"struct_context": cc})
    out.sum().backward()
    ck("ASPX2-self-forward", out.shape == xx.shape and torch.isfinite(out).all(),
       f"out={tuple(out.shape)}")
    ck("ASPX2-self-grad", all(p.grad is not None for p in asp.qkv.parameters())
       and asp.proj.g.grad is not None and asp.slots.out_gate.grad is not None)
    ratio = asp.param_count / sum(p.numel() for p in tsa.parameters())
    ck("ASPX2-param-ratio<1", ratio < 1.0, f"ASPX2/teacher={ratio:.4f}")

    tca = SakikoM85CrossAttention(dim=d, num_heads=H, impl="math")
    aspc = ASPX2CrossAttention.from_teacher(tca, X_act=X, Y_act=Y, r_ratio=0.30)
    aspc.train()
    oc = aspc(xx, torch.randn(B, 4, d))
    oc.sum().backward()
    ck("ASPX2-cross-forward", oc.shape == xx.shape and torch.isfinite(oc).all())

    print("=" * 62)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    _selftest()
