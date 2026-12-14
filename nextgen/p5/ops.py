"""P5 SXPL-X 核心算子（严格按设计文档第13–16轮重写）。

- SASO：仿射结构状态 `S_t = A_t⊙S_{t-1} + B_t`，低秩读写 `R_t = C_t S_t + D_t U_t`，
  沿时间做并行 affine scan；块级仿射摘要严格闭合。
- BMASD：双向时间 scan + 空间分块传播（三轴），双向融合带方向交互项。
- SCOB：三路联合投影 `Z = XW_x + SW_s + RW_r` + 共享基底状态条件通道变换，
  替代旁挂 FFN（文档明确禁止"FFN + 状态残差"）。
- HCSA-3：块边界双缓冲提交，摘要组合 `(a2a1, a2b1+b2)` 严格结合。
- 默认移除标准 attention（文档红线：不用稀疏 attention 作主要优化）。

所有模块默认开，env 回滚见 config。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import NextGenConfig
from .scan import parallel_affine_scan, parallel_affine_scan_bidir, compose_affine


def sigma_b(sigma: torch.Tensor, b: int, dtype=None) -> torch.Tensor:
    """把 sigma 归一成 [b, 1]，支持标量/单元素/逐样本三种输入。

    2026-12-13：原来各处写死 `sigma.view(b, 1)`，b>1 时传标量直接
    RuntimeError: shape '[2, 1]' is invalid for input of size 1，
    导致 batch>1 采样跑不起来。这里统一处理，且 b==1 时与旧行为逐位一致。
    """
    s = sigma.reshape(-1)
    n = s.numel()
    if n == 1:
        s = s.expand(b)
    elif n != b:
        raise ValueError(f"sigma 元素数 {n} 既不是 1 也不等于 batch {b}")
    s = s.view(b, 1)
    return s if dtype is None else s.to(dtype)


import os as _os_san

# BEMA-X 2.4F：中间态 sanitize 的 NanToNumBackward0 占 backward 12.7%（最大单项）。
# full（默认）：每处都 nan_to_num；minimal：中间态直接透传，只在关键出口
# sanitize_hard 真清洗。实测 loss 一直有限时 minimal 安全，且回滚一键。
_SAN_MODE = str(_os_san.environ.get("PYRAGATE_NG_SANITIZE", "full")).strip().lower()

# FMA 形状融合：`a*b + c` 用 torch.addcmul 合成一个 kernel（PyTorch eager 下
# 每个 `*` 和 `+` 都是独立 kernel + 一次全尺寸读写）。回滚 PYRAGATE_NG_FMA=0。
_FMA_ON = str(_os_san.environ.get("PYRAGATE_NG_FMA", "1")).strip().lower() \
    not in {"0", "false", "no", "off"}


def sanitize(t: torch.Tensor) -> torch.Tensor:
    """廉价清洗；posinf/neginf 显式 0，否则平方再次溢出。

    PYRAGATE_NG_SANITIZE=minimal 时中间态直接透传（省 NanToNumBackward0 节点），
    关键出口由 sanitize_hard 兜底。默认 full 保持原行为。
    """
    if _SAN_MODE in {"minimal", "off", "0", "false", "no"}:
        return t
    return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


def sanitize_hard(t: torch.Tensor) -> torch.Tensor:
    """关键出口无条件清洗（不受 minimal 影响）。"""
    return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


class RMSNorm(nn.Module):
    """RMSNorm。2026-12-12（BEMA-X 2.4D）：默认走 fused F.rms_norm，
    避免 x.pow(2) 物化整个 [.., d] 平方中间张量（微基准 0.79ms vs 2.335ms）。
    回滚 PYRAGATE_NG_RMSNORM_LEGACY=1 走旧逐元素实现。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        import os as _os
        self.legacy = str(_os.environ.get("PYRAGATE_NG_RMSNORM_LEGACY", "0")).strip().lower() in {
            "1", "true", "yes", "on"}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 2026-12-15：weight 可被提升为 FP32 主副本（BF16 下 |w|~1 的 ULP=0.0078
        # 远大于单步更新 ~1e-4，norm gain 永久冻结）。入口 cast 回激活 dtype，
        # 保持 fused rms_norm 路径；未提升时逐位不变。
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        if self.legacy:
            rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return x * rms * w
        return F.rms_norm(x, (x.shape[-1],), w, self.eps)


class LayerNormFP32(nn.LayerNorm):
    """LayerNorm，允许 weight/bias 以 FP32 主副本存储，前向入口 cast 回 x.dtype。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        b = None
        if self.bias is not None:
            b = self.bias if self.bias.dtype == x.dtype else self.bias.to(x.dtype)
        return F.layer_norm(x, self.normalized_shape, w, b, self.eps)


class SpatialBlockProp(nn.Module):
    """空间分块传播：与 depthwise Conv1d(kernel=3, padding=1) 数学等价。

    y[c,n] = w[c,0]·x[c,n-1] + w[c,1]·x[c,n] + w[c,2]·x[c,n+1] + b[c]
    用两次切片移位 + 逐通道加权实现，不依赖 MIOpen/卷积后端。
    """

    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d, 3) * 0.02)
        self.b = nn.Parameter(torch.zeros(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B*F, N, D] -> 沿 N 轴做 3 点加权
        left = F.pad(x[:, :-1, :], (0, 0, 1, 0))    # x[n-1]
        right = F.pad(x[:, 1:, :], (0, 0, 0, 1))    # x[n+1]
        if _FMA_ON:
            # `x*w1 + left*w0 + right*w2 + b` 是 3 mul + 3 add = 6 个 kernel；
            # addcmul 链只要 3 个（b + x*w1 -> + left*w0 -> + right*w2）。
            out = torch.addcmul(self.b, x, self.w[:, 1])
            out = torch.addcmul(out, left, self.w[:, 0])
            return torch.addcmul(out, right, self.w[:, 2])
        return x * self.w[:, 1] + left * self.w[:, 0] + right * self.w[:, 2] + self.b


class SASO(nn.Module):
    """Structural Associative State Operator.

    严格版（文档第13轮 §2 / 第15轮 §3.1）：
      U = norm(X)
      A_t = sigmoid(W_a U)          # 分组对角转移，O(B·d_s)
      B_t = W_b U                   # 低秩写入
      S_t = A_t ⊙ S_{t-1} + B_t     # 沿时间并行 affine scan
      R_t = W_c S_t + W_d U         # 低秩关系读写
    回滚 saso_scan=0：退化为旧的单次 φ@A 近似（仅对照用）。
    """

    def __init__(self, cfg: NextGenConfig):
        super().__init__()
        d, ds = cfg.hidden_dim, cfg.state_dim
        self.on = cfg.saso_on and cfg.strand_s_on and cfg.dual_strand
        self.scan_on = cfg.saso_scan
        self.chunk = cfg.scan_chunk
        self.ds = ds
        self.norm = RMSNorm(d)
        # 一次宽投影产出 a/b（合并 GEMM，减少 launch）
        self.to_ab = nn.Linear(d, 2 * ds, bias=False)
        self.to_a_bias = nn.Parameter(torch.zeros(ds))
        self.to_c = nn.Linear(ds, d, bias=False)
        self.to_d = nn.Linear(d, d, bias=False)
        # 旧近似路径参数（回滚用）
        self.phi = nn.Linear(d, ds, bias=False)
        self.A = nn.Parameter(torch.randn(ds, ds) * (ds ** -0.5))

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, f, n, d = z.shape
        if not self.on:
            zero = torch.zeros(b, self.ds, device=z.device, dtype=z.dtype)
            return torch.zeros_like(z), zero
        u = self.norm(z)
        if not self.scan_on:
            # 回滚：单次低秩关系近似（旧实现，仅对照）
            phi = self.phi(u)
            proj = torch.matmul(phi, self.A)
            ubar = proj.mean(dim=2, keepdim=True)
            r = proj - phi.pow(2).sum(-1, keepdim=True) * ubar
            out = self.to_c(r) + self.to_d(u)
            return sanitize(out), sanitize(u.mean(dim=(1, 2)))

        ab = self.to_ab(u)                       # [B,F,N,2ds]
        a_raw, b_w = ab.chunk(2, dim=-1)
        a = torch.sigmoid(a_raw + self.to_a_bias)  # [B,F,N,ds] 分组对角转移
        S = parallel_affine_scan(a, b_w, chunk=self.chunk, dim=1)  # 沿 F
        out = self.to_c(S) + self.to_d(u)
        summary = S.mean(dim=(1, 2))             # [B,ds] 压缩结构摘要
        return sanitize(out), sanitize(summary)


class BMASD(nn.Module):
    """Bidirectional Multi-Axis State Dynamics.

    严格版（文档第13轮 §3 / 第16轮 §5）：
      A_t = sigmoid(W_a U), B_t = W_b U
      正向/反向 affine scan，融合 W_f R+ + W_b R- + W_c(R+⊙R-)
      空间分块传播（token 序列 depthwise conv）
    三轴中：时间=双向 scan；空间=分块 conv；深度=HCSA-3 双缓冲（在 model 层）。
    """

    def __init__(self, cfg: NextGenConfig):
        super().__init__()
        d, ds = cfg.hidden_dim, cfg.state_dim
        self.on = cfg.bmasd_on and cfg.strand_r_on
        self.bidir = cfg.bmasd_bidir
        self.spatial_on = cfg.bmasd_spatial
        self.chunk = cfg.scan_chunk
        self.ds = ds
        self.norm = RMSNorm(d)
        self.to_ab = nn.Linear(d, 2 * ds, bias=False)
        self.to_a_bias = nn.Parameter(torch.zeros(ds))
        self.to_c = nn.Linear(ds, d, bias=False)
        self.to_d = nn.Linear(d, d, bias=False)
        # 双向融合权重（按状态维 ds）
        self.wf = nn.Parameter(torch.ones(ds))
        self.wb = nn.Parameter(torch.ones(ds))
        self.wc = nn.Parameter(torch.zeros(ds))
        # 空间分块传播：等价于 depthwise Conv1d(k=3,pad=1)，用移位加权实现，
        # 避开 Windows ROCm 的 miopenStatusUnknownError，且 launch 更少。
        self.spatial = SpatialBlockProp(d)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, f, n, d = z.shape
        if not self.on:
            zero = torch.zeros(b, self.ds, device=z.device, dtype=z.dtype)
            return torch.zeros_like(z), zero
        u = self.norm(z)
        ab = self.to_ab(u)
        a_raw, b_w = ab.chunk(2, dim=-1)
        a = torch.sigmoid(a_raw + self.to_a_bias)

        if self.bidir:
            fwd, rev = parallel_affine_scan_bidir(a, b_w, chunk=self.chunk, dim=1)
            if _FMA_ON:
                # wf*fwd + wb*rev + wc*(fwd*rev)：6 个 kernel -> 4 个
                R = torch.addcmul(self.wf * fwd, self.wb, rev)
                R = torch.addcmul(R, self.wc, fwd * rev)
            else:
                R = self.wf * fwd + self.wb * rev + self.wc * (fwd * rev)
        else:
            R = parallel_affine_scan(a, b_w, chunk=self.chunk, dim=1)
        out = self.to_c(R) + self.to_d(u)

        if self.spatial_on:
            x = out.reshape(b * f, n, d)
            out = out + self.spatial(x).reshape(b, f, n, d)
        summary = R.mean(dim=(1, 2))
        return sanitize(out), sanitize(summary)


class SCOB(nn.Module):
    """State-Conditioned Operator Block（三路联合投影，替代旁挂 FFN）。

    严格版（文档第13轮 §5 / 第14轮 §5.1 / 第16轮 §8）：
      Z = X W_x + S W_s + R W_r         （三路联合低秩投影）
      G = σ(Z W_g + C_g a_g(S,R))
      U = Z W_u + C_u a_u(S,R)
      Y = X + (G ⊙ U) W_o
    共享基底 C_g/C_u + 状态系数 a(S,R)，不物化动态权重。
    回滚 scob_joint=0：旁挂低秩 FFN + 门控（旧实现）。
    """

    def __init__(self, cfg: NextGenConfig):
        super().__init__()
        d, ds = cfg.hidden_dim, cfg.state_dim
        r = max(128, int(d * cfg.ffn_ratio) // 2)
        k = 32
        self.on = cfg.scob_on
        self.joint_on = cfg.scob_joint
        self.r, self.k = r, k
        # 回滚开关：PYRAGATE_NG_SCOB_JOINT_CAT=1 走旧的 cat 物化路径（仅对照）
        import os as _os
        self.joint_cat = str(_os.environ.get("PYRAGATE_NG_SCOB_JOINT_CAT", "0")).strip().lower() in {
            "1", "true", "yes", "on"}
        self.norm = RMSNorm(d)
        # 三路联合：X / S / R 分别投影到 d，再 concat 一次 GEMM 产出 2r（G,U）
        self.x_proj = nn.Linear(d, d, bias=False)
        self.s_proj = nn.Linear(ds, d, bias=False)
        self.r_proj = nn.Linear(ds, d, bias=False)
        self.joint = nn.Linear(3 * d, 2 * r, bias=False)
        self.out = nn.Linear(r, d, bias=False)
        # 共享基底 + 状态系数（S/R 摘要 -> 通道方向）
        self.Cg = nn.Parameter(torch.randn(r, k) * 0.02)
        self.Cu = nn.Parameter(torch.randn(r, k) * 0.02)
        self.ag = nn.Linear(2 * ds, k, bias=False)
        self.au = nn.Linear(2 * ds, k, bias=False)
        # 回滚：旁挂低秩 FFN
        self.down = nn.Linear(d, r, bias=False)
        self.up = nn.Linear(r, d, bias=False)
        self.sigma_gate = nn.Linear(1, r)
        self.state_gate = nn.Linear(2 * ds, r)
        # R13-21：状态决定动态权重的 U/V 低秩分解（复用 k 维系数，r×k 小参数）。
        self.uv_on = bool(getattr(cfg, "scob_uv_factor_on", True))
        self.sigma_mod_on = bool(getattr(cfg, "scob_sigma_mod_on", True))
        self.Vu = nn.Parameter(torch.randn(r, k) * 0.02)   # V 侧
        self.gamma_sigma = nn.Linear(1, k, bias=False)     # Γ_S(τ): σ -> k 维调制

    def forward(self, x, sigma, s_state, r_state):
        # x: [B,F,N,d]; s_state/r_state: [B,ds] 压缩状态
        b = x.shape[0]
        if not self.on:
            return torch.zeros_like(x)
        if not self.joint_on:
            h = self.down(self.norm(x))
            sg = self.sigma_gate(sigma_b(sigma, b, x.dtype)).view(b, 1, 1, -1)
            stg = self.state_gate(torch.cat([s_state, r_state], -1)).view(b, 1, 1, -1)
            h = h * torch.sigmoid(sg + stg)
            return sanitize(self.up(F.silu(h)))

        u = self.norm(x)
        # 三路联合投影：Z = XW_x + SW_s + RW_r（压缩状态广播，不物化完整 token）
        # 2026-12-12 优化：原实现 torch.cat([x_proj(u), s_b, r_b]) 会物化
        # [B,F,N,3d] 中间张量（满宽 b4a1 ≈ 669MB/层）。改为三路独立投影相加，
        # 严格等价（cat 后 @ W == 各路 @ W 切片之和），且 s/r 只在 [B,d] 上算、
        # 结果以 [B,1,1,2r] 广播，不物化大张量。复用 self.joint.weight 切片，
        # 不新增参数，state_dict 完全兼容。回滚：PYRAGATE_NG_SCOB_JOINT_CAT=1。
        if getattr(self, "joint_cat", False):
            s_b = self.s_proj(s_state).view(b, 1, 1, -1).expand_as(u)
            r_b = self.r_proj(r_state).view(b, 1, 1, -1).expand_as(u)
            z = self.joint(torch.cat([self.x_proj(u), s_b, r_b], dim=-1))
        else:
            xw = self.x_proj(u)                              # [B,F,N,d]
            Wx, Ws, Wr = self.joint.weight.chunk(3, dim=1)   # [2r,d] each
            z = F.linear(xw, Wx)
            z = z + F.linear(self.s_proj(s_state), Ws).view(b, 1, 1, -1)
            z = z + F.linear(self.r_proj(r_state), Wr).view(b, 1, 1, -1)
        g, uu = z.chunk(2, dim=-1)
        # 共享基底状态调制
        cat = torch.cat([s_state, r_state], dim=-1)
        ag = self.ag(cat)  # [B,k]
        au = self.au(cat)  # [B,k]
        # R13-37 Γ_S(τ)：噪声强度 σ 调制状态系数（默认路径，不再是回滚专属）。
        if self.sigma_mod_on:
            tau = sigma_b(sigma, b, cat.dtype).clamp(0.0, 1.0)
            gs = torch.sigmoid(self.gamma_sigma(tau))  # [B,k] 有界调制
            ag = ag * gs
            au = au * gs
        g = g + (ag @ self.Cg.t()).view(b, 1, 1, -1)
        # R13-21 U/V 低秩因子：W = U·diag(α)·Vᵀ，V 侧独立（非纯加法基底）。
        if self.uv_on:
            uu = uu + (au @ (self.Cu * self.Vu).t()).view(b, 1, 1, -1)
        else:
            uu = uu + (au @ self.Cu.t()).view(b, 1, 1, -1)
        y = torch.sigmoid(g) * uu
        return sanitize(self.out(y))


class HCSA(nn.Module):
    """Heterogeneous Closed-State Algebra：块边界双缓冲提交。

    每个块产出仿射摘要 (a_b, b_b)，块间严格组合：
      (a2,b2)∘(a1,b1) = (a2*a1, a2*b1+b2)
    双缓冲：本块用已提交摘要，块结束提交新摘要。
    """

    def __init__(self, cfg: NextGenConfig):
        super().__init__()
        d, ds = cfg.hidden_dim, cfg.state_dim
        self.on = cfg.hcsa_on
        self.double_buffer = cfg.hcsa_double_buffer
        self.ds = ds
        self.norm = RMSNorm(d)
        self.to_a = nn.Linear(2 * ds, 1)
        self.to_b = nn.Linear(2 * ds, ds, bias=False)
        self.read = nn.Linear(ds, d, bias=False)

    def forward(self, z, s_sum, r_sum, prev_a=None, prev_b=None):
        b = z.shape[0]
        if not self.on:
            return torch.zeros_like(z), prev_a, prev_b
        cat = torch.cat([s_sum, r_sum], dim=-1)
        a_b = torch.sigmoid(self.to_a(cat)) + 1e-4      # [B,1] 衰减
        b_b = self.to_b(cat)                            # [B,ds]
        if prev_a is not None and self.double_buffer:
            new_a = a_b * prev_a
            new_b = torch.addcmul(b_b, a_b, prev_b) if _FMA_ON else a_b * prev_b + b_b
        else:
            new_a, new_b = a_b, b_b
        msg = self.read(new_b).view(b, 1, 1, -1).expand_as(z)
        return sanitize(msg), new_a, new_b


class CrossStrandComm(nn.Module):
    """跨链压缩状态交换 + 交叉调制（文档第14轮 §6）。

    只交换 [B,ds]，绝不交换完整 [B,F,N,D]。
    """

    def __init__(self, cfg: NextGenConfig):
        super().__init__()
        d, ds = cfg.hidden_dim, cfg.state_dim
        self.on = cfg.cross_comm_on
        self.ds = ds
        self.s2r = nn.Linear(ds, ds, bias=False)
        self.r2s = nn.Linear(ds, ds, bias=False)

    def forward(self, s_sum, r_sum):
        b = s_sum.shape[0]
        if not self.on:
            z = torch.zeros(b, self.ds, device=s_sum.device, dtype=s_sum.dtype)
            return z, z
        s_out = s_sum + self.r2s(r_sum)
        r_out = r_sum + self.s2r(s_sum)
        return sanitize(s_out), sanitize(r_out)


class SpatialAttention(nn.Module):
    """保留但默认不使用（文档红线：不用 attention 作主要优化）。"""

    def __init__(self, cfg: NextGenConfig):
        super().__init__()
        d, h = cfg.hidden_dim, cfg.num_heads
        self.norm = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d, bias=False)
        self.num_heads = h
        self.window = getattr(cfg, "attn_window", 8)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, f, n, d = z.shape
        w = min(self.window, n)
        pad = (-n) % w
        x = self.norm(z)
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        n_pad = n + pad
        x = x.reshape(b * f, n_pad // w, w, d)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        hd = d // self.num_heads
        q = q.view(b * f, n_pad // w, w, self.num_heads, hd).permute(0, 1, 3, 2, 4)
        k = k.view(b * f, n_pad // w, w, self.num_heads, hd).permute(0, 1, 3, 2, 4)
        v = v.view(b * f, n_pad // w, w, self.num_heads, hd).permute(0, 1, 3, 2, 4)
        from torch.nn.attention import sdpa_kernel, SDPBackend
        # #41 DCT 域稀疏注意力（默认关，见 nextgen/improvements/attn_dct.py）。
        # 只在 **score** 上用 DCT 截断内积，V 聚合仍是全维 —— 因为截断 V 会
        # 直接损失输出信息，而截断 score 只是让注意力权重变粗。
        # 实测 keep=0.5 时 score 相对误差 52.7%，属于近似而非等价优化，
        # 所以默认 OFF，且 SpatialAttention 本身在生产里也不启用。
        try:
            from ..improvements import attn_dct as _ad
            _use_dct = _ad.enabled()
        except Exception:  # noqa: BLE001
            _use_dct = False
        if _use_dct:
            import math as _m
            sc = _ad.dct_trunc_scores(q, k, _ad.keep_ratio())
            sc = sc / _m.sqrt(hd)
            y = torch.matmul(torch.softmax(sc, dim=-1), v)
        else:
            with sdpa_kernel(SDPBackend.MATH):
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        y = y.permute(0, 1, 3, 2, 4).reshape(b * f, n_pad, d)[:, :n, :].reshape(b, f, n, d)
        return sanitize(self.proj(y))
