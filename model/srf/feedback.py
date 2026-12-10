"""SRF：Semantic Representation Feedback（语义表征反馈）。

为什么要它
----------
文档《思考了 51s》的核心判断：HELIOS-X 不缺输出头，缺的是"中间层已经形成的
语义摘要如何持续参与后续计算"。现有 165.53M 的输出端模块（FullGatedTokenHead /
SemanticBoundaryDualHead / LatentRefine）全都在**最终预测**上做加法，
而高 σ 阶段需要的是"后续 block 能不能读到前面已经建立的场景表征"。

SRF 不改最终预测，只把中间表征回注到**已有条件通道**：

    r_k     = W_k · Pool(h_k)                       # 紧凑语义摘要
    c_{k+1} = c_k + α_k(σ) · r_k                    # 反馈进条件

分组（对应文档 §二的分组表征反馈；本仓没有 Temporal SSM / 对象 Attention，
落到真实可执行的四个落点）：

===========  ==============================  =====================
组           池化方式                        注入落点
===========  ==============================  =====================
scene        S 链全 token 均值               cond（两链共享）
object       S 链 3×3 局部均值后空间 max      structure strand 残差
relation     S/R 全局摘要在 rank 空间之差      cond（语义不对齐信号）
texture      R 链减局部均值后的高频分量        rendering strand 残差
temporal     S 链逐帧均值沿 T 的一阶差分       cond（时间分量）
===========  ==============================  =====================

零初始化与死锁
--------------
文档"问题 3"指出 ``y = x + tanh(g)·f(x)`` 在 g=0 时分支内部参数拿不到主任务
梯度，要等门先打开。本实现刻意避开双因子串联：

- 末层输出投影 ``up`` 零初始化 → **step0 严格恒等**（这是必须的）；
- α(σ) 取**非零**初值 0.1（``exp(log 0.2)·sigmoid(0)``）→ 不构成第二个零点。

于是 step0 输出逐值不变，而 ``up.weight`` 在**第一步**就能从主 loss 拿到梯度
（∂L/∂W_up = α·δ·zᵀ ≠ 0），上游 down 分支在第二步接上，不存在"门先学会打开"
的延迟。探针 ``verify_srf_msp.py::V3`` 专门验证这一点。
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GROUPS = ("scene", "object", "relation", "texture", "temporal")


class _LowRank(nn.Module):
    """rank 瓶颈投影；``up`` 零初始化，保证 ``forward`` 起步恒为 0。"""

    def __init__(self, in_dim: int, rank: int, out_dim: int,
                 zero_up: bool = True, norm: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim) if norm else nn.Identity()
        self.down = nn.Linear(in_dim, rank, bias=False)
        self.up = nn.Linear(rank, out_dim, bias=False)
        if zero_up:
            nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.silu(self.down(self.norm(x))))


class _SigmaAlpha(nn.Module):
    """σ 条件化的分组反馈强度 α(σ) ∈ (0, alpha_max)。

    ``alpha_max`` 用 exp 参数化保证为正；末层零初始化使 sigmoid(·)=0.5，
    即初始 α = 0.5·0.2 = 0.1 —— 非零，但乘上零初始化的注入投影后仍严格恒等。
    """

    def __init__(self, groups: int, alpha_max: float = 0.2, hidden: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, groups))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.log_alpha_max = nn.Parameter(torch.tensor(float(alpha_max)).log())

    def forward(self, sigma: Optional[torch.Tensor], batch: int,
                device, dtype) -> torch.Tensor:
        # dtype 跟随模块 mlp 权重（bf16 主干下为 bf16）；此前硬编码 fp32 会让
        # sigma 输入与 Linear(bf16) 冲突（mat1 Float / mat2 BFloat16）。
        # 调用方传入的 dtype 即主干 dtype，与权重一致。
        if sigma is None:
            s = torch.full((batch, 1), 0.5, device=device, dtype=dtype)
        else:
            s = sigma.reshape(-1, 1).to(device=device, dtype=dtype)
            if s.shape[0] == 1 and batch > 1:
                s = s.expand(batch, 1)
        a_max = self.log_alpha_max.exp().clamp(0.0, 1.0).to(dtype)
        return a_max * torch.sigmoid(self.mlp(s))          # [B, groups]


def _chw(tok: torch.Tensor, grid: Tuple[int, int, int]):
    """[B, T*H*W, C] -> [B*T, C, H, W]。"""
    B = tok.shape[0]
    T, H, W = int(grid[0]), int(grid[1]), int(grid[2])
    if T * H * W != tok.shape[1]:
        raise ValueError(f"token 数 {tok.shape[1]} 与 grid {grid} 不符")
    x = tok.reshape(B, T, H, W, tok.shape[-1])
    x = x.permute(0, 1, 4, 2, 3).reshape(B * T, tok.shape[-1], H, W)
    return x, B, T, H, W


class SemanticRepresentationFeedback(nn.Module):
    """双链中间表征 → 分组语义摘要 → 回注条件 / 双链残差。

    参数规模（默认 rank=64, dim=3072, S=1536, R=2304）:
      scene/object/texture/temporal 各 dim·rank + rank·out
      relation 额外一个跨链 down（R 侧）
      合计约 0.9M，不到 causal 支路 219M 的 0.5%。
    """

    def __init__(self, dim: int, s_dim: int, r_dim: int,
                 rank: int = 64, alpha_max: float = 0.2):
        super().__init__()
        self.dim, self.s_dim, self.r_dim = int(dim), int(s_dim), int(r_dim)
        self.rank = int(rank)

        # --- 摘要 -> cond（scene / relation / temporal 三路）---
        self.p_scene = _LowRank(s_dim, rank, dim)
        self.p_relation = _LowRank(rank, rank, dim, norm=False)
        self.p_temporal = _LowRank(s_dim, rank, dim)

        # --- 摘要 -> 双链残差（object -> S，texture -> R）---
        self.p_object = _LowRank(s_dim, rank, s_dim)
        self.p_texture = _LowRank(r_dim, rank, r_dim)

        # --- 跨链不一致：S/R 全局摘要各自投到 rank 再相减 ---
        self.rel_down_s = nn.Linear(s_dim, rank, bias=False)
        self.rel_down_r = nn.Linear(r_dim, rank, bias=False)

        self.alpha = _SigmaAlpha(len(GROUPS), alpha_max=alpha_max)
        self._last_stats: Dict[str, float] = {}

    def forward(self, s_tok: torch.Tensor, r_tok: torch.Tensor,
                grid_s: Tuple[int, int, int], grid_r: Tuple[int, int, int],
                sigma: Optional[torch.Tensor] = None,
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float]]:
        """返回 (Δs [B,1,S], Δr [B,1,R], Δcond [B,1,dim], stats)。"""
        B = s_tok.shape[0]
        dev, dt = s_tok.device, s_tok.dtype

        s4 = s_tok.reshape(B, int(grid_s[0]), int(grid_s[1]), int(grid_s[2]), -1)
        scene = s4.mean(dim=(1, 2, 3))                                  # [B,S]
        # object：先 3×3 局部平均压掉纹理，再在空间维取 max —— 近似"最显著区域"
        s_chw, Bs, Ts, Hs, Ws = _chw(s_tok, grid_s)
        loc = F.avg_pool2d(s_chw, kernel_size=3, stride=1, padding=1)
        obj = loc.amax(dim=(2, 3)).reshape(B, Ts, -1).mean(dim=1)        # [B,S]
        # temporal：逐帧通道均值沿 T 的一阶差分（T=1 时为零）
        fmean = s4.mean(dim=(2, 3))                                      # [B,T,S]
        if fmean.shape[1] > 1:
            temporal = (fmean[:, 1:] - fmean[:, :-1]).mean(dim=1)
        else:
            temporal = torch.zeros_like(fmean[:, 0])
        # texture：R 链减局部均值后的高频分量（有符号均值）
        r_chw, Br, Tr, Hr, Wr = _chw(r_tok, grid_r)
        r_low = F.avg_pool2d(r_chw, kernel_size=3, stride=1, padding=1)
        tex = (r_chw - r_low).mean(dim=(2, 3)).reshape(B, Tr, -1).mean(dim=1)
        # relation：S/R 全局摘要的 rank 空间差 —— "两链对场景的理解是否一致"
        r_glob = r_tok.mean(dim=1)
        rel = self.rel_down_s(scene) - self.rel_down_r(r_glob)           # [B,rank]

        # dtype 直接用主干 dt（bf16 主干下 alpha.mlp 权重也是 bf16），
        # 不再 fp32 计算后再 cast —— 避免 Linear 混合 dtype 崩溃。
        a = self.alpha(sigma, B, dev, dt)                                 # [B,5]
        a_scene, a_obj, a_rel, a_tex, a_temp = (a[:, i:i + 1] for i in range(5))

        d_cond = (a_scene * self.p_scene(scene)
                  + a_rel * self.p_relation(rel)
                  + a_temp * self.p_temporal(temporal)).unsqueeze(1)     # [B,1,dim]
        d_s = (a_obj * self.p_object(obj)).unsqueeze(1)                  # [B,1,S]
        d_r = (a_tex * self.p_texture(tex)).unsqueeze(1)                 # [B,1,R]

        with torch.no_grad():
            # 诊断遥测留 GPU 标量：原先每 forward 6 次 GPU→CPU 同步。
            self._last_stats = {
                "alpha_scene": a_scene.float().mean(),
                "alpha_object": a_obj.float().mean(),
                "alpha_texture": a_tex.float().mean(),
                "d_cond_norm": d_cond.float().norm(),
                "d_s_norm": d_s.float().norm(),
                "d_r_norm": d_r.float().norm(),
            }
        return d_s, d_r, d_cond, self._last_stats
