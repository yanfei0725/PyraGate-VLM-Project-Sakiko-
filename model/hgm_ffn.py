"""HGM-FFN：结构映射替换热启动（2026-12-02，HOM-3 Engine A）。

为什么不是"新建一个低秩 FFN 再把旧权重取前 r 行"：
  HGConvGLU 的四投影 hourglass（D->Cb->2Cw->Cw->Cb->D）里，非线性是
  ``silu(g)*v``；HGM 的递归 sigmoid 门控不是同一个函数。任何"搬前 r 行"的
  映射都只是近似，loss 必然跳变。用户要求的是**替换热启动**，那就必须做到
  可证明的等价，而不是"看起来接上了"。

做法：**动态基类 + 零初始化增量分支**
  * ``build_hgm_fused()`` 在**构造时**读取 ``hg_convglu.HGConvGLU`` 当前指向的
    类作为基类，动态生成子类 ``HGMFused``。
    这一点是必须的：``unified_wiring.install_train_hot()`` 会把
    ``hg_convglu.HGConvGLU`` 这个**符号**替换成 ``HGConvGLUWithCausalCond``
    （causal 条件 FFN）。如果在 import 时就把基类绑死，R 链 FFN 会逃过那次
    替换，直接丢掉 12 个 causal-cond 分支（实测 -60,224,256 参数）——
    这不是"少几个参数"，是**功能性丢失**。
  * 子类沿用基类全部字段名与形状（``w_d/w_e/w_c/w_o/gate_spatial/
    gate_temporal/causal_cond/...``）-> 旧 ckpt 权重逐键原样落位，
    不需要映射表，热启动是**严格等价**。
  * 新增分支 ``mix.*``：RMSNorm -> 低秩 3r(a,b,c) -> a 上做残差式 3x3 DWConv
    -> ``b*sigmoid(a)`` / ``c*sigmoid(b)``（gnConv 两级递归门控）
    -> GRN 通道校准 -> **零初始化**输出投影。
    ``mix.out.weight = 0`` -> ``y = base(x) + 0``，step0 前向**逐 bit 不变**。

  分支作用在 FFN 的**输入 x** 上（而不是内部瓶颈 u）：
    R 链 Cb == D == 2304，两者宽度相同，参数量一致；但作用在 x 上不需要
    重算 ``w_d``（5.3M MACs/token，×12 层约 342 GFLOPs/forward），
    也不会因为基类被 causal-cond 包装而拿不到瓶颈值。

分层唤醒（不是死锁）：
  step0: h = a+b+c != 0（a 来自 mix.inp 随机初值），delta = mix.out(h) = 0
         -> 只有 mix.out 拿到梯度（grad ∝ h）
  step1: mix.out 非零 -> mix.inp / mix.dw / mix.grn / mix.norm 陆续苏醒
  已由 verify 脚本的梯度探针守护。

诚实边界：
  * 没有把 ``w_c -> w_o`` 折叠成单矩阵（会改形状、破坏键名继承）。
  * 没有删 ``gate_spatial``（已训，删了就丢能力）。
  * 所以第一版是"等价替换 + 增量增强"，**不是**净 FLOPs 下降。
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

try:  # 作为包内模块导入
    from .hom3 import GRNND
except Exception:  # 作为顶层模块导入
    from hom3 import GRNND


def _recursive_gate2(a: torch.Tensor, b: torch.Tensor,
                     c: torch.Tensor):
    """两级递归门控（严格等价：b=b*sigmoid(a); c=c*sigmoid(b)）。

    集中一处，便于后续单点替换为预计算/融合实现；不改变默认语义，
    更高阶的 gnConv 仍只在 opt-in 分支使用。
    """
    b = b * torch.sigmoid(a)
    c = c * torch.sigmoid(b)
    return b, c


class HGMMixer(nn.Module):
    """零初始化高阶门控混合分支（独立残差出口）。

    输入 ``[B,N,C]``（或 ``[B,T,H,W,C]``），输出同形状的增量。
    ``out`` 零初始化 -> 起步返回严格 0。
    """

    def __init__(self, dim: int, rank_ratio: float = 0.0625,
                 spatial: bool = True, eps: float = 1e-6):
        super().__init__()
        dim = int(dim)
        self.dim = dim
        self.rank = max(16, int(round(dim * float(rank_ratio))))
        self.spatial = bool(spatial)
        r = self.rank

        self.norm = nn.RMSNorm(dim, eps=float(eps))
        self.inp = nn.Linear(dim, 3 * r, bias=False)
        if self.spatial:
            self.dw = nn.Conv2d(r, r, kernel_size=3, padding=1,
                                groups=r, bias=True)
            nn.init.zeros_(self.dw.weight)   # 残差式 -> 起步严格恒等
            nn.init.zeros_(self.dw.bias)
        else:
            self.dw = None
        # 预计算：DWConv 的 reshape/permute 计划按 (B,T,H,W,r) 缓存。
        self._grid_plan_cache = {}
        self.grn = GRNND(r, eps=eps)
        self.out = nn.Linear(r, dim, bias=False)
        nn.init.zeros_(self.out.weight)      # 关键：增量起步严格为 0

    def extra_repr(self) -> str:
        return f"dim={self.dim} rank={self.rank} spatial={self.spatial}"

    def forward(self, x: torch.Tensor,
                grid: Optional[Tuple[int, int, int]] = None) -> torch.Tensor:
        if x.dim() == 5:
            B, T, H, W, C = x.shape
            n = T * H * W
            xin = x.reshape(B, n, C)
            g = (T, H, W)
        elif x.dim() == 3:
            B, n, C = x.shape
            g = tuple(int(v) for v in grid) if grid is not None else None
            xin = x
        else:
            raise ValueError("HGMMixer 输入须为 [B,N,C] 或 [B,T,H,W,C]")

        r = self.rank
        a, b, c = self.inp(self.norm(xin)).chunk(3, dim=-1)
        if self.dw is not None and g is not None and g[0] * g[1] * g[2] == n:
            T, H, W = int(g[0]), int(g[1]), int(g[2])
            key = (B, T, H, W, r)
            plan = self._grid_plan_cache.get(key)
            if plan is None:
                plan = ((B, T, H, W, r), (0, 1, 4, 2, 3), (B * T, r, H, W),
                        (B, T, r, H, W), (0, 1, 3, 4, 2), (B, n, r))
                self._grid_plan_cache[key] = plan
            ar = a.view(*plan[0]).permute(*plan[1]).reshape(*plan[2])
            ar = ar + self.dw(ar)
            a = ar.view(*plan[3]).permute(*plan[4]).reshape(*plan[5])
        b, c = _recursive_gate2(a, b, c)
        h = self.grn(a + b + c)                    # gnConv 两级递归门控
        out = self.out(h)                          # 零初始化 -> 0

        if x.dim() == 5:
            out = out.reshape(B, T, H, W, C)
        return out


class _HGMFFNMixin:
    """给任意 HGConvGLU（含被替换后的子类）叠加零初始化混合分支。

    ``__init__`` 只多吃 ``mix_rank_ratio`` / ``mix_spatial`` 两个 kw，
    其余参数原样透传给基类 -> 基类字段名/形状完全不变。
    """

    def __init__(self, *args, mix_rank_ratio: float = 0.0625,
                 mix_spatial: bool = True, mix_enabled: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.mix = (HGMMixer(self.dim, rank_ratio=mix_rank_ratio,
                             spatial=mix_spatial) if mix_enabled else None)

    def forward(self, x, t_cond=None, grid=None, **kwargs):
        y = super().forward(x, t_cond=t_cond, grid=grid, **kwargs)
        if self.mix is None:
            return y
        return y + self.mix(x, grid)


_BUILD_CACHE = {}


def resolve_ffn_base():
    """取当前 ``hg_convglu.HGConvGLU`` 指向的类（可能已被 wired 替换）。"""
    import hg_convglu
    return getattr(hg_convglu, "HGConvGLU", None)


def get_hgm_fused_cls(base_cls=None):
    """动态生成 ``HGMFused`` 子类（按基类缓存，避免重复建类）。"""
    if base_cls is None:
        base_cls = resolve_ffn_base()
    if base_cls is None:
        return None
    cls = _BUILD_CACHE.get(base_cls)
    if cls is None:
        cls = type("HGMFused", (_HGMFFNMixin, base_cls),
                   {"__module__": __name__,
                    "__doc__": "HGConvGLU + 零初始化高阶门控混合（动态基类）。"})
        _BUILD_CACHE[base_cls] = cls
    return cls


def build_hgm_fused(dim: int, **kwargs):
    """按当前基类构造 HGMFused；基类不可用时返回 None。"""
    cls = get_hgm_fused_cls()
    if cls is None:
        return None
    return cls(int(dim), **kwargs)


def hgm_fused_param_count(dim: int, rank_ratio: float = 0.0625,
                          spatial: bool = True) -> int:
    """仅统计新增的 ``mix.*`` 参数（基类部分不计）。"""
    r = max(16, int(round(int(dim) * float(rank_ratio))))
    n = dim                    # norm
    n += dim * 3 * r           # inp
    if spatial:
        n += r * 9 + r         # dw
    n += 2 * r                 # grn
    n += r * dim               # out
    return n
