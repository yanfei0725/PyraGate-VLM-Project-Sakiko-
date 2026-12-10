"""SCALE optimizer — arXiv:2506.16659 (ICML 2026)
Stochastic Column-normAlized Last-layer momEntum.

论文核心（Algorithm 1 + Eq.6）：
  非最后层:  m = g ;  θ -= η · C(m)
  最后层:    m = β·m + (1-β)·g ;  θ -= η · C(m)
  列归一化 C(G)[:,j] = G[:,j] / ||G[:,j]||₂   （沿 output 维按列归一化）

向量参数（1D，LayerNorm/gate 等）论文用 Adam —— 本实现沿用
（mem 开销可忽略，且不破坏既有 gate 训练动态）。

显存：矩阵参数无 state（最后层只 1 份 momentum）+ 向量参数 Adam state，
相比 AdamW 的 2×state 与 Adafactor 的 factored state 都小。

回滚：训练侧 PYRAGATE_USE_SCALE=0 走原 Adafactor。
"""
import torch
from torch.optim import Optimizer

_EPS = 1e-12   # 论文无 eps；这里只为防止零列除零，取极小值（对正常梯度无影响）


class SCALE(Optimizer):
    def __init__(self, params, lr=1e-3, beta=0.9,
                 last_layer_params=None, vector_params_lr=None):
        """params: 全部待训练参数（或 param_groups）。
        last_layer_params: 需要一阶动量的参数集合（输出投影层）。
        vector_params_lr: 向量参数用的 Adam lr；None 时与 lr 相同。
        """
        if lr <= 0:
            raise ValueError(f"lr must > 0, got {lr}")
        if not (0.0 <= beta < 1.0):
            raise ValueError(f"beta must in [0,1), got {beta}")
        defaults = dict(lr=float(lr), beta=float(beta), weight_decay=0.0)
        super().__init__(params, defaults)
        self._last_ids = set()
        if last_layer_params is not None:
            for p in last_layer_params:
                self._last_ids.add(id(p))
        self._vec_lr = float(vector_params_lr) if vector_params_lr else float(lr)

    @staticmethod
    def _col_norm(g: torch.Tensor) -> torch.Tensor:
        """按 output 维（dim=1 for 2D matrix, 最后一维 for >2D）列归一化。

        对 2D [d_in, d_out]：每个输出列 j 归一化。
        对 >2D（如 [C,T,H,W]）：展平为 [prod(in_dims), out_dim]，按最后一维归一化，
        再 reshape 回去 —— 保证与论文 column = output dim 的定义一致。
        """
        if g.dim() == 2:
            norm = g.norm(dim=0, keepdim=True)   # 每个输出列的 L2
            return g / norm.clamp_min(_EPS)
        if g.dim() > 2:
            flat = g.reshape(-1, g.shape[-1])
            norm = flat.norm(dim=0, keepdim=True)
            return (flat / norm.clamp_min(_EPS)).reshape_as(g)
        return g / g.norm().clamp_min(_EPS)      # 1D 兜底（实际走 Adam）

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, beta = group['lr'], group['beta']
            wd = float(group.get('weight_decay', 0.0))
            for p in group['params']:
                if p.grad is None:
                    continue
                if wd:
                    p.mul_(1 - lr * wd)   # 与 AdamW 一致的 decoupled wd
                g = p.grad
                if p.dim() <= 1:
                    # 向量参数：论文用 Adam（β1=0.9, β2=0.999）
                    st = self.state[p]
                    # 兼容从 Adafactor ckpt 恢复的旧 state（没有 exp_avg）：
                    # 检测到就重建 Adam state，避免 KeyError。
                    if ('exp_avg' not in st) or ('exp_avg_sq' not in st):
                        st.clear()
                        st['step'] = 0
                        st['exp_avg'] = torch.zeros_like(p)
                        st['exp_avg_sq'] = torch.zeros_like(p)
                    st['step'] += 1
                    m, v = st['exp_avg'], st['exp_avg_sq']
                    m.mul_(0.9).add_(g, alpha=0.1)
                    v.mul_(0.999).addcmul_(g, g, value=0.001)
                    bc1 = 1 - 0.9 ** st['step']
                    bc2 = 1 - 0.999 ** st['step']
                    denom = (v / bc2).sqrt().add_(1e-8)
                    p.addcdiv_(m, denom, value=-self._vec_lr)
                    continue

                # 矩阵参数：列归一化 SCALE
                if id(p) in self._last_ids:
                    st = self.state[p]
                    if 'momentum' not in st:
                        st['momentum'] = torch.zeros_like(p)
                    m = st['momentum']
                    m.mul_(beta).add_(g, alpha=1 - beta)
                    update = self._col_norm(m)
                else:
                    update = self._col_norm(g)
                p.add_(update, alpha=-lr)
        return loss
