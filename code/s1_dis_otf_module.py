"""S1 + DIS / OTF 函数表达自由度模块 (对齐用户四臂矩阵 A/B/C/D + 统一参数预算)。

A: S1 原始 (InnovativeSXPL stage="S1", 完整四部分与 K=4 状态循环, 不动任何参数)
B: S1 + DIS (导数感知响应子空间: h_out = h_0 + P_s a_s + P_f a_f)
     P_s/P_f 由教师局部雅可比 J_T(x)=W2 diag(g1(z)) W1 在对应域输入扰动下的输出响应矩阵
     SVD 正交基初始化 (不是权值 PCA, 不压缩 W1/W2, 主路径 S1 原样保留)。
C: S1 + OTF (Legendre 正交多项式基 + Tensor Train 链的域内高阶交互, 分别作用于 dS_bar 与 dF_bar,
     一阶 SXPL 行为由旁路原样保留, 不做 S2 那种跨域逐元素硬乘)
D: S1 + DIS + OTF

统一参数预算:
  四臂实例总参数严格相等 = 12,635,400 (S1 原始参数量)。
  B/C/D 新增的活跃模块参数 P_new 通过精确移除 S1 前向永不调用的死参数 (经 autograd 实证 + 前向逐位相等验证)
  来抵消, 移除数精确等于 P_new, 无装饰性参数。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from innovative_sxpl import InnovativeSXPL

S1_TOTAL_PARAMS = 12_635_400


class DomainDIS(nn.Module):
    """P: [D, r] 响应子空间基 (nn.Linear(r,D)), A: [r, ds] 坐标生成器。"""

    def __init__(self, ds, D, r):
        super().__init__()
        self.r = r
        self.P = nn.Linear(r, D, bias=True)
        self.A = nn.Linear(ds, r, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.A.weight, std=0.02 / math.sqrt(ds))
            nn.init.zeros_(self.A.bias)
            nn.init.zeros_(self.P.bias)

    def set_basis(self, Q):
        # Q: [D, r] 正交列基
        assert Q.shape == self.P.weight.shape
        with torch.no_grad():
            self.P.weight.copy_(Q)
            nn.init.zeros_(self.P.bias)

    def forward(self, a_in):
        return self.P(self.A(a_in))


class DomainOTF(nn.Module):
    """Legendre 正交基 + Tensor Train 链表达域内高阶多变量交互。

    x: [B, N, ds] -> u = tanh(wf(x)) [B,N,G] -> Legendre L_0..L_{q-1} -> Phi [B,N,G,q]
    -> TT 链 (core0 [q,r] + (G-1) 个 [r,q,r]) 得 psi [B,N,r] -> ro 读出 ds 维。
    beta 为可学习缩放 (初值 0.1), 旁路保留原 SXPL 一阶行为。
    """

    def __init__(self, ds, G=16, q=4, r_tt=128):
        super().__init__()
        self.ds, self.G, self.q, self.r_tt = ds, G, q, r_tt
        self.wf = nn.Linear(ds, G, bias=True)
        self.bscale = nn.Parameter(torch.ones(G * q))
        self.core0 = nn.Parameter(torch.empty(q, r_tt))
        self.cores = nn.ParameterList([
            nn.Parameter(torch.empty(r_tt, q, r_tt)) for _ in range(G - 1)
        ])
        self.ro = nn.Linear(r_tt, ds, bias=True)
        self.beta = nn.Parameter(torch.tensor(0.1))
        self.last_psi = None
        with torch.no_grad():
            # 小方差初始化使初始高阶交互温和; ro 用正交/小方差初始化保证输出尺度非零
            nn.init.normal_(self.wf.weight, std=0.5 / math.sqrt(ds))
            nn.init.uniform_(self.wf.bias, -0.5, 0.5)
            nn.init.normal_(self.core0, std=1.0 / math.sqrt(q))
            for c in self.cores:
                nn.init.normal_(c, std=1.0 / math.sqrt(r_tt * q))
            nn.init.normal_(self.ro.weight, std=0.02 / math.sqrt(r_tt))
            nn.init.zeros_(self.ro.bias)

    def forward(self, x, store_psi=False):
        u = torch.tanh(self.wf(x))                       # [B,N,G]
        Ls = [torch.ones_like(u)]
        if self.q > 1:
            Ls.append(u)
        for k in range(1, self.q - 1):
            Ls.append(((2 * k + 1) * u * Ls[-1] - k * Ls[-2]) / (k + 1))
        Phi = torch.stack(Ls, dim=-1) * self.bscale.view(1, 1, self.G, self.q)  # [B,N,G,q]
        psi = torch.einsum("bnq,qr->bnr", Phi[:, :, 0], self.core0)
        for g in range(1, self.G):
            tmp = torch.einsum("bnr,rqc->bnqc", psi, self.cores[g - 1])
            psi = torch.einsum("bnqc,bnq->bnc", tmp, Phi[:, :, g])
        self.last_psi = psi.detach()
        return self.beta * self.ro(psi)


def _named_dead_params(model, sample_input):
    """实证检测前向死参数 (梯度 None 或恒 0)。"""
    model.zero_grad(set_to_none=True)
    y = model._s1_base_forward(sample_input)
    params = list(model.parameters())
    grads = torch.autograd.grad(y.square().sum(), params, allow_unused=True)
    dead = []
    for (name, p), g in zip(model.named_parameters(), grads):
        if g is None or g.abs().max().item() == 0.0:
            dead.append((name, p))
    model.zero_grad(set_to_none=True)
    return dead


def _remove_n_params_from_dead(model, dead_list, n_remove):
    """从实证死参数列表中精确移除 n_remove 个标量参数, 返回实际移除清单。"""
    removed, budget = [], int(n_remove)
    for name, p in sorted(dead_list, key=lambda kv: -kv[1].numel()):
        if budget <= 0:
            break
        # 找 owning module 与属性名
        mod = model
        parts = name.split(".")
        for part in parts[:-1]:
            mod = getattr(mod, part)
        attr = parts[-1]
        k = min(int(p.numel()), budget)
        if k == p.numel():
            mod._parameters.pop(attr)
        else:

            keep = p.numel() - k
            with torch.no_grad():
                flat = p.detach().reshape(-1)[:keep].clone()
            mod._parameters[attr] = nn.Parameter(flat, requires_grad=True)
        budget -= k
        removed.append((name, k))
    assert budget == 0, f"死参数池不足以移除 {n_remove} (差 {budget})"
    return removed


class S1DIS_OTF(InnovativeSXPL):
    """继承 InnovativeSXPL(stage='S1') 的完整 S1 主干, 按 arm 挂 DIS/OTF 并精确平衡死参数。"""

    def __init__(self, ds, K, rat, arm="A", spec=None, grid=(9, 15, 22)):
        super().__init__(ds, K, rat, stage="S1", rank=64, grid=grid)
        self.arm = arm
        self.spec = spec or {}
        self.dis_s = self.dis_f = self.otf_s = self.otf_f = None
        if arm in ("B", "D"):
            self.dis_s = DomainDIS(ds, 3072, self.spec["rs"])
            self.dis_f = DomainDIS(ds, 3072, self.spec["rf"])
        if arm in ("C", "D"):
            gs, qs, rs = self.spec["otf_s"]
            gf, qf, rf = self.spec["otf_f"]
            self.otf_s = DomainOTF(ds, gs, qs, rs)
            self.otf_f = DomainOTF(ds, gf, qf, rf)
        self.p_new = sum(p.numel() for name, p in self.named_parameters() if self._is_new_param(name))
        self.removed_dead = []
        self._p_s_init = self._p_f_init = None

    @staticmethod
    def _is_new_param(name):
        return name.startswith(("dis_s.", "dis_f.", "otf_s.", "otf_f."))

    def _s1_core_state(self, x):
        """逐行对齐 InnovativeSXPL.forward (stage='S1'), 额外返回 dS/dF 的 K 步均值。"""
        flat = (x.ndim == 2)
        c = self.core
        if flat:
            z = c.Ein(x).unsqueeze(0)
        else:
            b, n, d = x.shape
            z = c.Ein(x.reshape(-1, d)).unsqueeze(0)
        full_grid = (not flat) and (c.grid[0] * c.grid[1] * c.grid[2] == x.shape[1])
        g = c.grid if full_grid else None
        S = z
        dS_acc, dF_acc = 0.0, 0.0
        for k in range(self.K):
            dS, dF, G, Zsp, Zfn = self._one_round(S, z, grid=g, step=k)
            inc = c.update.scale * c.step_gate[k] * (dS + dF + G)
            S = S + inc
            dS_acc = dS_acc + dS
            dF_acc = dF_acc + dF
        y = c.Eout(S).squeeze(0)
        if not flat:
            y = y.reshape(x.shape[0], x.shape[1], D_DIM)
        return S, dS_acc / self.K, dF_acc / self.K, y

    def _s1_base_forward(self, x):
        S, dS_bar, dF_bar, y = self._s1_core_state(x)
        return y

    def forward(self, x):
        S, dS_bar, dF_bar, h0 = self._s1_core_state(x)
        if self.dis_s is not None:
            # DIS: 导数感知子空间坐标修正 h_out = h_0 + P_s a_s + P_f a_f
            a_s = self.dis_s.A(dS_bar.reshape(-1, dS_bar.shape[-1]))
            a_f = self.dis_f.A(dF_bar.reshape(-1, dF_bar.shape[-1]))
            corr = self.dis_s.P(a_s) + self.dis_f.P(a_f)
            h0 = h0 + corr.reshape_as(h0)
        if self.otf_s is not None:
            # OTF: 域内高阶交互分别作用 dS_bar / dF_bar, 经原 Eout 投回输出 (保留一阶旁路)
            cs = self.otf_s(dS_bar)
            cf = self.otf_f(dF_bar)
            h0 = h0 + self.core.Eout(cs + cf).reshape_as(h0)
        return h0

    def remove_dead_for_budget(self, probe_x, target_total=S1_TOTAL_PARAMS):
        """精确移除自身 P_new 等量死参数, 使总参数 == target_total, 并逐位核验前向不变。"""
        assert target_total + self.p_new <= 2 * target_total
        with torch.no_grad():
            y_before = self._s1_base_forward(probe_x).clone()
        need_remove = self.p_new
        dead = _named_dead_params(self, probe_x)
        # 排除新模块参数 (它们本就有梯度, 不会进 dead)
        dead = [(n, p) for n, p in dead if not self._is_new_param(n)]
        self.removed_dead = _remove_n_params_from_dead(self, dead, need_remove)
        with torch.no_grad():
            y_after = self._s1_base_forward(probe_x)
        max_diff = (y_before - y_after).abs().max().item()
        total = sum(p.numel() for p in self.parameters())
        assert total == target_total, f"参数预算不符: {total} != {target_total}"
        assert max_diff == 0.0, f"移除死参数改变前向: max_diff={max_diff}"
        return {"p_new": self.p_new, "removed_dead": need_remove, "total": total, "max_diff": max_diff}

    def new_param_total(self):
        return sum(p.numel() for n, p in self.named_parameters() if self._is_new_param(n))


D_DIM = 3072


def compute_response_bases(x_tokens, W1, b1, W2, b2, qs, qf, grid=(9, 15, 22), n_probe=1024, seed=123):
    """用教师局部雅可比 J_T(x) 对两域扰动的响应矩阵构造正交子空间基 (返回 Qs, Qf, info)。

    功能域扰动: 逐 token 独立随机方向 (点态函数响应)。
    空间域扰动: 在 3D (T,H,W) 网格上做局部邻域平滑的扰动 (空间耦合响应)。
    两域扰动分别经 J_T(x) = W2 diag(g1(W1 x+b1)) W1 作用得到响应矩阵 R_fn / R_sp,
    对其协方差做特征分解取前 qs/qf 个特征向量作为 P_s / P_f 初始列基 (局部行为响应坐标)。
    只用训练侧 ID token (由调用方传入), 不碰 OOD。
    """
    from ragx2_l14 import gelu_tanh_derivs
    dev = x_tokens.device
    ds_dim = 3072
    torch.manual_seed(seed)
    T, H, Wd = grid
    nt = x_tokens.shape[0]
    n_ch = max(n_probe, 1024)
    noise3 = torch.randn(n_ch, T, H, Wd, device=dev)
    pad3 = F.pad(noise3.unsqueeze(1), (1, 1, 1, 1, 1, 1), mode="replicate")
    sm3 = F.avg_pool3d(pad3, kernel_size=3, stride=1).squeeze(1).reshape(n_ch, -1)  # [n_ch, T*H*Wd]
    idx_tok = torch.arange(nt, device=dev) % sm3.shape[1]
    ch_proj = torch.randn(n_ch, ds_dim, device=dev) / math.sqrt(ds_dim)
    V_sp = sm3.T[idx_tok] @ ch_proj                                # [nt, D]
    V_fn = torch.randn(nt, ds_dim, device=dev) / math.sqrt(ds_dim) # 点态独立扰动
    n_pts = min(64, nt)
    pts = torch.linspace(0, nt - 1, n_pts, device=dev).long()
    C_sp = torch.zeros(ds_dim, ds_dim, device=dev, dtype=torch.float64)
    C_fn = torch.zeros(ds_dim, ds_dim, device=dev, dtype=torch.float64)
    with torch.no_grad():
        for pi in pts:
            xp = x_tokens[pi:pi + 1].float()
            zz = (xp @ W1.T + b1)
            g1, _ = gelu_tanh_derivs(zz)
            d_sp = ((g1 * (V_sp @ W1.T)) @ W2.T)
            d_fn = ((g1 * (V_fn @ W1.T)) @ W2.T)
            C_sp += (d_sp.T @ d_sp).double()
            C_fn += (d_fn.T @ d_fn).double()
        es, Vs = torch.linalg.eigh(C_sp)
        ef, Vf = torch.linalg.eigh(C_fn)
    Qs = Vs[:, -qs:].flip(1).contiguous().float()
    Qf = Vf[:, -qf:].flip(1).contiguous().float()
    ov = (Qs.T @ Qf).norm().pow(2).item() / min(qs, qf)
    info = {"P_s_P_f_overlap": round(ov, 4),
            "C_sp_top1_frac": round(es[-1].item() / es.sum().item(), 5),
            "C_fn_top1_frac": round(ef[-1].item() / ef.sum().item(), 5)}
    return Qs, Qf, info


def init_dis_bases(model, x_tokens, W1, b1, W2, b2, grid=(9, 15, 22), n_probe=1024, seed=123):
    """用教师局部雅可比响应基初始化 model.dis_s / model.dis_f。"""
    Qs, Qf, info = compute_response_bases(x_tokens, W1, b1, W2, b2,
                                          model.dis_s.r, model.dis_f.r,
                                          grid=grid, n_probe=n_probe, seed=seed)
    model.dis_s.set_basis(Qs)
    model.dis_f.set_basis(Qf)
    model._p_s_init = Qs.detach().clone()
    model._p_f_init = Qf.detach().clone()
    return info



SPECS = {
    "A": dict(),
    "B": dict(rs=302, rf=307),                                   # P_new = 2,501,217
    "C": dict(otf_s=(16, 4, 131), otf_f=(16, 4, 139)),           # P_new = 2,501,458
    "D": dict(rs=135, rf=135, otf_s=(16, 4, 98), otf_f=(16, 4, 98)),  # P_new = 2,501,280
}
