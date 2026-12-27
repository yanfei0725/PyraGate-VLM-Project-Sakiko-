"""Chebyshev Rational activation — LP-SXPL-NBR-R 文档 2.1–2.4 实现。

公式 (文档 2.1/2.2):
    u_l(x) = (x - mu_l) / (sigma_l + eps)
    P_l(u) = sum_{i=0}^{5} a_{l,i} T_i(u)                  (Chebyshev T0..T5)
    Q_l(u) = 1 + sum_{j=1}^{3} softplus(b_{l,j}) * u^{2j}  (>= 1, 实数域无极点)
    R_l(x) = P_l(u) / Q_l(u)

粒度 (文档 2.3):
    R0: 每层一组系数 (n_groups=1) —— 第一版
    R1: 每层按通道分组 (n_groups>1) —— 第二版
    R2: 每通道独立 —— 暂不采用

热启动 (文档 2.4): 离线在每层真实激活分布 D_l 上拟合
    theta_l^(0) = argmin E_{x~D_l} [(R_theta(x) - G(x))^2]
    G = GELU(approximate='tanh') (教师 Wan2.2 FFN 实际激活)。
最终推理只执行有理函数, 不保留 GELU 作为额外计算路径。

数值稳定工程措施 (文档 2.2 "限制 u 的校准范围, 检查范围外行为"):
    - u 硬钳制在 [-u_clamp, u_clamp] (默认 10, 覆盖真实激活分布的极端尾部);
      钳制外导数为 0 (常量段), 保证范围外有界。
    - Q >= 1 恒成立 (softplus >= 0), 无极点。
    - 系数恒 FP32 主副本 (禁 bf16 ULP 吞更新); 前向在 fp32 计算, 输出 cast 回输入 dtype。

只依赖 torch。运行 `python cheb_rational.py` 在 CPU 上执行自检。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

CHEB_ORDER = 5          # P 最高次 T5
DEN_ORDER = 3           # Q 最高 u^6 = (u^2)^3


def gelu_tanh(x):
    """教师实际激活 GELU(approximate='tanh') (float 任意 dtype)。"""
    return F.gelu(x, approximate="tanh")


def gelu_tanh_deriv(x):
    """GELU(tanh) 解析导数 (fp32/fp64)。"""
    c = 0.7978845608028654
    x2 = x * x
    x3 = x2 * x
    th = torch.tanh(c * (x + 0.044715 * x3))
    return 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * c * (1.0 + 3.0 * 0.044715 * x2)


def cheb_T(u, order=CHEB_ORDER):
    """Chebyshev 多项式 T_0..T_order 在 u 上的值 (递推, 数值稳)。"""
    T = [torch.ones_like(u), u]
    for _ in range(1, order):
        T.append(2.0 * u * T[-1] - T[-2])
    return T[: order + 1]


def cheb_dT(u, order=CHEB_ORDER):
    """dT_n/du, 递推: T'_n = 2 T_{n-1} + 2u T'_{n-1} - T'_{n-2}。"""
    T = cheb_T(u, order=order)
    dT = [torch.zeros_like(u), torch.ones_like(u)]
    for n in range(2, order + 1):
        dT.append(2.0 * T[n - 1] + 2.0 * u * dT[-1] - dT[-2])
    return dT[: order + 1]


def cheb_tscale(x, mu, sigma, u_clamp=10.0, eps=1e-6):
    """各阶 Chebyshev 基在数据分布上的 RMS: s_i = sqrt(E[T_i(u)^2])。

    用途 (参数重标定): 高阶 T_i(u) 在尾部可达 1e3~1e4, 直接对原始系数做 Adam
    (逐参数归一化步长 ~lr) 会让 a5 每步把函数改变 lr*T5(u) -> 函数爆炸。
    存储参数 p_i = a_i * s_i, 前向用 a_i = p_i / s_i; 这样各阶参数敏感度 ~O(1)。
    """
    x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
    u = (x - float(mu)) / (float(sigma) + eps)
    if u_clamp is not None and u_clamp > 0:
        u = torch.clamp(u, -float(u_clamp), float(u_clamp))
    T = cheb_T(u)
    return torch.stack([t.pow(2).mean().sqrt().clamp_min(1e-3) for t in T]).float()


def rational_core(x, a, b, mu, sigma, u_clamp=10.0, eps=1e-6, deriv=False):
    """单组系数的有理函数 (支持 float32/float64)。

    x: [N, C] 或任意 shape (按元素计算)
    a: [6]  b: [3]  mu/sigma: 标量 tensor
    """
    inv_s = 1.0 / (sigma + eps)
    u_raw = (x - mu) * inv_s
    if u_clamp is not None and u_clamp > 0:
        u = torch.clamp(u_raw, -float(u_clamp), float(u_clamp))
        inrange = ((u_raw >= -float(u_clamp)) & (u_raw <= float(u_clamp)))
    else:
        u = u_raw
        inrange = torch.ones_like(u, dtype=torch.bool)
    T = cheb_T(u)
    P = a[0] * T[0]
    for i in range(1, CHEB_ORDER + 1):
        P = P + a[i] * T[i]
    d1 = F.softplus(b[0])
    d2 = F.softplus(b[1])
    d3 = F.softplus(b[2])
    u2 = u * u
    u4 = u2 * u2
    u6 = u4 * u2
    Q = 1.0 + d1 * u2 + d2 * u4 + d3 * u6
    R = P / Q
    if not deriv:
        return R
    dT = cheb_dT(u)
    dP = torch.zeros_like(u)
    for i in range(1, CHEB_ORDER + 1):
        dP = dP + a[i] * dT[i]
    dQ = 2.0 * d1 * u + 4.0 * d2 * u * u2 + 6.0 * d3 * u * u4
    dRdu = (dP * Q - P * dQ) / (Q * Q)
    dR = dRdu * inv_s
    dR = torch.where(inrange, dR, torch.zeros_like(dR))
    return R, dR


class ChebRational(nn.Module):
    """Layer-Private Chebyshev Rational 激活 (R0/R1)。

    forward(x, layer_idx=0) -> 与 x 同 shape/同 dtype。
    x 形状约定: dim==2 -> [N, C]; dim>=3 -> 前两维 (B,N) 保留, 其余维展平为通道 C
    (旧 backbone h=[B,N,K,r] 时 C=K*r, 按通道分组自然对齐 k 分支)。
    """

    MODES = ("r0", "r1")

    def __init__(self, mode="r0", n_layers=30, n_groups=1, u_clamp=10.0, eps=1e-6):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be 'r0'/'r1', got {mode}")
        self.mode = str(mode)
        self.n_layers = int(n_layers)
        self.n_groups = 1 if mode == "r0" else int(n_groups)
        self.u_clamp = float(u_clamp)
        self.eps = float(eps)
        G = self.n_groups
        # 系数恒 FP32 主副本; 初始化: a1 = 1 (近似线性), 其余 0; b=-2 (Q 近 1)
        self.a = nn.Parameter(torch.zeros(self.n_layers, G, CHEB_ORDER + 1, dtype=torch.float32))
        with torch.no_grad():
            self.a[..., 1] = 1.0
        self.b = nn.Parameter(torch.full((self.n_layers, G, DEN_ORDER), -2.0, dtype=torch.float32))
        # 归一化参数 (由拟合分布统计量给出; buffer 随 state_dict 存/载)
        self.register_buffer("mu", torch.zeros(self.n_layers, G, dtype=torch.float32))
        self.register_buffer("sigma", torch.ones(self.n_layers, G, dtype=torch.float32))
        # 各阶 Chebyshev 基 RMS 重标定 (默认 1 = 原始系数); 见 cheb_tscale
        self.register_buffer("tscale", torch.ones(self.n_layers, G, CHEB_ORDER + 1,
                                                  dtype=torch.float32))

    # ---------- 前向 ----------
    def _forward_2d(self, x2d, li, deriv=False):
        """x2d [N, C] float32/float64 -> y [N, C] (同 dtype)。"""
        N, C = x2d.shape
        G = self.n_groups
        a = self.a[li].to(x2d.dtype) / self.tscale[li].to(x2d.dtype)   # [G, 6] 还原原始系数
        b = self.b[li].to(x2d.dtype)          # [G, 3]
        mu = self.mu[li].to(x2d.dtype)        # [G]
        sig = self.sigma[li].to(x2d.dtype)    # [G]
        if G == 1:
            return rational_core(x2d, a[0], b[0], mu[0], sig[0],
                                 self.u_clamp, self.eps, deriv=deriv)
        if C % G != 0:
            raise ValueError(f"channels {C} not divisible by n_groups {G}")
        Cg = C // G
        xg = x2d.view(N, G, Cg)
        outs = []
        for g in range(G):
            r = rational_core(xg[:, g, :], a[g], b[g], mu[g], sig[g],
                              self.u_clamp, self.eps, deriv=deriv)
            outs.append(r)
        if deriv:
            R = torch.stack([o[0] for o in outs], dim=1).reshape(N, C)
            dR = torch.stack([o[1] for o in outs], dim=1).reshape(N, C)
            return R, dR
        return torch.stack(outs, dim=1).reshape(N, C)

    def _to_2d(self, x):
        """-> (x2d [M, C], orig_shape)。
        dim==1: [1, C]; dim==2: [N, C]; dim>=3: 前两维合并为 M, 其余维展平为通道 C。"""
        orig = x.shape
        if x.dim() == 1:
            return x.unsqueeze(0), orig
        if x.dim() == 2:
            return x, orig
        B, N = orig[0], orig[1]
        C = 1
        for s in orig[2:]:
            C *= s
        return x.reshape(B * N, C), orig

    def forward(self, x, layer_idx=0):
        dtype = x.dtype
        li = int(layer_idx) % self.n_layers
        x2d, orig = self._to_2d(x)
        y = self._forward_2d(x2d.float(), li).to(dtype)
        return y.reshape(orig)

    def deriv(self, x, layer_idx=0):
        """解析导数 R'(x), 与 autograd 一致 (自检验证)。"""
        dtype = x.dtype
        li = int(layer_idx) % self.n_layers
        x2d, orig = self._to_2d(x)
        _, dR = self._forward_2d(x2d.float(), li, deriv=True)
        return dR.to(dtype).reshape(orig)

    # ---------- 配置/加载工具 ----------
    def set_norm(self, layer_idx, mu, sigma):
        """设置某层归一化统计量 (mu/sigma: 标量或 [G])。"""
        li = int(layer_idx) % self.n_layers
        G = self.n_groups
        with torch.no_grad():
            if torch.is_tensor(mu):
                mv = mu.float().reshape(-1)
            else:
                mv = torch.tensor([float(mu)])
            if mv.numel() == 1:
                mv = mv.expand(G)
            self.mu[li].copy_(mv.reshape(G))
            if torch.is_tensor(sigma):
                sv = sigma.float().reshape(-1)
            else:
                sv = torch.tensor([float(sigma)])
            if sv.numel() == 1:
                sv = sv.expand(G)
            self.sigma[li].copy_(sv.reshape(G))

    def set_coeff(self, layer_idx, a, b, tscale=None):
        """设置某层系数 (a: [6] 或 [G,6]; b: [3] 或 [G,3]; tscale: 各阶基 RMS)。

        内部存储 p_i = a_i * tscale_i, 前向还原 a_i = p_i / tscale_i;
        tscale=None 时存原始系数 (tscale=1)。"""
        li = int(layer_idx) % self.n_layers
        G = self.n_groups
        with torch.no_grad():
            av = torch.as_tensor(a, dtype=torch.float32).reshape(G, CHEB_ORDER + 1)
            bv = torch.as_tensor(b, dtype=torch.float32).reshape(G, DEN_ORDER)
            if tscale is None:
                ts = torch.ones_like(av)
            else:
                ts = torch.as_tensor(tscale, dtype=torch.float32).reshape(G, CHEB_ORDER + 1).clamp_min(1e-3)
            self.tscale[li].copy_(ts)
            self.a[li].copy_(av * ts)
            self.b[li].copy_(bv)

    def state_dict_extra(self):
        return {"mode": self.mode, "n_layers": self.n_layers,
                "n_groups": self.n_groups, "u_clamp": self.u_clamp, "eps": self.eps}

    def restore_fp32(self):
        for nm in ("a", "b", "mu", "sigma", "tscale"):
            p = getattr(self, nm)
            p.data = p.data.float()


# ================= 离线拟合 (文档 2.4 热启动) =================
def fit_rational_1d(x, y, u_clamp=10.0, steps=400, restarts=3, seed=0,
                    x_val=None, y_val=None, eps=1e-6, verbose=False):
    """在样本 (x, y) 上拟合单组有理函数 R(x)≈y (float64 LBFGS)。

    返回 dict: a(6), b(3), mu, sigma, train_mse, val_mse。
    """
    x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
    y = torch.as_tensor(y, dtype=torch.float64).reshape(-1)
    mu = x.mean()
    sigma = x.std().clamp_min(1e-8)
    if x_val is not None:
        xv = torch.as_tensor(x_val, dtype=torch.float64).reshape(-1)
        yv = torch.as_tensor(y_val, dtype=torch.float64).reshape(-1)
    else:
        xv = yv = None
    best = None
    for r in range(max(1, restarts)):
        g = torch.Generator().manual_seed(seed * 131 + r)
        a0 = torch.zeros(CHEB_ORDER + 1, dtype=torch.float64)
        # 线性主项: y ≈ mu + sigma*u 时 a1≈sigma (Cheb T1=u)
        a0[0] = float(y.mean())
        a0[1] = float(sigma)
        # 多起点扰动
        if r > 0:
            a0 = a0 + 0.05 * torch.randn(CHEB_ORDER + 1, generator=g, dtype=torch.float64)
        b0 = torch.full((DEN_ORDER,), -2.0 + 1.0 * r, dtype=torch.float64)
        a = a0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([a, b], max_iter=steps, lr=1.0,
                                tolerance_grad=1e-10, tolerance_change=1e-12,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            pred = rational_core(x, a, b, mu, sigma, u_clamp, eps)
            loss = (pred - y).pow(2).mean()
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except Exception:
            pass
        with torch.no_grad():
            pred = rational_core(x, a, b, mu, sigma, u_clamp, eps)
            tr = float((pred - y).pow(2).mean())
            va = tr
            if xv is not None:
                pv = rational_core(xv, a, b, mu, sigma, u_clamp, eps)
                va = float((pv - yv).pow(2).mean())
        if verbose:
            print(f"  restart {r}: train_mse={tr:.3e} val_mse={va:.3e}")
        if best is None or va < best["val_mse"]:
            best = {"a": a.detach().clone(), "b": b.detach().clone(),
                    "mu": mu.clone(), "sigma": sigma.clone(),
                    "train_mse": tr, "val_mse": va}
    return best


def fit_rational_grouped(x, y, n_groups=1, u_clamp=10.0, steps=400, restarts=3,
                         seed=0, x_val=None, y_val=None, eps=1e-6):
    """R1: x/y shape [N, C] 按通道分 n_groups 组分别拟合 (每组独立 mu/sigma/a/b)。

    返回 dict: a [G,6], b [G,3], mu [G], sigma [G], per_group_val_mse [G]。
    """
    if n_groups == 1:
        r = fit_rational_1d(x, y, u_clamp, steps, restarts, seed, x_val, y_val, eps)
        return {"a": r["a"].view(1, -1), "b": r["b"].view(1, -1),
                "mu": r["mu"].view(1), "sigma": r["sigma"].view(1),
                "val_mse": torch.tensor([r["val_mse"]]), "train_mse": torch.tensor([r["train_mse"]])}
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if y.dim() == 1:
        y = y.unsqueeze(0)
    N, C = x.shape
    if C % n_groups != 0:
        raise ValueError(f"C={C} not divisible by n_groups={n_groups}")
    Cg = C // n_groups
    A, B, MU, SIG, VM, TM = [], [], [], [], [], []
    for g in range(n_groups):
        xs = x[:, g * Cg:(g + 1) * Cg].reshape(-1)
        ys = y[:, g * Cg:(g + 1) * Cg].reshape(-1)
        xvs = yvs = None
        if x_val is not None:
            xv = torch.as_tensor(x_val, dtype=torch.float64)
            yv = torch.as_tensor(y_val, dtype=torch.float64)
            if xv.dim() == 1:
                xv = xv.unsqueeze(0); yv = yv.unsqueeze(0)
            xvs = xv[:, g * Cg:(g + 1) * Cg].reshape(-1)
            yvs = yv[:, g * Cg:(g + 1) * Cg].reshape(-1)
        r = fit_rational_1d(xs, ys, u_clamp, steps, restarts, seed + 17 * g, xvs, yvs, eps)
        A.append(r["a"]); B.append(r["b"]); MU.append(r["mu"]); SIG.append(r["sigma"])
        VM.append(r["val_mse"]); TM.append(r["train_mse"])
    return {"a": torch.stack(A), "b": torch.stack(B),
            "mu": torch.stack(MU), "sigma": torch.stack(SIG),
            "val_mse": torch.tensor(VM), "train_mse": torch.tensor(TM)}


# ---------------- CPU 自检 ----------------
def run_checks():
    torch.manual_seed(0)
    ok = True
    B, N, C = 2, 16, 64

    # 1) 输出 shape/dtype 保持 (bf16 入 -> bf16 出)
    m = ChebRational(mode="r0", n_layers=3)
    x = torch.randn(B, N, C, dtype=torch.bfloat16)
    y = m(x, 0)
    print(f"[1] shape={tuple(y.shape)} dtype={y.dtype} (期望 {tuple(x.shape)} bfloat16)")
    ok &= (y.shape == x.shape and y.dtype == torch.bfloat16)

    # 2) R0 vs R1 参数形状与分组区分
    m1 = ChebRational(mode="r1", n_layers=2, n_groups=4)
    xr = torch.randn(8, 32)
    with torch.no_grad():
        m1.a[0, 1] = torch.tensor([0.0, 2.0, 0.5, 0.0, 0.0, 0.0])
    y1 = m1(xr, 0)
    # 不同组应有不同输出 (改一组系数只影响该组通道)
    y_before = y1.clone()
    with torch.no_grad():
        m1.a[0, 1, 1] = 5.0
    y_after = m1(xr, 0)
    diff = (y_after - y_before).abs()
    g1 = diff[:, 8:16].max().item()
    g0 = diff[:, 0:8].max().item()
    print(f"[2] R1 分组隔离: 改组1 -> 组1变化={g1:.3e} 组0变化={g0:.3e} (期望 组1>0, 组0=0)")
    ok &= (g1 > 1e-6 and g0 == 0.0)

    # 3) 解析导数 vs autograd
    m = ChebRational(mode="r0", n_layers=2)
    with torch.no_grad():
        m.a[0] = torch.tensor([0.1, 1.3, -0.4, 0.2, 0.05, -0.02])
        m.b[0] = torch.tensor([-1.0, -0.5, 0.3])
        m.mu[0] = 0.2; m.sigma[0] = 0.9
    xd = (torch.randn(4, 128) * 2.0).requires_grad_(True)
    y = m(xd, 0)
    (ga,) = torch.autograd.grad(y.sum(), xd)
    gd = m.deriv(xd.detach(), 0)
    de = (ga.float() - gd.float()).abs().max().item()
    print(f"[3] 解析导数 vs autograd maxdiff = {de:.3e} (期望 <1e-4)")
    ok &= de < 1e-4

    # 3b) R1 解析导数
    m1 = ChebRational(mode="r1", n_layers=2, n_groups=4)
    with torch.no_grad():
        m1.a[0] = torch.tensor([[0.1, 1.3, -0.4, 0.2, 0.05, -0.02]] * 4) * torch.tensor([1., 1.2, .8, 1.1])[:, None]
        m1.b[0] = torch.tensor([[-1.0, -0.5, 0.3]] * 4)
        m1.mu[0] = torch.tensor([0.2, -0.1, 0.0, 0.3]); m1.sigma[0] = torch.tensor([0.9, 1.1, 0.8, 1.0])
    xd = (torch.randn(4, 32) * 2.0).requires_grad_(True)
    y = m1(xd, 0)
    (ga,) = torch.autograd.grad(y.sum(), xd)
    gd = m1.deriv(xd.detach(), 0)
    de1 = (ga.float() - gd.float()).abs().max().item()
    print(f"[3b] R1 解析导数 maxdiff = {de1:.3e} (期望 <1e-4)")
    ok &= de1 < 1e-4

    # 4) Q >= 1 且 u 钳制外有界 (极端系数下检查范围外行为)
    m = ChebRational(mode="r0", n_layers=1, u_clamp=10.0)
    with torch.no_grad():
        m.a[0] = torch.tensor([1.0, 5.0, 3.0, 2.0, 1.5, 1.0])
        m.b[0] = torch.tensor([-6.0, -6.0, -6.0])   # softplus 很小, Q 接近 1
    uu = torch.linspace(-20, 20, 4001).reshape(-1, 1)
    with torch.no_grad():
        yy = m(uu, 0)
    finite = bool(torch.isfinite(yy).all())
    mmax = float(yy.abs().max())
    print(f"[4] 极端系数 |R|max on u∈[-20,20] = {mmax:.2f} (u_clamp=10 截断) finite={finite}")
    ok &= finite and mmax < 1e4

    # 5) state_dict 往返
    m = ChebRational(mode="r1", n_layers=3, n_groups=2)
    with torch.no_grad():
        m.a.normal_(0, 0.5); m.b.normal_(0, 0.5); m.mu.normal_(0, 0.1); m.sigma.uniform_(0.5, 2.0)
    sd = m.state_dict()
    m2 = ChebRational(mode="r1", n_layers=3, n_groups=2)
    m2.load_state_dict(sd, strict=True)
    x = torch.randn(2, 8, 16)
    e = (m(x, 1) - m2(x, 1)).abs().max().item()
    print(f"[5] state_dict strict 往返 maxdiff = {e:.3e} (期望 0)")
    ok &= e < 1e-7

    # 6) 拟合: 在真实-ish 分布上拟合 GELU 并检查误差/导数
    torch.manual_seed(1)
    xs = torch.randn(30000, dtype=torch.float64) * 1.5
    ys = gelu_tanh(xs)
    r = fit_rational_1d(xs, ys, u_clamp=10.0, steps=200, restarts=2, seed=0)
    with torch.no_grad():
        pred = rational_core(xs, r["a"], r["b"], r["mu"], r["sigma"], 10.0)
        rel = float((pred - ys).norm() / ys.norm())
        _, dp = rational_core(xs, r["a"], r["b"], r["mu"], r["sigma"], 10.0, deriv=True)
        gp = gelu_tanh_deriv(xs)
        drel = float((dp - gp).norm() / gp.norm())
    print(f"[6] 拟合 GELU: rel_err={rel:.4f} deriv_rel={drel:.4f} (期望 <0.05/<0.15)")
    ok &= (rel < 0.05 and drel < 0.15)

    print("=" * 52)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if run_checks() else 1)
