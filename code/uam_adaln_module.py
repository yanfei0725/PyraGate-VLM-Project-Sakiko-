# -*- coding: utf-8 -*-
"""UAM-AdaLN 2.0：零初始化结构化增量分支（依据 UAM_ADALN_2_MAPPING.md）

保留 Sakiko 原始 AdaLN（`block.modulation` + `time_projection` + `modulate` +
残差门控 `addcmul`）逐位不变，在其上叠加零输出初始化的增量控制：

  A. Shared Condition Encoder : e_i = W_s(A_i C_i) + b_i  (仅接真实存在的 time/text 两域)
  B. Factorized Interaction   : q=Σa_i⊙U_i e_i, k=Σb_i⊙V_i e_i, h=q⊙k
     条件优先级 π_i = ε/K + (1-ε)softmax(qᵀe_i/τ), C_l = W_c(Σπ_i e_i + h)
  C. Bounded Scale/Shift      : Δγ=a_γ tanh(W_γ[C_l,m_l]), Δβ=a_β tanh(W_β[..])
  D. Givens Rotation          : θ=a_θ tanh(W_θ[..]), R_l=diag(R_2D(θ_j))  (相邻通道两两)
  E. Factorized Space-Time    : 时间优先 K_s=8, Δγ_t=Σ_k a_k(t)v_k, Δβ_t=Σ_k c_k(t)w_k
  F. Cross-Layer State        : m_{l+1}=m_l+η tanh(W_s s_l + W_m m_l + W_c' C_l), s_l=P_s(Pool(Z_l))
  G. Residual Gate Δg         : a_g tanh(W_g[C_l,m_l]) 加到 e[2]/e[5]

  Z̃_l = (1+Δγ_l+Δγ_l(t)) ⊙ R_l(Z_l) + Δβ_l + Δβ_l(t)
  X_{l+1} = X_l + (g_l^0 + Δg_l) ⊙ F_l(Z̃_l)

默认零输出初始化 → Δγ=Δβ=θ=Δg=Δγ_t=Δβ_t=0, η=0 → Z̃_l=Z_l 逐位等价（E0 行为锁定）。
不挂主干 named_modules（不动 4,217,517,936 活跃参数账）；hook 注入，可 `remove()` 完全回退。
训练/推理：`PYRAGATE_UAM=1` 启用；`PYRAGATE_UAM=0` 完全卸载；`PYRAGATE_UAM_SHORT=0` 关闭零权重短路（训练时用）。
"""
import os
import math
import torch
import torch.nn as nn


class UAMAdaLN2(nn.Module):
    """共享控制基底 + 条件交互 + 有界调制 + Givens + 时间基底 + 压缩跨层状态。

    条件域：真实前向仅有 time(e_time [B,1,3072]) 与 text(pooled [B,3072]) 两域。
    旋转/scale/shift/gate 的输出基底与时空基底、状态更新全部零初始化。
    """

    def __init__(self, dim=3072, rank=128, state_dim=64, ks=8,
                 cond_dim_text=3072, limits=(0.1, 0.1, 0.1, 0.1),
                 eps_prio=0.2, tau=1.0, eta_init=0.0, device=None, dtype=torch.float32):
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.state_dim = state_dim
        self.ks = ks
        self.eps_prio = eps_prio
        self.tau = tau
        self.limits = limits  # (a_gamma, a_beta, a_theta, a_gate)
        K = 2  # time, text
        kw = dict(device=device, dtype=dtype)

        # A. Shared Condition Encoder: P_i = W_s(A_i C_i) + b_i
        self.A_time = nn.Linear(dim, rank, **kw)
        self.A_text = nn.Linear(cond_dim_text, rank, **kw)
        self.W_s = nn.Linear(rank, rank, **kw)
        self.b_time = nn.Parameter(torch.zeros(rank, **kw))
        self.b_text = nn.Parameter(torch.zeros(rank, **kw))

        # B. Factorized Interaction: 共享低秩双线性因子 q, k
        self.U = nn.Linear(rank, rank, bias=False, **kw)
        self.V = nn.Linear(rank, rank, bias=False, **kw)
        self.a_gate = nn.Parameter(torch.ones(K, rank, **kw))
        self.b_gate = nn.Parameter(torch.ones(K, rank, **kw))
        self.W_c = nn.Linear(rank, rank, **kw)

        # F. Cross-Layer State
        self.P_s = nn.Linear(dim, state_dim, **kw)
        self.W_sm = nn.Linear(state_dim, state_dim, **kw)
        self.W_m = nn.Linear(state_dim, state_dim, **kw)
        self.W_cm = nn.Linear(rank, state_dim, **kw)
        self.eta = nn.Parameter(torch.tensor(float(eta_init), **kw))

        # C/D/G. Bounded modulation outputs: [C_l, m_l] -> rank+state_dim
        cd = rank + state_dim
        self.scale_basis = nn.Linear(cd, dim, **kw)       # Δγ
        self.shift_basis = nn.Linear(cd, dim, **kw)       # Δβ
        self.angle_basis = nn.Linear(cd, dim // 2, **kw)  # θ (Givens)
        self.gate_basis = nn.Linear(cd, dim, **kw)        # Δg

        # E. Factorized Space-Time (time-first): Fourier MLP -> K_s coeffs, zero-init bases
        self.fourier_freqs = nn.Parameter(torch.linspace(0.0, math.pi, ks, **kw))
        self.time_mlp_a = nn.Sequential(nn.Linear(2 * ks, 2 * ks, **kw), nn.SiLU(),
                                        nn.Linear(2 * ks, ks, **kw))
        self.time_mlp_b = nn.Sequential(nn.Linear(2 * ks, 2 * ks, **kw), nn.SiLU(),
                                        nn.Linear(2 * ks, ks, **kw))
        self.v_basis = nn.Parameter(torch.zeros(ks, dim, **kw))  # Δγ_t
        self.w_basis = nn.Parameter(torch.zeros(ks, dim, **kw))  # Δβ_t

        # 零输出初始化（E0 step0 逐位等价）
        for layer in (self.scale_basis, self.shift_basis, self.angle_basis,
                      self.gate_basis, self.time_mlp_a[-1], self.time_mlp_b[-1]):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.v_basis.zero_(); self.w_basis.zero_()

    def is_zero_init(self):
        """所有输出基底与状态更新均为零 → 可短路为逐位恒等。"""
        z = True
        for t in (self.scale_basis.weight, self.shift_basis.weight,
                  self.angle_basis.weight, self.gate_basis.weight,
                  self.v_basis, self.w_basis, self.eta,
                  self.time_mlp_a[-1].weight, self.time_mlp_b[-1].weight):
            if torch.any(t != 0):
                z = False
                break
        return z

    def encode_condition(self, e_time, pooled_text):
        """阶段 A（每步一次，与 token 数无关）：返回共享控制 [B, rank]。"""
        et = self.W_s(self.A_time(e_time.float())) + self.b_time
        ex = self.W_s(self.A_text(pooled_text.float())) + self.b_text
        E = torch.stack([et, ex], dim=1)  # [B,2,rank]
        q = (self.a_gate.unsqueeze(0) * self.U(E)).sum(dim=1)  # [B,rank]
        k = (self.b_gate.unsqueeze(0) * self.V(E)).sum(dim=1)  # [B,rank]
        h_int = q * k
        # 条件优先级：ε 保底 + softmax(qᵀ e_i / τ)
        score = torch.einsum("br,blr->bl", q, E) / self.tau
        pi = self.eps_prio / E.shape[1] + (1.0 - self.eps_prio) * torch.softmax(score, dim=1)
        c = (pi.unsqueeze(-1) * E).sum(dim=1) + h_int
        return self.W_c(c), q  # [B,rank], [B,rank]

    def step_state(self, m, z_pool, C, active=True):
        """阶段 B：更新压缩跨层状态 m_{l+1} = m_l + η tanh(W_s s_l + W_m m_l + W_c' C_l)。"""
        if not active:
            return m
        s = self.P_s(z_pool.float())
        dm = torch.tanh(self.W_sm(s) + self.W_m(m.float()) + self.W_cm(C.float()))
        return m + self.eta * dm.to(m.dtype)

    def mod_delta(self, C, m, t=None):
        """生成 Δγ, Δβ, θ, Δg, Δγ_t, Δβ_t（均 [B,dim] / [B,dim/2]）。"""
        base = torch.cat([C.float(), m.float()], dim=-1)
        a_g, a_b, a_t, a_gate = self.limits
        dg = a_g * torch.tanh(self.scale_basis(base))
        db = a_b * torch.tanh(self.shift_basis(base))
        th = a_t * torch.tanh(self.angle_basis(base))
        dgate = a_gate * torch.tanh(self.gate_basis(base))
        if t is not None:
            w = (2.0 * math.pi * self.fourier_freqs).to(t.dtype)
            tf = torch.cat([torch.sin(t.unsqueeze(-1) * w), torch.cos(t.unsqueeze(-1) * w)], dim=-1)
            at = self.time_mlp_a(tf)  # [B,ks]
            ct = self.time_mlp_b(tf)  # [B,ks]
            dg_t = at @ self.v_basis
            db_t = ct @ self.w_basis
        else:
            dg_t = torch.zeros_like(dg); db_t = torch.zeros_like(db)
        return dg, db, th, dgate, dg_t, db_t

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


def givens_rotate(z, theta):
    """相邻通道两两 Givens 正交旋转。z:[B,N,D], theta:[B,D/2] → 同形 z'（单次分配）。
    生产提速须把旋转与 Scale/Shift 融合到单个 Triton/HIP kernel（文档 §6/§7）。"""
    dt = z.dtype
    a = z[..., 0::2]
    b = z[..., 1::2]
    c = torch.cos(theta.float()).to(dt).unsqueeze(1)
    s = torch.sin(theta.float()).to(dt).unsqueeze(1)
    out = torch.empty_like(z)
    out[..., 0::2] = c * a - s * b
    out[..., 1::2] = s * a + c * b
    return out


def apply_uam_to_z(z, dg, db, theta, dg_t, db_t, do_rotate):
    """Z̃ = (1+Δγ+Δγ_t) ⊙ R(Z) + Δβ + Δβ_t；do_rotate 为 python 标志，无 GPU→CPU 同步。"""
    rz = givens_rotate(z, theta) if do_rotate else z
    scale = 1.0 + (dg + dg_t).unsqueeze(1).to(z.dtype)
    shift = (db + db_t).unsqueeze(1).to(z.dtype)
    return torch.addcmul(shift, rz, scale)


class UAMInstaller:
    """把 UAM-AdaLN 2.0 零初始化增量分支挂到 assembled WanModel 上，返回可移除句柄。"""

    def __init__(self, dm, rank=128, state_dim=64, ks=8, device=None, dtype=torch.float32):
        self.dm = dm
        dev = device or next(dm.parameters()).device
        self.mod = UAMAdaLN2(dim=3072, rank=rank, state_dim=state_dim, ks=ks,
                             device=dev, dtype=dtype)
        self.state = {"e_time": None, "pooled": None, "t": None, "C": None,
                      "m": None, "cur": None, "block_idx": -1, "short": True}
        self._hooks = []

    def install(self):
        dm = self.dm
        mod = self.mod
        st = self.state
        nblk = len(dm.blocks)

        def dm_pre(mod0, args, kwargs):
            # 每个 dm.forward 重置 step 缓存并捕获 t（WanModel.forward_orig 位置参数 args[1]）
            _t = kwargs.get("t", args[1] if len(args) > 1 else None)
            st["e_time"] = None; st["pooled"] = None
            st["t"] = _t.reshape(-1).float() if torch.is_tensor(_t) else None
            st["C"] = None; st["cur"] = None; st["block_idx"] = -1
            bs = int(_t.reshape(-1).shape[0]) if torch.is_tensor(_t) else 1
            st["m"] = torch.zeros(bs, mod.state_dim, device=mod.P_s.weight.device,
                                  dtype=mod.P_s.weight.dtype)
            return None

        def te_hook(m, args, out):
            st["pooled"] = out.float().mean(dim=1).detach()  # [B,3072]
            return None

        def time_hook(m, args, out):
            st["e_time"] = out  # [B,1,3072]
            return None

        def block_pre(blk, args, kwargs):
            idx = st["block_idx"] + 1
            if idx >= nblk:
                idx = 0
            st["block_idx"] = idx
            if st["short"]:
                return None
            if st["C"] is None and st["e_time"] is not None and st["pooled"] is not None:
                et = st["e_time"]
                if et.ndim == 3:
                    et = et[:, 0]
                C, _ = mod.encode_condition(et, st["pooled"])
                st["C"] = C
            if st["C"] is None:
                return None
            dg, db, th, dgate, dg_t, db_t = mod.mod_delta(st["C"], st["m"], st["t"])
            st["cur"] = (dg, db, th, dgate, dg_t, db_t)
            # gate Δg 叠加到 e[2]/e[5]（[B,1,6,3072]）
            e0 = kwargs.get("e", None)
            if e0 is not None:
                # e 布局 [shift1,scale1,gate1,shift2,scale2,gate2] -> gate 在 2,5
                add = torch.zeros_like(e0)
                add[..., 2, :] = dgate.to(e0.dtype)
                add[..., 5, :] = dgate.to(e0.dtype)
                kwargs = dict(kwargs); kwargs["e"] = e0 + add
                return args, kwargs
            return None

        def z_pre(branch):
            def _h(m, args, kwargs):
                if st["short"] or st["cur"] is None:
                    return None
                z = args[0]
                dg, db, th, dgate, dg_t, db_t = st["cur"]
                new_z = apply_uam_to_z(z, dg, db, th, dg_t, db_t, do_rotate=True)
                # 压缩状态更新（每层一次，取 self_attn 分支的 Z 摘要；bf16 mean 免 fp32 全量）
                if branch == "self_attn":
                    zp = new_z.mean(dim=1).float()
                    st["m"] = mod.step_state(st["m"], zp, st["C"], active=True)
                args = (new_z,) + tuple(args[1:])
                return args, kwargs
            return _h

        self._hooks.append(dm.register_forward_pre_hook(dm_pre, with_kwargs=True))
        self._hooks.append(dm.text_embedding.register_forward_hook(te_hook))
        self._hooks.append(dm.time_embedding.register_forward_hook(time_hook))
        for i, blk in enumerate(dm.blocks):
            self._hooks.append(blk.register_forward_pre_hook(block_pre, with_kwargs=True))
            self._hooks.append(blk.self_attn.register_forward_pre_hook(z_pre("self_attn"), with_kwargs=True))
            self._hooks.append(blk.ffn.register_forward_pre_hook(z_pre("ffn"), with_kwargs=True))
        self.set_short_circuit(mod.is_zero_init() and not dm.training)
        return self

    def set_short_circuit(self, flag):
        self.state["short"] = bool(flag)

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def zero(self):
        with torch.no_grad():
            for layer in (self.mod.scale_basis, self.mod.shift_basis,
                          self.mod.angle_basis, self.mod.gate_basis,
                          self.mod.time_mlp_a[-1], self.mod.time_mlp_b[-1]):
                nn.init.zeros_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            self.mod.v_basis.zero_(); self.mod.w_basis.zero_()
            self.mod.eta.zero_()
        if not self.dm.training:
            self.set_short_circuit(True)

    def save(self, path):
        torch.save({"mod": {k: v.cpu() for k, v in self.mod.state_dict().items()}}, path)

    def load(self, path):
        sd = torch.load(path, map_location="cpu")
        self.mod.load_state_dict(sd["mod"])
        self.set_short_circuit(self.mod.is_zero_init() and not self.dm.training)

    def param_count(self):
        return self.mod.param_count()


DEFAULT_ON = False  # E0 锁定默认 opt-in；`PYRAGATE_UAM=1` 开启


def _env_on(name, default):
    v = os.environ.get(name, str(int(default))).strip().lower()
    return v not in ("0", "false", "no", "off")


def install_default(dm, weights_dir, device=None, dtype=torch.float32):
    """生产装配入口：PYRAGATE_UAM=1 启用；可选加载 uam_adaln2.pt。"""
    if not _env_on("PYRAGATE_UAM", DEFAULT_ON):
        return None, {"installed": False, "reason": "env"}
    inst = UAMInstaller(dm, device=device, dtype=dtype)
    ckpt = os.path.join(str(weights_dir), "uam_adaln2.pt")
    if os.path.exists(ckpt):
        inst.load(ckpt)
    short_env = os.environ.get("PYRAGATE_UAM_SHORT", None)
    if short_env is not None:
        inst.set_short_circuit(not _env_on("PYRAGATE_UAM_SHORT", True)
                               or (inst.mod.is_zero_init() and not dm.training))
    inst.install()
    info = {"installed": True, "params": inst.param_count(),
            "rank": inst.mod.rank, "state_dim": inst.mod.state_dim,
            "ks": inst.mod.ks, "zero_init": inst.mod.is_zero_init(),
            "short_circuit": inst.state["short"],
            "ckpt": os.path.basename(ckpt) if os.path.exists(ckpt) else None,
            "reason": "env"}
    return inst, info
