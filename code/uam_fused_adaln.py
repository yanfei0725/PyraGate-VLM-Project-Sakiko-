# -*- coding: utf-8 -*-
"""UAM-AdaLN 2.0 融合版原型（FusedAdaLN）：让 UAM 接管原生 AdaLN 数据路径。

设计目标（三合一）：显存不增反降、速度不慢反快、条件控制能力增强。

原生 WanAttentionBlock 每块 2 次 modulate + 2 次 residual gate：
  e = (modulation + e0).unbind(2)
  Z_attn = torch.addcmul(repeat_e(e[0]), norm1(x), 1 + repeat_e(e[1]))   # 4~5 个全尺寸张量
  x = torch.addcmul(x, self_attn(Z_attn), repeat_e(e[2]))                # 2 个全尺寸张量
  Z_ffn  = torch.addcmul(repeat_e(e[3]), norm2(x), 1 + repeat_e(e[4]))
  x = torch.addcmul(x, self.ffn(Z_ffn), repeat_e(e[5]))
其中 repeat_e 用 repeat_interleave 实体化 [B,N,3072] 广播张量。

本模块把原生 modulate 与 UAM 的 Givens/Scale/Shift 合并成**单个 Triton kernel**：
  读 x 一次、写 out 一次；e[0]/e[1] 与 UAM 系数均按 [B,1,C]/[B,C] 在 kernel 内广播，
  不实体化任何 [B,N,C] 中间张量；并把 repeat_e 换为零拷贝 expand 视图。
数学上完全等价于「原生 modulate → UAM Z̃ = (1+Δγ+Δγ_t) R(θ)(Z) + Δβ+Δβ_t」的复合：
  z = (1+s)·LayerNorm(x) + b
  y_even = (1+Δγ_even)(cosθ·z_even - sinθ·z_odd) + Δβ_even
  y_odd  = (1+Δγ_odd )(sinθ·z_even + cosθ·z_odd) + Δβ_odd
Δγ/Δβ/θ=0 时逐位复现原生 modulate（保留 norm(x)/(1+scale) 的 bf16 中间舍入）。

安装：只替换 comfy.ldm.wan.model.modulate 与 block_pre hook，不改 ComfyUI 核心文件；
remove() 完全恢复。PYRAGATE_UAM_FUSED=1 才启用（默认关，待验收）。
"""
import os, math
import torch
import triton
import triton.language as tl
import uam_adaln_module as UAM

try:
    import comfy.ldm.wan.model as WM
except Exception:
    WM = None


@triton.jit
def _fused_adaln_uam_kernel(
    X, Shift, Scale, DG, DB, Cos, Sin, Out,
    N, C: tl.constexpr, EPS: tl.constexpr,
    P: tl.constexpr,
):
    """每 program 处理 1 个 token（row=b*N+n），成对处理 C/2 个相邻通道。"""
    row = tl.program_id(0)
    b = row // N
    p = tl.arange(0, P)
    m = p < (C // 2)
    idx = 2 * p

    x_e = tl.load(X + row * C + idx, mask=m, other=0.0).to(tl.float32)
    x_o = tl.load(X + row * C + idx + 1, mask=m, other=0.0).to(tl.float32)
    mean = (tl.sum(x_e, 0) + tl.sum(x_o, 0)) / C
    xe = x_e - mean
    xo = x_o - mean
    var = (tl.sum(xe * xe, 0) + tl.sum(xo * xo, 0)) / C
    rstd = tl.rsqrt(var + EPS)
    # 复现 norm(x) 的 bf16 输出舍入
    ne = (xe * rstd).to(tl.bfloat16).to(tl.float32)
    no = (xo * rstd).to(tl.bfloat16).to(tl.float32)

    # 原生 modulate 系数（[B,1,C] → kernel 内广播，不实体化 [B,N,C]）
    se_raw = tl.load(Scale + b * C + idx, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
    so_raw = tl.load(Scale + b * C + idx + 1, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
    se = (1.0 + se_raw).to(tl.bfloat16).to(tl.float32)
    so = (1.0 + so_raw).to(tl.bfloat16).to(tl.float32)
    be = tl.load(Shift + b * C + idx, mask=m, other=0.0).to(tl.float32)
    bo = tl.load(Shift + b * C + idx + 1, mask=m, other=0.0).to(tl.float32)

    # UAM 系数（[B,C] / [B,C/2]）；复现未融合 apply_uam_to_z 的 bf16 系数量化
    dge = tl.load(DG + b * C + idx, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
    dgo = tl.load(DG + b * C + idx + 1, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
    dbe = tl.load(DB + b * C + idx, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
    dbo = tl.load(DB + b * C + idx + 1, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)
    c = tl.load(Cos + b * (C // 2) + p, mask=m, other=1.0).to(tl.bfloat16).to(tl.float32)
    s = tl.load(Sin + b * (C // 2) + p, mask=m, other=0.0).to(tl.bfloat16).to(tl.float32)

    # 逐段复现未融合路径的 bf16 中间舍入：modulate 输出 → Givens 旋转 → addcmul
    ze = (se * ne + be).to(tl.bfloat16).to(tl.float32)
    zo = (so * no + bo).to(tl.bfloat16).to(tl.float32)
    ca_e = (c * ze).to(tl.bfloat16).to(tl.float32)
    sb_e = (s * zo).to(tl.bfloat16).to(tl.float32)
    ca_o = (c * zo).to(tl.bfloat16).to(tl.float32)
    sb_o = (s * ze).to(tl.bfloat16).to(tl.float32)
    rz_e = (ca_e - sb_e).to(tl.bfloat16).to(tl.float32)
    rz_o = (ca_o + sb_o).to(tl.bfloat16).to(tl.float32)
    sce = (1.0 + dge).to(tl.bfloat16).to(tl.float32)
    sco = (1.0 + dgo).to(tl.bfloat16).to(tl.float32)
    ye = dbe + rz_e * sce
    yo = dbo + rz_o * sco
    tl.store(Out + row * C + idx, ye.to(tl.bfloat16), mask=m)
    tl.store(Out + row * C + idx + 1, yo.to(tl.bfloat16), mask=m)


def fused_adaln_uam(x, shift, scale, dg, db, cos, sin, eps=1e-6, out=None):
    """x:[B,N,C] bf16, shift/scale:[B,1,C] x.dtype, dg/db:[B,C] fp32, cos/sin:[B,C/2] fp32."""
    B, N, C = x.shape
    if out is None:
        out = torch.empty_like(x)
    P = triton.next_power_of_2(C // 2)
    _fused_adaln_uam_kernel[(B * N,)](
        x, shift, scale, dg, db, cos, sin, out,
        N, C=C, EPS=eps, P=P, num_warps=16,
    )
    return out


class FusedUAMInstaller:
    """把融合 AdaLN 装进生产装配；零初值时 dg/db/θ=0 → 与原生 modulate 逐位一致。"""

    def __init__(self, dm, rank=128, state_dim=64, ks=8, device=None, dtype=torch.float32):
        self.dm = dm
        dev = device or next(dm.parameters()).device
        self.mod = UAM.UAMAdaLN2(dim=3072, rank=rank, state_dim=state_dim, ks=ks,
                                 device=dev, dtype=dtype)
        self.state = {"e_time": None, "pooled": None, "t": None, "C": None,
                      "m": None, "cur": None, "block_idx": -1, "short": True,
                      "dg_t": None, "db_t": None, "cur_const": None, "eta_nonzero": False}
        self._hooks = []
        self._patched = []
        self.norm_map = {}
        self._scratch = None  # 全网络 60 次 modulate 复用同一 [B,N,C] 输出缓冲

    def install(self):
        assert WM is not None, "comfy.ldm.wan.model unavailable"
        dm = self.dm; mod = self.mod; st = self.state
        nblk = len(dm.blocks)
        for i, blk in enumerate(dm.blocks):
            self.norm_map[blk.norm1] = (i, "attn")
            self.norm_map[blk.norm2] = (i, "ffn")

        def dm_pre(mod0, args, kwargs):
            _t = kwargs.get("t", args[1] if len(args) > 1 else None)
            st["e_time"] = None; st["pooled"] = None
            st["t"] = _t.reshape(-1).float() if torch.is_tensor(_t) else None
            st["C"] = None; st["cur"] = None; st["cur_const"] = None; st["block_idx"] = -1
            bs = int(_t.reshape(-1).shape[0]) if torch.is_tensor(_t) else 1
            st["m"] = torch.zeros(bs, mod.state_dim, device=mod.P_s.weight.device,
                                  dtype=mod.P_s.weight.dtype)
            # 时间基底只依赖 t，每步算一次而非每块重复 30 次
            if st["t"] is not None:
                w = (2.0 * math.pi * mod.fourier_freqs).to(st["t"].dtype)
                tf = torch.cat([torch.sin(st["t"].unsqueeze(-1) * w),
                                torch.cos(st["t"].unsqueeze(-1) * w)], dim=-1)
                tf = tf.to(mod.v_basis.dtype)
                st["dg_t"] = mod.time_mlp_a(tf) @ mod.v_basis
                st["db_t"] = mod.time_mlp_b(tf) @ mod.w_basis
            else:
                st["dg_t"] = None; st["db_t"] = None
            return None

        def te_hook(m, args, out):
            st["pooled"] = out.float().mean(dim=1).detach()
            return None

        def time_hook(m, args, out):
            st["e_time"] = out
            return None

        def compute_cur(C, m):
            cdtype = mod.scale_basis.weight.dtype
            base = torch.cat([C, m], dim=-1).to(cdtype)
            a_g, a_b, a_t, a_gate = mod.limits
            dg = a_g * torch.tanh(mod.scale_basis(base))
            db = a_b * torch.tanh(mod.shift_basis(base))
            th = a_t * torch.tanh(mod.angle_basis(base))
            dgate = a_gate * torch.tanh(mod.gate_basis(base))
            dg_tot = (dg + (st["dg_t"] if st["dg_t"] is not None else 0.0)).contiguous()
            db_tot = (db + (st["db_t"] if st["db_t"] is not None else 0.0)).contiguous()
            return (dg_tot, db_tot, torch.cos(th.float()).contiguous(),
                    torch.sin(th.float()).contiguous(), dgate)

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
                d = mod.A_time.weight.dtype
                eti = et.to(d)
                if eti.ndim == 3:
                    eti = eti[:, 0]
                E = torch.stack([mod.W_s(mod.A_time(eti)) + mod.b_time,
                                 mod.W_s(mod.A_text(st["pooled"].to(d))) + mod.b_text], dim=1)
                q = (mod.a_gate.unsqueeze(0) * mod.U(E)).sum(dim=1)
                k = (mod.b_gate.unsqueeze(0) * mod.V(E)).sum(dim=1)
                score = torch.einsum("br,blr->bl", q, E) / mod.tau
                pi = mod.eps_prio / E.shape[1] + (1.0 - mod.eps_prio) * torch.softmax(score, dim=1)
                st["C"] = mod.W_c((pi.unsqueeze(-1) * E).sum(dim=1) + q * k)
                st["C"] = st["C"].float()  # 统一 fp32 条件，与 base 计算一致
            if st["C"] is None:
                return None
            if not inst.state["eta_nonzero"]:
                # η=0 时 m 恒为 0，30 块共享同一份调制系数（E1/E2 阶段每步只算一次）
                if st["cur_const"] is None:
                    st["cur_const"] = compute_cur(st["C"], st["m"])
                st["cur"] = st["cur_const"]
            else:
                st["cur"] = compute_cur(st["C"], st["m"])
            # residual gate Δg → e[2]/e[5]（[B,1,6,C] 极小张量）
            e0 = kwargs.get("e", None)
            if e0 is not None:
                dgate = st["cur"][4]
                en = e0.clone()
                en[..., 2, :] += dgate.to(e0.dtype)
                en[..., 5, :] += dgate.to(e0.dtype)
                kwargs = dict(kwargs); kwargs["e"] = en
                return args, kwargs
            return None

        self._hooks.append(dm.register_forward_pre_hook(dm_pre, with_kwargs=True))
        self._hooks.append(dm.text_embedding.register_forward_hook(te_hook))
        self._hooks.append(dm.time_embedding.register_forward_hook(time_hook))
        for blk in dm.blocks:
            self._hooks.append(blk.register_forward_pre_hook(block_pre, with_kwargs=True))

        # 接管原生 modulate：融合 norm + scale/shift + UAM 旋转
        # 注：原生 repeat_e 在 Wan T2V 路径直接返回 [B,1,C] 广播张量，本身零拷贝，不做替换
        orig_modulate = WM.modulate
        inst = self

        def fused_modulate(x, norm, shift, scale):
            if inst.state["short"] or inst.state["cur"] is None:
                return orig_modulate(x, norm, shift, scale)
            info = inst.norm_map.get(norm)
            if info is None or x.ndim != 3 or x.shape[2] != 3072:
                return orig_modulate(x, norm, shift, scale)
            dg_tot, db_tot, cos, sin, _ = inst.state["cur"]
            B = x.shape[0]
            if B != dg_tot.shape[0]:
                return orig_modulate(x, norm, shift, scale)
            if inst._scratch is None or inst._scratch.shape != x.shape or inst._scratch.dtype != x.dtype:
                inst._scratch = torch.empty_like(x)
            out = fused_adaln_uam(x, shift, scale, dg_tot, db_tot, cos, sin,
                                  eps=norm.eps, out=inst._scratch)
            # 跨层压缩状态更新：仅 self_attn 分支，且 η≠0 时才做（零初值完全跳过）
            if info[1] == "attn" and inst.state["eta_nonzero"] and inst.state["C"] is not None:
                d = mod.P_s.weight.dtype
                zp = out.mean(dim=1).to(d)
                s = mod.P_s(zp)
                dm = torch.tanh(mod.W_sm(s) + mod.W_m(inst.state["m"]) + mod.W_cm(inst.state["C"].to(d)))
                inst.state["m"] = inst.state["m"] + mod.eta.to(inst.state["m"].dtype) * dm.to(inst.state["m"].dtype)
            return out

        WM.modulate = fused_modulate
        self._patched.append((WM, "modulate", orig_modulate))
        self.set_short_circuit(mod.is_zero_init() and not dm.training)
        self.state["eta_nonzero"] = bool(torch.any(mod.eta != 0).item())
        return self

    def set_short_circuit(self, flag):
        self.state["short"] = bool(flag)

    def remove(self):
        for h in self._hooks: h.remove()
        self._hooks = []
        for obj, attr, fn in self._patched: setattr(obj, attr, fn)
        self._patched = []

    def zero(self):
        UAM.UAMInstaller.zero(self)

    def param_count(self):
        return self.mod.param_count()

    def save(self, path):
        torch.save({"mod": {k: v.cpu() for k, v in self.mod.state_dict().items()}}, path)

    def load(self, path):
        sd = torch.load(path, map_location="cpu")
        self.mod.load_state_dict(sd["mod"])
        self.state["eta_nonzero"] = bool(torch.any(self.mod.eta != 0).item())
        self.set_short_circuit(self.mod.is_zero_init() and not self.dm.training)


def install_default(dm, weights_dir, device=None, dtype=torch.float32):
    if not UAM._env_on("PYRAGATE_UAM_FUSED", False):
        return None, {"installed": False, "reason": "env"}
    inst = FusedUAMInstaller(dm, device=device, dtype=dtype)
    ckpt = os.path.join(str(weights_dir), "uam_adaln2.pt")
    if os.path.exists(ckpt):
        inst.load(ckpt)
    inst.install()
    return inst, {"installed": True, "params": inst.param_count(), "reason": "env"}
