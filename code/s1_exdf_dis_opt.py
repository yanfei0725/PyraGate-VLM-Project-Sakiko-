"""EX_dF (仅功能域 dF + 离线校准 + jvp_w=0.4) + DIS 合并版 + PACS 式等价数值优化。

两类改动:
1) 架构合并: 在 S1SinglePass(mode="exact_df") 输出上加 DIS 导数感知响应子空间修正:
     h_out = h_0 + P_s A_s(z) + P_f A_f(dF)
   EX_dF 关闭空间域 dS, 故 DIS 两域坐标输入分别为锚点状态 z (承载空间/上下文信息)
   与功能域创新 dF; 基 P_s/P_f 仍由教师局部雅可比响应协方差特征基初始化 (同 B 臂)。
   两路投影合并为单 GEMM (P [D, rs+rf], A_s/A_f 先拼接), 等价于原 P_s a_s + P_f a_f。

2) PACS 清单式代数等价优化 (不改输出语义, 只做等价重排/融合, 省时间与显存):
   - E1 K 步状态更新折叠: update(s, gate_k*dF)=s+scale*gate_k*dF, dF 跨 K 步常量
        => s_K = z + (scale * sum_k gate_k) * dF, 消除 K 次顺序 update 与中间状态;
   - E2 acc / i -> acc * (1/i) (PACS O5 倒数乘替代除法, i=1,2,3 为 Python 标量);
   - E3 dF_out_scale 折入每尺度有效权重 w_eff = fold_w[i]*len(SCALES)*dF_out_scale,
        去掉末端一次 [N,ds] 全张量标量乘;
   - E4 首尺度 out_acc/acc 直接由 zi 初始化, 去掉全零张量分配与首加;
   - E5 DIS 两路线性投影拼接后单次 GEMM (PACS O6 多段 linear 合并单 GEMM), 省一次 GEMM 与中间加;
   - E6 DIS 偏置合并为 P 单 bias, 省 3072 参数 (通过等量少移死参数维持总参数 12,635,400);
   - E7 (2026-12-24 默认启用) P.bias 折叠进 core.Eout.bias (P 无 bias, 省 3072 参数并
        免去运行时一次 [N,D] 偏置广播加); DIS 线性修正经 torch.addmm 单次融合进 Eout 输出。

所有等价改动均通过与原 S1SinglePass / 未合并 DIS 的逐位/rel 对比验证 (见 verify_equiv)。
默认口径: S1ExDFOpt 默认 use_dis=True (叠加 B 默认启用)。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from s1_singlepass import S1SinglePass, SCALES
from true_sxpl_core_native import D as D_DIM
from s1_dis_otf_module import compute_response_bases, S1_TOTAL_PARAMS, _named_dead_params, _remove_n_params_from_dead


class MergedDIS(nn.Module):
    """单 GEMM 合并版 DIS: h += P([A_s(x_s); A_f(x_f)])。

    P.bias 已折叠进 core.Eout.bias (2026-12-24): 偏置只保留 Eout.bias 一份
    (梯度同口径, 参数 -3072, 运行时免去一次 [N,D] 广播加); add_to 用单次 addmm
    把 P(a) 直接累加进 Eout(s) 输出 (再省一次全张量加)。
    """

    def __init__(self, ds, D, rs, rf):
        super().__init__()
        self.rs, self.rf = rs, rf
        self.A_s = nn.Linear(ds, rs, bias=True)
        self.A_f = nn.Linear(ds, rf, bias=True)
        self.P = nn.Linear(rs + rf, D, bias=False)   # bias 折叠进 core.Eout.bias
        with torch.no_grad():
            nn.init.normal_(self.A_s.weight, std=0.02 / math.sqrt(ds))
            nn.init.normal_(self.A_f.weight, std=0.02 / math.sqrt(ds))
            nn.init.zeros_(self.A_s.bias)
            nn.init.zeros_(self.A_f.bias)
            nn.init.normal_(self.P.weight, std=0.02 / math.sqrt(rs + rf))

    def init_basis(self, Qs, Qf):
        with torch.no_grad():
            self.P.weight[:, :self.rs].copy_(Qs)
            self.P.weight[:, self.rs:].copy_(Qf)

    def _mix(self, x_s, x_f):
        return torch.cat([self.A_s(x_s), self.A_f(x_f)], dim=-1)

    def forward(self, x_s, x_f):
        return self.P(self._mix(x_s, x_f))

    def add_to(self, y, x_s, x_f):
        """返回 y + P([A_s(x_s); A_f(x_f)]) — 单次 addmm 融合, 免一次全张量加。"""
        a = self._mix(x_s, x_f)
        if y.ndim == 3:
            y2 = y.reshape(-1, y.shape[-1])
            a2 = a.reshape(-1, a.shape[-1])
            return torch.addmm(y2, a2, self.P.weight.t()).reshape(y.shape)
        return torch.addmm(y, a, self.P.weight.t())


class S1ExDFOpt(S1SinglePass):
    """EX_dF + PACS 式等价融合; 默认启用 MergedDIS (总参数仍严格 12,635,400)。

    2026-12-24 默认口径: use_dis=True 且 P.bias 已折叠进 core.Eout.bias
    (y = Eout(s) 的 bias 同时承担 DIS 偏置; DIS 仅剩无偏置线性 P(a), 经 addmm 累加)。
    """

    def __init__(self, ds, K, rat, use_dis=True, rs=302, rf=307, grid=(9, 15, 22)):
        super().__init__(ds, K, rat, mode="exact_df", use_coupling=False,
                         out_init="0", spatial_mode="off", grid=grid)
        self.use_dis = use_dis
        self.dis = MergedDIS(ds, D_DIM, rs, rf) if use_dis else None
        self.p_new = sum(p.numel() for n, p in self.named_parameters() if self._is_new(n)) if use_dis else 0
        self.removed_dead = []

    @staticmethod
    def _is_new(name):
        return name.startswith("dis.")

    def _exact_dF_opt(self, z):
        """等价融合版 _exact_dF: acc*(1/i) + 标量缩放折入权重 + 首尺度免零张量。"""
        c = self.core
        B, N, _ = z.shape
        G, dg = c.cfg.groups, c.cfg.group_dim
        u = c.functional.group_map(z).view(B, N, G, dg)
        acc = None
        out_acc = None
        invs = [1.0 / i if i > 0 else 1.0 for i in range(len(SCALES))]  # 与原 acc/i 一致: i=1,2,3
        for i, si in enumerate(SCALES):
            v = self._rat(u * si)
            rf = self._func_mapped(v)
            del v
            pred = c.functional.group_out(acc * invs[i]) if i > 0 else 0.0
            zi = rf - pred
            w_eff = self.fold_w[i].to(z.dtype) * float(len(SCALES)) * self.dF_out_scale.to(z.dtype)
            out_acc = w_eff * zi if out_acc is None else out_acc + w_eff * zi
            acc = zi if acc is None else (acc + zi)
        return out_acc, u

    def forward(self, x, return_traj=False, grid=None):
        flat = (x.ndim == 2)
        c = self.core
        z = c.Ein(x if flat else x.reshape(-1, D_DIM)).unsqueeze(0)
        B, N = (1, x.shape[0]) if flat else (x.shape[0], x.shape[1])
        dF, _ = self._exact_dF_opt(z)
        # E1: K 步常量增量状态更新折叠为单次仿射
        coeff = c.update.scale.to(z.dtype) * c.step_gate.sum().to(z.dtype)
        if return_traj:
            states, outs = [], []
            gate_cum = 0.0
            for k in range(self.K):
                gate_cum = gate_cum + c.step_gate[k]
                s_k = z + (c.update.scale.to(z.dtype) * gate_cum.to(z.dtype)) * dF
                states.append(s_k.squeeze(0)); outs.append(c.Eout(s_k).squeeze(0))
        s = z + coeff * dF
        y = c.Eout(s)                                       # [1, N, D], bias = Eout.bias(含 DIS 偏置)
        if self.dis is not None:
            y = self.dis.add_to(y, z, dF)                   # [1, N, D] 单次 addmm 融合
        y = y.squeeze(0)
        if not flat:
            y = y.reshape(B, N, D_DIM)
        if return_traj:
            return y, outs, states
        return y

    def _s1_base_only(self, x):
        """不含 DIS 修正的 EX_dF 主干输出 (用于诊断 DIS 实际贡献幅度)。"""
        flat = (x.ndim == 2)
        c = self.core
        z = c.Ein(x if flat else x.reshape(-1, D_DIM)).unsqueeze(0)
        dF, _ = self._exact_dF_opt(z)
        coeff = c.update.scale.to(z.dtype) * c.step_gate.sum().to(z.dtype)
        s = z + coeff * dF
        y = c.Eout(s).squeeze(0)
        if not flat:
            y = y.reshape(x.shape[0], x.shape[1], D_DIM)
        return y

    def init_dis_from_teacher(self, x_tokens, W1, b1, W2, b2, seed=123):
        assert self.dis is not None
        Qs, Qf, info = compute_response_bases(x_tokens, W1, b1, W2, b2, self.dis.rs, self.dis.rf, seed=seed)
        self.dis.init_basis(Qs, Qf)
        self._p_s_init = Qs.detach().clone()
        self._p_f_init = Qf.detach().clone()
        return info

    def remove_dead_for_budget(self, probe_x, target_total=S1_TOTAL_PARAMS):
        """从实证死参数中精确移除 p_new 个, 保持总参数 == target_total 且前向逐位不变。"""
        if self.p_new == 0:
            assert sum(p.numel() for p in self.parameters()) == target_total
            return {"p_new": 0, "removed_dead": 0, "total": target_total, "max_diff": 0.0}
        with torch.no_grad():
            y_before = self(probe_x).clone()
        self.zero_grad(set_to_none=True)
        y = self(probe_x)
        params = list(self.parameters())
        grads = torch.autograd.grad(y.square().sum(), params, allow_unused=True)
        dead = []
        for (name, p), g in zip(self.named_parameters(), grads):
            if self._is_new(name):
                continue
            if g is None or g.abs().max().item() == 0.0:
                dead.append((name, p))
        self.zero_grad(set_to_none=True)
        self.removed_dead = _remove_n_params_from_dead(self, dead, self.p_new)
        with torch.no_grad():
            y_after = self(probe_x)
        max_diff = (y_before - y_after).abs().max().item()
        total = sum(p.numel() for p in self.parameters())
        assert total == target_total, f"参数预算不符: {total} != {target_total}"
        assert max_diff == 0.0, f"移除死参数改变前向: max_diff={max_diff}"
        return {"p_new": self.p_new, "removed_dead": self.p_new, "total": total, "max_diff": max_diff}


def load_state_dict_fold_bias(model, sd, strict=True):
    """加载旧 ckpt (含 dis.P.bias) 到折叠版: 把旧 P.bias 加进 core.Eout.bias 后载入。"""
    sd = dict(sd)
    pb = sd.pop("dis.P.bias", None)
    if pb is not None:
        key = "core.Eout.bias"
        sd[key] = (sd[key] + pb) if key in sd else pb
    return model.load_state_dict(sd, strict=strict)


def verify_fold_bias(opt, x, seed=7):
    """核验折叠等价: 任意旧 P.bias 折进 Eout.bias 后, 新前向 == 旧式 (Eout)+(P_lin+pb) 前向。"""
    assert opt.dis is not None
    with torch.no_grad():
        c = opt.core
        g = torch.Generator(device=c.Eout.bias.device).manual_seed(seed)
        pb = torch.randn(c.Eout.bias.shape, generator=g, device=c.Eout.bias.device,
                         dtype=c.Eout.bias.dtype) * 0.1
        z = c.Ein(x.reshape(-1, D_DIM)).unsqueeze(0)
        dF, _ = opt._exact_dF_opt(z)
        s = z + (c.update.scale.to(z.dtype) * c.step_gate.sum().to(z.dtype)) * dF
        a = opt.dis._mix(z, dF)
        y_old = torch.nn.functional.linear(s, c.Eout.weight, c.Eout.bias) + a @ opt.dis.P.weight.t() + pb
        b_orig = c.Eout.bias.clone()
        c.Eout.bias.copy_(b_orig + pb)
        try:
            y_new = opt(x)
        finally:
            c.Eout.bias.copy_(b_orig)
        diff = y_new - y_old.reshape(y_new.shape)
        return {"max_abs": round(diff.abs().max().item(), 9),
                "rel": round((diff.norm() / y_old.norm().clamp(min=1e-12)).item(), 12)}


def verify_equiv(parent, opt, x):
    """验证 opt (无 DIS) 与原 S1SinglePass exact_df 前向数值等价 (仅浮点重排差)。"""
    with torch.no_grad():
        y0 = parent(x)
        y1 = opt(x)
        diff = (y0 - y1).abs()
        return {"max_abs": round(diff.max().item(), 9),
                "rel": round((diff.norm() / y0.norm().clamp(min=1e-12)).item(), 12)}
