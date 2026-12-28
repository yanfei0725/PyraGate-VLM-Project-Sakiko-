"""机制 D: 教师神经元结构迁移 -> SXPL 群体算子初始化 (无 SVD 包装).

教师 FFN:  y = W2 GELU(W1 x + b1) + b2,  W1 [H,d], W2 [d,H], H=14336
SXPL 群体算子: group_map [M,d] -> GELU -> 群耦合 A -> group_out [d,M]

迁移方法 (功能神经元分组, 不是逐位复制也不是 SVD):
  1. 按输入响应范数把 H 个教师隐藏神经元均匀分到 M=G*dg 个功能组。
  2. 组内 W1 行取均值作为 group_map 行; b1 取均值; W2 对应列求和作为 group_out 列。
  3. 群体耦合 A_f 初始化为单位阵(不做所有群体平均); 状态传播尺度初始化为 1。
  这样 step0 就是一个"结构化投影后的教师 FFN", 之后用 Value+Jacobian 精修。

★ 推理时计算图里只有 SXPL 群体算子和空间涟漪, 没有教师 FFN、没有 SVD 因子。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import sxpl_core as _SC


def install():
    """给 FunctionalRipple 加逐点非线性 + 可学习偏置; StateUpdate 改成线性尺度传播。"""
    if getattr(_SC, "_thesis_patched", False):
        return
    _SC._thesis_patched = True

    def fr_forward(self, x, cond=None, query_idx=None, kv_idx=None):
        b, n, d = x.shape
        g, dg = self.cfg.groups, self.cfg.group_dim
        z = self.group_map(x).reshape(b, n, g, dg)
        if hasattr(self, "map_bias"):
            z = z + self.map_bias.view(1, 1, g, dg).to(z.dtype)
        z = F.gelu(z, approximate="tanh")       # ★ 教师 GELU 的功能对应物
        a = self.a_base
        if cond is not None:
            c = cond if cond.ndim == 2 else cond.mean(dim=1)
            delta = self.cond_up(F.silu(self.cond_down(c))).reshape(b, g, g)
            a = a.unsqueeze(0) + delta
        if a.dim() == 3:
            zp = torch.einsum("bngd,bgh->bnhd", z, a)
        else:
            zp = torch.einsum("bngd,gh->bnhd", z, a)
        zpf = zp.reshape(b, n, g * dg)
        if query_idx is not None:
            xg = x.gather(1, query_idx.unsqueeze(-1).expand(-1, -1, d))
            zg = zpf.gather(1, query_idx.unsqueeze(-1).expand(-1, -1, g * dg))
            out = torch.zeros_like(x)
            out.scatter_(1, query_idx.unsqueeze(-1).expand(-1, -1, d), zg)
            y = self.group_out(out) if getattr(self, "skip_out", False) else self.out(self.group_out(out))
        else:
            y = self.group_out(zpf) if getattr(self, "skip_out", False) else self.out(self.group_out(zpf))
        if hasattr(self, "out_bias"):
            y = y + self.out_bias.view(1, 1, -1).to(y.dtype)   # 教师 b2
        return y

    def su_forward(self, q, p_sxpl):
        # 线性传播, 不做 LayerNorm(归一化会破坏教师输出的幅值与坐标)
        if not hasattr(self, "scale"):
            self.register_parameter("scale", nn.Parameter(torch.ones((), device=q.device, dtype=q.dtype)))
        return q + self.scale.to(q.dtype) * p_sxpl

    cc_orig = _SC.CrossDomainCoupling.forward

    def cc_forward(self, p_s, p_f, step=0):
        if getattr(self, "skip", False):
            # 迁移时群耦合权重精确置零 => ms=mf=1, ps=p_s, pf=p_f。
            # 原实现这里做 4 次 .item() GPU->CPU 同步(rho_s/rho_f/gamma_s/gamma_f),
            # 30 层 x CFG 双前向 = 240 次同步/步, 是出图慢 35 倍的主因。
            return p_s, p_f, {"rho_s": 1.0, "rho_f": 1.0, "gamma_s": 0.0,
                              "gamma_f": 0.0, "coupling_warmup": 1.0}
        return cc_orig(self, p_s, p_f, step=step)

    _SC.FunctionalRipple.forward = fr_forward
    _SC.StateUpdate.forward = su_forward
    _SC.CrossDomainCoupling.forward = cc_forward


def init_from_teacher(m, ffn, groups, group_dim, device, dtype):
    """把教师 FFN 的 W1/b1/W2/b2 结构迁移进 SXPL 群体算子。"""
    install()
    src = ffn.state_dict()
    w1 = src["net.0.proj.weight"].detach().float().cpu()
    b1 = src["net.0.proj.bias"].detach().float().cpu()
    w2 = src["net.2.weight"].detach().float().cpu()
    b2 = src["net.2.bias"].detach().float().cpu()
    h, d = w1.shape
    M = groups * group_dim
    # 按输入响应范数排序, 再均匀分到 M 组, 避免随机分组把强神经元挤在一起
    order = torch.argsort(w1.norm(dim=1), descending=True)
    gid = torch.empty(h, dtype=torch.long)
    gid[order] = torch.arange(h) % M
    w1g = torch.zeros(M, d)
    b1g = torch.zeros(M)
    w2g = torch.zeros(d, M)
    cnt = torch.zeros(M)
    for n in range(h):
        k = int(gid[n])
        w1g[k] += w1[n]
        b1g[k] += b1[n]
        w2g[:, k] += w2[:, n]
        cnt[k] += 1
    cnt = cnt.clamp_min(1)
    w1g /= cnt[:, None]
    b1g /= cnt

    fr = m.functional
    if not hasattr(fr, "map_bias"):
        fr.register_parameter("map_bias", nn.Parameter(torch.zeros(M, device=device, dtype=dtype)))
        fr.register_parameter("out_bias", nn.Parameter(torch.zeros(d, device=device, dtype=dtype)))
    with torch.no_grad():
        fr.group_map.weight.copy_(w1g.to(device=device, dtype=dtype))
        fr.map_bias.copy_(b1g.to(device=device, dtype=dtype))
        fr.group_out.weight.copy_(w2g.to(device=device, dtype=dtype))
        fr.out_bias.copy_(b2.to(device=device, dtype=dtype))
        # 群耦合单位阵: 每个功能群保持自己的教师神经元贡献
        fr.a_base.copy_(torch.eye(groups))
        fr.out.weight.copy_(torch.eye(d, device=device, dtype=dtype))
        # 空间涟漪默认 0; 状态传播尺度=1
        m.spatial.out.weight.zero_()
        # 群间耦合起点精确置零: 教师 FFN 没有这层随机调制,
        # 权重保留但输出为 0, 训练时可逐步打开成为真正的 SXPL 特化。
        m.coupling.s_from_f.weight.zero_()
        m.coupling.f_from_s.weight.zero_()
        if not hasattr(m.update, "scale"):
            m.update.register_parameter(
                "scale", nn.Parameter(torch.ones((), device=device, dtype=dtype)))
        m.update.scale.fill_(1.0)
        m.update.log_alpha.fill_(1.0)   # softplus≈1.313, 训练中可自由调
    return m


def build_full(cfg, hidden, groups, device, dtype):
    """构造满容量 SXPL 学生骨架(不加载教师权重), 供 ckpt 恢复使用。"""
    install()
    from sxpl_core import SXPLCore
    m = SXPLCore(cfg).to(device, dtype)
    m.spatial.skip = True   # spatial.out 恒零 -> 跳过 27 次移位卷积
    m.coupling.skip = True  # 耦合权重为零 -> 跳过 4 次 .item() GPU 同步
    fr = m.functional
    fr.skip_out = True   # out=I, 跳过一次 bf16 matmul 与舍入
    fr.cfg.group_dim = hidden // groups
    fr.group_map = nn.Linear(cfg.dim, hidden, bias=False).to(device=device, dtype=dtype)
    fr.group_out = nn.Linear(hidden, cfg.dim, bias=False).to(device=device, dtype=dtype)
    if not hasattr(fr, "map_bias"):
        fr.register_parameter("map_bias", nn.Parameter(torch.zeros(hidden, device=device, dtype=dtype)))
        fr.register_parameter("out_bias", nn.Parameter(torch.zeros(cfg.dim, device=device, dtype=dtype)))
    if not hasattr(m.update, "scale"):
        m.update.register_parameter(
            "scale", nn.Parameter(torch.ones((), device=device, dtype=dtype)))
    return m


def init_from_teacher_full(m, ffn, groups, device, dtype):
    """满容量结构迁移: 教师全部隐藏神经元成为 SXPL 功能群单元, 不降秩.

    计算仍由 SXPL 群体算子完成 (group_map -> GELU -> 群耦合 A_f -> group_out),
    保留空间涟漪与状态传播; 只是把功能群维度开到教师 FFN 的隐藏宽度, 这样
    step0 就继承教师功能, 之后训练让相邻群耦合/空间涟漪逐步接管。
    ★ 不是 SVD 分解再乘回: 推理计算图里没有教师 FFN、没有因子矩阵。
    """
    install()
    src = ffn.state_dict()
    w1 = src["net.0.proj.weight"].detach().to(device=device, dtype=dtype)
    b1 = src["net.0.proj.bias"].detach().to(device=device, dtype=dtype)
    w2 = src["net.2.weight"].detach().to(device=device, dtype=dtype)
    b2 = src["net.2.bias"].detach().to(device=device, dtype=dtype)
    h, d = w1.shape
    assert h % groups == 0, f"hidden {h} 不能被 groups {groups} 整除"
    fr = m.functional
    fr.cfg.group_dim = h // groups
    fr.group_map = nn.Linear(d, h, bias=False).to(device=device, dtype=dtype)
    fr.group_out = nn.Linear(h, d, bias=False).to(device=device, dtype=dtype)
    if not hasattr(fr, "map_bias"):
        fr.register_parameter("map_bias", nn.Parameter(torch.zeros(h, device=device, dtype=dtype)))
        fr.register_parameter("out_bias", nn.Parameter(torch.zeros(d, device=device, dtype=dtype)))
    with torch.no_grad():
        fr.group_map.weight.copy_(w1)
        fr.map_bias.copy_(b1)
        fr.group_out.weight.copy_(w2)
        fr.out_bias.copy_(b2)
        fr.a_base.copy_(torch.eye(groups, device=device, dtype=dtype))
        fr.out.weight.copy_(torch.eye(d, device=device, dtype=dtype))
        m.spatial.out.weight.zero_()
        # 群间耦合起点精确置零: 教师 FFN 没有这层随机调制,
        # 权重保留但输出为 0, 训练时可逐步打开成为真正的 SXPL 特化。
        m.coupling.s_from_f.weight.zero_()
        m.coupling.f_from_s.weight.zero_()
        if not hasattr(m.update, "scale"):
            m.update.register_parameter(
                "scale", nn.Parameter(torch.ones((), device=device, dtype=dtype)))
        m.update.scale.fill_(1.0)
    return m
