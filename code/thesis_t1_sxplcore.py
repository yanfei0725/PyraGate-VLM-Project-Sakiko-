"""T1 对比实验: 用原始 SXPL Core (继任者本体) 替代 SCOB 做 FFN 功能迁移。

用户核心问题: SXPL-X(SCOB)学不会教师FFN深层行为(rel 0.82), 
原始SXPL的SXPLCore(SpatialRipple+FunctionalRipple+Coupling)是不是更合适?
这个实验在同样的 L7 最难层上对比, 判据 value_rel。

SXPLCore: [B,N,D]+grid -> 同形更新, 专门为"学 FFN 行为"设计的 shadow。
"""
import argparse
import math
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ = Path(__file__).resolve().parents[2]
SXPL_REPO = Path("K:/ai/2026-12-01-16-45-03/sxpl_repo")
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(SXPL_REPO / "src"))
import sxpl_core as SC
from sxpl_core import SXPLCore, SXPLConfig

DEV = torch.device("cuda", 0)
DT = torch.bfloat16


# --- ROCm/MIOpen 规避: Conv3d 在本机不可用, 用移位加权做逐通道等价卷积 ---
# 只改计算方式, 权重仍是原始 dwconv.weight [D,1,k,k,k], 梯度照常回传.
def _spatial_forward_no_conv3d(self, x, space_mask=None, grid=None):
    if x.ndim == 3:
        if grid is None:
            raise ValueError("SpatialRipple 输入 [B,N,D] 时必须提供 grid=(F,H,W)")
        b, n, d = x.shape
        f, h, w = grid
        if n != f * h * w:
            raise ValueError(f"N={n} != F*H*W={f*h*w}")
        x5 = x.reshape(b, f, h, w, d)
        flat = True
    elif x.ndim == 5:
        x5 = x
        b, f, h, w, d = x5.shape
        flat = False
    else:
        raise ValueError(f"SpatialRipple 输入形状非法 {tuple(x.shape)}")
    if getattr(self, "skip", False):
        # 满容量迁移时 spatial.out=0, p_s 恒为 0; 27 次移位卷积纯浪费
        z = torch.zeros_like(x5)
        return z.reshape(b, f*h*w, d) if flat else z
    k = int(self.cfg.kernel)
    pad = k // 2
    xc = x5.permute(0, 4, 1, 2, 3)  # [B,D,F,H,W]
    xp = F.pad(xc, (pad, pad, pad, pad, pad, pad))
    wt = self.dwconv.weight[:, 0]  # [D,k,k,k]
    y5d = None
    for i in range(k):
        for j in range(k):
            for l in range(k):
                term = xp[:, :, i:i+f, j:j+h, l:l+w] * wt[:, i, j, l].view(1, d, 1, 1, 1)
                y5d = term if y5d is None else y5d + term
    y = y5d.permute(0, 2, 3, 4, 1)
    y = self.out(y)
    if space_mask is not None:
        m = space_mask
        if m.ndim == 4:
            m = m.unsqueeze(-1)
        y = y * m.to(y.dtype)
    return y.reshape(b, f*h*w, d) if flat else y


SC.SpatialRipple.forward = _spatial_forward_no_conv3d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=7)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--mb", type=int, default=2)
    ap.add_argument("--lambda-j", type=float, default=0.05)
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--group-dim", type=int, default=64)
    ap.add_argument("--open-init", action="store_true",
                    help="打开 SXPL step-0 恒等零初值: alpha=softplus(0), out 小正态初始化。"
                         "功能迁移阶段教师支架负责 alpha=0, 学生不需要恒等起点")
    ap.add_argument("--coord", action="store_true",
                    help="功能坐标自由度: 恒等残差换成可学习 q_map(单位阵初始化)")
    ap.add_argument("--no-residual", action="store_true",
                    help="直接用 SXPL 传播增量 alpha*LN(P) 作为 FFN 输出, 去掉固定 +x")
    ap.add_argument("--ripple-act", choices=["none", "gelu", "silu", "tanh"], default="none",
                    help="FunctionalRipple 群体传播逐点非线性(默认 none=原始 SXPLCore)")
    ap.add_argument("--from-teacher", action="store_true",
                    help="机制D: 教师功能神经元分组迁移进 SXPL 群体算子(权重迁移, 非SVD包装)")
    ap.add_argument("--from-teacher-full", action="store_true",
                    help="机制D满容量: 不降秩, 教师全部隐藏神经元装入 SXPL 功能群")
    ap.add_argument("--init-ckpt", default="",
                    help="从迁移 ckpt 独立续训(教师完全脱离, 只作 no_grad 目标)")
    ap.add_argument("--log-every", type=int, default=300)
    ap.add_argument("--out", default="outputs/theseus/thesis_sxplcore")
    a = ap.parse_args()

    print(f"[SXPLCore-T1] layer={a.layer} steps={a.steps} lr={a.lr} "
          f"groups={a.groups} λj={a.lambda_j} open_init={a.open_init} coord={a.coord}", flush=True)
    s = torch.load(PROJ / "outputs/theseus/shadow10/samples_onpolicy.pt",
                   map_location="cpu", weights_only=False, mmap=True)
    xall = torch.stack([s[k][0][a.layer] for k in range(len(s))])  # [N,1344,3072]
    print(f"[data] {tuple(xall.shape)}", flush=True)

    import sample_official_wan as W  # 仅本训练实验脚本需要；公开运行时只取 _spatial_forward_no_conv3d
    tr, _, _, _ = W.build_transformer(DT)
    blocks = [m for m in tr.modules() if m.__class__.__name__ == "WanTransformerBlock"]
    ffn_t = blocks[a.layer].ffn.eval().requires_grad_(False).to(DEV, DT)

    # SXPLCore: 输入 [B,N,D] + grid=(F,H,W). 1344 = F*H*W, 用 F=4,H=12,W=28 (4*12*28=1344)
    cfg = SXPLConfig(dim=3072, groups=a.groups, group_dim=a.group_dim, enabled=True)
    if a.coord:
        from sxplcoord import CoordSXPLCore
        m = CoordSXPLCore(cfg).to(DEV, DT).train()
        core = m.core
    else:
        m = SXPLCore(cfg).to(DEV, DT).train()
        core = m
    if a.init_ckpt:
        import sxpl_teacher_init as STI
        td = torch.load(PROJ / a.init_ckpt, map_location="cpu", weights_only=False)
        meta = td["cfg"]
        cfg_i = SXPLConfig(dim=int(meta["dim"]), groups=int(meta["groups"]),
                           group_dim=64, enabled=True)
        m = STI.build_full(cfg_i, int(meta["hidden"]), int(meta["groups"]), DEV, DT)
        m.load_state_dict(td["state_dict"], strict=True)
        m.to(DEV, DT).train()
        a.no_residual = True   # 与迁移 ckpt 的输出口径一致
        print(f"[SXPL-X] independent continuation from {a.init_ckpt} "
              f"(teacher detached, rel_start={td.get('rel', 0):.5f})", flush=True)
    elif a.from_teacher or a.from_teacher_full:
        import sxpl_teacher_init as STI
        STI.install()
        if a.from_teacher_full:
            STI.init_from_teacher_full(m, ffn_t, a.groups, DEV, DT)
            print("[SXPL-X] teacher FULL-capacity functional groups -> SXPL operators (no rank cut)",
                  flush=True)
        else:
            STI.init_from_teacher(m, ffn_t, a.groups, a.group_dim, DEV, DT)
            print("[SXPL-X] teacher functional-neuron groups migrated into SXPL operators", flush=True)
    if a.open_init and not a.from_teacher:
        with torch.no_grad():
            # 教师支架接管 alpha=0, 学生端不再需要 step-0 恒等;
            # 打开 alpha 与两路 out, 否则 zero-init 把输出梯度掐死(实测30步 rel 几乎不动).
            core.update.log_alpha.fill_(0.0)
            for p in (core.spatial.out.weight, core.functional.out.weight):
                nn.init.normal_(p, mean=0.0, std=0.02)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr)
    # 真实网格: vae /16 -> (28,48), patch_size(1,2,2) -> F=4,H=14,W=24, 4*14*24=1344
    grid = (4, 14, 24)
    if a.ripple_act != "none":
        import sxplcore_act
        sxplcore_act.install(a.ripple_act)
        print(f"[SXPL-X] FunctionalRipple activation = {a.ripple_act}", flush=True)

    def sxpl_forward(xb):
        # xb: [b,1,1344,d] -> [b,1344,d] -> SXPLCore
        y = m(xb.squeeze(1), grid=grid)
        if a.no_residual:
            # SXPL 传播增量本身就是 FFN 输出, 不再被迫先抵消 x
            y = y - xb.squeeze(1)
        return y.unsqueeze(1)

    with torch.no_grad():
        xb = xall[:8].to(DEV).unsqueeze(1)
        yt = ffn_t(xb.squeeze(1)).unsqueeze(1)
        ys = sxpl_forward(xb)
        r0 = ((ys.float()-yt.float()).norm()/yt.float().norm()).item()
    print(f"[SXPLCore-T1] start rel={r0:.5f}", flush=True)

    t0 = time.time(); dts = []
    for step in range(a.steps):
        st = time.perf_counter()
        lr_now = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi*step/a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr_now
        idx = torch.randint(0, len(xall), (a.mb,))
        xb = xall[idx].to(DEV).unsqueeze(1).requires_grad_(True)
        with torch.no_grad():
            yt = ffn_t(xb.detach().squeeze(1)).unsqueeze(1)
        ys = sxpl_forward(xb)
        loss_v = F.mse_loss(ys.float(), yt.float())
        loss_j = torch.zeros((), device=DEV)
        if a.lambda_j > 0:
            v = torch.randn_like(yt)
            with torch.enable_grad():
                xt = xb.detach().requires_grad_(True)
                yt_g = ffn_t(xt.squeeze(1)).unsqueeze(1)
                g_t = torch.autograd.grad(yt_g, xt, v, retain_graph=False,
                                          allow_unused=True)[0]
            ys_g = sxpl_forward(xb)
            g_s = torch.autograd.grad(ys_g, xb, v, retain_graph=False,
                                      allow_unused=True)[0]
            if g_t is not None and g_s is not None:
                loss_j = F.mse_loss(g_s.float(), g_t.float())
        loss = loss_v + a.lambda_j*loss_j
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        dts.append(time.perf_counter()-st)
        if (step+1) % a.log_every == 0:
            with torch.no_grad():
                xb8 = xall[:8].to(DEV).unsqueeze(1)
                yt8 = ffn_t(xb8.squeeze(1)).unsqueeze(1)
                ys8 = sxpl_forward(xb8)
                rel = ((ys8.float()-yt8.float()).norm()/yt8.float().norm()).item()
            med = sorted(dts)[len(dts)//2]
            print(f"[SXPLCore-T1] step{step+1} lr={lr_now:.2e} "
                  f"Lv={loss_v.item():.4f} Lj={loss_j.item():.4f} "
                  f"rel={rel:.4f} dt={med:.3f}s", flush=True)

    with torch.no_grad():
        xb8 = xall[:8].to(DEV).unsqueeze(1)
        yt8 = ffn_t(xb8.squeeze(1)).unsqueeze(1)
        ys8 = sxpl_forward(xb8)
        r_end = ((ys8.float()-yt8.float()).norm()/yt8.float().norm()).item()
    print(f"[SXPLCore-T1] DONE layer={a.layer} rel {r0:.5f}->{r_end:.5f} "
          f"(SCOB基线 L7=0.82) elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
