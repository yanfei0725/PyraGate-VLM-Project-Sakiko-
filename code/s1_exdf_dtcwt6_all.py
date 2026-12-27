"""用自研 DTCWT6 替代 HDW-SR 的 2D-IDWT 高频引导, 全叠到恢复结构的 S1ExDFOpt 上 (2026-12-24)。

用户 12-24 指令: 不跑大对照, 只跑 2 个臂 (基线用已有未开基线 0.27162/0.27281/0.88380 参照);
用自研 DTCWT6 替代 HDW-SR 的 2D-DWT/2D-IDWT 直接测。

替换口径 (诚实边界):
- HDW-SR: 3 级 Haar 2D-DWT -> 高频子带引导 -> 2D-IDWT 合成重建。
- 本实现: 自研 `nextgen/p6/amfr/dtcwt6.py` DirectionalComplexBank (6 方向 15/45/75/105/135/165°
  复值 Gabor 带通) 提取六方向 (re, im) 子带, 经 DTB 精神动态阈值软掩码筛选显著方向高频,
  再用可学合成滤波层 (1x1 conv 把 6*2=12 路子带合回通道平面) 承担 IDWT 的"子带->特征重建"职责。
  注: DTCWT6 为 Gabor 近似带通非正交变换, 无严格解析逆变换, 故以学习合成层替代 IDWT 的重建职能。
  作用在 FFN 槽输出残差上 (对应 HDW-SR "只对残差图扩散" 的残差聚焦), 零初值门控 step0 严格透传。

臂 (BLAPO 默认 + 标量/小参数 AdamW FP32; 200 步; lr=1.6e-2; jvp_w=0.4; NTOK=504):
  A: struct+DTCWT6       = 恢复 SpatialRipple/CrossDomainCoupling + DTCWT6 高频引导模块
  B: ALL_DTCWT6          = A + DCT频带loss(低频对齐辅助, probe定权) + Dispersive + Self Forcing on-policy
  参照(未开基线, 不重复跑): BASE_fold 200步 id=0.27162 ood=0.27281 jvp=0.88380/0.88385, 12,635,400/层。

用法:
  HIP_VISIBLE_DEVICES=1 PYTORCH_ALLOC_CONF=expandable_segments:True \
  PYTHONPATH="<K_ROOT>/ai/_engines/_bridge/pyragate/model;<K_ROOT>/ai/_engines/_bridge/pyragate/tools;<K_ROOT>/ai/_engines/_bridge/SNOR-optimizer" \
  /k/ComfyUI-rocm/venv/Scripts/python.exe -u tools/theseus_full_20261222_1658/s1_exdf_dtcwt6_all.py [--smoke] [--steps 200]
"""
import os
os.environ["PYRAGATE_NG_FUSED_DELTA"] = "0"
os.environ["PYRAGATE_NG_NATIVE_FAST"] = "0"

import sys, json, time, math, statistics, types, argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jvp as jvp_fn

from _kpath import kroot
_KR = kroot()
sys.path.insert(0, _KR + "/ComfyUI-rocm/ComfyUI")
sys.path.insert(0, _KR + "/ai/_engines/_bridge/pyragate/tools")
sys.path.insert(0, _KR + "/ai/_engines/_bridge/pyragate")
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, _KR + "/ai/_engines/_bridge/SNOR-optimizer")

import teacher_generator as TG
from safetensors import safe_open
from ragx2_l14 import DEV, gelu_tanh_derivs
from behavior_migration_l14 import load_rat
from e4_real import load_ctx, D, Ls, chain_forward
from s1_dis_otf_module import S1_TOTAL_PARAMS
from sflo_lite import loss_freq_energy
import snor.r4_blapo as _r4m
assert "SNOR-optimizer" in _r4m.__file__.replace("\\", "/"), f"BLAPO 来源错误: {_r4m.__file__}"
from snor.r4_blapo import BLAPO, build_blapo_groups
from nextgen.p6.amfr.dtcwt6 import DirectionalComplexBank
from s1_exdf_struct_all import S1ExDFStruct, sample_tokens, dispersive_loss, NTOK, F_FRAMES, FRAME_LEN

OUT = Path("outputs/theseus/lp_nbr_r/mjm/icv")
CKPT_DIR = OUT / "ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
C_CH = 64
BUDGET = S1_TOTAL_PARAMS + 3_000_000
REF_BASE = {"id": 0.27162, "ood": 0.27281, "jvp_id": 0.88380, "jvp_ood": 0.88385,
            "params_layer": S1_TOTAL_PARAMS, "note": "已有未开基线(冻结主线 BASE_fold 200步, 不重复跑)"}


def group_u(core_model, z):
    """功能群表征 u = group_map(z), 形状 [B,N,G,dg] (与 _exact_dF_opt 返回一致)。"""
    c = core_model.core
    B, N = z.shape[0], z.shape[1]
    zc = c.Ein(z)   # group_map 作用在 Ein 压缩后的 ds 维状态上 (与 _exact_dF_opt 一致)
    return c.functional.group_map(zc).view(B, N, c.cfg.groups, c.cfg.group_dim)


def token_to_spatial(y):
    """[B,N,D] -> (img [B,D,Fl,Hl,Wl]? 用 2D 平面 [B,D,H,W], meta) 支持 N=504(9x7x8) 与 N=2970(9x15x22)。"""
    b, n, d = y.shape
    if n == 2970:
        fl, hl, wl = 9, 15, 22
    elif n == 504:
        fl, hl, wl = 9, 7, 8
    else:
        fl, hl, wl = 1, 1, n
    # 单帧内 2D 平面 [B, D, Hl, Wl], 帧维合并进通道 (只影响 c_ch 划分; 这里对每帧分别处理太费, 直接合并 H*W 维?
    # 为保持真实空间邻域, 对每帧单独做: reshape [B*fl, D, hl, wl]
    return y.reshape(b, fl, hl, wl, d).permute(0, 1, 4, 2, 3).reshape(b * fl, d, hl, wl), (b, fl, hl, wl, d)


def spatial_to_token(img, meta):
    b, fl, hl, wl, d = meta
    return img.reshape(b, fl, d, hl, wl).permute(0, 1, 3, 4, 2).reshape(b, fl * hl * wl, d)


class DTCWT6Guide(nn.Module):
    """自研 DTCWT6 六方向高频提取 + 动态阈值软掩码 + 学习合成层(替代 2D-IDWT) 的残差高频引导。

    step0: g_hf=0 -> delta=0, 严格透传。
    """
    def __init__(self, d=D, c_ch=C_CH, k=5):
        super().__init__()
        self.d, self.c_ch = d, c_ch
        self.down = nn.Linear(d, c_ch)
        self.up = nn.Linear(c_ch, d)
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(d)); nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, std=0.02 / math.sqrt(c_ch)); nn.init.zeros_(self.up.bias)
        self.bank = DirectionalComplexBank(kernel_size=k, directions=(15, 45, 75, 105, 135, 165))
        # 学习合成层: 6 方向 x (re,im) x c_ch 通道 -> c_ch 通道 (替代 IDWT 合成)
        self.synth = nn.Conv2d(12 * c_ch, c_ch, kernel_size=1, bias=False)
        nn.init.normal_(self.synth.weight, std=0.02 / math.sqrt(12 * c_ch))
        self.g_hf = nn.Parameter(torch.zeros(1))
        self.dirs = self.bank.directions

    def forward(self, y):
        # 先在 token 域降维到 c_ch 通道, 再排成帧内 2D 平面 [B*fl, c_ch, hl, wl]
        tok_s = self.down(y)                                  # [B, N, c_ch]
        b, n = tok_s.shape[0], tok_s.shape[1]
        fl, hl, wl = (9, 15, 22) if n == 2970 else ((9, 7, 8) if n == 504 else (1, 1, n))
        meta = (b, fl, hl, wl, self.c_ch)
        s = tok_s.reshape(b, fl, hl, wl, self.c_ch).permute(0, 1, 4, 2, 3).reshape(b * fl, self.c_ch, hl, wl)
        s2 = s / (s.float().pow(2).mean(dim=(2, 3), keepdim=True).sqrt() + 1e-6)  # 归一化使阈值尺度稳定
        masked_planes = []
        for dth in self.dirs:
            re, im = self.bank(s2, dth)
            a = (re.pow(2) + im.pow(2) + 1e-12).sqrt()
            # DTB 精神: 动态阈值软掩码 (每方向按自身幅度分布自适应阈值, 可微)
            thr = a.detach().mean(dim=(2, 3), keepdim=True)
            sc = a.detach().std(dim=(2, 3), keepdim=True) + 1e-6
            m = torch.sigmoid((a - thr) / sc)
            masked_planes.extend([re * m, im * m])
        syn = self.synth(torch.cat(masked_planes, dim=1))     # 合成回 c_ch 平面
        delta_plane = syn + s                                 # 合成高频 + 保留低频
        dflat = delta_plane.reshape(b, fl, self.c_ch, hl, wl).permute(0, 1, 3, 4, 2).reshape(b, n, self.c_ch)
        return self.up(dflat).to(y.dtype), self.g_hf


class StudentAll(nn.Module):
    """冻结主线 S1ExDFOpt 的结构恢复版 + DTCWT6Guide 残差高频引导, 统一入口。

    ortho_alpha: 固定超参(非 nn.Parameter, 不当参数学), 默认 0 逐位等价标准残差;
      =1.0 时对输出相对 FFN 输入残差流 x 做正交投影(论文 Eq.3/Eq.4),
      丢弃平行放大分量, 切断自回归残差流正反馈回路。不改 ckpt state_dict 兼容。
    """
    ortho_alpha = 0.0

    def __init__(self, core, guide):
        super().__init__()
        self.core, self.guide = core, guide

    def forward(self, x, return_traj=False, grid=None):
        y = self.core(x, use_struct=True)
        delta, g = self.guide(y)
        y = y + g.to(y.dtype) * delta
        if self.ortho_alpha > 0.0:
            xf = x.float(); yf = y.float()
            num = (xf * yf).sum(dim=-1, keepdim=True)
            den = (xf * xf).sum(dim=-1, keepdim=True) + 1e-6
            s = (num / den).to(y.dtype)
            y = y - self.ortho_alpha * s * xf.to(y.dtype)
        return (y, [], []) if return_traj else y


ARMS = {
    "struct+DTCWT6": dict(disp=False, onpol=False),
    "ALL_DTCWT6":    dict(disp=True,  onpol=True),
}


def _is_block(p):
    return p.ndim >= 2 and p.numel() >= 1024


def make_opts(student, lr):
    blk_ps, tiny_ps = [], []
    for mm in student:
        for n, p in mm.named_parameters():
            if p.requires_grad:
                (blk_ps if _is_block(p) else tiny_ps).append(p)
    defaults = dict(lr=lr, beta=0.95, eps=1e-8, eps_w=1e-8, weight_decay=1e-5,
                    rho=1.0, cap_max=1.0, block_min=1024)
    groups = build_blapo_groups(torch.nn.Module(), blk_ps, defaults)
    opt_b = BLAPO(groups, lr=lr, **{k: v for k, v in defaults.items() if k != "lr"}) if blk_ps else None
    opt_t = torch.optim.AdamW(tiny_ps, lr=lr, weight_decay=1e-5) if tiny_ps else None
    info = {"blk_params": sum(p.numel() for p in blk_ps), "tiny_params": sum(p.numel() for p in tiny_ps)}
    return (opt_b, opt_t), blk_ps + tiny_ps, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.016)
    ap.add_argument("--arms", type=str, default=",".join(ARMS.keys()))
    a = ap.parse_args()
    if a.smoke:
        a.steps = 4
    arm_names = [x.strip() for x in a.arms.split(",") if x.strip() in ARMS]
    t0 = time.time()
    ds, K, jvp_w = 1024, 4, 0.4
    TAG = "smoke_" if a.smoke else ""
    jpath = OUT / (f"S1_EXDF_DTCWT6_ALL_{TAG}.json" if a.smoke else "S1_EXDF_DTCWT6_ALL.json")

    samples = load_ctx()
    p0 = samples[0]["meta"]["prompt"]
    id_s = [s for s in samples if s["meta"]["prompt"] == p0]
    ood_s = [s for s in samples if s["meta"]["prompt"] != p0]
    assert len(id_s) == 2 and len(ood_s) == 2

    eng = TG.TeacherEngine(teacher_weight=_KR + "/ai/cache/Wan5B_fastwan_m85.safetensors",
                           cfg=1.0, text_device="cuda", log=lambda *x: None)
    eng.load_model_only()
    m = eng.model.model
    mods = dict(m.named_modules())
    pref = "diffusion_model."
    m.to(DEV)
    for p in m.parameters():
        p.requires_grad_(False)
    f = safe_open(_KR + "/ai/cache/Wan5B_fastwan_m85.safetensors", "pt", device="cpu")
    ws = [(f.get_tensor(f"blocks.{l}.ffn.0.weight").float().to(DEV),
           f.get_tensor(f"blocks.{l}.ffn.0.bias").float().to(DEV),
           f.get_tensor(f"blocks.{l}.ffn.2.weight").float().to(DEV),
           f.get_tensor(f"blocks.{l}.ffn.2.bias").float().to(DEV)) for l in Ls]
    m.to("cpu"); torch.cuda.empty_cache(); torch.cuda.synchronize()

    def bench_block(mm_or_none, tag):
        l = 14
        blk = mods[f"{pref}blocks.{l}"]
        rec0 = samples[0]
        x3 = rec0["xn2_14"].to(DEV).float()
        xb = rec0["x_in"].to(DEV)
        freqs = rec0["freqs"].to(DEV)[:, :x3.shape[1]]
        context = rec0["context"].to(DEV)
        e0 = rec0["e0_14"].to(DEV)
        ci = rec0["cil"]
        orig = blk.ffn.forward
        ffn_ms_l, blk_ms_l, ffn_pk_l, blk_pk_l = [], [], [], []
        n_warm, n_rep = (2, 5) if a.smoke else (4, 12)
        m.to(DEV)
        try:
            if mm_or_none is not None:
                mm_or_none.eval()
            with torch.no_grad():
                for rnd in range(2):
                    if mm_or_none is None:
                        xf = x3.to(torch.bfloat16)
                        for _ in range(n_warm): _ = blk.ffn(xf)
                        torch.cuda.synchronize(); ts = time.perf_counter()
                        for _ in range(n_rep): _ = blk.ffn(xf)
                        torch.cuda.synchronize(); ffn_ms = (time.perf_counter() - ts) / n_rep * 1000
                        torch.cuda.synchronize(); mem0 = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats(); _ = blk.ffn(xf); torch.cuda.synchronize()
                        ffn_pk = (torch.cuda.max_memory_allocated() - mem0) / 1024 ** 2
                        blk.ffn.forward = orig
                    else:
                        for _ in range(n_warm): _ = mm_or_none(x3)
                        torch.cuda.synchronize(); ts = time.perf_counter()
                        for _ in range(n_rep): _ = mm_or_none(x3)
                        torch.cuda.synchronize(); ffn_ms = (time.perf_counter() - ts) / n_rep * 1000
                        torch.cuda.synchronize(); mem0 = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats(); _ = mm_or_none(x3); torch.cuda.synchronize()
                        ffn_pk = (torch.cuda.max_memory_allocated() - mem0) / 1024 ** 2
                        blk.ffn.forward = types.MethodType(
                            lambda _m, xx, _s=mm_or_none: _s(xx.to(torch.float32)).to(xx.dtype), blk.ffn)
                    for _ in range(2):
                        _ = blk(x=xb, e=e0, freqs=freqs, context=context, context_img_len=ci, transformer_options={})
                    torch.cuda.synchronize(); ts = time.perf_counter()
                    for _ in range(6):
                        _ = blk(x=xb, e=e0, freqs=freqs, context=context, context_img_len=ci, transformer_options={})
                    torch.cuda.synchronize(); blk_ms = (time.perf_counter() - ts) / 6 * 1000
                    torch.cuda.synchronize(); bmem0 = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    _ = blk(x=xb, e=e0, freqs=freqs, context=context, context_img_len=ci, transformer_options={})
                    torch.cuda.synchronize()
                    blk_pk = (torch.cuda.max_memory_allocated() - bmem0) / 1024 ** 2
                    ffn_ms_l.append(ffn_ms); blk_ms_l.append(blk_ms)
                    ffn_pk_l.append(ffn_pk); blk_pk_l.append(blk_pk)
        finally:
            blk.ffn.forward = orig
            m.to("cpu"); torch.cuda.empty_cache(); torch.cuda.synchronize()
        bres = {"ffn_ms": round(statistics.median(ffn_ms_l), 3),
                "blk_ms": round(statistics.median(blk_ms_l), 3),
                "ffn_pk_MB": round(statistics.median(ffn_pk_l), 1),
                "blk_pk_MB": round(statistics.median(blk_pk_l), 1)}
        print(f"[bench] {tag:16s} {bres}", flush=True)
        return bres

    def eval_set(student, ss):
        se = sn = 0.0
        m.to(DEV)
        with torch.no_grad():
            for rec in ss:
                y, _, _ = chain_forward(mods, pref, student, rec)
                t = rec["x_out_T"].to(DEV)
                se += ((y - t) ** 2).sum().item(); sn += t.pow(2).sum().item()
        m.to("cpu"); torch.cuda.empty_cache()
        return (se / max(sn, 1e-12)) ** 0.5

    def eval_jvp(student, ss):
        errs = []
        with torch.no_grad():
            g = torch.Generator(device=DEV).manual_seed(20261224)
            for rec in ss:
                for li in range(len(Ls)):
                    z = sample_tokens(rec[f"xn2_{Ls[li]}"]).float().to(DEV)
                    v = torch.randn(z.shape, generator=g, device=DEV)
                    v = v / v.norm(dim=-1, keepdim=True)
                    W1, b1, W2, b2 = ws[li]
                    zz = z @ W1.T + b1; g1, _ = gelu_tanh_derivs(zz)
                    dyt = (g1 * (v @ W1.T)) @ W2.T
                    _, dys = jvp_fn(lambda xx, _m=student[li]: _m(xx), (z,), (v,))
                    errs.append(((dys - dyt).norm() / dyt.norm().clamp(min=1e-6)).item())
        return sum(errs) / len(errs)

    if jpath.exists() and not a.smoke:
        rep = json.loads(jpath.read_text(encoding="utf-8"))
    else:
        rep = json.loads(jpath.read_text(encoding="utf-8")) if (jpath.exists() and not a.smoke) else {"protocol": "S1ExDF_DTCWT6_replace_IDWT_v1", "ds": ds, "K": K,
           "steps": a.steps, "Ls": Ls, "lr": a.lr, "jvp_w": jvp_w, "ntok": NTOK,
           "budget_per_layer": BUDGET,
           "dtcwt6_note": "DirectionalComplexBank 6方向(15/45/75/105/135/165°)复值Gabor k=5 + 动态阈值软掩码 + "
                          "学习1x1合成层(替代2D-IDWT, Gabor非正交无严格解析逆); 残差残差引导零初值门控透传",
           "optimizer": "BLAPO(native HIP, FUSED_DELTA=0/NATIVE_FAST=0 for functorch.jvp) + AdamW FP32 tiny; cosine 0.1lr; clip 1.0",
           "S1_TOTAL_PARAMS_PER_LAYER": S1_TOTAL_PARAMS,
           "ref_base_unopened": REF_BASE, "groups": {}}

    for tag in arm_names:
        cfg = ARMS[tag]
        if tag in rep["groups"] and not a.smoke:
            continue
        ts = time.time()
        torch.manual_seed(1000)
        cores, guides, student = [], [], []
        for li, l in enumerate(Ls):
            rat = load_rat(l)
            W1, b1, W2, b2 = ws[li]
            base = S1ExDFStruct(ds, K, rat, rs=302, rf=307).to(DEV)
            idx = torch.argsort(W2.norm(dim=0), descending=True)[:ds]
            with torch.no_grad(): base.init_weight_gene(W1, b1, W2, b2, idx)
            id_xn2 = torch.cat([samples[0][f"xn2_{l}"][0], samples[1][f"xn2_{l}"][0]], dim=0).float().to(DEV)
            base.init_dis_from_teacher(id_xn2[:4096], W1, b1, W2, b2, seed=123)
            base.calibrate_offline([samples[0][f"xn2_{l}"], samples[1][f"xn2_{l}"]], W1, b1, W2, b2)
            base.activate_struct_weights(seed=777 + li)
            cores.append(base)
        torch.manual_seed(9000)
        for li in range(len(Ls)):
            guides.append(DTCWT6Guide(d=D, c_ch=C_CH, k=5).to(DEV))
            student.append(StudentAll(cores[li], guides[li]))

        # step0 透传核验: 全叠模型输出 == 纯 S1ExDFOpt 主干 (门控全零)
        step0_pass = []
        for li, l in enumerate(Ls):
            z = sample_tokens(samples[0][f"xn2_{l}"]).float().to(DEV)
            with torch.no_grad():
                ya = student[li](z); yb = cores[li](z, use_struct=False)
            step0_pass.append({"layer": l, "max_diff": round((ya - yb).abs().max().item(), 9)})
        print(f"[step0] {tag:16s} {[d['max_diff'] for d in step0_pass]}", flush=True)

        npar = sum(p.numel() for p in student[1].parameters())
        assert npar <= BUDGET, f"超预算 {npar} > {BUDGET}"
        opts, all_ps, opt_info = make_opts(student, a.lr)
        opt_b, opt_t = opts
        lr_b0 = [g["lr"] for g in opt_b.param_groups] if opt_b is not None else []
        lr_t0 = [g["lr"] for g in opt_t.param_groups] if opt_t is not None else []
        print(f"[opts] {tag} params={npar:,} (+{npar-S1_TOTAL_PARAMS:,}) {opt_info}", flush=True)

        # 梯度 probe: Dispersive 自动定权 (相对主 loss 梯度范数)
        disp_w = 0.0
        zp = sample_tokens(samples[0]["xn2_14"]).float().to(DEV)
        tp = sample_tokens(samples[0]["yT_14"]).float().to(DEV)
        probe_ps = [p for p in student[1].parameters() if p.requires_grad]
        yp = student[1](zp)
        l_main = ((yp - tp) ** 2).sum() / tp.norm().clamp(min=1e-6).pow(2)
        g_main = sum((g.pow(2).sum() for g in torch.autograd.grad(l_main, probe_ps, retain_graph=True, allow_unused=True) if g is not None)).sqrt().item()
        gate_g = {}
        for k in ("g_spatial", "g_couple"):
            gp = getattr(cores[1], k)
            gg = torch.autograd.grad(l_main, [gp], retain_graph=True, allow_unused=True)[0]
            gate_g[k] = float(gg.abs().max().item()) if gg is not None else 0.0
        if cfg["disp"]:
            u = group_u(cores[1], zp)
            l_d = dispersive_loss(u, 0.5)
            gd = sum((g.pow(2).sum() for g in torch.autograd.grad(l_d, probe_ps, retain_graph=False, allow_unused=True) if g is not None)).sqrt().item()
            disp_w = min(0.1 * g_main / max(gd, 1e-12), 5.0 * g_main / max(gd, 1e-12))
            assert disp_w < 1e4, f"Dispersive probe 异常: gd={gd}, disp_w={disp_w}, l_d={l_d.item()}"
        student[1].zero_grad(set_to_none=True)
        print(f"[probe] {tag} g_main={g_main:.4f} disp_w={disp_w:.4f} gate_grad={gate_g}", flush=True)

        torch.cuda.empty_cache(); torch.cuda.synchronize()
        init_id, init_ood = eval_set(student, id_s), eval_set(student, ood_s)
        init_jvp = eval_jvp(student, id_s)
        print(f"[init] {tag} id={init_id:.5f} ood={init_ood:.5f} jvp={init_jvp:.5f} ({time.time()-t0:.1f}s)", flush=True)

        torch.manual_seed(2000)
        g_sp_t, g_cp_t, g_hf_t = [], [], []
        onp_cache, onp_cnt = {}, {}
        for st in range(a.steps):
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / max(a.steps, 1)))
            if opt_b is not None:
                for g, b0 in zip(opt_b.param_groups, lr_b0): g["lr"] = b0 * scale
            if opt_t is not None:
                for g, b0 in zip(opt_t.param_groups, lr_t0): g["lr"] = b0 * scale
            rec = samples[st % len(samples)]
            for o in (opt_b, opt_t):
                if o is not None: o.zero_grad(set_to_none=True)

            onp_z = None
            if cfg["onpol"]:
                ridx = st % len(samples)
                cnum = onp_cnt.get(ridx, 0)
                onp_cnt[ridx] = cnum + 1
                if (ridx not in onp_cache) or (cnum % 2 == 0):
                    with torch.no_grad():
                        m.to(DEV)
                        _, xfs, _ = chain_forward(mods, pref, student, rec)
                        onp_cache[ridx] = [sample_tokens(xf).float().to(DEV).detach() for xf in xfs]
                        m.to("cpu"); torch.cuda.empty_cache()
                onp_z = onp_cache[ridx]
            for li, mm in enumerate(student):
                z = onp_z[li] if (cfg["onpol"] and onp_z is not None) else sample_tokens(rec[f"xn2_{Ls[li]}"]).float().to(DEV)
                t = sample_tokens(rec[f"yT_{Ls[li]}"]).float().to(DEV)
                y = mm(z)
                l_i = ((y - t) ** 2).sum() / t.norm().clamp(min=1e-6).pow(2) / 3.0
                if cfg["disp"]:
                    l_i = l_i + disp_w * dispersive_loss(group_u(cores[li], z), 0.5)
                v = torch.randn_like(z)
                v = v / v.norm(dim=-1, keepdim=True)
                W1, b1, W2, b2 = ws[li]
                zz = z @ W1.T + b1; g1, _ = gelu_tanh_derivs(zz)
                dyt = (g1 * (v @ W1.T)) @ W2.T
                _, dys = jvp_fn(lambda xx, _m=mm: _m(xx), (z,), (v,))
                l_i = l_i + jvp_w * ((dys - dyt) ** 2).sum() / dyt.norm().clamp(min=1e-6).pow(2) / 3.0
                l_i.backward()
            torch.nn.utils.clip_grad_norm_(all_ps, 1.0)
            for o in (opt_b, opt_t):
                if o is not None: o.step()
            if st % 20 == 0 or a.smoke:
                g_sp_t.append(round(cores[0].g_spatial.item(), 4))
                g_cp_t.append(round(cores[0].g_couple.item(), 4))
                g_hf_t.append(round(guides[0].g_hf.item(), 4))
            if a.smoke:
                print(f"[smoke] {tag} st{st} loss={l_i.item():.4f} g_hf={guides[0].g_hf.item():.4f} "
                      f"mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB ({time.time()-t0:.1f}s)", flush=True)
        train_s = time.time() - ts
        del opt_b, opt_t, opts
        for mm in student: mm.zero_grad(set_to_none=True)
        torch.cuda.empty_cache(); torch.cuda.synchronize()

        ri, ro = eval_set(student, id_s), eval_set(student, ood_s)
        ji, jo = eval_jvp(student, id_s), eval_jvp(student, ood_s)
        bres = bench_block(student[1], tag)
        sds = [{"core": {k: v.detach().cpu() for k, v in c.state_dict().items()},
                "guide": {k: v.detach().cpu() for k, v in gd.state_dict().items()}} for c, gd in zip(cores, guides)]
        torch.save({"tag": tag, "cfg": cfg, "ds": ds, "K": K, "Ls": Ls, "sds": sds},
                   CKPT_DIR / f"{TAG}DTCWT6_{tag.replace('+','p')}.pt")
        row = {"tag": tag, "cfg": cfg, "params_layer": npar, "delta_params_layer": npar - S1_TOTAL_PARAMS,
               "step0_passthrough": step0_pass, "disp_w": round(disp_w, 5), "gate_grad_step0": gate_g,
               "init_id": round(init_id, 5), "init_ood": round(init_ood, 5), "init_jvp_id": round(init_jvp, 6),
               "id": round(ri, 5), "ood": round(ro, 5), "jvp_id": round(ji, 6), "jvp_ood": round(jo, 6),
               "g_spatial_traj": g_sp_t, "g_couple_traj": g_cp_t, "g_hf_traj": g_hf_t,
               "bench": bres, "train_s": round(train_s, 1)}
        rep["groups"][tag] = row
        jpath.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[RES] {tag:16s} params={npar:,} (+{npar-S1_TOTAL_PARAMS:,}) "
              f"id={ri:.5f} ood={ro:.5f} jvp={ji:.5f}/{jo:.5f} "
              f"ffn={bres['ffn_ms']}ms blk={bres['blk_ms']}ms pk={bres['ffn_pk_MB']}MB "
              f"g_hf_end={g_hf_t[-1] if g_hf_t else None} ({train_s:.1f}s)", flush=True)
        del student, cores, guides
        torch.cuda.empty_cache()
    print(f"[ALL DONE] {time.time()-t0:.1f}s -> {jpath}", flush=True)


if __name__ == "__main__":
    main()
