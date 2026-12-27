# -*- coding: utf-8 -*-
"""统一出图管线的共享装备模块：冻结基线 FAG_BDLR 4.5581B.

装配内容（与冻结基线逐位一致，不改动任何 ckpt）：
  - 27L ASP-X² (fa1_dag_all, sdpa) + 30L BDLR 轻压 SXPL FFN
  - DTCWT6Guide L13-15 (guide_v1.pt)
  - cond cache + _infer_accel (RoPE bf16 + cross-attn KV cache)
提供：
  - build_engine()      -> dict(mp, vae, cond_fn, asp_attn, shape, ...)
  - encode_ref_image()  -> 参考帧 [1,48,1,30,44]
  - decode_latent()     -> tiled 解码 (仅采样进程内诊断用；正式解码走独立进程 fast_vae_decode.py)
  - apply_refgap() / apply_tedio()  可选开关
"""
from __future__ import annotations
import os, sys, math
from pathlib import Path
KR = os.environ.get("PYRA_K_ROOT", "<K_ROOT>")
HERE = Path("<K_ROOT>/ai/_engines/_bridge/pyragate/tools/theseus_full_20261222_1658")
for p in (str(HERE), KR + "/ComfyUI-rocm/ComfyUI", KR + "/ai/_engines/_bridge/pyragate/tools",
          KR + "/ai/_engines/_bridge/pyragate", KR + "/ai/2026-12-01-16-45-03/sxpl_repo/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn.functional as _F
import comfy.model_management
comfy.model_management.in_training = True
import comfy.samplers, comfy.sd, comfy.utils
import teacher_generator as TG
import sxplcore_rational as SR
from asp_x2 import ASPX2Attention
from _infer_27layer_accept import M85, HUMMING, DEV, DT, PLAN
from _infer_merge_sxpl_attn import SXPLCoreAdapter, _make_core, attach_grid_hook, GUIDE_LAYERS, make_guide

SHAPE = (1, 48, 9, 30, 44)
REF_LEN = 15 * 22  # 首帧 token 数 (patch 1x2x2 on 1x30x44)
STEPS = 12
SEED = 1234
CFG = 6.0


def to_dev(o):
    if torch.is_tensor(o):
        return o.to(DEV)
    if isinstance(o, dict):
        return {k: to_dev(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(to_dev(v) for v in o)
    return o


def build_engine(prompt_idx: int = 0):
    """装配冻结基线，返回共享对象字典。"""
    rat = SR.load_rational("<CACHE_DIR>/cheb_rational_sxpl_aligned_HI2_regen.pt").to(DEV)
    SR.install_rational(rat)
    eng = TG.TeacherEngine(teacher_weight=M85, cfg=CFG, log=lambda *x: None)
    eng.load_model_only()
    mp = eng.model
    for p in mp.model.parameters():
        p.requires_grad_(False)
    import _infer_accel
    _infer_accel.apply_all(mp.model)
    mods = dict(mp.model.named_modules()); pref = "diffusion_model."
    orig_sa = {l: mods[f"{pref}blocks.{l}"].self_attn for l in range(30)}
    orig_ffn = {l: mods[f"{pref}blocks.{l}"].ffn for l in range(30)}
    asp_attn = {}
    for li in range(30):
        if li in PLAN:
            sd = torch.load(f"<CACHE_DIR>/asp_x2_all30_ckpt/asp_x2_L{li:02d}_fa1_dag_all.pt",
                            map_location="cpu", weights_only=True)
            rr = sd["qkv.Vs"].shape[1] / 3072
            st = ASPX2Attention(dim=3072, num_heads=24, eps=1e-6, impl="sdpa",
                                r_ratio=rr, dynamic_slots=False, qkv_share="joint").to(DEV, DT)
            st.load_state_dict(sd, strict=True); st.eval()
            for p in st.parameters():
                p.requires_grad_(False)
            mods[f"{pref}blocks.{li}"].self_attn = st
            asp_attn[li] = st
            orig_sa[li].to("cpu")
    ffn_dir = Path("<CACHE_DIR>/full_sxpl_bdlr_ckpt")
    gsd = torch.load("<CACHE_DIR>/dtcwt6_guide_ckpt/guide_v1.pt", map_location=DEV, weights_only=False)
    guides = {}
    for li in GUIDE_LAYERS:
        g = make_guide(); g.load_state_dict(gsd[str(li)], strict=True); g.float()
        for p in g.parameters():
            p.requires_grad_(False)
        guides[li] = g
    for l in range(30):
        ad = SXPLCoreAdapter(
            _make_core(torch.load(ffn_dir / f"L{l:02d}.pt", map_location="cpu", weights_only=False)),
            guide=guides.get(l)).to(DEV, DT)
        for p in ad.parameters():
            p.requires_grad_(False)
        mods[f"{pref}blocks.{l}"].ffn = ad
        attach_grid_hook(mods[f"{pref}blocks.{l}"], ad)
        orig_ffn[l].to("cpu")
    torch.cuda.empty_cache()

    cond = to_dev(torch.load(f"<CACHE_DIR>/text_cond_cache/p{prompt_idx}.pt",
                             map_location="cpu", weights_only=False)["cond"])
    empty = to_dev(torch.load("<CACHE_DIR>/text_cond_cache/p-1.pt",
                              map_location="cpu", weights_only=False)["cond"])
    sd_v, md_v = comfy.utils.load_torch_file(HUMMING, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd_v, metadata=md_v)
    vae.first_stage_model = vae.first_stage_model.to(DEV, dtype=DT).eval()
    del sd_v, md_v
    torch.cuda.empty_cache()
    ks = comfy.samplers.KSampler(mp, steps=STEPS, device=str(DEV), sampler="euler", scheduler="simple", denoise=1.0)
    samp = comfy.samplers.KSAMPLER(comfy.samplers.k_diffusion_sampling.sample_euler)
    return dict(mp=mp, vae=vae, cond=cond, empty=empty, asp_attn=asp_attn,
                ks=ks, samp=samp, mods=mods, pref=pref)


def encode_ref_image(E, img01):
    """img01: np.ndarray [H,W,3] float in [0,1] -> ref latent [1,48,1,30,44]."""
    x = torch.from_numpy(np.asarray(img01, dtype=np.float32)).to(DEV, dtype=DT).movedim(-1, 0).unsqueeze(0)
    with torch.inference_mode():
        return E["vae"].first_stage_model.encode(E["vae"].process_input(x)).unsqueeze(2)


def make_noise(seed=SEED):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(SHAPE, generator=g, dtype=torch.float32).to(DEV, DT)


def i2v_init(E, ref_lat):
    """首帧锚定 I2V 的 latent_image 与 denoise_mask。"""
    lat_init = torch.zeros(SHAPE, device=DEV, dtype=DT)
    lat_init[:, :, 0:1] = ref_lat
    mask = torch.ones(SHAPE, device=DEV, dtype=DT)
    mask[:, :, 0:1] = 0.0
    return lat_init, mask


def apply_refgap(E, delta=0.0, alpha=0.0, target_mass=0.10, layers=None):
    """挂 RefGAP 在线参考注意力 logit 偏移 (返回 restore 函数 + state dict)。
    仅 delta/alpha 非零时生效；默认全 0 不改动任何 _attn_core。"""
    asp_attn = E["asp_attn"]
    layers = set(PLAN if layers is None else layers)
    orig = {li: m._attn_core for li, m in asp_attn.items()}
    state = {"mass": {}, "delta_last": {}, "enabled": True}
    if delta == 0.0 and alpha == 0.0:
        return (lambda: None), state

    def install(li):
        m = asp_attn[li]; orig_core = orig[li]
        def patched(q, k, v):
            if not state["enabled"]:
                return orig_core(q, k, v)
            b, s, _ = q.shape; nh, hd = m.num_heads, m.head_dim; klen = k.shape[1]
            d = delta
            if alpha != 0.0 and li in state["mass"]:
                d = alpha * (target_mass - state["mass"][li])
            if d == 0.0 and li in state["mass"]:
                return orig_core(q, k, v)
            qh = q.view(b, s, nh, hd).permute(0, 2, 1, 3)
            kh = k.view(b, klen, nh, hd).permute(0, 2, 1, 3)
            vh = v.view(b, klen, nh, hd).permute(0, 2, 1, 3)
            sim = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) * (hd ** -0.5)
            if s > REF_LEN and klen >= REF_LEN and li not in state["mass"]:
                with torch.no_grad():
                    state["mass"][li] = float(_F.softmax(sim[:, :, REF_LEN:, :REF_LEN], dim=-1).mean())
            if d != 0.0 and s > REF_LEN and klen >= REF_LEN:
                sim[:, :, REF_LEN:, :REF_LEN] += d
            state["delta_last"][li] = d
            attn = _F.softmax(sim, dim=-1)
            o = torch.matmul(attn.to(vh.dtype), vh)
            return o.permute(0, 2, 1, 3).reshape(b, s, nh * hd)
        m._attn_core = patched

    for li in layers:
        if li in asp_attn:
            install(li)

    def restore():
        for li, m in asp_attn.items():
            m._attn_core = orig[li]
    return restore, state


def apply_refgap_fast(E, delta=0.5, layers=None, chunk=256):
    """RefGAP 轻量化 fused 实现 (论文 2609.35708 §12.1):
       参考 key(前 REF_LEN=330, 首帧) 与其余 key 分开算, 用 log-sum-exp 组合输出,
       按 query 分块流式累加, 不物化完整 [S,S] attention 矩阵.
       默认仅后半层 (论文层选择规则: 多数模型只修正后半层).
       相比全 27 层 math 物化版: 峰值显存 ~16.8GB -> ~13.xGB, 采样明显加速.
    """
    import torch.nn.functional as _F
    asp_attn = E["asp_attn"]
    if layers is None:
        # 论文后半层规则: {floor(L/2)+1..L} 与 PLAN 的交集
        layers = [li for li in PLAN if li >= 15]
    layers = set(layers)
    orig = {li: m._attn_core for li, m in asp_attn.items()}
    state = {"mass": {}, "delta_last": {}, "enabled": True, "chunk": int(chunk), "delta": float(delta)}
    if delta == 0.0:
        return (lambda: None), state

    def install(li):
        m = asp_attn[li]; orig_core = orig[li]
        nh, hd, scale = m.num_heads, m.head_dim, m.head_dim ** -0.5
        def fused(q, k, v):
            if not state["enabled"]:
                return orig_core(q, k, v)
            b, s, _ = q.shape; klen = k.shape[1]
            if s <= REF_LEN or klen < REF_LEN:
                return orig_core(q, k, v)
            qh = q.view(b, s, nh, hd).permute(0, 2, 1, 3)
            kh = k.view(b, klen, nh, hd).permute(0, 2, 1, 3)
            vh = v.view(b, klen, nh, hd).permute(0, 2, 1, 3)
            d = state["delta"]
            out = torch.empty_like(qh)  # [B,nh,S,hd]
            Bc = state["chunk"]
            # 首帧 query (0:REF_LEN): 无偏移, sdpa flash
            with torch.no_grad():
                qr = qh[:, :, :REF_LEN, :]
                kr = kh[:, :, :REF_LEN, :]
                vr = vh[:, :, :REF_LEN, :]
                sr = torch.matmul(qr.float(), kr.float().transpose(-2, -1)) * scale
                state["mass"][li] = float(_F.softmax(sr, dim=-1).mean())
            out[:, :, :REF_LEN, :] = _F.scaled_dot_product_attention(
                qh[:, :, :REF_LEN, :], kh, vh)
            # 生成帧 query (REF_LEN:S): 分块算 ref(+δ) 与 rest, log-sum-exp 组合
            k_ref = kh[:, :, :REF_LEN, :]; v_ref = vh[:, :, :REF_LEN, :]
            k_rest = kh[:, :, REF_LEN:, :]; v_rest = vh[:, :, REF_LEN:, :]
            for st in range(REF_LEN, s, Bc):
                ed = min(st + Bc, s)
                qc = qh[:, :, st:ed, :]
                s_ref = torch.matmul(qc.float(), k_ref.float().transpose(-2, -1)) * scale + d
                s_rest = torch.matmul(qc.float(), k_rest.float().transpose(-2, -1)) * scale
                m = torch.maximum(s_ref.max(dim=-1, keepdim=True).values,
                                  s_rest.max(dim=-1, keepdim=True).values)
                e_ref = torch.exp(s_ref - m); e_rest = torch.exp(s_rest - m)
                Z = e_ref.sum(dim=-1, keepdim=True) + e_rest.sum(dim=-1, keepdim=True)
                o = (torch.matmul(e_ref, v_ref.float()) + torch.matmul(e_rest, v_rest.float())) / Z
                out[:, :, st:ed, :] = o.to(qh.dtype)
            state["delta_last"][li] = d
            return out.permute(0, 2, 1, 3).reshape(b, s, nh * hd)
        m._attn_core = fused

    for li in layers:
        if li in asp_attn:
            install(li)

    def restore():
        for li, m in asp_attn.items():
            m._attn_core = orig[li]
    return restore, state


def apply_refgap_online(E, gamma_edit=0.6, gamma_keep=0.8, region="all_edit",
                        scale=1.0, layers=None, chunk=256, floor=1e-6, edit_clip=8.0):
    """RefGAP 论文真正双区在线强度公式 (2609.35708v2 Eq.1/2/4/5):
        在线测每层每步的参考注意力质量 rho_bar, 动态算偏置, 取代固定 delta:
          b_edit  = +gamma_edit * log(1 / max(rho_bar_edit, floor))   clip [0, edit_clip]
          b_keep  = -gamma_keep * log(1 / max(rho_bar_keep, floor))   (不 clip)
        参考 key R = 首帧前 REF_LEN=330 token; content query = 生成帧行 330:;
        偏置只加在参考 key 的 logit 上, 保持组内相对权重.
        基于 fused 分块 (不物化完整 [S,S]), 默认仅后半层 (论文 §3.4 层选择规则).

        region 分区策略 (无外部 edit mask 时的适配):
          - "all_edit": 全部生成帧 query 属 edit set (I2V 首帧保形语义最忠实), 只用 gamma_edit
          - "mass_split": 按当步 rho_i 中位数分低参考组(E, 加强)/高参考组(K, 抑制), 双系数均生效
        scale: 对两区偏置统一缩放 (便于强度扫描; 1.0 = 论文原式).
    """
    asp_attn = E["asp_attn"]
    if layers is None:
        layers = [li for li in PLAN if li >= 15]  # 后半层, 与 E / 论文后半层规则一致
    layers = set(layers)
    orig = {li: m._attn_core for li, m in asp_attn.items()}
    state = {"enabled": True, "chunk": int(chunk), "gamma_edit": float(gamma_edit),
             "gamma_keep": float(gamma_keep), "region": region, "scale": float(scale),
             "mass": {}, "delta_last": {}, "b_log": [], "n_layers": len(layers)}
    ge, gk, sc = float(gamma_edit), float(gamma_keep), float(scale)

    def install(li):
        m = asp_attn[li]; orig_core = orig[li]
        nh, hd, scale_s = m.num_heads, m.head_dim, m.head_dim ** -0.5

        def online_fused(q, k, v):
            if not state["enabled"]:
                return orig_core(q, k, v)
            b, s, _ = q.shape; klen = k.shape[1]
            if s <= REF_LEN or klen < REF_LEN:
                return orig_core(q, k, v)
            qh = q.view(b, s, nh, hd).permute(0, 2, 1, 3)
            kh = k.view(b, klen, nh, hd).permute(0, 2, 1, 3)
            vh = v.view(b, klen, nh, hd).permute(0, 2, 1, 3)
            k_ref = kh[:, :, :REF_LEN, :]; v_ref = vh[:, :, :REF_LEN, :]
            k_rest = kh[:, :, REF_LEN:, :]; v_rest = vh[:, :, REF_LEN:, :]
            Bc = state["chunk"]

            # --- Pass 1 (no_grad): 在线测每个生成帧 query 的参考注意力质量 rho_i (Eq.1/2) ---
            with torch.no_grad():
                rho_chunks = []
                for st in range(REF_LEN, s, Bc):
                    ed = min(st + Bc, s)
                    qc = qh[:, :, st:ed, :]
                    s_ref = torch.matmul(qc.float(), k_ref.float().transpose(-2, -1)) * scale_s
                    s_rest = torch.matmul(qc.float(), k_rest.float().transpose(-2, -1)) * scale_s
                    mx = torch.maximum(s_ref.max(dim=-1, keepdim=True).values,
                                       s_rest.max(dim=-1, keepdim=True).values)
                    er = torch.exp(s_ref - mx).sum(dim=-1)      # [B,nh,Bc]
                    eo = torch.exp(s_rest - mx).sum(dim=-1)
                    rho_chunks.append(er / (er + eo).clamp_min(1e-12))
                rho_all = torch.cat(rho_chunks, dim=-1)          # [B,nh,S-REF_LEN]
                if region == "mass_split":
                    med = rho_all.median()
                    edit_m = (rho_all < med)
                    rho_edit = float(rho_all[edit_m].mean()) if edit_m.any() else float(rho_all.mean())
                    rho_keep = float(rho_all[~edit_m].mean()) if (~edit_m).any() else rho_edit
                else:  # all_edit
                    med = None; edit_m = None
                    rho_edit = float(rho_all.mean()); rho_keep = rho_edit
                b_edit = min(max(ge * math.log(1.0 / max(rho_edit, floor)) * sc, 0.0), edit_clip)
                b_keep = -gk * math.log(1.0 / max(rho_keep, floor)) * sc
                state["mass"][li] = rho_edit
                state["delta_last"][li] = b_edit
                state["b_log"].append({"layer": li, "rho_edit": round(rho_edit, 6),
                                       "rho_keep": round(rho_keep, 6),
                                       "b_edit": round(b_edit, 4), "b_keep": round(b_keep, 4)})

            # --- Pass 2: 施加 Eq.4/5 偏置, log-sum-exp 组合输出 ---
            out = torch.empty_like(qh)
            # 首帧 query: 无偏置, sdpa flash
            with torch.no_grad():
                sr = torch.matmul(qh[:, :, :REF_LEN, :].float(),
                                  k_ref.float().transpose(-2, -1)) * scale_s
                state["mass_ref"][li] = float(_F.softmax(sr, dim=-1).mean())
            out[:, :, :REF_LEN, :] = _F.scaled_dot_product_attention(
                qh[:, :, :REF_LEN, :], kh, vh)
            off = 0
            for st in range(REF_LEN, s, Bc):
                ed = min(st + Bc, s)
                qc = qh[:, :, st:ed, :]
                s_ref = torch.matmul(qc.float(), k_ref.float().transpose(-2, -1)) * scale_s
                s_rest = torch.matmul(qc.float(), k_rest.float().transpose(-2, -1)) * scale_s
                if region == "mass_split":
                    bq = torch.where(edit_m[:, :, off:off + (ed - st)],
                                     torch.tensor(b_edit, device=q.device, dtype=torch.float32),
                                     torch.tensor(b_keep, device=q.device, dtype=torch.float32))
                    s_ref = s_ref + bq.unsqueeze(-1)
                else:
                    s_ref = s_ref + b_edit
                mx = torch.maximum(s_ref.max(dim=-1, keepdim=True).values,
                                   s_rest.max(dim=-1, keepdim=True).values)
                e_ref = torch.exp(s_ref - mx); e_rest = torch.exp(s_rest - mx)
                Z = e_ref.sum(dim=-1, keepdim=True) + e_rest.sum(dim=-1, keepdim=True)
                o = (torch.matmul(e_ref, v_ref.float()) + torch.matmul(e_rest, v_rest.float())) / Z
                out[:, :, st:ed, :] = o.to(qh.dtype)
                off += (ed - st)
            return out.permute(0, 2, 1, 3).reshape(b, s, nh * hd)
        m._attn_core = online_fused

    state["mass_ref"] = {}
    for li in layers:
        if li in asp_attn:
            install(li)

    def restore():
        for li, m in asp_attn.items():
            m._attn_core = orig[li]
    return restore, state


def apply_mist_cfg(E, ia=0.0, st=0.0, drift_scope="channel"):
    """免训练 CFG 统计修正（IA 不变对齐 + ST 稳定性阈值），挂在 ComfyUI
    model_options["sampler_cfg_function"]，替换默认 v = v_u + w*(v_c - v_u)。

    思想来源：高 CFG 的引导增量 Δ = v_c - v_u 含全局线性漂移（系统性抬升
    幅度→过饱和/过曝）与二次能量不稳定（方差爆炸→伪影）。
      IA: Δ <- Δ - ia * mean(Δ)   移除全局线性漂移，保留空间结构化引导
      ST: Δ <- Δ * min(1, st*rms(v_u)/rms(Δ))  二次能量超阈值时压制，不放大
    参数 ia=st=0 时与标准 CFG 逐位一致（纯透传）。
    drift_scope: "channel"(逐 batch 逐通道均值) | "global"(全张量标量均值)。
    """
    mp = E["mp"]
    ia, st = float(ia), float(st)
    state = {"ia": ia, "st": st, "drift_scope": drift_scope, "calls": 0,
             "drift_mean": [], "delta_rms": [], "st_scale": []}

    def cfg_fn(args):
        vc = args["cond"]; vu = args["uncond"]; w = args["cond_scale"]
        delta = vc - vu
        if ia == 0.0 and st == 0.0:
            return vu + w * delta
        state["calls"] += 1
        if ia != 0.0:
            if drift_scope == "global":
                drift = delta.mean(dim=tuple(range(1, delta.ndim)), keepdim=True)
            else:  # channel: 逐 batch 逐通道，对 T,H,W 求均值
                drift = delta.mean(dim=tuple(range(2, delta.ndim)), keepdim=True)
            delta = delta - ia * drift
            if state["calls"] <= 12:
                state["drift_mean"].append(float(drift.float().abs().mean()))
        if st != 0.0:
            e_d = delta.float().square().mean().sqrt().clamp_min(1e-8)
            e_u = vu.float().square().mean().sqrt().clamp_min(1e-8)
            scale = (st * e_u / e_d).clamp(max=1.0)
            delta = delta * scale.to(delta.dtype)
            if state["calls"] <= 12:
                state["delta_rms"].append(float(e_d))
                state["st_scale"].append(float(scale))
        return vu + w * delta

    # 关键：CFGGuider.model_options = model_patcher.model_options，会 clone 透传到 cfg_function
    mp.model_options["sampler_cfg_function"] = cfg_fn
    state["restore"] = lambda: mp.model_options.pop("sampler_cfg_function", None)
    return state


def apply_flowmo_shrink(E, strength=0.0, mode="laplacian", norm="max",
                        exclude_first=True, patch=1, sigma_max=None):
    """FlowMo 免梯度轻量档 (B): 挂 sampler_post_cfg_function 对 CFG 后 denoised
    做 patch-wise 高时间方差显式收缩。零反向 / 零额外 NFE / 显存不变。

    与梯度版区别: 不求 ∇_z L, 直接把高方差 patch 往相邻帧均值收缩 (见 flowmo_p0.flowmo_shrink)。
    strength=0 逐位透传冻结基线。sigma_max: 仅在高噪声早期步 (sigma >= sigma_max) 生效,
    对应论文「前 12 步决定粗运动」; None=全程生效。
    与 TeDiO / RefGAP / SageAttention / 三层 L1 正交, 可叠加。
    """
    import flowmo_p0 as FP
    mp = E["mp"]
    strength = float(strength)
    state = {"strength": strength, "mode": mode, "norm": norm, "calls": 0,
             "active_calls": 0, "stats": []}

    def post_fn(args):
        d = args["denoised"]
        if strength <= 0.0:
            return d
        sig = args.get("sigma")
        sig_val = float(sig.flatten()[0]) if torch.is_tensor(sig) else float(sig)
        state["calls"] += 1
        if sigma_max is not None and sig_val < float(sigma_max):
            return d
        out, st = FP.flowmo_shrink(d, strength=strength, mode=mode, norm=norm,
                                   exclude_first=exclude_first, patch=patch)
        state["active_calls"] += 1
        if len(state["stats"]) <= 14:
            st2 = dict(st); st2["sigma"] = round(sig_val, 4)
            state["stats"].append(st2)
        return out

    key = "sampler_post_cfg_function"
    prev = mp.model_options.get(key, [])
    mp.model_options[key] = list(prev) + [post_fn]
    state["restore"] = lambda: mp.model_options.__setitem__(key, prev)
    return state


def apply_self_refining(E, start_step=0, guided_steps=3, K=2,
                        tau_quantile=0.5, fixed_eps=False, mask_mode="element"):
    """L2 步内自审 (Self-Refining Video Sampling, arXiv 2601.18577 ICML26):
    返回 (KSAMPLER, logs)。P&P 内循环 K 次 + 不确定度 mask, 全程 no_grad 显存不变。
    与 TeDiO 同为定制 euler sampler, 二者互斥(同一时刻只装一个)。
    """
    import self_refining_p0 as SRP
    logs = []
    def sampler_fn(model, x, sigmas, extra_args=None, callback=None, disable=None):
        return SRP.sample_euler_self_refine(
            model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable,
            start_step=start_step, guided_steps=guided_steps, K=K,
            tau_quantile=tau_quantile, fixed_eps=fixed_eps, mask_mode=mask_mode, log=logs)
    return comfy.samplers.KSAMPLER(sampler_fn), logs


def apply_tedio(E, start_step=9, guided_steps=3, niters=3, eta_rel=0.005, topk=1, block=2):
    """挂可选 TeDiO (需 p0_samplers/tedio_p0 在路径中), 返回定制 sampler_fn 或 None。"""
    try:
        from p0_samplers import sample_euler_tedio
    except Exception:
        return None
    attn = E["asp_attn"][block]
    logs = []
    def sampler_fn(model, x, sigmas, extra_args=None, callback=None, disable=None):
        return sample_euler_tedio(model, x, sigmas, extra_args=extra_args, callback=callback,
                                  disable=disable, attn_mod=attn, frames=9, num_heads=24, head_dim=128,
                                  topk=topk, guided_steps=guided_steps, niters=niters, eta_rel=eta_rel,
                                  start_step=start_step, log=logs)
    return comfy.samplers.KSAMPLER(sampler_fn), logs


def apply_livelight(E, light=None, ckpt=None, layers=None, strength=1.0,
                    n_tokens=4, gate=0.0):
    """LiveLight 3D 光照条件入口（薄封装，实现见 livelight_adapter.py）。
    gate=0 时逐位透传冻结基线、零额外开销；默认浅层 L0..L5 注入。
    """
    import livelight_adapter as LL
    if light is None:
        light = LL.DEFAULT_LIGHT
    return LL.apply_livelight(E, light=light, ckpt=ckpt, layers=layers,
                              strength=strength, n_tokens=n_tokens, gate=gate)


def apply_sage_attn(E, layers=None):
    """把 27L ASP-X² 的 self-attn 核替换为 SageAttention ROCm (INT8 QK + FP16 PV).

    公共 API `sageattention.sageattn` 不变，native gfx11 HIP kernel 自动启用。
    仅替换 self-attn (2970x2970, SageAttention 有加速收益)；cross-attn 短序列保持 SDPA。
    返回 restore 函数 + state；须在 apply_refgap / apply_tedio 之前安装，使它们能在
    Sage 核之上继续 patch（RefGAP/TeDiO 分时暂停时还原到 Sage 核）。
    """
    import sageattention
    asp_attn = E["asp_attn"]
    layers = set(PLAN if layers is None else layers)
    orig = {li: m._attn_core for li, m in asp_attn.items() if li in layers}
    state = {"enabled": True, "n_layers": len(orig), "calls": 0}

    def sage_core(li):
        m = asp_attn[li]
        nh, hd = m.num_heads, m.head_dim
        def core(q, k, v):
            if not state["enabled"]:
                return orig[li](q, k, v)
            state["calls"] += 1
            b, s, _ = q.shape
            kl, vl = k.shape[1], v.shape[1]
            qh = q.view(b, s, nh, hd).transpose(1, 2).contiguous()      # [B,nh,S,hd] HND
            kh = k.view(b, kl, nh, hd).transpose(1, 2).contiguous()
            vh = v.view(b, vl, nh, hd).transpose(1, 2).contiguous()
            o = sageattention.sageattn(qh, kh, vh, tensor_layout="HND")
            return o.transpose(1, 2).reshape(b, s, nh * hd)
        return core

    for li in orig:
        asp_attn[li]._attn_core = sage_core(li)

    def restore():
        for li, fn in orig.items():
            asp_attn[li]._attn_core = fn
    return restore, state


def make_unipc_sampler(order: int = 2, variant: str = "bh1"):
    """ComfyUI 原生 UniPC 求解器，可指定阶数 (order=2 即 2M, multistep predictor-corrector).

    复用 comfy.extra_samplers.uni_pc 的 SigmaConvert / model_wrapper / UniPC，
    CFG 与 I2V denoise_mask 由 ComfyUI 的 model_wrap 透传，与 euler 同一 sigma 序列，
    可做严格单变量（仅求解器不同）对照。variant: 'bh1'(UniPC 标准) / 'bh2'.
    """
    from comfy.extra_samplers import uni_pc as UPC
    import comfy.samplers
    order = int(order)

    def sample_fn(model, noise, sigmas, extra_args=None, callback=None, disable=None):
        extra_args = extra_args or {}
        timesteps = sigmas.clone()
        if timesteps[-1] == 0:
            timesteps[-1] = 0.001
        ns = UPC.SigmaConvert()
        q = noise / torch.sqrt(1.0 + timesteps[0] ** 2.0)
        model_fn = UPC.model_wrapper(
            lambda inp, sigma, **kw: UPC.predict_eps_sigma(model, inp, sigma, **kw),
            ns, model_type="noise", guidance_type="uncond", model_kwargs=extra_args)
        od = min(order, len(timesteps) - 2)
        uni_pc = UPC.UniPC(model_fn, ns, predict_x0=True, thresholding=False, variant=variant)
        x = uni_pc.sample(q, timesteps=timesteps, skip_type="time_uniform",
                          method="multistep", order=od, lower_order_final=True,
                          callback=callback, disable_pbar=bool(disable))
        x /= ns.marginal_alpha(timesteps[-1])
        return x

    return comfy.samplers.KSAMPLER(sample_fn)


def make_flow_wls_sampler(poly_degree: int = 2, beta: float = 0.5):
    """L1 Flow-WLS：在原生 sigma 网格上用加权最小二乘(WLS)拟合抛物线接管多步更新.

    与 UniPC 2M 严格单变量对照：复用同一 SigmaConvert / model_wrapper /
    predict_eps_sigma / 原生 sigma 序列 / 每步 1 次 NFE，仅替换「用历史速度算下一步」
    的更新公式：
      在 λ = marginal_lambda(σ) 空间维护历史 (λ_i, D_i)，D_i 为 x0 预测；
      与 UniPC 共享同一指数积分底座：x_t_ = (σ_next/σ_cur)*x - α_next*expm1(-h)*D_0,
      x_next = x_t_ - α_next*B_h*pred_res (B_h=-h, predict_x0 约定)，仅把 pred_res
      从 UniPC 的多项式插值系数换成 WLS 抛物线在区间 [0,1] 的平均增量：
        对最近 max_hist=poly_degree+1 个点，以当前 λ_0 为原点、步长 h=λ_next-λ_0
        归一化 δ_i=(λ_i-λ_0)/h (≤0)，指数衰减权重 w_i=exp(beta*δ_i) 做 WLS 拟合
        deg 次多项式 D(δ)=Σ c_k δ^k，取积分平均 pred_res = Σ_{k≥1} c_k/(k+1)。
      deg=1 时 pred_res=c1/2 与 UniPC order2 的 rhos_p=0.5 斜率系数数值一致，
      故数值底座与 UniPC 相同，差异纯粹来自 WLS 加权与高阶曲率项。
    poly_degree=2 → 抛物线；beta=0 退化为普通最小二乘(OLS)，beta 越大越偏重近点。
    """
    from comfy.extra_samplers import uni_pc as UPC
    import comfy.samplers
    poly_degree = int(poly_degree)
    beta = float(beta)

    def sample_fn(model, noise, sigmas, extra_args=None, callback=None, disable=None):
        extra_args = extra_args or {}
        timesteps = sigmas.clone()          # 原生 sigma 网格（不做 Karras 重排）
        if timesteps[-1] == 0:
            timesteps[-1] = 0.001
        ns = UPC.SigmaConvert()
        q = noise / torch.sqrt(1.0 + timesteps[0] ** 2.0)
        model_fn = UPC.model_wrapper(
            lambda inp, sigma, **kw: UPC.predict_eps_sigma(model, inp, sigma, **kw),
            ns, model_type="noise", guidance_type="uncond", model_kwargs=extra_args)
        steps = len(timesteps) - 1
        max_hist = poly_degree + 1
        hist_lam, hist_D = [], []
        reg = 1e-6
        def x0_pred(x, t):
            eps = model_fn(x, t)                       # noise prediction (CFG/denoise_mask 已透传)
            dims = x.dim()
            a = ns.marginal_alpha(t).reshape(-1, *([1] * (dims - 1)))
            s = ns.marginal_std(t).reshape(-1, *([1] * (dims - 1)))
            return (x - s * eps) / a                   # x0 data prediction, 同 UniPC.data_prediction_fn

        for i in range(steps):
            t_cur = timesteps[i].expand(q.shape[0])
            D_cur = x0_pred(q, t_cur)
            t_next = timesteps[i + 1].expand(q.shape[0])
            lam_cur = ns.marginal_lambda(t_cur)
            lam_next = ns.marginal_lambda(t_next)
            h = lam_next - lam_cur                     # >0 (σ 递减, λ=-logσ 递增)
            hist_lam.append(lam_cur)
            hist_D.append(D_cur)
            L = torch.cat(hist_lam[-max_hist:])        # [K]
            D = torch.stack(hist_D[-max_hist:])        # [K, *q.shape]
            K = D.shape[0]
            deg = min(poly_degree, K - 1)
            delta = (L - lam_cur) / h                  # [K], ≤0, 当前点为 0
            A = torch.stack([delta ** k for k in range(deg + 1)], dim=1)   # [K,deg+1]
            w = torch.exp(beta * delta)                # 近点权重大
            Aw = A * w[:, None]
            G = Aw.t() @ A + reg * torch.eye(deg + 1, device=q.device, dtype=A.dtype)
            B = Aw.t() @ D.reshape(K, -1)              # [deg+1, N]
            coef = torch.linalg.solve(G, B)            # [deg+1, N], c_k 为 δ^k 系数
            # WLS 抛物线在积分区间 [0,1] 的平均增量 (除 k=0 常数项), 同 UniPC 的 pred_res 量纲
            w_int = torch.tensor([0.0] + [1.0 / (k + 1) for k in range(1, deg + 1)],
                                 device=q.device, dtype=coef.dtype)
            pred_res = (coef * w_int[:, None]).sum(dim=0).reshape(q.shape)
            # 末步到 0 时 h 会突变(如 0.42->0.001 => h≈6), 大 h 放大外推项导致过冲;
            # 与 UniPC lower_order_final 一致: 用步长门控压回一阶(仅 x_t_), 不做多步外推
            h_val = float(h.mean())
            if i == steps - 1 or h_val > 1.0:
                pred_res = torch.zeros_like(pred_res)
            D0 = D[-1]                                 # 当前点 x0 预测
            sigma_cur = ns.marginal_std(t_cur)
            sigma_next = ns.marginal_std(t_next)
            alpha_next = ns.marginal_alpha(t_next)
            bshape = (-1, *([1] * (q.dim() - 1)))
            h_phi_1 = torch.expm1(-h)                  # predict_x0 约定 hh=-h
            x_t_ = (sigma_next / sigma_cur).reshape(bshape) * q \
                - alpha_next.reshape(bshape) * h_phi_1.reshape(bshape) * D0
            B_h = -h                                   # bh1
            q = x_t_ - alpha_next.reshape(bshape) * B_h.reshape(bshape) * pred_res
            if os.environ.get("WLS_TRACE", "0") == "1":
                print(f"  [WLS] step {i:2d} sigma={float(timesteps[i]):.4f}->{float(timesteps[i+1]):.4f} "
                      f"h={float(h):.4f} D0std={float(D0.std()):.4f} prstd={float(pred_res.std()):.4f} "
                      f"x_std={float(q.std()):.4f}", flush=True)
            if callback is not None:
                callback({'x': q, 'i': i, 'denoised': D0})
        q /= ns.marginal_alpha(timesteps[-1])
        return q

    return comfy.samplers.KSAMPLER(sample_fn)
