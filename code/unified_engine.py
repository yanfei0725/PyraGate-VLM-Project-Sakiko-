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
HERE = Path(os.environ.get("PYRA_ENGINE_DIR",
                                  KR + "/ai/_engines/_bridge/pyragate/tools/theseus_full_20261222_1658"))
# 只把 ComfyUI 加到 sys.path（公开/内部都需要）；研究路径延后到内部装配时再加，
# 避免 public 运行时被 tools/ 下的同名模块（sxpl_core / sxplcore_rational / asp_x2 等）遮蔽。
_COMFY_DIR = KR + "/ComfyUI-rocm/ComfyUI"
if _COMFY_DIR not in sys.path:
    sys.path.insert(0, _COMFY_DIR)
_INTERNAL_DIRS = (str(HERE), KR + "/ai/_engines/_bridge/pyragate/tools",
                  KR + "/ai/_engines/_bridge/pyragate",
                  KR + "/ai/2026-12-01-16-45-03/sxpl_repo/src")


def _setup_internal_paths():
    for _p in _INTERNAL_DIRS:
        if _p not in sys.path:
            sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as _F
import comfy.model_management
comfy.model_management.in_training = True
import comfy.samplers, comfy.sd, comfy.utils
# 公共常量（内部/公开两条装配路径共用；不再在模块级依赖研究脚本 teacher_generator）
DEV = torch.device("cuda", 0)
DT = torch.bfloat16
PLAN = tuple(list(range(0, 22)) + list(range(25, 30)))  # 27 层 ASP-X²
GUIDE_LAYERS = (13, 14, 15)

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
    """装配冻结基线，返回共享对象字典。

    注意：本函数是内部研究路径（教师 M85 + 私有缓存目录），需要 teacher_generator /
    _infer_27layer_accept / _infer_merge_sxpl_attn。公开发布权重请走 public_runtime.build_engine。
    """
    _setup_internal_paths()
    import sxplcore_rational as SR
    from asp_x2 import ASPX2Attention
    import teacher_generator as TG
    from _infer_27layer_accept import M85, HUMMING
    from _infer_merge_sxpl_attn import SXPLCoreAdapter, _make_core, attach_grid_hook, make_guide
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
                # V1.0.3：all_edit 只需全局均值 -> 分块累加（不建 rho_chunks、不 cat）；
                # 偏置全在 GPU 上算（无 float()/round() 同步），日志默认关闭。
                _log_on = os.environ.get("PYRAGATE_REFGAP_LOG", "0") == "1"
                if region == "mass_split":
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
                    med = rho_all.median()
                    edit_m = (rho_all < med)
                    rho_edit = (rho_all * edit_m).sum() / edit_m.sum().clamp_min(1)
                    rho_keep = (rho_all * (~edit_m)).sum() / (~edit_m).sum().clamp_min(1)
                else:  # all_edit
                    med = None; edit_m = None
                    rho_sum = None; n_q = 0
                    for st in range(REF_LEN, s, Bc):
                        ed = min(st + Bc, s)
                        qc = qh[:, :, st:ed, :]
                        s_ref = torch.matmul(qc.float(), k_ref.float().transpose(-2, -1)) * scale_s
                        s_rest = torch.matmul(qc.float(), k_rest.float().transpose(-2, -1)) * scale_s
                        mx = torch.maximum(s_ref.max(dim=-1, keepdim=True).values,
                                           s_rest.max(dim=-1, keepdim=True).values)
                        er = torch.exp(s_ref - mx).sum(dim=-1)
                        eo = torch.exp(s_rest - mx).sum(dim=-1)
                        r = er / (er + eo).clamp_min(1e-12)
                        rho_sum = r.sum() if rho_sum is None else (rho_sum + r.sum())
                        n_q += r.numel()
                    rho_edit = rho_sum / max(n_q, 1)
                    rho_keep = rho_edit
                # 全 GPU 标量：不做 float() 同步
                b_edit = torch.clamp(ge * torch.log(1.0 / torch.clamp(rho_edit, min=floor)) * sc,
                                     min=0.0, max=edit_clip)
                b_keep = -gk * torch.log(1.0 / torch.clamp(rho_keep, min=floor)) * sc
                state["mass"][li] = rho_edit
                state["delta_last"][li] = b_edit
                if _log_on:
                    state["b_log"].append({"layer": li, "rho_edit": round(float(rho_edit), 6),
                                           "rho_keep": round(float(rho_keep), 6),
                                           "b_edit": round(float(b_edit), 4),
                                           "b_keep": round(float(b_keep), 4)})

            # --- Pass 2: 施加 Eq.4/5 偏置, log-sum-exp 组合输出 ---
            out = torch.empty_like(qh)
            # 首帧 query: 无偏置, sdpa flash
            # V1.0.3：mass_ref 只是诊断统计（不参与输出），此前每层每步额外算一遍
            # 首帧 QK^T 仅用于记录；默认关闭（PYRAGATE_REFGAP_DIAG=1 可开）。
            if os.environ.get("PYRAGATE_REFGAP_DIAG", "0") == "1":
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
                    bq = torch.where(edit_m[:, :, off:off + (ed - st)], b_edit, b_keep)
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


def apply_tedio(E, start_step=9, guided_steps=3, niters=3, eta_rel=0.005, topk=1, block=2,
                frames=None):
    """挂可选 TeDiO (需 p0_samplers/tedio_p0 在路径中), 返回定制 sampler_fn 或 None。

    frames=None 时从采样输入 latent 的 T 维动态推断（不再硬编码 9），兼容任意帧数；
    梯度期由 tedio_grad_at 临时切回可微后端，避免与 rope_fast / adaln fast / KV 缓存冲突。
    """
    try:
        from p0_samplers import sample_euler_tedio
    except Exception:
        return None
    attn = E["asp_attn"][block]
    logs = []
    def sampler_fn(model, x, sigmas, extra_args=None, callback=None, disable=None):
        nf = int(frames) if frames is not None else (int(x.shape[2]) if x.dim() == 5 else 9)
        return sample_euler_tedio(model, x, sigmas, extra_args=extra_args, callback=callback,
                                  disable=disable, attn_mod=attn, frames=nf, num_heads=24, head_dim=128,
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

    # stride 免拷贝：native ROCm kernel 按真实 stride 读取，与 .contiguous() 逐位等价(maxdiff=0)
    strided = os.environ.get("PYRAGATE_SAGE_STRIDED", "1").strip().lower() not in ("0", "false", "no", "off")
    def sage_core(li):
        m = asp_attn[li]
        nh, hd = m.num_heads, m.head_dim
        def core(q, k, v):
            if not state["enabled"]:
                return orig[li](q, k, v)
            state["calls"] += 1
            b, s, _ = q.shape
            kl, vl = k.shape[1], v.shape[1]
            if strided:
                qh = q.view(b, s, nh, hd).transpose(1, 2)
                kh = k.view(b, kl, nh, hd).transpose(1, 2)
                vh = v.view(b, vl, nh, hd).transpose(1, 2)
            else:
                qh = q.view(b, s, nh, hd).transpose(1, 2).contiguous()  # [B,nh,S,hd] HND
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


def make_rpu_x2_sampler(order_max: int = 3, damping: bool = False,
                        kappa: float = 10.0, mu: float = 10.0,
                        adaptive: bool = False, tau=(3.5, 2.2, 1.9, 1.75),
                        variant: str = "bh1", cache_D=None, fast: bool = True):
    """RPU-Solver-X2：UniPC-2M 主积分 + 历史差商高阶修正 + 单一有理阻尼（0 额外 NFE）.

    架构（相对原 RPU-Solver-X 做数学精简）：
      1. UniPC-2M            基础积分与预测（严格复用官方 UPC.UniPC，不重造系数）
      2. History Difference  非均匀 λ 节点的 Newton 差商重构（只缓存真实模型输出）
      3. Rational Limiter    单一集中有理阻尼 α_n = 1/(1+κη²+μξ²)
      4. Adaptive Virt-Order 自适应高阶修正 p_n ∈ {2..order_max}

    关键数学约定（避免「未经归一化的差分直接相加」）：
      高阶修正 C_p 实现为「官方 UniPC order-p predictor − order-2 predictor」之差：
        C_p = P_UniPC(p, use_corrector=False) − P_UniPC(2, use_corrector=False)
      由于 UniPC 的 predictor 本身是由 (λ_i, D_i) 的 Newton 一阶差商 D1s 经指数积分
      系数 rhos_p（含 φ_k）按实际非均匀时间节点 rks 组合而成，C_p 天然满足对应积分
      系数与时间节点条件；Σ_{p=3}^{p_n} C_p = P(p_n) − P(2)（望远镜）。
      且 predictor 为纯缓存张量运算 → 全程 0 额外 NFE，不构造 Jacobian，不做高维拟合。

    与速度 v_θ 的等价性：ComfyUI UniPC 以 noise-prediction → x0-prediction D 为历史，
    D 与 v 线性等价，Δ^k 差商与 RMS 比值在线性变换下不变，故在 D 空间实现等价。

    α_n=0 或 p_n=2 时严格退化为官方 UniPC-2M（与 make_unipc_sampler(order=2) 逐位一致）。
    """
    from comfy.extra_samplers import uni_pc as UPC
    import comfy.samplers
    order_max = max(2, int(order_max))
    damping = bool(damping)
    adaptive = bool(adaptive)
    kappa, mu = float(kappa), float(mu)
    tau = tuple(float(x) for x in tau)
    # 计算 D3/C4（η、ξ、d_n）需 4 个真实输出，故缓存至少 4 份；高阶再按 order_max 扩
    cache_D = max(4, int(cache_D)) if cache_D else max(4, order_max)
    eps = 1e-6

    def rms(t):
        tf = t.float()
        return torch.sqrt(torch.mean(tf * tf) + eps)

    def sample_fn(model, noise, sigmas, extra_args=None, callback=None, disable=None):
        extra_args = extra_args or {}
        timesteps = sigmas.clone()          # 原生 sigma 网格，与 E0/Euler 同源
        if timesteps[-1] == 0:
            timesteps[-1] = 0.001
        ns = UPC.SigmaConvert()
        q = noise / torch.sqrt(1.0 + timesteps[0] ** 2.0)
        model_fn = UPC.model_wrapper(
            lambda inp, sigma, **kw: UPC.predict_eps_sigma(model, inp, sigma, **kw),
            ns, model_type="noise", guidance_type="uncond", model_kwargs=extra_args)
        uni_pc = UPC.UniPC(model_fn, ns, predict_x0=True, thresholding=False, variant=variant)
        steps = len(timesteps) - 1
        order = 2                           # 基础引擎恒为 UniPC-2M
        hist_t, hist_D = [], []             # 扩展历史缓冲（仅真实模型输出）
        nfe = [0]
        bshape = (-1, *([1] * (q.dim() - 1)))

        def real_D(x, t):
            nfe[0] += 1
            return uni_pc.model_fn(x, t)

        def push(t, D):
            hist_t.append(t); hist_D.append(D)
            if len(hist_t) > cache_D:
                hist_t.pop(0); hist_D.pop(0)

        def pred(order_q, x, t_next):
            """官方 UniPC order-q predictor（0 NFE，仅用缓存历史；历史不足返回 None）。"""
            if len(hist_D) < order_q:
                return None
            return uni_pc.multistep_uni_pc_bh_update(
                x, hist_D[-order_q:], hist_t[-order_q:], t_next, order=order_q,
                use_corrector=False)[0]

        def divdiff(k):
            """最近 k+1 个真实输出在非均匀 λ 节点上的 k 阶 Newton 差商。"""
            if len(hist_D) < k + 1:
                return None
            lam = [ns.marginal_lambda(t) for t in hist_t[-(k + 1):]]
            dd = list(hist_D[-(k + 1):])
            for j in range(1, k + 1):
                dd = [(dd[m + 1] - dd[m]) / (lam[m + j] - lam[m]).reshape(bshape)
                      for m in range(len(dd) - 1)]
            return dd[0]

        def pred_multi(t_next, max_order):
            """共享底座一次算出 P_2..P_max_order，与官方 multistep_uni_pc_bh_update predictor 逐位一致。

            marginal_lambda/std/alpha、h_phi/b 系数、x_t_、D1_i 均只算一次；
            仅 rhos_p 随阶数变化（小 (q-1)x(q-1) 标量 solve），避免每阶重复调用整套 bh_update。
            """
            K = min(len(hist_D), max_order)
            if K < 2:
                return {}
            D_cur = hist_D[-1]; t_cur = hist_t[-1]
            lam_cur = ns.marginal_lambda(t_cur)
            lam_next = ns.marginal_lambda(t_next)
            h = lam_next - lam_cur
            hh = -h[0]                                    # predict_x0
            B_h = hh if variant == "bh1" else torch.expm1(hh)
            h_phi_1 = torch.expm1(hh)
            h_phi_k = h_phi_1 / hh - 1
            factorial_i = 1
            b_seq = []
            for _ in range(K):
                b_seq.append(h_phi_k * factorial_i / B_h)
                factorial_i *= (len(b_seq) + 1)           # 官方 factorial_i *= (i+1)
                h_phi_k = h_phi_k / hh - 1 / factorial_i
            rk_base, D1s = [], []
            for i in range(1, K):
                lam_i = ns.marginal_lambda(hist_t[-1 - i])
                rk = ((lam_i - lam_cur) / h)[0]
                rk_base.append(rk)
                D1s.append((hist_D[-1 - i] - D_cur) / rk)
            sigma_cur = ns.marginal_std(t_cur)
            sigma_next = ns.marginal_std(t_next)
            alpha_next = ns.marginal_alpha(t_next)
            x_t_ = (sigma_next / sigma_cur).reshape(bshape) * q \
                   - (alpha_next * h_phi_1).reshape(bshape) * D_cur
            coef = (alpha_next * B_h).reshape(bshape)
            D1_stack = torch.stack(D1s, dim=1)            # [B, K-1, *shape]
            rk_stack = torch.stack(rk_base)
            one = torch.ones_like(hh)
            P = {}
            for order_q in range(2, K + 1):
                d1q = D1_stack[:, :order_q - 1]
                if order_q == 2:
                    rhos_p = torch.tensor([0.5], device=q.device, dtype=d1q.dtype)
                else:
                    rks_q = torch.cat([rk_stack[:order_q - 1], one.unsqueeze(0)])
                    Rq = torch.stack([torch.pow(rks_q, j) for j in range(order_q)])
                    bq = torch.stack(b_seq[:order_q])
                    rhos_p = torch.linalg.solve(Rq[:-1, :-1], bq[:-1])
                pred_res = torch.tensordot(d1q, rhos_p, dims=([1], [0]))
                P[order_q] = x_t_ - coef * pred_res
            return P

        trace_on = os.environ.get("RPU_X2_TRACE", "0") == "1"

        for step_index in range(steps):
            if step_index == 0:
                vec_t = timesteps[0].expand(q.shape[0])
                D0 = real_D(q, vec_t)
                model_prev_list = [D0]; t_prev_list = [vec_t]
                push(vec_t, D0)
            elif step_index < order:               # step_index == 1 (init_order=1)
                vec_t = timesteps[1].expand(q.shape[0])
                q, model_x = uni_pc.multistep_uni_pc_bh_update(
                    q, model_prev_list, t_prev_list, vec_t, step_index,
                    use_corrector=True)
                nfe[0] += 1
                if model_x is None:
                    model_x = real_D(q, vec_t)
                model_prev_list.append(model_x); t_prev_list.append(vec_t)
                push(vec_t, model_x)
            else:
                extra_final_step = 1 if step_index == steps - 1 else 0
                for step in range(step_index, step_index + 1 + extra_final_step):
                    vec_t = timesteps[step].expand(q.shape[0])
                    step_order = min(order, steps + 1 - step)   # lower_order_final
                    use_corrector = (step < steps)
                    x2, model_x = uni_pc.multistep_uni_pc_bh_update(
                        q, model_prev_list, t_prev_list, vec_t, step_order,
                        use_corrector=use_corrector)
                    if use_corrector:
                        nfe[0] += 1
                        # ===== RPU-X2 高阶差商修正 + 单一有理阻尼（0 额外 NFE）=====
                        # 步长门控：末步 h 突变(如 0.42->0.001 => h≈6)时高阶外推病态，
                        # 与论文「预测分歧过大→回退 UniPC-2M」及官方 lower_order_final 一致，
                        # 平稳步(h<=1)才启用高阶修正。
                        h_val = float((ns.marginal_lambda(vec_t) - ns.marginal_lambda(hist_t[-1])).mean())
                        p_cap = min(order_max, len(hist_D), max(2, steps + 1 - step))  # lower_order_final
                        # 惰性早退：末步大步长 / 历史不足 3 点时无需任何高阶计算，直接回退 UniPC-2M
                        if h_val > 1.0 or len(hist_D) < 3:
                            p_n = 2; alpha_n = 0.0
                            eta = xi = d_n = torch.zeros((), device=q.device)
                            P2 = P3 = P4 = None
                        else:
                            if fast:
                                # V1.0.3：自适应判阶只需要 P2/P3/P4；先把 pred_multi 截到 4 阶，
                                # 5/6 阶仅在实际选中时才补算（pred() 与 pred_multi 逐位一致）。
                                Pall = pred_multi(vec_t, min(p_cap, 4))
                                P2 = Pall.get(2); P3 = Pall.get(3); P4 = Pall.get(4)
                            else:
                                P2 = pred(2, q, vec_t)
                                P3 = pred(3, q, vec_t)
                                P4 = pred(4, q, vec_t)
                            C3 = (P3 - P2) if (P3 is not None and P2 is not None) else None
                            C4 = (P4 - P3) if (P4 is not None and P3 is not None) else None
                            # 有理阻尼 α_n 的两个低成本归约量（步长归一化的无量纲差商，
                            # 消除 1/h^p 随非均匀 λ 网格的漂移，使 κ/μ 为 O(1) 稳定系数）
                            D2 = divdiff(2); D3 = divdiff(3)
                            hist_short = damping and (D2 is None or D3 is None)
                            if damping and not hist_short:
                                D2s = D2 * (h_val ** 2)
                                D3s = D3 * (h_val ** 3)
                                eta = rms(D3s) / (rms(D2s) + eps)
                                xi = rms(D2s) / (rms(hist_D[-1]) + eps)
                                alpha_n = 1.0 / (1.0 + kappa * eta * eta + mu * xi * xi)
                            else:
                                eta = xi = torch.zeros((), device=q.device)
                                alpha_n = 0.0 if hist_short else 1.0  # 历史不足→回退 UniPC-2M
                            # 虚拟阶数选择
                            if adaptive:
                                if C3 is None:
                                    p_n = 2; alpha_n = 0.0; d_n = 1e9
                                else:
                                    d_n = (rms(C4 - C3) / (rms(C3) + eps)) if C4 is not None else 1e9
                                    if d_n > tau[0]:
                                        p_n = 2; alpha_n = 0.0
                                    elif d_n > tau[1]:
                                        p_n = 3
                                    elif d_n > tau[2]:
                                        p_n = 4
                                    elif d_n > tau[3]:
                                        p_n = 5
                                    else:
                                        p_n = 6
                                    p_n = min(p_n, p_cap)
                            else:
                                d_n = torch.zeros((), device=q.device)
                                p_n = p_cap
                            if p_n >= 3 and alpha_n > 0.0 and P2 is not None:
                                if fast:
                                    Ppn = Pall.get(p_n)
                                    if Ppn is None:
                                        # 仅在自适应真正选中 5/6 阶时补算
                                        Ppn = pred(p_n, q, vec_t)
                                else:
                                    Ppn = {3: P3, 4: P4}.get(p_n, pred(p_n, q, vec_t))
                                if Ppn is not None:
                                    x2 = x2 + alpha_n * (Ppn - P2)
                        if trace_on:
                            print(f"  [RPU-X2] step {step:2d} sigma={float(timesteps[step]):.4f}->"
                                  f"{float(timesteps[step+1]):.4f} p_n={p_n} alpha={float(alpha_n):.4f} "
                                  f"eta={float(eta):.3e} xi={float(xi):.3e} d={float(d_n):.3e} "
                                  f"hist={len(hist_D)} nfe={nfe[0]}", flush=True)
                    # 官方滑动窗口更新
                    for j in range(order - 1):
                        t_prev_list[j] = t_prev_list[j + 1]
                        model_prev_list[j] = model_prev_list[j + 1]
                    t_prev_list[-1] = vec_t
                    if step < steps:
                        if model_x is None:
                            model_x = real_D(x2, vec_t)
                        model_prev_list[-1] = model_x
                        push(vec_t, model_x)
                    q = x2
            if callback is not None:
                callback({'x': q, 'i': step_index, 'denoised': hist_D[-1] if hist_D else q})
        q /= ns.marginal_alpha(timesteps[-1])
        if trace_on:
            print(f"  [RPU-X2] DONE nfe={nfe[0]} (official UniPC-2M = {steps})", flush=True)
        return q

    return comfy.samplers.KSAMPLER(sample_fn)


def _unipc_phi_weights(h: float, deg: int):
    """与官方 UniPC 对齐的指数积分系数 w_k = k!·φ_{k+1}(-h) = ∫₀¹ e^{-h(1-s)} s^k ds (k>=1).

    predict_x0 + bh1 约定下 hh=-h, B_h=hh，UniPC 的 b_i = i!·φ_{i+1}(hh)/B_h·hh
    化简即 b_i = i!·φ_{i+1}(-h)，故 w_k 与 UniPC b_k 逐项相等；pred_res=Σ_{k>=1} c_k·w_k
    配合 q = x_t_ - α_next·B_h·pred_res 与 UniPC 高阶 predictor 数值底座严格一致。
    h→0 时 w_k→1/(k+1)，与旧的均匀区间积分权重连续；大 h 时指数衰减，消除 c₂/3 无界外推。
    """
    import math
    z = -float(h)                       # predict_x0 约定 hh = -h
    w = [0.0] * (deg + 1)               # w_0=0 (常数项 c_0=D_0 已由 x_t_ 精确吸收)
    if abs(z) < 1e-2:
        # φ_{k+1}(z) = Σ_{j>=0} z^j/(j+k+1)!，小 |z| 无灾难性相消
        for k in range(1, deg + 1):
            s = 0.0
            term = 1.0 / math.factorial(k + 1)
            for j in range(12):
                s += term
                term *= z / (j + k + 2)
            w[k] = math.factorial(k) * s
        return w
    phi = math.expm1(z) / z             # φ_1(z)
    for k in range(1, deg + 1):
        phi_next = (phi - 1.0 / math.factorial(k)) / z   # φ_{k+1}(z)
        w[k] = math.factorial(k) * phi_next
        phi = phi_next
    return w


def make_flow_wls_sampler(poly_degree: int = 2, beta: float = 0.5, exp_weight: bool = False):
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
    exp_weight=True 时把积分区间权重从均匀 1/(k+1) 换成 UniPC 对齐的指数积分 φ_k
    权重 w_k=k!·φ_{k+1}(-h)（严格 WLS 抛物线，大步长自动衰减，消除偏亮过冲）；
    默认 False 保持旧路径逐位可复现。
    """
    from comfy.extra_samplers import uni_pc as UPC
    import comfy.samplers
    poly_degree = int(poly_degree)
    beta = float(beta)
    exp_weight = bool(exp_weight)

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
            h_val = float(h.mean())
            # 积分区间权重 (除 k=0 常数项): 旧=均匀 1/(k+1)(仅 h→0 成立);
            # exp_weight=UniPC 对齐的指数积分 φ_k 权重 k!·φ_{k+1}(-h), 大 h 自动衰减
            if exp_weight:
                w_list = _unipc_phi_weights(h_val, deg)
            else:
                w_list = [0.0] + [1.0 / (k + 1) for k in range(1, deg + 1)]
            w_int = torch.tensor(w_list, device=q.device, dtype=coef.dtype)
            pred_res = (coef * w_int[:, None]).sum(dim=0).reshape(q.shape)
            # 末步到 0 时 h 会突变(如 0.42->0.001 => h≈6), 大 h 放大外推项导致过冲;
            # 与 UniPC lower_order_final 一致: 用步长门控压回一阶(仅 x_t_), 不做多步外推
            # 注: 打开 exp_weight 时 φ_k 已自然衰减, 仍保留同一门控以保持严格单变量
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
                      f"h={float(h):.4f} deg={deg} exp_w={int(exp_weight)} w_int={[round(x,4) for x in w_list]} "
                      f"D0std={float(D0.std()):.4f} prstd={float(pred_res.std()):.4f} "
                      f"x_std={float(q.std()):.4f}", flush=True)
            if callback is not None:
                callback({'x': q, 'i': i, 'denoised': D0})
        q /= ns.marginal_alpha(timesteps[-1])
        return q

    return comfy.samplers.KSAMPLER(sample_fn)
