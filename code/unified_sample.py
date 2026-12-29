# -*- coding: utf-8 -*-
"""统一采样器（默认基线 v2 = FAG_BDLR 4.5581B 含 DTCWT6 + 免训练叠加默认启用）.

默认启用（v2 默认基线，见 DEFAULT_BASELINE_V2_20261227.md）：
  - DTCWT6Guide L13-15（已在冻结权重内，build_engine 默认装配）
  - 首帧锚定 I2V（denoise_mask 固定参考帧，真正保人形；默认参考图按 prompt_idx）
  - RefGAP-online Eq.5 在线强度（γ_edit=0.6，all_edit，fused+后半层）
  - TeDiO 时序对角带平滑（与 RefGAP 分时生效，避免显存叠加）
回滚：
  - --pure-t2v：一键关闭全部叠加，逐位对齐冻结基线 4.5581B（maxdiff=0.0）
  - --no-i2v / --no-refgap / --no-tedio：单独关闭某一叠加
  - 手动档 --refgap-fast / --refgap-delta 覆盖默认在线档

仅输出 latent.pt + meta.json；正式解码由独立进程 fast_vae_decode.py --mode full 完成，
避免 9.31GB 扩散模型与 12.58GB FULL 解码同进程 OOM。
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import unified_engine as UE
import comfy.samplers

ap = argparse.ArgumentParser()
ap.add_argument("--prompt-idx", type=int, default=0)
ap.add_argument("--engine", default="auto", choices=["auto", "public", "internal"],
                help="装配路径：auto=有发布权重走 public(release 权重)，否则 internal(研究教师路径)")
ap.add_argument("--weights-dir", default=None, help="发布权重目录 (默认 PYRA_WEIGHTS_DIR 或 code/../weights)")
ap.add_argument("--vae-ckpt", default=None, help="VAE 权重 (默认 PYRA_VAE_CKPT)")
ap.add_argument("--text-encoder", default=None, help="UMT5-XXL 文本编码器 (默认 PYRA_TEXT_ENC)")
ap.add_argument("--cond-cache", default=None, help="预计算 text cond 目录 (默认 PYRA_COND_CACHE)")
ap.add_argument("--prompt", default=None, help="提示词文本 (public 且无 cond cache 时必填)")
ap.add_argument("--seed", type=int, default=UE.SEED)
ap.add_argument("--steps", type=int, default=UE.STEPS)
ap.add_argument("--ref-image", default=None, help="参考图路径：.npy[33,H,W,3] 或 .png/.jpg (默认按 prompt_idx 取)")
ap.add_argument("--ref-images", default=None, help="V1.1/P1 多参考 JSON 文件 (list[dict]: path/role/identity_id/region)；默认 None 走单参考逐位等价路径")
ap.add_argument("--identity-phase", default=None, help="V1.1/P2 PoCo 身份侧信息 JSON ({identity_id: phase})；默认 None 关闭 R_id 逐位等价")
ap.add_argument("--layer-coeff", default=None, help="V1.1/P3 Vera 30 层系数 JSON (长度 30)；默认 None 全 0 逐位等价")
ap.add_argument("--ref-frame", type=int, default=16, help="参考图来自 .npy 时取哪一帧")
ap.add_argument("--pure-t2v", action="store_true", help="一键关闭全部叠加，逐位对齐冻结基线 4.5581B (maxdiff=0.0)")
ap.add_argument("--no-i2v", action="store_true", help="关闭首帧锚定 I2V")
ap.add_argument("--no-refgap", action="store_true", help="关闭 RefGAP-online")
ap.add_argument("--no-tedio", action="store_true", help="关闭 TeDiO")
ap.add_argument("--refgap-delta", type=float, default=0.0)
ap.add_argument("--refgap-alpha", type=float, default=0.0)
ap.add_argument("--refgap-target", type=float, default=0.10)
ap.add_argument("--refgap-fast", action="store_true", help="fused 分块 + 后半层轻量化版 (固定δ, 覆盖在线档)")
ap.add_argument("--refgap-chunk", type=int, default=256)
ap.add_argument("--refgap-online", action="store_true", default=True, help="默认启用：论文 Eq.5 在线强度 (γ_edit/γ_keep)")
ap.add_argument("--gamma-edit", type=float, default=0.6)
ap.add_argument("--gamma-keep", type=float, default=0.8)
ap.add_argument("--online-region", default="all_edit", choices=["all_edit", "mass_split"])
ap.add_argument("--online-scale", type=float, default=1.0)
ap.add_argument("--tedio", action="store_true", default=False, help="显式 opt-in：TeDiO 时序对角带平滑（默认关闭）")
ap.add_argument("--tedio-start", type=int, default=9)
ap.add_argument("--tedio-eta", type=float, default=0.005)
ap.add_argument("--mist-ia", type=float, default=0.0, help="MIST 思想 IA 去线性漂移强度 (0=关)")
ap.add_argument("--mist-st", type=float, default=0.0, help="MIST 思想 ST 二次能量阈值 (0=关)")
ap.add_argument("--mist-scope", default="channel", choices=["channel", "global"])
ap.add_argument("--light", default=None, help="LiveLight 3D 光照参数 x,y,z,intensity,r,g,b (逗号分隔 7 数)")
ap.add_argument("--light-ckpt", default=os.environ.get("PYRA_LIGHT_CKPT", "<CACHE_DIR>/ll_ckpt/livelight_analytic.pt"), help="LiveLight 适配器权重路径")
ap.add_argument("--light-gate", type=float, default=1.0, help="LiveLight 输出门控 (默认 1.0 启用; 0=关逐位透传)")
ap.add_argument("--light-strength", type=float, default=1.0, help="LiveLight 残差强度缩放")
ap.add_argument("--light-layers", default=None, help="注入浅层索引，如 0,1,2,3,4,5 (默认前 6 层)")
ap.add_argument("--light-from-ref", action="store_true", help="从参考图亮度/色温启发式估计光照参数")
ap.add_argument("--no-light", action="store_true", help="关闭 LiveLight 光照模块（回滚到 gate=0 逐位透传）")
ap.add_argument("--sage-attn", action="store_true", default=True, help="默认启用：27L self-attn 替换为 SageAttention ROCm (INT8 QK+FP16 PV)")
ap.add_argument("--no-sage-attn", action="store_false", dest="sage_attn", help="关闭 SageAttention，回退 SDPA")
ap.add_argument("--solver", default="rpu_x2", choices=["euler", "unipc", "flow_wls", "rpu_x2"], help="L1 更新规则：rpu_x2(默认=E4_fast: UniPC-2M+差商高阶+有理阻尼+自适应2-6阶) | euler | unipc(预测-校正) | flow_wls(WLS 加权最小二乘)")
ap.add_argument("--unipc-order", type=int, default=2, help="UniPC 阶数，2=2M (默认), 3=3M")
ap.add_argument("--unipc-variant", default="bh1", choices=["bh1", "bh2"])
ap.add_argument("--rpu-order-max", type=int, default=6, help="RPU-X2 最高虚拟阶数 (默认 6 = E4_fast)")
ap.add_argument("--rpu-damping", action="store_true", default=True, help="RPU-X2 单一有理阻尼 α_n=1/(1+κη²+μξ²)（默认开；--no-rpu-damping 回退）")
ap.add_argument("--no-rpu-damping", action="store_false", dest="rpu_damping", help="关闭 RPU-X2 有理阻尼")
ap.add_argument("--rpu-kappa", type=float, default=10.0, help="RPU-X2 有理阻尼 κ 系数")
ap.add_argument("--rpu-mu", type=float, default=10.0, help="RPU-X2 有理阻尼 μ 系数")
ap.add_argument("--rpu-adaptive", action="store_true", default=True, help="RPU-X2 自适应虚拟阶数 2..order_max（默认开；--no-rpu-adaptive 回退固定阶）")
ap.add_argument("--no-rpu-adaptive", action="store_false", dest="rpu_adaptive", help="关闭 RPU-X2 自适应阶数（用固定 order_max）")
ap.add_argument("--rpu-tau", default="3.5,2.2,1.9,1.75", help="RPU-X2 自适应降阶阈值 τ2,τ3,τ4,τ5（按 12 步实测 d_n 校准）")
ap.add_argument("--rpu-cache", type=int, default=None, help="RPU-X2 真实模型输出缓存份数 (默认=order_max)")
ap.add_argument("--rpu-no-fast", action="store_true", help="关闭 RPU-X2 共享底座快速路径（仅用于逐位对照/回滚）")
ap.add_argument("--wls-degree", type=int, default=1, help="Flow-WLS 拟合阶数：1=稳定线性(默认, 真图验收); 2=抛物线(有偏亮伪影, 不接默认)")
ap.add_argument("--wls-beta", type=float, default=0.0, help="Flow-WLS 时间衰减权重 beta (0=OLS, 默认)")
ap.add_argument("--wls-exp-weight", action="store_true", help="Flow-WLS 用 UniPC 对齐的指数积分 φ_k 权重替代均匀 1/(k+1)（严格抛物线，默认关以保持旧路径可复现）")
# 三层采样架构（见 SAMPLER_THREE_LAYER_ARCH_20261227.md）
ap.add_argument("--update-rule", default=None, choices=["euler", "unipc2m", "flow_wls", "rpu_x2"],
                help="L1 互斥更新规则（显式指定时由它决定最终执行路径；与显式 --solver 冲突直接报错）")
ap.add_argument("--sigma-grid", default="native", choices=["native", "karras"],
                help="与 L1 正交的 sigma 网格；karras 预留未实现（采样路径仍 simple，传入会被拒绝）；Flow-WLS/RPU-X2 须用 native")
ap.add_argument("--self-refining", action="store_true", help="L2 步内自审 P&P 内循环 (Self-Refining ICML26; 与 TeDiO 互斥)")
ap.add_argument("--sr-steps", type=int, default=3, help="触发 P&P 的步数 (前 N 步)")
ap.add_argument("--sr-k", type=int, default=2, help="P&P 内循环迭代次数 K (2~3)")
ap.add_argument("--sr-tau", type=float, default=0.5, help="不确定度阈值分位数 (越低越保守)")
ap.add_argument("--sr-mask", default="element", choices=["element", "patch"])
ap.add_argument("--sr-fixed-eps", action="store_true", help="K 轮复用同一扰动噪声 (自洽定点)")
ap.add_argument("--sadrift", action="store_true", help="L3 速度历史漂移校正+随机精炼（预留）")
ap.add_argument("--flowmo", action="store_true", help="L3 原版梯度 FlowMo（未落地，单卡 20GB OOM；传入会被拒绝）")
ap.add_argument("--flowmo-shrink", type=float, default=0.0, help="L3 FlowMo 免梯度轻量档显式方差收缩强度 (0=关, 推荐 0.3-0.6)")
ap.add_argument("--flowmo-shrink-mode", default="laplacian", choices=["laplacian", "mean"])
ap.add_argument("--flowmo-shrink-norm", default="max", choices=["max", "sqrt", "unit"])
ap.add_argument("--flowmo-shrink-sigma", type=float, default=None, help="仅在高噪声步 sigma>=此值生效 (如 0.5)")
ap.add_argument("--allow-l3-coexist", action="store_true", help="允许 L3 的 SADrift 与 FlowMo 同开")
ap.add_argument("--out", required=True, help="输出 latent.pt 路径")
ap.add_argument("--meta", default=None, help="输出 meta.json 路径 (默认同目录)")
a = ap.parse_args()
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
meta_path = Path(a.meta) if a.meta else out.with_suffix(".json")

# 三层架构校验（L1 互斥 / L2 正交 / L3 协调）
import sampler_arch as SA
# L1 规则与执行路径的单一映射：rpu_x2 是 unipc2m 规则族下的显式子类型，映射到自身
_SOLVER_TO_RULE = {"euler": "euler", "unipc": "unipc2m", "flow_wls": "flow_wls", "rpu_x2": "rpu_x2"}
_RULE_TO_SOLVER = {v: k for k, v in _SOLVER_TO_RULE.items()}
# 显式传参判定（argparse 无法区分默认值与显式传入，直接看原始 argv）
_argv = sys.argv[1:]
_solver_explicit = any(t == "--solver" or t.startswith("--solver=") for t in _argv)
_rule_explicit = a.update_rule is not None
if _rule_explicit:
    _rule = a.update_rule
    # 冲突检查：显式 --solver 与显式 --update-rule 指向不同规则族 → 直接报错，绝不静默覆盖
    if _solver_explicit and _SOLVER_TO_RULE[a.solver] != _rule:
        raise ValueError(
            f"配置冲突：--solver {a.solver!r} 对应 L1 规则 {_SOLVER_TO_RULE[a.solver]!r}，"
            f"而显式 --update-rule {_rule!r}；两者不一致。请只指定其中一个，或改成一致。")
else:
    # 未显式给 --update-rule 时，才由 --solver 推导规则
    _rule = _SOLVER_TO_RULE[a.solver]
# 单一真相：最终执行路径完全由 _rule 决定，验证的配置 == 真正运行的配置
a.solver = _RULE_TO_SOLVER[_rule]
_stack = SA.validate_stack(update_rule=_rule, sigma_grid=a.sigma_grid,
                           self_refining=a.self_refining, sadrift=a.sadrift,
                           flowmo=a.flowmo, flowmo_shrink=(a.flowmo_shrink > 0.0),
                           allow_l3_coexist=a.allow_l3_coexist)
print(f"[sample] L1 resolved: update_rule={_rule} family={_stack['L1']['family']} "
      f"-> solver={a.solver} (solver_explicit={_solver_explicit} rule_explicit={_rule_explicit})", flush=True)
print("[sample] 3-layer stack:", json.dumps(_stack, ensure_ascii=False), flush=True)
if os.environ.get("SAMPLER_DRYRUN") == "1":
    print("[sample] DRYRUN exit after L1 resolution", flush=True)
    sys.exit(0)

# 默认基线 v2：各叠加默认开，--pure-t2v / --no-* 回滚
if a.pure_t2v:
    a.no_i2v = True; a.no_refgap = True; a.no_tedio = True
    a.no_light = True; a.sage_attn = False
    a.refgap_delta = 0.0; a.refgap_alpha = 0.0
use_refgap_online = a.refgap_online and not a.no_refgap and not (a.refgap_fast or a.refgap_delta != 0.0 or a.refgap_alpha != 0.0)
use_tedio = a.tedio and not a.no_tedio and a.solver == "euler" and not a.self_refining  # TeDiO / Self-Refining 均为定制 euler sampler，互斥
# 默认参考图按 prompt_idx（与冻结基线真出图验收同源）
DEFAULT_REF = {
    0: "<K_ROOT>/ai/2026-12-01-16-45-03/p0_test_p0_v2/BASE_dec.npy",
    1: "<K_ROOT>/ai/2026-12-01-16-45-03/p0_p1_base/BASE_dec.npy",
}
ref_image = a.ref_image
if ref_image is None and not a.no_i2v and a.prompt_idx in DEFAULT_REF:
    ref_image = DEFAULT_REF[a.prompt_idx]
    print(f"[sample] default ref for prompt {a.prompt_idx}: {ref_image}", flush=True)

t0 = time.time()
_eng = a.engine
if _eng == "auto":
    _wd = a.weights_dir or os.environ.get("PYRA_WEIGHTS_DIR") or str(Path(__file__).resolve().parent.parent / "weights")
    # V1.0.3 P0：auto 同时识别 Flash (4.2190B) 与 Preview mini (4.5581B) 权重，
    # 统一走公开装配入口；此前只看 Preview 文件名，Flash 权重会被误判成 internal。
    _fl = None
    try:
        import public_runtime as _PR
        _fl = _PR.detect_flavor(_wd)
    except Exception:
        _fl = None
    if _fl is None and (Path(_wd) / "PyraGate-Sakiko-V1.0-Preview-mini.safetensors").exists():
        _fl = "preview"
    _eng = "public" if _fl else "internal"
    print(f"[sample] auto engine -> {_eng} (flavor={_fl}, weights={_wd})", flush=True)
if _eng == "public":
    import public_runtime as PR
    E = PR.build_engine(prompt_idx=a.prompt_idx, prompt=a.prompt, weights_dir=a.weights_dir,
                        vae_ckpt=a.vae_ckpt, text_enc=a.text_encoder,
                        cond_cache=a.cond_cache, steps=a.steps,
                        need_vae=bool(ref_image) or bool(a.ref_images))
    print(f"[sample] engine=public flavor={E.get('flavor')} weights={E['ident']['weights_dir']} "
          f"params={E['ident'].get('assembled_params')} livelight={E['ident'].get('livelight')}", flush=True)
else:
    E = UE.build_engine(a.prompt_idx)
    print("[sample] engine=internal (teacher M85 path)", flush=True)
print("[sample] engine ready", flush=True)

# 关键变量：latent_image / denoise_mask / 定制 sampler
lat_init = None; dmask = None; sampler = E["samp"]
ref_lat = None; restore = lambda: None; rg_state = {}; tedio_logs = []
sage_restore = lambda: None; sage_state = {}
if a.sage_attn:
    # Flash 装配入口已自带 Sage（assemble_flash.sage_attn_fusion），避免重复安装
    _installed = (E.get("ident", {}) or {}).get("sage_attn", {}) or {}
    if _installed.get("enabled"):
        sage_state = dict(_installed)
        print(f"[sample] SageAttention-ROCm already installed by assemble "
              f"({sage_state.get('n_layers')} self-attn layers, strided={sage_state.get('strided')})", flush=True)
    else:
        # 安装顺序：Sage 核在最底层，RefGAP/TeDiO 在其之上 patch，restore 时逐层回退
        sage_restore, sage_state = UE.apply_sage_attn(E)
        print(f"[sample] SageAttention-ROCm installed on {sage_state['n_layers']} self-attn layers", flush=True)

if ref_image:
    p = Path(ref_image)
    if p.suffix == ".npy":
        img = np.load(p).astype(np.float32)[a.ref_frame]
    else:
        from PIL import Image
        img = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    ref_lat = UE.encode_ref_image(E, img)
    lat_init, dmask = UE.i2v_init(E, ref_lat)
    print("[sample] ref image loaded:", tuple(ref_lat.shape), flush=True)

# V1.1 P1/P2/P3：多参考输入与侧信息（全部 opt-in，默认逐位等价 v1.0.4）
if a.ref_images or a.identity_phase or a.layer_coeff:
    import json as _json
    import multi_ref as _MR
    if a.ref_images:
        _spec = _json.load(open(a.ref_images, encoding="utf-8"))
        _pack = _MR.MultiRefPack.from_json(_spec)
        _MR.encode_multi_ref(E, _pack, ref_frame=a.ref_frame)
        _MR.encode_ref_tokens(E, _pack)
        # 首张 person 参考沿用首帧锚定路径；其余参考进入 pack 供 P2/P3 消费（不改 30 层主干）
        if lat_init is None:
            _p0 = _pack.by_role("person")[:1]
            if _p0 and _p0[0].latent is not None:
                lat_init, dmask = UE.i2v_init(E, _p0[0].latent)
        print(f"[sample] P1 MultiRefPack: {len(_pack.refs)} refs, roles="
              f"{ {r: len(_pack.by_role(r)) for r in _MR.VALID_ROLES} }, "
              f"identities={_pack.identity_ids}", flush=True)
    if a.identity_phase:
        _MR.set_identity_phase(_json.load(open(a.identity_phase, encoding="utf-8")))
        print("[sample] P2 PoCo identity side-info enabled", flush=True)
    if a.layer_coeff:
        _MR.set_layer_coeff(_json.load(open(a.layer_coeff, encoding="utf-8")))
        print("[sample] P3 Vera layer-routing coeff enabled", flush=True)

# 采样阶段不使用 VAE（正式解码由独立进程 fast_vae_decode.py 完成）。
# 将 VAE 移出 GPU，释放约 1.31 GiB 常驻显存（单步峰值 12.321→11.227 GiB，lat_std 逐位不变）。
if E.get("vae") is None:
    print("[sample] VAE 未加载（纯 T2V，need_vae=False），跳过 offload", flush=True)
elif os.environ.get("PYRAGATE_VAE_OFFLOAD", "1").strip().lower() not in ("0", "false", "no", "off"):
    try:
        E["vae"].first_stage_model.to("cpu")
        torch.cuda.empty_cache()
        print("[sample] VAE offloaded to CPU for sampling (frees ~1.31 GiB GPU)", flush=True)
    except Exception as _exc:
        print("[sample] VAE offload skipped:", _exc, flush=True)

if use_refgap_online:
    restore, rg_state = UE.apply_refgap_online(
        E, gamma_edit=a.gamma_edit, gamma_keep=a.gamma_keep, region=a.online_region,
        scale=a.online_scale, chunk=a.refgap_chunk)
    print(f"[sample] RefGAP-ONLINE (Eq.5 γe={a.gamma_edit} γk={a.gamma_keep} "
          f"region={a.online_region} scale={a.online_scale}) installed", flush=True)
elif not a.no_refgap and (a.refgap_delta != 0.0 or a.refgap_alpha != 0.0):
    if a.refgap_fast:
        restore, rg_state = UE.apply_refgap_fast(E, delta=a.refgap_delta, chunk=a.refgap_chunk)
        print("[sample] RefGAP-FAST (fused + half layers) installed", flush=True)
    else:
        restore, rg_state = UE.apply_refgap(E, delta=a.refgap_delta, alpha=a.refgap_alpha,
                                            target_mass=a.refgap_target)
        print("[sample] RefGAP (full math) installed", flush=True)

if use_tedio:
    r = UE.apply_tedio(E, start_step=a.tedio_start, eta_rel=a.tedio_eta)
    if r is not None:
        sampler, tedio_logs = r
        # 分时生效: TeDiO 梯度前向只抓 block2 的 q/k 算时序对角带 loss, 不需要 RefGAP 偏移;
        # 暂停 RefGAP 可避免 math attention (16.8GB) 与 autograd 图叠加 OOM (>20GB).
        if (use_refgap_online or a.refgap_delta != 0.0 or a.refgap_alpha != 0.0) and rg_state:
            import p0_samplers
            _orig_grad = p0_samplers.tedio_grad_at
            def _grad_pause_refgap(*args, **kwargs):
                rg_state["enabled"] = False
                try:
                    return _orig_grad(*args, **kwargs)
                finally:
                    rg_state["enabled"] = True
            p0_samplers.tedio_grad_at = _grad_pause_refgap
            print("[sample] TeDiO installed (RefGAP paused during grad)", flush=True)
        else:
            print("[sample] TeDiO installed", flush=True)
    else:
        print("[sample] TeDiO unavailable (p0_samplers not importable)", flush=True)

sr_logs = []
if a.self_refining:
    sr = UE.apply_self_refining(E, start_step=0, guided_steps=a.sr_steps, K=a.sr_k,
                                tau_quantile=a.sr_tau, fixed_eps=a.sr_fixed_eps,
                                mask_mode=a.sr_mask)
    if sr is not None:
        sampler, sr_logs = sr
        print(f"[sample] Self-Refining L2 (steps={a.sr_steps} K={a.sr_k} tau={a.sr_tau} "
              f"mask={a.sr_mask} fixed_eps={a.sr_fixed_eps}) installed, TeDiO off", flush=True)

mist_state = {}
if a.mist_ia != 0.0 or a.mist_st != 0.0:
    mist_state = UE.apply_mist_cfg(E, ia=a.mist_ia, st=a.mist_st, drift_scope=a.mist_scope)
    print(f"[sample] MIST-IA/ST (ia={a.mist_ia} st={a.mist_st} scope={a.mist_scope}) installed", flush=True)

flowmo_state = {}
flowmo_restore = lambda: None
if a.flowmo_shrink > 0.0:
    flowmo_state = UE.apply_flowmo_shrink(
        E, strength=a.flowmo_shrink, mode=a.flowmo_shrink_mode,
        norm=a.flowmo_shrink_norm, sigma_max=a.flowmo_shrink_sigma)
    flowmo_restore = flowmo_state["restore"]
    print(f"[sample] FlowMo-SHRINK (strength={a.flowmo_shrink} mode={a.flowmo_shrink_mode} "
          f"norm={a.flowmo_shrink_norm} sigma_max={a.flowmo_shrink_sigma}) installed", flush=True)

light_state = {}
light_restore = lambda: None
light_val = None
if a.light is not None:
    light_val = tuple(float(x) for x in a.light.split(","))
    assert len(light_val) == 7, "--light 需 7 个数字 x,y,z,intensity,r,g,b"
if a.light_from_ref and ref_lat is not None:
    import livelight_adapter as _LL
    light_val = _LL.light_from_ref_image(img)
    print("[sample] LiveLight light estimated from ref:", light_val, flush=True)
if a.no_light:
    a.light_ckpt = None; a.light_gate = 0.0; a.light_from_ref = False
if a.light_ckpt is not None or a.light_gate != 0.0 or a.light_from_ref:
    ll_layers = [int(x) for x in a.light_layers.split(",")] if a.light_layers else None
    light_restore, light_state = UE.apply_livelight(
        E, light=light_val, ckpt=a.light_ckpt, layers=ll_layers,
        strength=a.light_strength, gate=a.light_gate)
    print(f"[sample] LiveLight (gate={a.light_gate} strength={a.light_strength} "
          f"layers={light_state['layers']} params={light_state['n_params']} "
          f"light={light_state['light']}) installed", flush=True)

# L1 sigma-grid：真正选择 ComfyUI scheduler。
# native -> simple：保持原有默认轨迹。
# karras -> karras：由 ComfyUI 根据当前 model_sampling 的
# sigma_min / sigma_max 生成 Karras rho=7 sigma 序列。
sigma_scheduler = {"native": "simple", "karras": "karras"}[a.sigma_grid]
try:
    ks = comfy.samplers.KSampler(
        E["mp"], steps=a.steps, device=str(UE.DEV),
        sampler="euler", scheduler=sigma_scheduler, denoise=1.0)
except Exception as exc:
    raise RuntimeError(
        f"Failed to construct sigma grid: grid={a.sigma_grid!r}, "
        f"scheduler={sigma_scheduler!r}, steps={a.steps}. "
        f"Check that the installed ComfyUI supports this scheduler.") from exc
sigmas = ks.sigmas
if sigmas.ndim != 1 or sigmas.numel() != a.steps + 1:
    raise RuntimeError(f"Invalid sigma sequence: shape={tuple(sigmas.shape)}, expected [{a.steps + 1}]")
if not torch.isfinite(sigmas).all():
    raise RuntimeError("Sigma sequence contains NaN or Inf")
if not torch.all(sigmas[:-1] > sigmas[1:]):
    raise RuntimeError("Sigma sequence must be strictly descending")
if float(sigmas[-1]) != 0.0:
    raise RuntimeError(f"Expected terminal sigma=0, got {float(sigmas[-1])}")
print(f"[sample] Sigma grid={a.sigma_grid} scheduler={sigma_scheduler} steps={a.steps} "
      f"sigma_max={float(sigmas[0]):.6f} sigma_min={float(sigmas[-2]):.6f} "
      f"sigma_final={float(sigmas[-1]):.6f}", flush=True)
if a.solver == "unipc":
    sampler = UE.make_unipc_sampler(order=a.unipc_order, variant=a.unipc_variant)
    print(f"[sample] UniPC solver installed (order={a.unipc_order} variant={a.unipc_variant}, "
          f"sigma_grid={a.sigma_grid}, TeDiO off)", flush=True)
elif a.solver == "flow_wls":
    sampler = UE.make_flow_wls_sampler(poly_degree=a.wls_degree, beta=a.wls_beta,
                                       exp_weight=a.wls_exp_weight)
    print(f"[sample] Flow-WLS solver installed (degree={a.wls_degree} beta={a.wls_beta} "
          f"exp_weight={a.wls_exp_weight}, native sigma grid, TeDiO off)", flush=True)
elif a.solver == "rpu_x2":
    _tau = [float(x) for x in a.rpu_tau.split(",")]
    sampler = UE.make_rpu_x2_sampler(order_max=a.rpu_order_max, damping=a.rpu_damping,
                                     kappa=a.rpu_kappa, mu=a.rpu_mu, adaptive=a.rpu_adaptive,
                                     tau=_tau, variant=a.unipc_variant, cache_D=a.rpu_cache,
                                     fast=not a.rpu_no_fast)
    print(f"[sample] RPU-Solver-X2 installed (order_max={a.rpu_order_max} damping={a.rpu_damping} "
          f"kappa={a.rpu_kappa} mu={a.rpu_mu} adaptive={a.rpu_adaptive} tau={_tau} "
          f"cache={a.rpu_cache} fast={not a.rpu_no_fast}, sigma_grid={a.sigma_grid}, "
          f"UniPC-2M base, 0 extra NFE)", flush=True)
noise = UE.make_noise(a.seed)
lat0 = torch.zeros(UE.SHAPE, device=UE.DEV, dtype=UE.DT)
torch.cuda.empty_cache(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
ts = time.time()
ctx = torch.enable_grad() if use_tedio else torch.no_grad()
try:
    with ctx:
        lat = comfy.samplers.sample(E["mp"], noise, E["cond"], E["empty"], UE.CFG, UE.DEV,
                                    sampler, sigmas, {},
                                    latent_image=(lat_init if lat_init is not None else lat0),
                                    denoise_mask=dmask, disable_pbar=True, seed=a.seed)
    torch.cuda.synchronize()
    sample_s = round(time.time() - ts, 2)
    peak_GB = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
    lat_f = lat.float().cpu()
    torch.save(lat_f, out)
finally:
    restore()
    sage_restore()
    light_restore()
    flowmo_restore()
    del noise, lat0
    torch.cuda.empty_cache()

meta = {
    "engine": {"name": E.get("engine", "internal"),
               "weights_dir": (E.get("ident") or {}).get("weights_dir"),
               "assembled_params": (E.get("ident") or {}).get("assembled_params")},
    "sigma_schedule": {
        "grid": a.sigma_grid,
        "scheduler": sigma_scheduler,
        "steps": a.steps,
        "rho": 7.0 if a.sigma_grid == "karras" else None,
        "sigma_max": float(sigmas[0]),
        "sigma_min": float(sigmas[-2]),
        "sigma_final": float(sigmas[-1]),
        "values": [float(x) for x in sigmas.cpu().tolist()],
    },
    "prompt_idx": a.prompt_idx, "seed": a.seed, "steps": a.steps, "cfg": UE.CFG,
    "i2v": bool(ref_image), "ref_image": ref_image, "ref_frame": a.ref_frame,
    "pure_t2v": bool(a.pure_t2v), "baseline": "v2_default_overlay" if not a.pure_t2v else "frozen_4p5581b_bitwise",
    "refgap": {"delta": a.refgap_delta, "alpha": a.refgap_alpha, "target": a.refgap_target,
               "fast": a.refgap_fast, "chunk": a.refgap_chunk,
               "online": use_refgap_online, "gamma_edit": a.gamma_edit, "gamma_keep": a.gamma_keep,
               "region": a.online_region, "scale": a.online_scale,
               "n_layers": len(rg_state.get("mass", {})),
               "mass_mean": round(float(np.mean([float(v) for v in rg_state["mass"].values()])), 5) if rg_state.get("mass") else None,
               "b_log_head": rg_state.get("b_log", [])[:6]},
    "tedio": bool(use_tedio), "tedio_n": len(tedio_logs),
    "self_refining": {"enabled": bool(a.self_refining), "steps": a.sr_steps, "K": a.sr_k,
                      "tau": a.sr_tau, "mask": a.sr_mask, "fixed_eps": a.sr_fixed_eps,
                      "calls": len(sr_logs),
                      "log": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}
                              for r in sr_logs[:5]]},
    "mist": {"ia": a.mist_ia, "st": a.mist_st, "scope": a.mist_scope,
             "calls": mist_state.get("calls", 0),
             "drift_mean": [round(x, 4) for x in mist_state.get("drift_mean", [])][:6],
             "st_scale": [round(x, 4) for x in mist_state.get("st_scale", [])][:6]},
    "sage_attn": {"enabled": bool(a.sage_attn), "n_layers": sage_state.get("n_layers", 0),
                  "calls": sage_state.get("calls", 0)},
    "flowmo_shrink": {"strength": a.flowmo_shrink, "mode": a.flowmo_shrink_mode,
                      "norm": a.flowmo_shrink_norm, "sigma_max": a.flowmo_shrink_sigma,
                      "calls": flowmo_state.get("calls", 0),
                      "active_calls": flowmo_state.get("active_calls", 0),
                      "stats": flowmo_state.get("stats", [])[:6]},
    "solver": {"name": a.solver, "update_rule": _rule, "rule_family": _stack["L1"]["family"],
               "order": (a.rpu_order_max if a.solver == "rpu_x2" else
                         (a.unipc_order if a.solver == "unipc" else (a.wls_degree if a.solver == "flow_wls" else 1))),
               "variant": a.unipc_variant if a.solver in ("unipc", "rpu_x2") else None,
               "wls_degree": a.wls_degree, "wls_beta": a.wls_beta,
               "wls_exp_weight": bool(a.wls_exp_weight),
               "rpu": ({"order_max": a.rpu_order_max, "damping": a.rpu_damping,
                        "kappa": a.rpu_kappa, "mu": a.rpu_mu, "adaptive": a.rpu_adaptive,
                        "tau": a.rpu_tau, "cache": a.rpu_cache}
                       if a.solver == "rpu_x2" else None)},
    "sampler_stack": _stack,
    "livelight": {"enabled": bool(light_state), "gate": a.light_gate,
                  "strength": a.light_strength, "light": light_state.get("light"),
                  "layers": light_state.get("layers"), "n_params": light_state.get("n_params"),
                  "calls": light_state.get("calls", 0),
                  "gate_eff": light_state.get("gate_eff", 0.0)},
    "latent": str(out), "sample_s": sample_s, "peak_GB": peak_GB,
    "latent_std": round(float(lat_f.std()), 4), "load_s": round(ts - t0, 2),
}
meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
print("[sample] DONE", json.dumps(meta, ensure_ascii=False), flush=True)
