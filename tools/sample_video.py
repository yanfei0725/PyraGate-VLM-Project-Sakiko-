#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
学生 checkpoint 采样器：UViT3D flow matching -> 48ch latent -> AMD 蜂鸟 VAE -> mp4

不加载教师、不连 ComfyUI 服务；VAE 直接复用 preencode_latent.load_vae（
Hummingbird-Wan2.2-VAE_bf16.safetensors，训练编码同款；路径见 PYRAGATE_VAE_PATH）。

采样口径与 ckpt5044 训练一致：
- t_emb = sinusoidal_timestep_embedding(sigma, t_dim)，内部 t_scale=1000
- text_emb = zeros（阶段1自监督没有文本条件）；A0 后可用 --text-emb 指向 UMT5 缓存
- 显式传 sigma=t，走 SNR 分层条件
- 默认 13 帧 / latent T=4（训练时 9f 已末帧补齐到 T=4）

注意：当前阶段1只做了流匹配自监督，text_emb 为零，因此这条样片检验的是：
架构是否收敛、时序是否稳定、画面有没有崩坏；不检验 prompt 服从度。
"""
import os
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
# 2026-11-29: 采样建模型走 full_stack_v3，默认带官方 Wan2.2 text-cross 初始化路径。
# 该路径在 ROCm/Windows 上加载 19G safetensors + .item() 触发 0xC0000005
# （与训练/门禁同坑）。权重已从 ckpt 恢复，必须跳过官方初始化。
os.environ.setdefault("SAKIKO_SKIP_TEXT_CROSS_INIT", "1")
os.environ.setdefault("AMD_LOG_LEVEL", "0")
os.environ.setdefault("HSA_ENABLE_SDMA", "1")
os.environ.setdefault("ROCM_USE_FLUSH_DEFER", "1")

import argparse
import gc
import json
import os
import subprocess
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("PYRAGATE_ROOT", os.path.dirname(_HERE))
MODEL = os.path.join(ROOT, "model")
TOOLS = os.path.join(ROOT, "tools")
COMFY = os.environ.get("PYRAGATE_COMFY_ROOT", "ComfyUI")
FFMPEG = os.environ.get("PYRAGATE_FFMPEG", "ffmpeg")
sys.path.insert(0, MODEL)
sys.path.insert(0, TOOLS)
sys.path.insert(0, COMFY)
# 2026-12-01 全接线：采样必须能按 ckpt 同图构造 HWM / causal FFN / scene prior。
for _p in (ROOT, ROOT + "/model_hspf", ROOT + "/model_hwm",
           ROOT + "/model_causal", ROOT + "/model_ftoe"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# P0 修复：bootstrap 必须在 torch import 之前完成（本处早于任何 torch 导入）。
import helios_env  # noqa: F401

C = 48
H, W = 28, 48   # 448/16, 768/16（旧 704×480 数据用 --width 704 -> W=44）
DEFAULT_CKPT = os.path.join(ROOT, "model", "ckpt_v2", "backbone_step5044.pt")
DEFAULT_OUT = os.path.join(ROOT, "outputs", "sakiko_step5044_13f.mp4")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=123456)
    ap.add_argument("--save-latent", default="", help="可选：把采样 latent 另存 .pt")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--frames", type=int, default=13, choices=(9, 13),
                    help="9 -> latent T=3；13 -> latent T=4（ckpt5044 用 13）")
    ap.add_argument("--height", type=int, default=448, help="像素高，需被32整除")
    ap.add_argument("--width", type=int, default=768,
                    help="像素宽，需被32整除；新数据 768，旧 704 数据显式传 704")
    ap.add_argument("--sched", choices=("uniform", "teacher", "beta"), default="teacher",
                    help="uniform=σ 等步；teacher=shift8；beta=Beta(0.6,0.6) ppf 时间表")
    ap.add_argument("--beta-alpha", type=float, default=0.6)
    ap.add_argument("--beta-beta", type=float, default=0.6)
    ap.add_argument("--t-shift", type=float, default=8.0)
    ap.add_argument("--sampler", choices=("euler", "renoise", "unipc"), default="euler",
                    help="euler=x-delta*v；renoise=固定初始噪声重加噪；"
                         "unipc=diffusers UniPC(flow_prediction, use_flow_sigmas)")
    ap.add_argument("--astree", action="store_true",
                    help="启用 ASTree 语义调度（不替代 Euler/UniPC 积分；默认关闭）")
    ap.add_argument("--astree-granularity", choices=("fine", "coarse", "causal", "none"),
                    default="coarse", help="本地高层调度意图；无在线 VLM 意图器时显式指定")
    ap.add_argument("--astree-drive", choices=("A_to_B", "B_to_A", "bidirectional"),
                    default="bidirectional")
    ap.add_argument("--astree-confidence", type=float, default=0.5)
    ap.add_argument("--astree-uncertainty", type=float, default=0.5)
    ap.add_argument("--astree-budget-cap", type=float, default=0.5,
                    help="ASTree 跨模态预算上限（0..1），控制残差幅度")
    ap.add_argument("--init-latent", default="", help="可选：从真实 latent 加噪做恢复测试")
    ap.add_argument("--init-sigma", type=float, default=1.0, help="恢复测试的起始噪声级")
    # TeaCache（2026-11-26 标定后接线）：原「输入相对 L1 累积阈值」策略在 ckpt7807 上实测为正反馈
    # （阈值 0.02 → 连续跳 9 步，最终 latent 偏差 17.8%），不采用；采用「高噪声区均匀隔步跳」。
    ap.add_argument("--teacache-stride", type=int, default=0,
                    help="TeaCache 均匀隔步跳：在 [--teacache-lo,--teacache-hi) 步数窗口内每 N 步跳 1 步主干"
                         "（复用上次速度场）。0=关闭（默认）。ckpt7807/20 步实测：stride=2 窗口 0.10~0.65 "
                         "→ 前向 15/20（省 25%%），最终 latent 相对 L1 3.3%%（28.9dB）")
    ap.add_argument("--teacache-lo", type=float, default=0.10, help="TeaCache 跳步窗口起点（占总步数比例）")
    ap.add_argument("--teacache-hi", type=float, default=0.65, help="TeaCache 跳步窗口终点（占总步数比例，不含）")
    # 2026-11-26 本机（RX 7900 XT / gfx1100 / torch 2.9.1+rocm7.2.1）实测的两个提速开关
    ap.add_argument("--no-hipblaslt", action="store_true",
                    help="关闭 hipBLASLt。默认在 import torch 前设 TORCH_BLAS_PREFER_HIPBLASLT=1：PyTorch 2.9.1 默认不在 "
                         "gfx1100 上启用它，实测单步前向 310→258ms。输出与旧版有 bf16 舍入级差异，"
                         "要逐位复现旧采样请加此项")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile 主干前向（实测单步再降到约 225ms）。首次编译约 7 分钟，之后走本机缓存约 8 秒；"
                         "换分辨率/帧数等形状会重新编译。输出与未编译版相对 L1 约 1.0%%（cos 0.9999）")
    ap.add_argument("--compile-mode", choices=("default", "reduce-overhead"), default="default",
                    help="配合 --compile。default：本机实测 225ms/步，稳定。reduce-overhead：编译器管理 CUDA Graph，"
                         "固定输入的基准里 214ms/步，但在本采样循环里实测报「CUDAGraphs 输出被后续运行覆盖」"
                         "（模型内缓存的频带掩码是图输出），暂不建议")
    ap.add_argument("--v-scale", type=float, default=1.0,
                    help="诊断：采样时速度场整体缩放，1.0=原样；用于验证幅值瓶颈")
    ap.add_argument("--set-out-gain", type=float, default=0.0,
                    help="诊断：加载后直接覆盖 full_head.out_gain，0=不改")
    ap.add_argument("--disable-detail", action="store_true", help="诊断：把细节残差头门控置 0")
    ap.add_argument("--full-head-disable", default="",
                    help="诊断：逗号分隔关闭 FullGatedHead 子模块，"
                         "如 patch_norm / dualact_gate / dualact_norm")
    ap.add_argument("--full-head-enable", action="store_true",
                    help="强制启用全部 FullGatedHead 子模块，覆盖 ckpt 中保存的 training disable 集合；"
                         "用于与 3200 raw 全头基线同图对比")
    ap.add_argument("--head-scale", type=float, default=1.0, help="诊断：主头权重整体缩放")
    ap.add_argument("--hf-bypass", type=float, default=0.0,
                    help="诊断：把当前 x 的 2x2 patch 内高频残差按该系数加进 velocity（0=关）")
    ap.add_argument("--seam-blend", type=float, default=0.0,
                    help="采样后只在 patch 接缝两侧做均值混合（0=关，建议 0.20）")
    ap.add_argument("--seam-renorm", action="store_true",
                    help="seam blend 后把 patch 均值逐通道补回 raw std，保色块对比")
    ap.add_argument("--seam-dc-gain", type=float, default=1.0,
                    help="patch 均值归一化增益，1=完全补回 raw")
    ap.add_argument("--structure-guidance", type=float, default=0.0,
                    help="推理期结构 guidance 步长；0=关（只在 latent 空间推 x0hat）")
    ap.add_argument("--sg-every", type=int, default=1,
                    help="每 N 个去噪步做一次 guidance")
    ap.add_argument("--sg-edge-weight", type=float, default=1.0)
    ap.add_argument("--sg-lap-weight", type=float, default=0.5)
    ap.add_argument("--sg-grid-weight", type=float, default=2.0,
                    help="2x2 边界/内部梯度比罚项；防止只刷高频变成 plaid")
    ap.add_argument("--sg-max-sigma", type=float, default=0.85,
                    help="σ 高于此值不 guidance（x0hat 太不可信）")
    ap.add_argument("--sg-min-sigma", type=float, default=0.12)
    ap.add_argument("--predict-x0", action="store_true",
                    help="ckpt 以 x0 参数化训练：把网络输出 x0 转成 v=(x-x0)/σ 再积分")
    ap.add_argument("--dc-correct", choices=("none", "global", "channel"), default="none",
                    help="诊断/兜底：每步把 pred 的 DC 减掉再积分。global=全张量均值；"
                         "channel=按 (T,H,W) 求每通道均值。用于验证采样漂移是否由常值偏置引起")
    ap.add_argument("--stop-sigma", type=float, default=0.0,
                    help="诊断：σ 降到该值即停（0=不停），并用 x0hat=x-σ*v 解码；"
                         "用于检验训练域（t∈[0.5,1]）内的结构")
    ap.add_argument("--text-emb", default="",
                    help="可选：离线 UMT5 文本向量 .pt；空=wired ckpt 自动按同 basename "
                         "从 model/text_todo5913 读取真文本，非 wired ckpt 才用零文本")
    ap.add_argument("--text-token", default="",
                    help="可选：离线 UMT5 token 缓存 .pt（v3 text-cross 用）；"
                         "空=text-cross 整条路不启用")
    # 2026-12-01 全接线：采样侧必须显式给出 CompiledScene，ASTSceneInject 才真正生效。
    ap.add_argument("--scene-json", default="",
                    help="H2 S0 场景 JSON；空=用默认 zs_dataset_s0_594_20261201.json")
    ap.add_argument("--scene-prompt-json", default="",
                    help="prompt->basename 映射；空=用默认 teacher_prompts.json")
    ap.add_argument("--asp-plan", action="store_true",
                    help="从真 prompt 经 ASP 编译 SemanticWorldPlan 并注入 SDS；"
                         "需模型开启 plan_cond_enabled；默认关闭")
    ap.add_argument("--scene-basename", default="",
                    help="指定训练侧的 latent basename；空=按 --scene-index 取")
    ap.add_argument("--scene-index", type=int, default=0,
                    help="未指定 basename 时，从可用场景按字典序取第 N 个（默认 0）")
    # 2026-12-01 架构二次审计修复：采样条件与 wired 训练对齐 + A/B 开关
    ap.add_argument("--no-scene", action="store_true",
                    help="不传 CompiledScene；用于有场景/无场景严格 A/B 对照")
    ap.add_argument("--scene-caption-fallback", action="store_true",
                    help="S0 未命中时用 caption 解析补齐 Z_s（与 wired 训练默认一致）")
    ap.add_argument("--use-scene-prior", action="store_true",
                    help="真正消费 ScenePriorFlow：text -> Z_s -> CompiledScene；默认关")
    ap.add_argument("--scene-prior-steps", type=int, default=20,
                    help="--use-scene-prior 的欧拉积分步数")
    ap.add_argument("--no-wired-text", action="store_true",
                    help="强制零文本；wired ckpt 默认自动从同 basename 的真文本 embedding 读取")
    ap.add_argument("--generation-mode", choices=("legacy", "text_conditioned", "partial_conditioned", "unconditional"),
                    default="legacy")
    return ap.parse_args()


def validate_candidate_args(args):
    from math import isfinite

    if args.astree:
        for name in ("astree_confidence", "astree_uncertainty", "astree_budget_cap"):
            value = getattr(args, name)
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if args.compile or args.teacache_stride >= 2:
            raise ValueError("ASTree requires eager per-step forwards; disable compile and TeaCache")
    mode = args.generation_mode
    if mode == "unconditional":
        if (args.text_emb or args.text_token or args.scene_json
                or args.scene_prompt_json or args.scene_basename or args.scene_caption_fallback
                or args.use_scene_prior or args.init_latent or args.astree or args.compile):
            raise ValueError("Strict unconditional mode cannot accept semantic, scene, reference or ASTree inputs")
        if args.init_sigma != 1.0:
            raise ValueError("Strict unconditional sampling starts from standard Gaussian noise at sigma=1")
    if mode in ("text_conditioned", "partial_conditioned") and not args.text_emb:
        raise ValueError("Explicit conditioned modes require a matching --text-emb")
    if mode == "partial_conditioned" and (args.text_token or args.scene_json or args.scene_prompt_json
                                           or args.scene_basename or args.scene_caption_fallback
                                           or args.use_scene_prior):
        raise ValueError("Partial mode only accepts the pooled --text-emb in this candidate")


def build_astree_runtime(args, model):
    if not args.astree:
        return None
    from astree_denoise_loop import ASTreeDenoiseLoop
    from astree_scheduler import ASTreeScheduler, InteractionGranularity, SemanticIntent

    if getattr(model, "crossmodal", None) is None or getattr(model, "vlm_injector", None) is None:
        raise ValueError("ASTree requires checkpoint crossmodal and VLM bridge paths")
    n_blocks = int(getattr(model, "_n_pau_blocks", getattr(model, "_n_blocks", 0)))
    if n_blocks <= 0 or args.steps <= 0:
        raise ValueError("ASTree requires positive block and step counts")
    loop = ASTreeDenoiseLoop(
        model, ASTreeScheduler(num_blocks=n_blocks, total_steps=args.steps, skip_enabled=False),
        apply_skips=False, mutate_budget=False, budget_ceiling=args.astree_budget_cap,
    )
    loop.set_intent(SemanticIntent(
        InteractionGranularity(args.astree_granularity), args.astree_drive,
        args.astree_confidence, args.astree_uncertainty,
    ))
    return loop


def run_sample_forward(model, astree, x, t_emb, text_emb, step, **kwargs):
    if astree is None:
        return model(x, t_emb, text_emb, **kwargs)
    astree.configure_backbone_inputs(t_emb, text_emb, **kwargs)
    return astree.step(x, step, advance_flow=False)


def null_sample_forward(model, x, t_emb, text_emb, **kwargs):
    # Zero text alone still runs the legacy planners and the PAU syntax head.
    suppressed = {name: getattr(model, name) for name in ("msp", "gspx", "syntax_compiler")
                  if getattr(model, name, None) is not None}
    try:
        for name in suppressed:
            setattr(model, name, None)
        return model(x, t_emb, text_emb.new_zeros(text_emb.shape), **kwargs)
    finally:
        for name, module in suppressed.items():
            setattr(model, name, module)


def seam_blend_latent(x, a):
    """只平滑 patch 接缝，不改 patch 内部；x=[B,C,T,H,W]，patch=2x2。"""
    if a <= 0:
        return x
    y = x.clone()
    for i in range(1, x.shape[-1] - 1, 2):
        l = x[..., i].clone()
        r = x[..., i + 1].clone()
        m = 0.5 * (l + r)
        y[..., i] = (1 - a) * l + a * m
        y[..., i + 1] = (1 - a) * r + a * m
    for j in range(1, x.shape[-2] - 1, 2):
        u = y[..., j, :].clone()
        d = y[..., j + 1, :].clone()
        m = 0.5 * (u + d)
        y[..., j, :] = (1 - a) * u + a * m
        y[..., j + 1, :] = (1 - a) * d + a * m
    return y


def patch_mean_up(x):
    b, c, t, h, w = x.shape
    h2, w2 = h // 2 * 2, w // 2 * 2
    z = x[..., :h2, :w2]
    pm = z.reshape(b, c, t, h2 // 2, 2, w2 // 2, 2).mean(dim=(4, 6))
    return pm.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


def latent_t(frames):
    if frames == 9:
        return 3
    if frames == 13:
        return 4
    raise ValueError(frames)


def resolve_full_head_disable(cli_value, ckpt, force_enable=False):
    """Explicit CLI wins; force_enable ignores both CLI and the checkpoint's saved set."""
    if force_enable:
        return []
    valid = {
        "cross", "group_mask", "time_mod", "rpe", "sobel", "antialias",
        "pyramid", "frame_aux", "head_scale", "vmag", "pre_proj_scale",
        "final_weight_clamp", "dualact_norm", "dualact_gate", "patch_norm",
        "bandnorm_dc", "bandnorm_res", "channel_freq", "dual_high",
        "hf_gen",
    }

    def parse(items):
        if isinstance(items, str):
            items = items.split(",")
        out = [str(s).strip() for s in (items or []) if str(s).strip()]
        unknown = sorted(set(out) - valid)
        if unknown:
            raise ValueError(f"未知 full-head-disable 开关: {unknown}")
        return out

    explicit = parse(cli_value)
    cfg = ckpt.get("train_config", {}) if isinstance(ckpt, dict) else {}
    saved = parse(cfg.get("full_head_disable", ckpt.get("full_head_disable", [])))
    if explicit and saved and set(explicit) != set(saved):
        print(f"[model][warn] 显式覆盖 ckpt full_head_disable: train={saved} sample={explicit}",
              flush=True)
    return explicit or saved


def main():
    args = parse_args()
    validate_candidate_args(args)
    strict_null = args.generation_mode == "unconditional"
    pooled_only = args.generation_mode == "partial_conditioned"
    if not args.no_hipblaslt:
        # 必须在 import torch 之前设置（首次矩阵乘时读取）
        os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
    global H, W
    assert args.height % 32 == 0 and args.width % 32 == 0, \
        f"height/width 必须被32整除，收到 {args.height}/{args.width}"
    H, W = args.height // 16, args.width // 16
    print(f"[sample] pixel={args.width}x{args.height} latent_grid={W}x{H}", flush=True)
    import torch

    # P1 修复：让采样与训练使用同一 attention 默认后端（S链D128 fa_rdna3）。
    import ftoe_attn
    _ftoe_n = ftoe_attn.install_patch(verbose=False)
    _ftoe_diag = ftoe_attn.policy_diagnose()
    print(f"[ftoe] 采样端绑定替换={_ftoe_n} S链D128={_ftoe_diag['default_for_s_chain']} "
          f"fa_rdna3可用={_ftoe_diag['fa_rdna3_available']}", flush=True)

    T = latent_t(args.frames)
    print(f"[sample] ckpt={args.ckpt}", flush=True)
    print(f"[sample] steps={args.steps} seed={args.seed} frames={args.frames} "
          f"latent=[1,{C},{T},{H},{W}]", flush=True)
    assert os.path.isfile(args.ckpt), f"[fatal] 找不到 checkpoint: {args.ckpt}"

    # 先读 checkpoint 元数据，采样结构默认继承训练结构；不在构建后再补救开关。
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    _tc = ck.get("train_config", {}) or {}

    # 2026-12-01：必须在 import train_backbone/sakiko 之前按 ckpt key 装同图 patch，
    # 否则 ASTSceneInject / HWM / causal_cond / scene_prior 权重会被 strict=False 丢弃。
    import wired_runtime
    wired_keys = wired_runtime.install_sampling(
        ck.get("model", {}), int(_tc.get("cond_dim", 0) or 0),
        architecture=ck.get("architecture"))
    print(f"[wired] 采样结构 = {wired_keys.get('sampling_keys')}", flush=True)
    from train_backbone import build_model, sinusoidal_timestep_embedding
    from sakiko import freeze_spectral_power_iteration
    # R1 修复：predict_x0 是改变输出语义的开关，必须从训练 ckpt 自动恢复；
    # 旧 ckpt 没有该字段时保持 CLI 默认（False，v 参数化）。
    if bool(_tc.get("predict_x0", False)) and not args.predict_x0:
        args.predict_x0 = True
        print("[sample] predict_x0=True auto from ckpt train_config", flush=True)
    # 2026-12-02 Step3 审计：ckpt 训练 σ 调度与 CLI 采样调度不一致时明确告警。
    # 只提示、不改 args、不改默认行为（冻结基线采样路径完全不变）。
    _tc_sched = _tc.get("t_sched")
    if _tc_sched and str(_tc_sched) != str(args.sched):
        print(f"[sigma][WARN] ckpt 训练 t_sched={_tc_sched!r}，CLI --sched={args.sched!r} 不一致；"
              f"高σ步数分布会与训练错配（step1600: 训练 30/50/20 vs 默认 teacher 5/15/80）。"
              f"对齐请加 --sched {_tc_sched}", flush=True)
    resolved_disable = resolve_full_head_disable(
        args.full_head_disable, ck, force_enable=args.full_head_enable)
    if args.full_head_enable:
        print("[model] full-head-enable：强制清空 training disable 集合", flush=True)
    print(f"[model] full_head_disable={resolved_disable}", flush=True)

    # ---------- 阶段 1：学生采样（占显存大头）----------
    _kind = str(_tc.get("model", "4b5") or "4b5")
    print(f"[model] kind={_kind} (from ckpt train_config)", flush=True)
    _sk = wired_keys.get("sampling_keys", {}) or {}
    _has_ast = bool(_sk.get("ast"))
    _ast_feat = int(_tc.get("ast_scene_feat_dim", 10) or 10)
    _ast_slots = int(_tc.get("ast_scene_max_slots", 16) or 16)
    _ast_hidden = int(_tc.get("ast_scene_hidden", 128) or 128)
    if _has_ast:
        _sd = ck.get("model", {})
        if "ast_scene_inject.slot_feat" in _sd:
            _ast_feat = int(_sd["ast_scene_inject.slot_feat"].shape[1])
        if "ast_scene_inject.slot_conf" in _sd:
            _ast_slots = int(_sd["ast_scene_inject.slot_conf"].shape[0])
        if "ast_scene_inject.slot_mlp.0.weight" in _sd:
            _ast_hidden = int(_sd["ast_scene_inject.slot_mlp.0.weight"].shape[0])
    dummy = argparse.Namespace(
        no_ckpt=True,
        share_special_ffn=(False if _tc.get("no_share_special_ffn") else True),
        dual_sem_head=_tc.get("dual_sem_head"),
        dual_sem_ffn_hidden=_tc.get("dual_sem_ffn_hidden"),
        a2_crossmodal=_tc.get("a2_crossmodal"),
        a2_crossmodal_in_attn=_tc.get("a2_crossmodal_in_attn"),
        dual_branch_adaln=_tc.get("dual_branch_adaln"),
        full_gated_head=True,
        full_head_groups=4,
        full_head_compress=4,
        full_head_ctx_dim=128,
        full_head_disable=resolved_disable,
        # 2026-11-28 A/B：结构开关必须从训练 ckpt 继承，否则 patch_sub /
        # hf_gen.raw_proj 的权重会被 strict=False 静默跳过。
        patch_subpixel=bool(_tc.get("patch_subpixel", False)),
        hf_raw_hp=bool(_tc.get("hf_raw_hp", False)),
        # 2026-11-29 E1: 抗混叠 patchify 开关必须从 ckpt 继承
        aa_patchify=bool(_tc.get("aa_patchify", False)),
        # 2026-11-29 MRSE-UDiT：结构开关必须从 ckpt 继承（否则权重被 strict=False 跳过）
        # 注意 build_model 读的是 args.mrse / args.uaap，不是 *_enabled。
        mrse=bool(_tc.get("mrse", False)), mrse_enabled=bool(_tc.get("mrse", False)),
        mrse_levels=int(_tc.get("mrse_levels", 2)),
        mrse_projection_dim=int(_tc.get("mrse_projection_dim", 128)),
        mrse_reliability=bool(_tc.get("mrse_reliability", True)),
        mrse_use_timestep=bool(_tc.get("mrse_use_timestep", True)),
        # 2026-11-29 UAAP-UDiT：结构开关必须从 ckpt 继承（否则权重被 strict=False 跳过）
        uaap=bool(_tc.get("uaap", False)), uaap_enabled=bool(_tc.get("uaap", False)),
        uaap_levels=int(_tc.get("uaap_levels", 1)),
        uaap_projection_dim=int(_tc.get("uaap_projection_dim", 128)),
        uaap_reliability=bool(_tc.get("uaap_reliability", True)),
        uaap_reliability_hidden=int(_tc.get("uaap_reliability_hidden", 32)),
        uaap_use_timestep=bool(_tc.get("uaap_use_timestep", True)),
        uaap_detail_gate_init=float(_tc.get("uaap_detail_gate_init", 0.0) or 0.0),
        # 2026-12-02 修复：band_cond 决定 HAFB cond_mlp 的**输入形状**
        # （σ1 + WPT3 + FSDTCWPT9 = 13）。原先只在 load_state_dict **之后**
        # 补设 model.band_cond_enabled，构建期拿不到 -> cond_mlp 建成 10 维 ->
        # 与 ckpt 的 13 维 size mismatch 直接崩。必须在构建期就位。
        band_cond=bool(_tc.get("band_cond", False)),
        # fusion：路由开关必须在构建期就位（sakiko __init__ 读取 cfg.freq_route*）。
        freq_route=bool(_tc.get("freq_route", False)),
        freq_route_rank=int(_tc.get("freq_route_rank", 8)),
        freq_route_scale=float(_tc.get("freq_route_scale", 1.0)),
        freq_route_topk=int(_tc.get("freq_route_topk", 0)),
        # BandLR compression is structural: training's low-rank FFN keys
        # (w12.down/up, w3.down/up) will not load into uncompressed Linear.
        band_lr_rank=int(_tc.get("band_lr_rank", 0) or 0),
        band_lr_scope=str(_tc.get("band_lr_scope", "all") or "all"),
        band_lr_rank_enc=int(_tc.get("band_lr_rank_enc", 0) or 0),
        band_lr_rank_bottleneck=int(_tc.get("band_lr_rank_bottleneck", 0) or 0),
        band_lr_rank_dec=int(_tc.get("band_lr_rank_dec", 0) or 0),
        band_lr_rank_attn=int(_tc.get("band_lr_rank_attn", 0) or 0),
        band_lr_rank_ffn=int(_tc.get("band_lr_rank_ffn", 0) or 0),
        band_lr_rank_ffn_enc=int(_tc.get("band_lr_rank_ffn_enc", 0) or 0),
        band_lr_rank_ffn_bottleneck=int(_tc.get("band_lr_rank_ffn_bottleneck", 0) or 0),
        band_lr_rank_ffn_dec=int(_tc.get("band_lr_rank_ffn_dec", 0) or 0),
        band_lr_qk_rank=int(_tc.get("band_lr_qk_rank", 0) or 0),
        band_lr_vo_rank=int(_tc.get("band_lr_vo_rank", 0) or 0),
        band_lr_attn_groups=int(_tc.get("band_lr_attn_groups", 0) or 0),
        band_lr_attn=bool(_tc.get("band_lr_attn", True)),
        band_lr_ffn=bool(_tc.get("band_lr_ffn", True)),
        # v3 full_stack keeps a global MLP on each bottleneck block; if omitted,
        # the checkpoint's 30 global-MLP tensors are silently unused.
        bottleneck_global_mlp=bool(_tc.get("bottleneck_global_mlp", True)),
        bottleneck_global_rank=int(_tc.get("bottleneck_global_rank", 128) or 128),
        # R2 修复：pau_syntax 是改变模型图的结构开关，采样必须同图构建；
        # 否则 syntax_compiler 的权重会 strict=False 静默跳过。
        pau_syntax_enabled=_tc.get("pau_syntax", _tc.get("pau_syntax_enabled", None)),
        pau_tiers=(None if _tc.get("pau_tiers") is None
                   else int(_tc.get("pau_tiers"))),
        pau_rank=(None if _tc.get("pau_rank") is None
                  else int(_tc.get("pau_rank"))),
        pau_gate_init=(None if _tc.get("pau_gate_init") is None
                       else float(_tc.get("pau_gate_init"))),
        # v3 text-cross decoder layers must match training; default 0 silently
        # drops the 4 decoder cross-attn layers and leaves text conditioning broken.
        text_cross_decoder_layers=int(_tc.get("text_cross_decoder_layers", 0) or 0),
        # 2026-12-01 全接线：ASTSceneInject/HWM 是结构开关，构建期必须同训练图。
        ast_scene_inject=_has_ast,
        ast_scene_feat_dim=_ast_feat,
        ast_scene_max_slots=_ast_slots,
        ast_scene_hidden=_ast_hidden,
        ast_scene_gate_init=0.0,   # 门控值从 ckpt 严格加载，不用初始值
        # 结构恢复模型开关必须从训练配置恢复，避免训练/采样构图不一致。
        helios_struct_mem=bool(_tc.get("helios_struct_mem", False)),
        helios_ebm_gate=bool(_tc.get("helios_ebm_gate", False)),
        # GSP-X v0：采样必须按 ckpt 同图构建，否则新增计划层权重会被 strict=False 丢弃。
        gspx=int(bool(_tc.get("gspx", 0))),
        gspx_sem=int(_tc.get("gspx_sem", 256) or 256),
        gspx_rank=int(_tc.get("gspx_rank", 64) or 64),
        gspx_aux_weight=float(_tc.get("gspx_aux_weight", 0.02) or 0.02),
    )   # 采样不建梯度检查点；必须与训练一样构 FullGatedTokenHead，否则新头权重进不来
    # ROCm/Windows 在 CPU 构建 4B 模型要 20+ 分钟；与 train_staged 一样直接在 GPU+bf16 构建。
    old_dtype = torch.get_default_dtype()
    with torch.device("cuda"):
        torch.set_default_dtype(torch.bfloat16)
        model = build_model(_kind, dummy)
    model = model.to("cuda").to(torch.bfloat16).eval()
    torch.set_default_dtype(old_dtype)
    print(f"[model] cfg in_channels={model.cfg.in_channels} "
          f"t_emb_dim={model.cfg.t_emb_dim} cond_dim={model.cfg.cond_dim}", flush=True)

    n_frozen = freeze_spectral_power_iteration(model)
    print(f"[model] 冻结 {n_frozen} 处 spectral norm 幂迭代（消除采样随机性）", flush=True)

    # fusion：bandlr 惰性构造必须在 load_state_dict 之前，否则 ckpt 里训练好的
    # bandlr.* 权重会被跳过、采样静默走零初始化。
    _fh_pre = getattr(model, "full_head", None)
    if (_fh_pre is not None and bool(_tc.get("band_head_lr", False))
            and hasattr(_fh_pre, "set_band_lr")):
        _fh_pre.set_band_lr(True, enable_high=False)

    incompatible = model.load_state_dict(ck["model"], strict=False)
    print(f"[resume] ckpt step={ck.get('step')} loss={ck.get('loss')} "
          f"missing={len(incompatible.missing_keys)} unexpected={len(incompatible.unexpected_keys)}",
          flush=True)
    print(f"[resume][missing-first] {list(incompatible.missing_keys)[:12]}", flush=True)
    print(f"[resume][unexpected-first] {list(incompatible.unexpected_keys)[:12]}", flush=True)
    # A1/A3/fusion 开关：以 ckpt train_config 为准；旧 Stage1 ckpt 没有这些字段，保持关闭。
    if bool(_tc.get("band_cond", False)):
        model.band_cond_enabled = True
        print("[a1a3] band_cond enabled from train_config", flush=True)
    if bool(_tc.get("freq_route", False)):
        print(f"[a1a3] freq_route enabled from train_config "
              f"rank={_tc.get('freq_route_rank', 8)} scale={_tc.get('freq_route_scale', 1.0)} "
              f"topk={_tc.get('freq_route_topk', 0)} "
              f"router_attached={getattr(model, 'freqrouter', None) is not None}", flush=True)
    _fh = getattr(model, "full_head", None)
    if _fh is not None and bool(_tc.get("band_heads", False)):
        _fh.set_band_heads(True)
        if "band_head_scale" in _tc:
            _fh.band_head_scale_buf.fill_(float(_tc["band_head_scale"]))
        print(f"[a1a3] band_heads enabled from train_config scale="
              f"{float(_fh.band_head_scale_buf):.4f}", flush=True)
    if _fh is not None and bool(_tc.get("band_head_lr", False)):
        print(f"[a1a3] band_head_lr enabled from train_config "
              f"bandlr_loaded={getattr(_fh, 'bandlr', None) is not None}", flush=True)
    del ck
    if args.set_out_gain > 0:
        fh = getattr(model, "full_head", None)
        if fh is None or not hasattr(fh, "out_gain"):
            raise SystemExit("--set-out-gain 需要 full_gated_head")
        with torch.no_grad():
            old = float(fh.out_gain.detach().float())
            fh.out_gain.data.fill_(float(args.set_out_gain))
        print(f"[diag] out_gain {old:.6f} -> {float(fh.out_gain.detach().float()):.6f}", flush=True)
    gc.collect()
    if args.disable_detail and getattr(model.head, "detail_head", None) is not None:
        model.head.detail_head.disable()
        print("[model] detail_head disabled (gate=0)", flush=True)
    if args.head_scale != 1.0:
        with torch.no_grad():
            model.head.head.weight.mul_(args.head_scale)
            if model.head.head.bias is not None:
                model.head.head.bias.mul_(args.head_scale)
        print(f"[model] main head scaled x{args.head_scale}", flush=True)

    if args.compile:
        # 放在所有诊断性改参（out_gain / head_scale / detail 开关）之后，避免改参触发重编译
        import torch._dynamo as _dyn
        # 同一代码位置有多种模块类型，默认上限 8 会触发重编译上限后回退 eager；实测 64 时独立图 28→32
        _dyn.config.cache_size_limit = 64
        _dyn.config.accumulated_cache_size_limit = 256
        model = torch.compile(model, dynamic=False,
                              mode=None if args.compile_mode == "default" else args.compile_mode)
        print("[compile] 主干已包 torch.compile(dynamic=False)，首步含编译", flush=True)

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    x = torch.randn(1, C, T, H, W, generator=g).to("cuda", dtype=torch.bfloat16)
    noise0 = x.clone()

    _wired_ckpt = bool(_sk.get("ast") or _sk.get("hwm")
                       or _sk.get("causal") or _sk.get("scene_prior"))

    # ---- 场景先定 basename，后面文本 embedding 才能与场景同源配对 ----
    compiled_scene = None
    _bn = ""
    _scene_record = None
    if _has_ast and not (strict_null or pooled_only):
        import h2_runtime as H2
        _s0 = args.scene_json or os.environ.get(
            "H2_S0_JSON", ROOT + "/artifacts/zs_dataset_s0_594_20261201.json")
        _pm = args.scene_prompt_json or os.environ.get(
            "H2_PROMPT_JSON", MODEL + "/teacher_prompts.json")
        _cache = H2.ZSPromptCache(
            s0_json=_s0, prompt_json=_pm, max_slots=_ast_slots,
            use_s0=True, caption_fallback=args.scene_caption_fallback)
        _keys = sorted(_cache.table.keys())
        _bn_hint = (args.scene_basename
                    or (os.path.basename(args.text_emb) if args.text_emb else ""))
        if _bn_hint:
            _bn = _bn_hint
            if _bn not in _cache.table:
                print(f"[scene][warn] basename={_bn} 不在缓存中，compiled_scene=None", flush=True)
        else:
            if args.scene_index < 0 or args.scene_index >= len(_keys):
                raise ValueError(
                    f"--scene-index {args.scene_index} 越界，可用 {len(_keys)} 条")
            _bn = _keys[args.scene_index]
        _scene_record = _cache.table.get(_bn)
        if args.no_scene:
            compiled_scene = None
        elif _scene_record is not None:
            compiled_scene = _cache.get(_bn)
            if compiled_scene is not None:
                compiled_scene = compiled_scene.to_device("cuda", torch.float32)
        _src = str(_scene_record.get("source", "unknown")) if _scene_record else "none"
        print(f"[scene] basename={_bn} source={_src} "
              f"compiled={'YES' if compiled_scene is not None else 'NO'} "
              f"objects={len(_scene_record.get('objects', [])) if _scene_record else 0} "
              f"no_scene={args.no_scene}", flush=True)
    elif args.scene_basename or args.scene_json or args.no_scene or args.use_scene_prior:
        print("[scene][warn] ckpt 无 ASTSceneInject 权重，场景相关开关被忽略", flush=True)

    # ---- ASP：prompt -> 字段 + SemanticWorldPlan（opt-in，零门控模型才有效） ----
    semantic_plan = None
    if args.asp_plan:
        if strict_null or pooled_only:
            raise ValueError("--asp-plan 不能用于 strict-unconditional / partial 模式")
        if getattr(model, "plan_cond", None) is None:
            raise ValueError("--asp-plan 需要模型开启 plan_cond_enabled（零初始化投影）")
        from asp_compiler import ASPCompiler
        _pmap = json.load(open(_pm, encoding="utf-8"))
        _prompt = str(_pmap.get(_bn) or "")
        if not _prompt:
            raise ValueError(f"--asp-plan 找不到 basename={_bn!r} 对应的真 prompt")
        _asp = ASPCompiler().compile(_prompt, compiled_scene=compiled_scene)
        semantic_plan = _asp.plan
        print(f"[asp] fields={_asp.fields.nonempty()} nodes={_asp.n_nodes} "
              f"edges={_asp.n_edges} warnings={_asp.warnings}", flush=True)

    # ---- 文本 embedding：wired ckpt 默认取同 basename 的真文本 ----
    _text_path = ""
    if args.text_emb:
        _text_path = args.text_emb
    elif args.no_wired_text:
        print("[cond][warn] --no-wired-text 强制零文本；wired ckpt 上属 OOD 对照", flush=True)
    elif _wired_ckpt and _bn:
        _cand = os.path.join(MODEL, "text_todo5913", os.path.basename(_bn))
        if os.path.isfile(_cand):
            _text_path = _cand
        else:
            print(f"[cond][warn] 自动真文本不存在: {_cand}，回退零文本", flush=True)
    elif _wired_ckpt:
        print("[cond][warn] wired ckpt 但没有 scene basename，无法自动配对真文本", flush=True)

    if _text_path:
        obj = torch.load(_text_path, map_location="cpu", weights_only=False)
        vec = obj.get("text_emb") if isinstance(obj, dict) else obj
        vec = vec.float().reshape(-1)
        if vec.numel() != model.cfg.cond_dim:
            raise ValueError(f"text_emb dim {vec.numel()} != cond_dim {model.cfg.cond_dim}")
        text_emb = vec.to("cuda", dtype=torch.bfloat16).unsqueeze(0)
        print(f"[cond] text_emb={_text_path} norm={float(text_emb.float().norm()):.4f}", flush=True)
    else:
        text_emb = torch.zeros(1, model.cfg.cond_dim, device="cuda", dtype=torch.bfloat16)
        print("[cond] text_emb=zeros（非 wired 或显式零文本）", flush=True)

    text_tokens = None
    text_mask = None
    if args.text_token:
        _tobj = torch.load(args.text_token, map_location="cpu", weights_only=False)
        _tt = _tobj.get("text_tokens") if isinstance(_tobj, dict) else _tobj
        if _tt is None:
            raise ValueError(f"text_token file missing text_tokens: {args.text_token}")
        if _tt.ndim == 2:
            _tt = _tt.unsqueeze(0)
        text_tokens = _tt.to("cuda", dtype=torch.bfloat16)
        _tm = _tobj.get("text_mask") if isinstance(_tobj, dict) else None
        if _tm is not None:
            text_mask = _tm.to("cuda").bool().reshape(1, -1)
        print(f"[cond] text_tokens={args.text_token} shape={tuple(text_tokens.shape)} "
              f"mask={tuple(text_mask.shape) if text_mask is not None else None}",
              flush=True)

    # causal FFN / HWM 使用与训练同源的真文本 embedding。
    wired_runtime.set_sampling_cond(None if strict_null or pooled_only else text_emb)
    # Legacy sampling uses the current noisy first frame as a reference.
    _vlm_hidden = None if strict_null or pooled_only else (
        text_tokens if text_tokens is not None else text_emb.unsqueeze(1))
    _style_tokens = None
    if not (strict_null or pooled_only) and getattr(model, "style_encoder", None) is not None:
        with torch.no_grad():
            _style_tokens = model.cond_proj(text_emb.unsqueeze(1)).detach()
    _crossmodal_budget = (0.5 if getattr(model, "crossmodal", None) is not None
                          else None)

    # P0-2 修复：真正消费 ScenePriorFlow（默认关，供严格 A/B）。
    if args.use_scene_prior:
        if not _sk.get("scene_prior"):
            raise RuntimeError("[fatal] ckpt 无 scene_prior 权重，不能 --use-scene-prior")
        compiled_scene = wired_runtime.sample_scene_prior_to_compiled(
            model, text_emb, n_steps=args.scene_prior_steps,
            max_slots=_ast_slots)
        compiled_scene = compiled_scene.to_device("cuda", torch.float32)
        if not _has_ast:
            print("[scene][warn] 主模型无 ASTSceneInject，生成的 CompiledScene 不会被消费", flush=True)

    astree = build_astree_runtime(args, model)

    def predict_step(cur, t_emb, sigma, step_index):
        kwargs = dict(text_tokens=None if strict_null or pooled_only else text_tokens,
                      text_mask=None if strict_null or pooled_only else text_mask,
                      return_aux=False, sigma=sigma,
                      compiled_scene=None if strict_null or pooled_only else compiled_scene,
                      vlm_hidden=_vlm_hidden, style_tokens=_style_tokens,
                      ref_latent=None if strict_null or pooled_only else cur[:, :, :1].contiguous(),
                      crossmodal_budget=0.0 if strict_null or pooled_only else _crossmodal_budget,
                      semantic_plan=semantic_plan)
        if strict_null:
            return null_sample_forward(model, cur, t_emb, text_emb, **kwargs)
        return run_sample_forward(model, astree, cur, t_emb, text_emb, step_index, **kwargs)

    def apply_hf_bypass(v, cur):
        if args.hf_bypass <= 0:
            return v
        r = cur.reshape(cur.shape[0], cur.shape[1], cur.shape[2],
                        cur.shape[3] // 2, 2, cur.shape[4] // 2, 2)
        m = r.mean(dim=(4, 6), keepdim=True)
        return v + args.hf_bypass * (r - m).reshape_as(cur)

    def apply_structure_guidance(x0hat, sigma_val):
        """One latent-space step: maximize edge/lap, penalize 2x2 grid seams.

        This is inference-only; the model is not retrained.  The grid term is
        essential: otherwise edge/lap alone can be gamed into high-frequency
        plaid noise.
        """
        if args.structure_guidance <= 0:
            return x0hat
        if sigma_val > args.sg_max_sigma or sigma_val < args.sg_min_sigma:
            return x0hat
        dtype = x0hat.dtype
        with torch.enable_grad():
            z = x0hat.float().detach().requires_grad_(True)
            dh = (z[..., 1:, :] - z[..., :-1, :]).abs()
            dw = (z[..., :, 1:] - z[..., :, :-1]).abs()
            edge = 0.5 * (dh.mean() + dw.mean())
            # 3-point Laplacian in H/W, ignoring borders for simplicity.
            lap = (z[..., 1:-1, 2:] - 2.0 * z[..., 1:-1, 1:-1]
                   + z[..., 1:-1, :-2]).abs().mean()
            lap += (z[..., 2:, 1:-1] - 2.0 * z[..., 1:-1, 1:-1]
                    + z[..., :-2, 1:-1]).abs().mean()
            bh = dh[..., 1::2, :].mean()
            ih = dh[..., 0::2, :].mean()
            bw = dw[..., :, 1::2].mean()
            iw = dw[..., :, 0::2].mean()
            grid = torch.relu((bh + bw) / (ih + iw + 1e-6) - 1.0)
            energy = (-args.sg_edge_weight * edge
                      - args.sg_lap_weight * lap
                      + args.sg_grid_weight * grid)
            g = torch.autograd.grad(energy, z, create_graph=False)[0]
            # 按梯度 std 归一化，步长变成“x0 std 的百分比”，
            # 否则全张量范数归一化后每元素增量只有 1e-4，等于没推。
            g = g / (g.std() + 1e-6)
            return (z + float(args.structure_guidance) * float(z.std()) * g).to(dtype).detach()

    if args.structure_guidance > 0:
        print(f"[structure-guidance] step={args.structure_guidance:g} every={args.sg_every} "
              f"edge={args.sg_edge_weight:g} lap={args.sg_lap_weight:g} "
              f"grid={args.sg_grid_weight:g} sigma=[{args.sg_min_sigma:g},{args.sg_max_sigma:g}]",
              flush=True)

    if args.hf_bypass > 0:
        print(f"[hf-bypass] alpha={args.hf_bypass:g} (2x2 latent patch high-pass added to velocity)", flush=True)
    if args.init_latent:
        rec = torch.load(args.init_latent, map_location="cpu", weights_only=False)
        x0 = (rec["latent"] if isinstance(rec, dict) else rec).float().to("cuda", dtype=torch.bfloat16)
        if x0.dim() == 5 and x0.shape[2] < T:
            # training pads 9f/T=3 latents by repeating the last frame to T=4
            x0 = torch.cat([x0, x0[:, :, -1:].repeat(1, 1, T - x0.shape[2], 1, 1)], dim=2)
        assert tuple(x0.shape) == (1, C, T, H, W), f"init latent 形状不符: {tuple(x0.shape)}"
        noise = x
        s0 = float(args.init_sigma)
        x = (1 - s0) * x0 + s0 * noise
        print(f"[init] 真实 latent + σ={s0:.3f} 噪声，做恢复测试", flush=True)
    print(f"[cond] t_emb=sinusoidal(sigma,t_scale=1000)；"
          f"text_emb={'真文本:' + _text_path if _text_path else 'zeros'}", flush=True)

    t0 = time.time()
    # teacher shift 的逆映射：σ = s·u/(1+(s-1)·u) -> u = σ/(s+(1-s)σ)
    s = float(args.t_shift)
    if args.sched == "teacher" and args.init_sigma >= 1.0:
        u0 = 1.0
    elif args.sched == "teacher":
        u0 = args.init_sigma / (s + (1.0 - s) * args.init_sigma)
    else:
        u0 = 1.0

    def sigma_at(frac):
        if args.sched == "beta":
            from scipy.stats import beta as _beta_dist
            q = min(max(float(frac), 1e-6), 1.0 - 1e-6)
            return args.init_sigma * float(_beta_dist.ppf(q, args.beta_alpha, args.beta_beta))
        if args.sched == "teacher":
            u = u0 * frac
            return (s * u) / (1.0 + (s - 1.0) * u)
        return args.init_sigma * frac

    pred = None
    _tc_pred = None          # TeaCache：上一次全算的速度场（跳步时复用）
    _tc_skips = 0
    _stop_x0 = None
    if args.sampler == "unipc":
        if args.sched == "beta":
            print("[warn] unipc 使用自身 flow sigmas，忽略 --sched beta", flush=True)
        from diffusers import UniPCMultistepScheduler
        flow_shift = float(args.t_shift) if args.sched == "teacher" else 1.0
        sch = UniPCMultistepScheduler(
            num_train_timesteps=1000,
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            flow_shift=flow_shift,
            solver_order=2,
            lower_order_final=True,
            final_sigmas_type="zero",
            timestep_spacing="linspace",
        )
        sch.set_timesteps(args.steps, device="cuda")
        _stop_x0 = None
        with torch.no_grad():
            for i, t_val in enumerate(sch.timesteps):
                sigma_val = float(sch.sigmas[i])
                sigma_next = float(sch.sigmas[i + 1])
                delta = sigma_val - sigma_next
                t_emb = sinusoidal_timestep_embedding(
                    torch.full((1,), sigma_val, device="cuda", dtype=torch.float32),
                    model.cfg.t_emb_dim).to(torch.bfloat16)
                sigma = torch.full((1, 1), sigma_val, device="cuda", dtype=torch.bfloat16)
                pred = predict_step(x, t_emb, sigma, i)
                if args.predict_x0:
                    pred = ((x.float() - pred.float()) / max(sigma_val, 1e-3)).to(pred.dtype)
                if (args.structure_guidance > 0
                        and i % max(1, int(args.sg_every)) == 0):
                    _sg_x0 = (x.float() - sigma_val * pred.float()).to(pred.dtype)
                    _sg_x0 = apply_structure_guidance(_sg_x0, sigma_val)
                    pred = ((x.float() - _sg_x0.float()) /
                            max(sigma_val, 1e-3)).to(pred.dtype)
                pred = apply_hf_bypass(pred, x)
                if args.dc_correct == "global":
                    pred = pred - pred.float().mean().to(pred.dtype)
                elif args.dc_correct == "channel":
                    pred = pred - pred.float().mean(dim=(2, 3, 4), keepdim=True).to(pred.dtype)
                if args.v_scale != 1.0:
                    pred = pred * args.v_scale
                if args.stop_sigma > 0 and sigma_val <= args.stop_sigma:
                    _stop_x0 = (x - sigma_val * pred).to(torch.bfloat16)
                    print(f"[denoise] stop at sigma={sigma_val:.3f} -> x0hat", flush=True)
                    break
                x = sch.step(pred, t_val, x, return_dict=False)[0].to(torch.bfloat16)
                if i == 0 or i == args.steps - 1 or (i + 1) % 5 == 0:
                    print(f"[denoise] {i+1:2d}/{args.steps} sigma={sigma_val:.3f} d={delta:.3f} "
                          f"x_mean={float(x.float().mean()):+.4f} "
                          f"x_std={float(x.float().std()):.4f} "
                          f"p_mean={float(pred.float().mean()):+.4f} "
                          f"p_std={float(pred.float().std()):.4f} {time.time()-t0:.0f}s", flush=True)
    else:
        with torch.no_grad():
            for i in range(args.steps):
                frac_cur = 1.0 - i / args.steps
                frac_next = 1.0 - (i + 1) / args.steps
                sigma_val = sigma_at(frac_cur)
                sigma_next = sigma_at(frac_next)
                delta = sigma_val - sigma_next
                t_val = torch.full((1,), sigma_val, device="cuda", dtype=torch.float32)
                sigma = t_val.view(-1, 1).to(torch.bfloat16)
                t_emb = sinusoidal_timestep_embedding(t_val, model.cfg.t_emb_dim).to(torch.bfloat16)
                # TeaCache 均匀隔步跳：首步/末步永不跳；窗口按总步数比例换算。
                _tc_skip = False
                if args.teacache_stride >= 2 and 0 < i < args.steps - 1:
                    _lo = int(args.teacache_lo * args.steps)
                    _hi = int(args.teacache_hi * args.steps)
                    _tc_skip = _lo <= i < _hi and (i - _lo) % args.teacache_stride == args.teacache_stride - 1
                if _tc_skip:
                    pred = _tc_pred
                    _tc_skips += 1
                else:
                    pred = predict_step(x, t_emb, sigma, i)
                    if args.predict_x0:
                        pred = ((x.float() - pred.float()) / max(sigma_val, 1e-3)).to(pred.dtype)
                    if (args.structure_guidance > 0
                            and i % max(1, int(args.sg_every)) == 0):
                        _sg_x0 = (x.float() - sigma_val * pred.float()).to(pred.dtype)
                        _sg_x0 = apply_structure_guidance(_sg_x0, sigma_val)
                        pred = ((x.float() - _sg_x0.float()) /
                                max(sigma_val, 1e-3)).to(pred.dtype)
                    pred = apply_hf_bypass(pred, x)
                    _tc_pred = pred
                if args.dc_correct == "global":
                    pred = pred - pred.float().mean().to(pred.dtype)
                elif args.dc_correct == "channel":
                    pred = pred - pred.float().mean(dim=(2, 3, 4), keepdim=True).to(pred.dtype)
                if args.stop_sigma > 0 and sigma_val <= args.stop_sigma:
                    _stop_x0 = (x - sigma_val * pred).to(torch.bfloat16)
                    print(f"[denoise] stop at sigma={sigma_val:.3f} -> x0hat", flush=True)
                    break
                if args.v_scale != 1.0:
                    pred = pred * args.v_scale
                if args.sampler == "renoise":
                    # x0hat = x_t - sigma*v；用同一个初始噪声x0轨迹重新加噪到sigma_next。
                    # 对精确v等价于Euler，但不会把每步的块状高频误差累积到下一步。
                    x0hat = x - sigma_val * pred
                    x = (1.0 - sigma_next) * x0hat + sigma_next * noise0
                else:
                    x = x - delta * pred
                if i == 0 or i == args.steps - 1 or (i + 1) % 5 == 0:
                    print(f"[denoise] {i+1:2d}/{args.steps} sigma={sigma_val:.3f} d={delta:.3f} "
                          f"x_mean={float(x.float().mean()):+.4f} "
                          f"x_std={float(x.float().std()):.4f} "
                          f"p_mean={float(pred.float().mean()):+.4f} "
                          f"p_std={float(pred.float().std()):.4f} {time.time()-t0:.0f}s", flush=True)

    if args.teacache_stride >= 2 and args.sampler != "unipc":
        print(f"[teacache] stride={args.teacache_stride} window={args.teacache_lo:.2f}~{args.teacache_hi:.2f} "
              f"skipped={_tc_skips}/{args.steps} forwards={args.steps - _tc_skips}", flush=True)

    if args.compile:
        print(f"[compile] 去噪结束（含首次编译）{time.time()-t0:.0f}s", flush=True)

    latent = (_stop_x0 if _stop_x0 is not None else x).detach().float().cpu().contiguous()
    if args.seam_blend > 0:
        raw = latent
        raw_dc = patch_mean_up(raw)
        raw_dc_std = raw_dc.std(dim=(0, 2, 3, 4))
        latent = seam_blend_latent(latent, args.seam_blend)
        if args.seam_renorm:
            y_dc = patch_mean_up(latent)
            y_dc_std = y_dc.std(dim=(0, 2, 3, 4))
            scale = (raw_dc_std / (y_dc_std + 1e-12)).view(1, -1, 1, 1, 1)
            scale = 1.0 + (scale - 1.0) * args.seam_dc_gain
            latent = y_dc * scale + (latent - y_dc)
        print(f"[seam] blend={args.seam_blend:.2f} renorm={args.seam_renorm} std={float(latent.std()):.4f}", flush=True)
    if args.save_latent:
        os.makedirs(os.path.dirname(args.save_latent) or ".", exist_ok=True)
        torch.save({"latent": latent, "ckpt": args.ckpt, "seed": args.seed}, args.save_latent)
        print(f"[save] latent -> {args.save_latent}", flush=True)

    del model, x, pred, t_emb, text_emb
    gc.collect()
    torch.cuda.empty_cache()
    print("[mem] 学生模型已释放，开始加载蜂鸟 VAE", flush=True)

    # ---------- 阶段 2：AMD 蜂鸟 VAE 解码 ----------
    import preencode_latent as P
    vae = P.load_vae("cuda")
    with torch.inference_mode():
        if latent.dim() == 5 and latent.shape[2] >= 2:
            # 768×448×13 帧直接 decode 仍按 tiled 路径；16×16 latent tile + overlap4，
            # 峰值约 6GB，输出仍是 13 帧。
            dec = vae.decode_tiled_3d(
                latent.to("cuda", dtype=vae.vae_dtype), tile_t=int(latent.shape[2]),
                tile_x=16, tile_y=16, overlap=(0, 4, 4))
            pixels = vae.process_output(dec.float())
        else:
            dec = vae.first_stage_model.decode(latent.to("cuda", dtype=vae.vae_dtype))
            pixels = vae.process_output(dec.float())
    pixels = pixels.detach().cpu()
    print(f"[vae] 解码输出 shape={tuple(pixels.shape)}", flush=True)

    # ComfyUI 各版本布局不同：[B,C,T,H,W] 或 [B,T,H,W,C]，自动识别
    if pixels.dim() == 5:
        if pixels.shape[1] <= 4:
            frames = pixels.permute(0, 2, 3, 4, 1)[0].contiguous()  # [B,C,T,H,W] -> [T,H,W,C]
        else:
            frames = pixels[0].contiguous()                       # [B,T,H,W,C]
    elif pixels.dim() == 4:
        frames = pixels[0].permute(1, 2, 0).contiguous().unsqueeze(0)
    else:
        raise RuntimeError(f"[fatal] 无法识别 VAE 输出维度: {pixels.shape}")

    frames = (frames.clamp(0, 1) * 255.0).to(torch.uint8)
    if frames.shape[-1] == 4:
        frames = frames[..., :3]
    elif frames.shape[-1] == 1:
        frames = frames.repeat(1, 1, 1, 3)
    frames = frames.numpy()
    nt, fh, fw, nc = frames.shape
    print(f"[video] {nt} 帧 {fw}x{fh} channels={nc}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cmd = [FFMPEG, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{fw}x{fh}", "-r", str(args.fps), "-i", "pipe:0",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    _, err = proc.communicate(frames.tobytes())
    if proc.returncode != 0:
        print(f"[fatal] ffmpeg 失败: {err.decode('utf-8', errors='replace')[-800:]}", flush=True)
        return 1
    # 2026-11-30: 实测推理显存峰值（学生与 VAE 分段加载，取全局峰值）。
    try:
        import torch as _torch
        if _torch.cuda.is_available():
            _peak_alloc = _torch.cuda.max_memory_allocated() / 1024 ** 3
            _peak_res = _torch.cuda.max_memory_reserved() / 1024 ** 3
            print(f"[vram] peak_alloc={_peak_alloc:.2f}GiB "
                  f"peak_reserved={_peak_res:.2f}GiB", flush=True)
    except Exception as _e:
        print(f"[vram][warn] {type(_e).__name__}: {_e}", flush=True)
    print(f"[done] {args.out}  size={os.path.getsize(args.out)} bytes "
          f"总耗时 {time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
