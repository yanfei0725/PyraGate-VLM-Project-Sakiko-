# -*- coding: utf-8 -*-
"""公开推理运行时（release 权重路径）—— 不依赖教师模型 / 私有缓存 / 内部研究脚本.

装配链路：
  发布权重目录 --assemble_pyragate.assemble--> ComfyUI ModelPatcher（27L ASP-X² + 30L BDLR-SXPL
  + DTCWT6Guide L13-15 + rational + LiveLight + _infer_accel）

外部依赖（与 Wan2.2 同级的公开件，由用户提供）：
  PYRA_WEIGHTS_DIR  发布权重目录（含 PyraGate-Sakiko-V1.0-Preview-mini.safetensors 等）
  PYRA_VAE_CKPT     Wan2.2 兼容 VAE 权重（safetensors）
  PYRA_TEXT_ENC     UMT5-XXL 文本编码器（ComfyUI 格式 safetensors）
  PYRA_COND_CACHE   可选：预计算 text cond 目录（p{idx}.pt / p-1.pt），给出则跳过文本编码器

返回的 E dict 与 unified_engine.build_engine 同构：
  {mp, vae, cond, empty, asp_attn, ks, samp, mods, pref, ident, engine="public"}
"""
from __future__ import annotations
import os
from pathlib import Path

import torch

import comfy.model_management
comfy.model_management.in_training = True
import comfy.samplers
import comfy.sd
import comfy.utils

SHAPE = (1, 48, 9, 30, 44)
CFG = 6.0
STEPS = 12
DEV = torch.device("cuda", 0)
DT = torch.bfloat16


def default_weights_dir() -> str | None:
    env = os.environ.get("PYRA_WEIGHTS_DIR")
    if env:
        return env
    cand = Path(__file__).resolve().parent.parent / "weights"
    return str(cand) if cand.is_dir() else None


_CLIP_CACHE = {}  # 同一 text_enc 只加载一次 UMT5-XXL，供多条件编码复用


def _get_clip(text_enc):
    key = os.path.abspath(text_enc)
    if key not in _CLIP_CACHE:
        emb_dir = os.path.join(os.environ.get("COMFY_DIR", ""), "models", "embeddings")
        _CLIP_CACHE[key] = comfy.sd.load_clip(
            ckpt_paths=[text_enc], embedding_directory=emb_dir,
            clip_type=comfy.sd.CLIPType.WAN,
            model_options={"load_device": DEV, "offload_device": DEV})
    return _CLIP_CACHE[key]


def _load_cond(prompt_idx, prompt, text_enc, cond_cache):
    """返回 (cond, empty)。优先用预计算缓存；否则用 UMT5-XXL 现算。"""
    if cond_cache:
        cp = Path(cond_cache)
        p0 = cp / f"p{prompt_idx}.pt"
        pm = cp / "p-1.pt"
        if not p0.exists() or not pm.exists():
            raise FileNotFoundError(f"cond cache 不完整：{p0} / {pm}")
        cond = torch.load(p0, map_location="cpu", weights_only=False)["cond"]
        empty = torch.load(pm, map_location="cpu", weights_only=False)["cond"]
        return cond, empty
    if not text_enc:
        raise RuntimeError("需要 --text-encoder（UMT5-XXL safetensors）或 --cond-cache 目录")
    if prompt is None:
        raise RuntimeError("需要 --prompt 文本（无 cond cache 时）")
    clip = _get_clip(text_enc)
    cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt), show_pbar=False)
    empty = clip.encode_from_tokens_scheduled(clip.tokenize(""), show_pbar=False)
    return cond, empty


def detect_flavor(weights_dir: str | None) -> str | None:
    """按权重文件判定装配分支：flash (4.2190B) / preview (4.5581B) / None。"""
    if not weights_dir:
        return None
    wd = Path(weights_dir)
    if (wd / "PyraGate-Sakiko-V1.0-Flash.safetensors").exists():
        return "flash"
    if (wd / "PyraGate-Sakiko-V1.0-Preview-mini.safetensors").exists():
        return "preview"
    return None


def build_engine(prompt_idx: int = 0, prompt: str | None = None,
                 weights_dir: str | None = None, vae_ckpt: str | None = None,
                 text_enc: str | None = None, cond_cache: str | None = None,
                 device: str | torch.device = DEV, dtype=None,
                 steps: int = STEPS, need_vae: bool = True):
    """用发布权重装配推理引擎（公开路径）。

    V1.0.3：按权重目录自动区分 Flash（assemble_flash）与 Preview（assemble_pyragate），
    避免 Flash 权重被送进旧 Preview 装配路径。need_vae=False 时跳过 VAE 加载（纯 T2V 采样
    不需要 VAE，解码由独立进程完成）。
    """
    weights_dir = weights_dir or default_weights_dir()
    if not weights_dir:
        raise RuntimeError("未找到发布权重目录：请设置 PYRA_WEIGHTS_DIR 或 --weights-dir")
    vae_ckpt = vae_ckpt or os.environ.get("PYRA_VAE_CKPT")
    text_enc = text_enc or os.environ.get("PYRA_TEXT_ENC")
    cond_cache = cond_cache or os.environ.get("PYRA_COND_CACHE")
    dtype = dtype or DT
    dev = torch.device(device) if isinstance(device, str) else device

    flavor = detect_flavor(weights_dir)
    if flavor == "flash":
        import assemble_flash as AF
        mp, ident = AF.assemble(weights_dir, device=str(dev), dtype=dtype)
        asp_plan = AF.ASP_PLAN
    else:
        import assemble_pyragate as AP
        mp, ident = AP.assemble(weights_dir, device=str(dev), dtype=dtype)
        asp_plan = AP.ASP_PLAN
    ident["flavor"] = flavor or "preview"
    ident["weights_dir"] = weights_dir
    mods = dict(mp.model.named_modules())
    pref = "diffusion_model."
    asp_attn = {li: mods[f"{pref}blocks.{li}"].self_attn for li in asp_plan}

    cond, empty = _load_cond(prompt_idx, prompt, text_enc, cond_cache)
    cond = _to_dev(cond, dev)
    empty = _to_dev(empty, dev)

    vae = None
    if need_vae:
        if not vae_ckpt:
            raise RuntimeError("需要 --vae-ckpt（Wan2.2 兼容 VAE safetensors）或 PYRA_VAE_CKPT")
        sd_v, md_v = comfy.utils.load_torch_file(vae_ckpt, return_metadata=True)
        vae = comfy.sd.VAE(sd=sd_v, metadata=md_v)
        vae.first_stage_model = vae.first_stage_model.to(dev, dtype=dtype).eval()
        del sd_v, md_v
        torch.cuda.empty_cache()
    else:
        print("[runtime] need_vae=False：跳过 VAE 加载（纯 T2V 采样不用 VAE）", flush=True)

    ks = comfy.samplers.KSampler(mp, steps=steps, device=str(dev),
                                 sampler="euler", scheduler="simple", denoise=1.0)
    samp = comfy.samplers.KSAMPLER(comfy.samplers.k_diffusion_sampling.sample_euler)
    return dict(mp=mp, vae=vae, cond=cond, empty=empty, asp_attn=asp_attn,
                ks=ks, samp=samp, mods=mods, pref=pref, ident=ident, engine="public",
                flavor=flavor or "preview")


def _to_dev(o, dev):
    if torch.is_tensor(o):
        return o.to(dev)
    if isinstance(o, dict):
        return {k: _to_dev(v, dev) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_to_dev(v, dev) for v in o)
    return o
