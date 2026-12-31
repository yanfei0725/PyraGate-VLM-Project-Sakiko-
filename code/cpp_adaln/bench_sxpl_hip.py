# -*- coding: utf-8 -*-
"""端到端基准：Triton native_fusion vs HIP SXPL rational vs HIP AdaLN（含组合）。"""
import os, sys, time, json, statistics as ST
from pathlib import Path
CPP = os.path.dirname(os.path.abspath(__file__))
for p in (CPP, "K:/ai/2026-12-01-16-45-03/release_flash/code", "K:/ComfyUI-rocm/ComfyUI",
          "K:/ai/_engines/_bridge/pyragate/tools", "K:/ai/_engines/_bridge/pyragate"):
    sys.path.insert(0, os.path.abspath(p))
os.environ["PYRAGATE_UAM_FUSED"] = "0"
os.environ["PYRAGATE_MODGUID"] = "0"

import torch, comfy.samplers, public_runtime as PR
import adaln_hip_install as AI

DEV = torch.device("cuda", 0); DT = torch.bfloat16
TE = "K:/ComfyUI-rocm/ComfyUI/models/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
PR_ = ("a cinematic close-up of a blue car parked on a wet street at night, "
       "neon reflections, photorealistic, 35mm film")
E = PR.build_engine(prompt_idx=0, prompt=PR_, text_enc=TE,
                    weights_dir="K:/ai/2026-12-01-16-45-03/release_flash/weights",
                    device=str(DEV), dtype=DT, need_vae=False, steps=12)
E["ident"].get("restore_uam", lambda: None)()
E["ident"].get("restore_modguid", lambda: None)()
PR._CLIP_CACHE.clear(); torch.cuda.empty_cache()
if os.environ.get("PYRAGATE_ADALN_HIP", "0") in ("1", "true", "yes"):
    _hip_inst, _info = AI.install_default(E["mp"].model.diffusion_model)
    print("[ADALN-HIP]", _info, flush=True)
SHAPE = (1, 48, 9, 30, 44); CFG = 6.0
ks = comfy.samplers.KSampler(E["mp"], steps=12, device=str(DEV), sampler="euler", scheduler="simple", denoise=1.0)
sigmas = ks.sigmas.to(DEV)
s0 = comfy.samplers.KSAMPLER(comfy.samplers.k_diffusion_sampling.sample_euler)


def sample(seed=1234):
    g = torch.Generator("cpu").manual_seed(seed)
    n = torch.randn(SHAPE, generator=g, dtype=torch.float32).to(DEV, DT)
    lat0 = torch.zeros(SHAPE, device=DEV, dtype=DT)
    torch.cuda.reset_peak_memory_stats(DEV)
    t0 = time.time()
    with torch.no_grad():
        z = comfy.samplers.sample(E["mp"], n, E["cond"], E["empty"], CFG,
                                  DEV, s0, sigmas, {}, latent_image=lat0,
                                  disable_pbar=True, seed=seed)
    sec = time.time() - t0
    peak = torch.cuda.max_memory_allocated(DEV) / 2**30
    zc = z.float().cpu(); del z
    return zc, sec, peak


def bench(n=3):
    sample()
    ss, pp = [], []
    z = None
    for _ in range(n):
        z, s, p = sample(); ss.append(s); pp.append(p)
    return z, {"sec_median": round(ST.median(ss), 2), "sec_all": [round(x, 2) for x in ss],
               "peak_GiB": round(ST.median(pp), 3)}


rep = {"sxpl_hip": os.environ.get("PYRAGATE_SXPL_HIP", "0"),
       "adaln_hip": os.environ.get("PYRAGATE_ADALN_HIP", "0")}
z, rep["run"] = bench()
if rep["sxpl_hip"] == "1" and rep["adaln_hip"] == "0":
    torch.save(z, Path(CPP) / "ref_triton.pt")
if (Path(CPP) / "ref_triton.pt").exists():
    ref = torch.load(Path(CPP) / "ref_triton.pt", weights_only=True)
    d = (z - ref).abs()
    rep["vs_triton"] = {"max": round(d.max().item(), 6),
                        "rms": round(float(torch.sqrt(d.pow(2).mean()).item()), 6),
                        "bitwise": bool(torch.equal(z, ref))}
print("[RESULT]", rep, flush=True)
(Path(CPP) / f"bench_sxpl_{rep['sxpl_hip']}_adaln_{rep['adaln_hip']}.json").write_text(
    json.dumps(rep, indent=2), encoding="utf-8")
