# -*- coding: utf-8 -*-
"""C++/HIP AdaLN 整条路径端到端对拍与基准。"""
import os, sys, time, json, statistics as ST
from pathlib import Path

AUD = "K:/ai/2026-12-01-16-45-03/_doc_in/nura_audit"
CPP = AUD + "/cpp_adaln"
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
E["ident"].get("restore_uam_fused", lambda: None)()
E["ident"].get("restore_uam", lambda: None)()
E["ident"].get("restore_modguid", lambda: None)()
PR._CLIP_CACHE.clear(); torch.cuda.empty_cache()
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
               "peak_GiB": round(ST.median(pp), 3), "peak_all": [round(x, 3) for x in pp]}


rep = {}
zb, rep["base"] = bench()
print("[BASE]", rep["base"], flush=True)

hip, info = AI.install_default(E["mp"].model.diffusion_model)
print("[INSTALL]", info, flush=True)
zh, rep["hip_e0"] = bench()
d = (zb - zh).abs()
rep["hip_e0_diff"] = {"max": round(d.max().item(), 6),
                      "rms": round(float(torch.sqrt(d.pow(2).mean()).item()), 6),
                      "bitwise": bool(torch.equal(zb, zh))}
print("[HIP E0]", rep["hip_e0"], rep["hip_e0_diff"], flush=True)

# 非零 UAM Δ 注入（合成小扰动，验证控制面合并后仍能影响输出）
st = {"short": False, "native_merged": False, "eta_nonzero": False,
      "cur_const": (torch.randn(1, 3072, device=DEV) * 1e-4,
                    torch.randn(1, 3072, device=DEV) * 1e-4,
                    torch.ones(1, 1536, device=DEV),
                    torch.zeros(1, 1536, device=DEV),
                    torch.randn(1, 3072, device=DEV) * 1e-4)}
hip.uam_state = st
zn, rep["hip_nonzero"] = bench()
rep["hip_nonzero_delta_vs_base"] = round(float(torch.sqrt((zb - zn).pow(2).mean()).item()), 6)
print("[HIP nonzero]", rep["hip_nonzero"], "delta_rms", rep["hip_nonzero_delta_vs_base"], flush=True)
hip.remove()

out = Path(CPP) / "bench_hip_adaln.json"
out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
print("[BENCH-DONE]", out, flush=True)
