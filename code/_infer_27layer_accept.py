"""冻结 4.5922B 27 层方案真出图/视频验收。
教师 FFN 全部保留, 仅按分层自适应 r 清单替换 27 层 self_attn 为 ASP-X²,
L22/L23/L24 保留教师注意力。T(教师基线) vs 27L 双臂同 seed/shape 对比。

清单见 ASP_X2_FINAL_30LAYER_PLAN.md:
  r=0.30 (jacinit_blapo): L00-08, L20, L27 (11层)
  r=0.45 (r45_final):     L09-18, L25, L26, L28, L29 (14层)
  r=0.60 (r60_final):     L19, L21 (2层)
  教师保留:                L22, L23, L24
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

KR = os.environ.get("PYRA_K_ROOT", "<K_ROOT>")
HERE = Path(__file__).resolve().parent
for p in (str(HERE), KR + "/ComfyUI-rocm/ComfyUI", KR + "/ai/_engines/_bridge/pyragate/tools",
          KR + "/ai/_engines/_bridge/pyragate", KR + "/ai/2026-12-01-16-45-03/sxpl_repo/src"):
    sys.path.insert(0, p)

import numpy as np
import torch
from PIL import Image, ImageDraw
import cv2

import comfy.model_management
comfy.model_management.in_training = True
import comfy.samplers
import comfy.sd
import teacher_generator as TG
from asp_x2 import ASPX2Attention

M85 = KR + "/ai/cache/Wan5B_fastwan_m85.safetensors"
HUMMING = KR + "/ai/cache/Hummingbird-Wan2.2-VAE_bf16.safetensors"
TEXT_POOL = Path(KR + "/ai/_engines/_bridge/pyragate/model/text_pool_b2_20261203")
ATTN_CKPT = Path("<CACHE_DIR>/asp_x2_all30_ckpt")
DEV = torch.device("cuda", 0)
DT = torch.bfloat16
D, NH = 3072, 24

# 27 层分层 r 清单: li -> 真实过线 ckpt 文件名 (由 _audit_ckpt_unseen8.py 逐层核实)
# 注意: PLAN 文档旧版把 r=0.30 的 11 层统一误写成 jacinit_blapo (其中 7 层未过线 0.55~0.62);
# 真正的过线权重在各层最优训练臂 (s2000_uj2 / f2000_fast / diagOnline / online_v2)。
PLAN = {}
for li in (0, 1, 2, 3):
    PLAN[li] = f"asp_x2_L{li:02d}_jacinit_blapo.pt"
for li in (4, 5):
    PLAN[li] = f"asp_x2_L{li:02d}_s2000_uj2.pt"
for li in (6, 20, 27):
    PLAN[li] = f"asp_x2_L{li:02d}_f2000_fast.pt"
PLAN[7] = "asp_x2_L07_diagOnline.pt"
PLAN[8] = "asp_x2_L08_online_v2.pt"
for li in (9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 25, 26, 28, 29):
    PLAN[li] = f"asp_x2_L{li:02d}_r45_final.pt"
for li in (19, 21):
    PLAN[li] = f"asp_x2_L{li:02d}_r60_final.pt"
assert len(PLAN) == 27
TEACHER_LAYERS = (22, 23, 24)


def load_attn_cores_27(impl="math", dtype=DT):
    cores = {}
    for li, fn in PLAN.items():
        ck = ATTN_CKPT / fn
        if not ck.exists():
            raise FileNotFoundError(f"缺少注意力权重 {ck}")
        sd = torch.load(ck, map_location="cpu", weights_only=True)
        r = sd["qkv.Vs"].shape[1]
        r_ratio = r / D
        st = ASPX2Attention(dim=D, num_heads=NH, eps=1e-6, impl=impl,
                            r_ratio=r_ratio, dynamic_slots=False, qkv_share="joint")
        st.load_state_dict(sd, strict=True)
        st = st.to(DEV, dtype).eval()
        cores[li] = st
    print(f"[27L] 加载 {len(cores)} 层 ASP-X² (分层 r), L22/23/24 保留教师", flush=True)
    return cores


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return -10.0 * math.log10(max(mse, 1e-12))


def save_mp4(arr, path, fps=8):
    t, h, w, _ = arr.shape
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fi in range(t):
        fr = (np.clip(arr[fi], 0.0, 1.0) * 255).astype(np.uint8)
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="T,L27")
    ap.add_argument("--attn-impl", default="math", choices=("math", "hip_fused", "fa2", "sdpa"))
    ap.add_argument("--attn-dtype", default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--prompt-idx", type=int, default=0)
    ap.add_argument("--accel", type=int, default=1)
    ap.add_argument("--only", default="", help="仅替换指定层(逗号分隔), 用于单层接线诊断; 空=全27层")
    ap.add_argument("--attn-tag", default="", help="覆盖全部27层的 ckpt 后缀 (如 op1_dag_all)")
    ap.add_argument("--out", default="<K_ROOT>/ai/2026-12-01-16-45-03/accept27_result")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    eng = TG.TeacherEngine(teacher_weight=M85, cfg=6.0, text_device="cuda", log=lambda *x: None)
    eng.load()
    mp = eng.model
    for p in mp.model.parameters():
        p.requires_grad_(False)
    if a.accel:
        import _infer_accel
        _infer_accel.apply_all(mp.model)
    pf = sorted(TEXT_POOL.glob("b2_*.pt"))[a.prompt_idx]
    prompt = torch.load(pf, map_location="cpu", weights_only=False)["prompt"]
    cond, empty = eng.encode(prompt), eng.encode("")
    try:
        eng.clip = None; torch.cuda.empty_cache()
    except Exception:
        pass
    print(f"[27L] teacher loaded {time.time()-t0:.0f}s prompt={prompt[:70]}", flush=True)

    sd_v, md_v = comfy.utils.load_torch_file(HUMMING, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd_v, metadata=md_v)
    vae.first_stage_model = vae.first_stage_model.to(DEV, dtype=DT).eval()
    del sd_v, md_v
    torch.cuda.empty_cache()

    shape = (1, 48, 9, 30, 44)
    mods = dict(mp.model.named_modules())
    pref = "diffusion_model."
    orig_sa = {l: mods[f"{pref}blocks.{l}"].self_attn for l in range(30)}

    adt = torch.float32 if a.attn_dtype == "fp32" else DT
    cores = load_attn_cores_27(impl=a.attn_impl, dtype=adt)
    if a.attn_tag:
        for li in PLAN:
            cp = ATTN_CKPT / f"asp_x2_L{li:02d}_{a.attn_tag}.pt"
            if not cp.exists():
                print(f"[27L] WARN {cp} missing, 保留 PLAN 权重", flush=True)
                continue
            sd = torch.load(cp, map_location="cpu", weights_only=True)
            rr = sd["qkv.Vs"].shape[1] / D
            st = ASPX2Attention(dim=D, num_heads=NH, eps=1e-6, impl=a.attn_impl,
                                r_ratio=rr, dynamic_slots=False, qkv_share="joint").to(DEV, adt)
            st.load_state_dict(sd, strict=True); st.eval()
            cores[li] = st
        print(f"[27L] 覆盖全部层 ckpt_tag={a.attn_tag}", flush=True)

    summary, decs = {}, {}
    for arm in a.arms.split(","):
        for l in range(30):
            mods[f"{pref}blocks.{l}"].self_attn = orig_sa[l]
        if arm == "L27":
            only = set(int(x) for x in a.only.split(",") if x.strip()) if a.only else None
            for li, st in cores.items():
                if only is None or li in only:
                    mods[f"{pref}blocks.{li}"].self_attn = st
            if only is not None:
                print(f"[27L] 单层诊断: 仅替换 {sorted(only)}", flush=True)
        ks = comfy.samplers.KSampler(mp, steps=a.steps, device=str(DEV), sampler="euler",
                                     scheduler="simple", denoise=1.0)
        g = torch.Generator(device="cpu").manual_seed(a.seed)
        noise = torch.randn(shape, generator=g, dtype=torch.float32).to(DEV, DT)
        lat0 = torch.zeros(shape, device=DEV, dtype=DT)
        torch.cuda.empty_cache(); torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = time.time()
        lat = ks.sample(noise, cond, empty, cfg=6.0, seed=a.seed, latent_image=lat0,
                        disable_pbar=True)
        torch.cuda.synchronize()
        dt_s = time.time() - ts
        pk = torch.cuda.max_memory_allocated() / 1024 ** 3
        lat_f = lat.float().cpu()
        torch.save(lat_f, out / f"{arm}_latent.pt")
        with torch.inference_mode():
            dec = vae.decode_tiled_3d(lat_f.to(DEV, DT), tile_t=9, tile_x=16, tile_y=16, overlap=(0, 4, 4))
        arr = np.clip(dec.movedim(1, -1).float().cpu().numpy()[0], 0.0, 1.0)
        decs[arm] = arr
        np.save(out / f"{arm}_dec.npy", arr.astype(np.float16))
        save_mp4(arr, out / f"{arm}.mp4")
        summary[arm] = {"sample_s": round(dt_s, 2), "peak_mem_GB": round(pk, 2),
                        "latent_std": round(float(lat_f.std()), 4), "frames": arr.shape[0]}
        print(f"[27L] {arm} sample={dt_s:.1f}s peak={pk:.2f}GB std={lat_f.std():.4f} -> {arm}.mp4", flush=True)
        del lat, lat_f, dec
        torch.cuda.empty_cache()

    if "T" in decs and "L27" in decs:
        latT = torch.load(out / "T_latent.pt", weights_only=False).float()
        latS = torch.load(out / "L27_latent.pt", weights_only=False).float()
        summary["L27"]["lat_rel_to_T"] = round(float((latS - latT).norm() / latT.norm()), 4)
        summary["L27"]["psnr_vs_T"] = round(psnr(decs["L27"], decs["T"]), 3)
        order = ["T", "L27"]
        labels = {"T": "Teacher M85", "L27": "27L ASP-X2 (分层r) + 教师FFN"}
        h, w, _ = decs["T"][0].shape
        bar = 36
        canvas = Image.new("RGB", (w * len(order), (h + bar) * 3), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        for r, fi in enumerate([0, decs["T"].shape[0] // 2, decs["T"].shape[0] - 1]):
            for c, k in enumerate(order):
                im = Image.fromarray((decs[k][fi] * 255).astype(np.uint8))
                canvas.paste(im, (c * w, r * (h + bar) + bar))
                draw.text((c * w + 8, r * (h + bar) + 10), f"{labels[k]} | frame {fi}", fill=(240, 240, 240))
        canvas.save(out / "ACCEPT27_GALLERY.png")
        print(f"[27L] gallery -> {out/'ACCEPT27_GALLERY.png'}", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)
    eng.unload()


if __name__ == "__main__":
    main()
