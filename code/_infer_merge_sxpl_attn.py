"""合并验收: 轻压 SXPL FFN (30层, full_sxpl_light_ckpt) + 自研 ASP-X² 注意力 (27层 op2_dag_all)
+ 可选 DTCWT6Guide 高频残差旁路 (Ls=13/14/15, 挂载在轻压 FFN 输出上, 门控 g_hf)。

不改动任何已冻结 ckpt (4.5922B 注意力基线 / 轻压 FFN ckpt 均只读), 输出独立目录。

臂:
  T     : 教师 M85 原样
  F     : 轻压 SXPL FFN + 教师注意力 (校验轻压单独表现)
  FA    : 轻压 SXPL FFN + 27 层 ASP-X² 注意力 (核心合并)
  FAG   : FA + DTCWT6Guide 旁路 (由 --guide-ckpt 加载训练好的旁路权重; 未给则等价 FA)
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
for p in (str(HERE), KR + "/ComfyUI-rocm/ComfyUI", KR + "/ai/_engines/_bridge/pyragate/tools", KR + "/ai/_engines/_bridge/pyragate/tools/ac_patch_20261226",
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
import sxplcore_rational as SR
import sxpl_teacher_init as STI
from sxpl_core import SXPLConfig
from _infer_27layer_accept import (
    M85, HUMMING, TEXT_POOL, DEV, DT, load_attn_cores_27, PLAN
)
from asp_x2 import ASPX2Attention

FFN_CKPT = Path("<CACHE_DIR>/full_sxpl_light_ckpt")
D, NH, G = 3072, 24, 8
GUIDE_LAYERS = (13, 14, 15)
C_CH = 64


class SXPLCoreAdapter(torch.nn.Module):
    def __init__(self, core, guide=None):
        super().__init__()
        object.__setattr__(self, "_core", core)
        self.grid = (9, 15, 22)
        self.guide = guide

    def set_grid(self, f, h, w):
        self.grid = (int(f), int(h), int(w))

    def forward(self, x, *args, **kwargs):
        # 与 _infer_combo.py 同口径: FFN 槽返回残差 delta, 由块加残差 x + delta
        y = self._core(x, grid=self.grid)
        if y is x:
            y = torch.zeros_like(x)
        else:
            y.sub_(x)
        if self.guide is not None:
            self.guide.float()
            with torch.autocast(device_type="cuda", enabled=False):
                if (hasattr(self.guide, "add_residual_inplace")
                        and os.environ.get("PYRAGATE_DTCWT6_FAST", "1") != "0"):
                    self.guide.add_residual_inplace(y, grid=getattr(self, 'grid', None))
                else:
                    delta, g = self.guide(y.float())
                    y.add_(g.to(y.dtype) * delta.to(y.dtype))
        return y


def attach_grid_hook(blk, adapter):
    def hook(mod, args, kwargs):
        to = kwargs.get("transformer_options", {}) or {}
        gs = to.get("grid_sizes", None)
        if gs is not None:
            try:
                adapter.set_grid(gs[0], gs[1], gs[2])
            except Exception:
                pass
        return None
    return blk.register_forward_pre_hook(hook, with_kwargs=True)


def _make_core(ck):
    m = int(ck["m"])
    cfg = SXPLConfig(dim=D, groups=G, group_dim=64, enabled=True)
    mod = STI.build_full(cfg, hidden=m, groups=G, device="cpu", dtype=DT)
    mod.functional.layer_idx = int(ck["li"])

    mod.functional.out = torch.nn.Identity()
    mod.functional.skip_out = True
    sd = ck["state"]
    # BDLR 模式: spatial.out / coupling.s_from_f / coupling.f_from_s 的 B,U,V
    if "spatial.out.B" in sd or "spatial.out.U" in sd:
        from sxplcore_rational import BlockDiagLowRankLinear
        for parent, attr, prefix in ((mod.spatial, "out", "spatial.out"),
                                     (mod.coupling, "s_from_f", "coupling.s_from_f"),
                                     (mod.coupling, "f_from_s", "coupling.f_from_s")):
            bk = prefix + ".B"
            uk = prefix + ".U"
            nb = int(sd[bk].shape[0])
            rank = int(sd[uk].shape[1])
            setattr(parent, attr, BlockDiagLowRankLinear(D, n_blocks=nb, rank=rank, dtype=DT))
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"L{ck['li']} 加载不齐: missing={missing[:8]} unexpected={unexpected[:8]}")
    assert sum(p.numel() for p in mod.parameters()) == sum(v.numel() for v in sd.values())
    mod.spatial.skip = False
    mod.coupling.skip = False
    return mod.to(DEV, DT).eval()


def make_guide():
    from s1_exdf_dtcwt6_all import DTCWT6Guide
    g = DTCWT6Guide(d=D, c_ch=C_CH, k=5).to(DEV, DT)
    return g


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
    ap.add_argument("--arms", default="T,F,FA")
    ap.add_argument("--attn-tag", default="op2_dag_all")
    ap.add_argument("--attn-impl", default="math", choices=("math", "sdpa"))
    ap.add_argument("--guide-ckpt", default="")
    ap.add_argument("--cond-cache", default="")
    ap.add_argument("--rat-ckpt", default="<CACHE_DIR>/cheb_rational_sxpl_aligned_HI2_regen.pt")
    ap.add_argument("--ffn-dir", default=str(FFN_CKPT))
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--prompt-idx", type=int, default=0)
    ap.add_argument("--out", default="<K_ROOT>/ai/2026-12-01-16-45-03/merge_sxpl_attn")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    rat = SR.load_rational(a.rat_ckpt).to(DEV)
    SR.install_rational(rat)
    print("[merge] rational HI2 loaded", flush=True)

    t0 = time.time()
    eng = TG.TeacherEngine(teacher_weight=M85, cfg=6.0, text_device="cuda", log=lambda *x: None)
    if a.cond_cache:
        eng.load_model_only()
    else:
        eng.load()
    mp = eng.model
    for p in mp.model.parameters():
        p.requires_grad_(False)
    import _infer_accel
    _infer_accel.apply_all(mp.model)
    if a.cond_cache:
        def to_dev(o):
            if torch.is_tensor(o): return o.to(DEV)
            if isinstance(o, dict): return {k: to_dev(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)): return type(o)(to_dev(v) for v in o)
            return o
        pd = torch.load(f"{a.cond_cache}/p{a.prompt_idx}.pt", map_location="cpu", weights_only=False)
        prompt = pd["prompt"]
        cond = to_dev(pd["cond"])
        empty = to_dev(torch.load(f"{a.cond_cache}/p-1.pt", map_location="cpu", weights_only=False)["cond"])
        print("[merge] 使用缓存 text cond (跳过 T5)", flush=True)
    else:
        pf = sorted(TEXT_POOL.glob("b2_*.pt"))[a.prompt_idx]
        prompt = torch.load(pf, map_location="cpu", weights_only=False)["prompt"]
        cond, empty = eng.encode(prompt), eng.encode("")
        try:
            eng.clip = None; torch.cuda.empty_cache()
        except Exception:
            pass
    print(f"[merge] teacher loaded {time.time()-t0:.0f}s prompt={prompt[:60]}", flush=True)

    sd_v, md_v = comfy.utils.load_torch_file(HUMMING, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd_v, metadata=md_v)
    vae.first_stage_model = vae.first_stage_model.to(DEV, dtype=DT).eval()
    del sd_v, md_v
    torch.cuda.empty_cache()

    shape = (1, 48, 9, 30, 44)
    mods = dict(mp.model.named_modules())
    pref = "diffusion_model."
    orig_ffn = {l: mods[f"{pref}blocks.{l}"].ffn for l in range(30)}
    orig_sa = {l: mods[f"{pref}blocks.{l}"].self_attn for l in range(30)}

    cores_a = load_attn_cores_27(impl=a.attn_impl, dtype=DT)
    if a.attn_tag:
        n_ov = 0
        for li in PLAN:
            cp = f"<CACHE_DIR>/asp_x2_all30_ckpt/asp_x2_L{li:02d}_{a.attn_tag}.pt"
            if not os.path.exists(cp):
                raise FileNotFoundError(f"--attn-tag 权重缺失: {cp}")
            sd = torch.load(cp, map_location="cpu", weights_only=True)
            rr = sd["qkv.Vs"].shape[1] / 3072
            st = ASPX2Attention(dim=3072, num_heads=24, eps=1e-6, impl=a.attn_impl,
                                r_ratio=rr, dynamic_slots=False, qkv_share="joint").to(DEV, DT)
            st.load_state_dict(sd, strict=True); st.eval()
            cores_a[li] = st
            n_ov += 1
        print(f"[merge] 已用 --attn-tag={a.attn_tag} 覆盖 {n_ov} 层注意力权重", flush=True)
    ffn_dir = Path(a.ffn_dir)
    cores_f = [_make_core(torch.load(ffn_dir / f"L{li:02d}.pt", map_location="cpu", weights_only=False))
               for li in range(30)]
    print(f"[merge] FFN ckpt dir={ffn_dir} 30L total params={sum(p.numel() for c in cores_f for p in c.parameters()):,}", flush=True)
    # 加载后把原教师 FFN 移出显存腾空间 (所有臂若需教师 FFN, 则从 CPU 拿回)
    guides = {}
    if a.guide_ckpt and os.path.exists(a.guide_ckpt):
        gsd = torch.load(a.guide_ckpt, map_location=DEV, weights_only=False)
        for li in GUIDE_LAYERS:
            g = make_guide()
            g.load_state_dict(gsd[str(li)], strict=True)
            guides[li] = g
        print(f"[merge] 加载 DTCWT6Guide {list(guides.keys())} 从 {a.guide_ckpt}", flush=True)

    summary, decs = {}, {}
    for arm in a.arms.split(","):
        for l in range(30):
            use_f = arm in ("F", "FA", "FAG")
            use_a = arm in ("A", "FA", "FAG")
            mods[f"{pref}blocks.{l}"].ffn = orig_ffn[l]  # 占位, 下面重设
            mods[f"{pref}blocks.{l}"].self_attn = cores_a[l] if (use_a and l in cores_a) else orig_sa[l]

        for l in range(30):
            use_a_l = (arm in ("A", "FA", "FAG")) and (l in cores_a)
            if use_a_l and next(orig_sa[l].parameters()).device.type != "cpu":
                orig_sa[l].to("cpu")
            elif not use_a_l and next(orig_sa[l].parameters()).device.type == "cpu":
                orig_sa[l].to(DEV)
        torch.cuda.empty_cache()
        # FFN: 教师 FFN 若已在 CPU, 需要时搬回 GPU
        handles = []
        for l in range(30):
            if arm in ("F", "FA", "FAG"):
                ad = SXPLCoreAdapter(cores_f[l], guide=(guides.get(l) if arm == "FAG" else None)).to(DEV, DT)
                mods[f"{pref}blocks.{l}"].ffn = ad
                handles.append(attach_grid_hook(mods[f"{pref}blocks.{l}"], ad))
            else:
                f = orig_ffn[l]
                if next(f.parameters()).device.type == "cpu":
                    f.to(DEV)
                mods[f"{pref}blocks.{l}"].ffn = f
        if arm in ("F", "FA", "FAG"):
            for l in range(30):
                orig_ffn[l].to("cpu")
            torch.cuda.empty_cache()

        ks = comfy.samplers.KSampler(mp, steps=a.steps, device=str(DEV), sampler="euler",
                                     scheduler="simple", denoise=1.0)
        g = torch.Generator(device="cpu").manual_seed(a.seed)
        noise = torch.randn(shape, generator=g, dtype=torch.float32).to(DEV, DT)
        lat0 = torch.zeros(shape, device=DEV, dtype=DT)
        torch.cuda.empty_cache(); torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ts = time.time()
        with torch.no_grad():
            lat = ks.sample(noise, cond, empty, cfg=6.0, seed=a.seed, latent_image=lat0, disable_pbar=True)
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
        summary[arm] = {"sample_s": round(dt_s, 2), "peak_mem_GB": round(pk, 2), "latent_std": round(float(lat_f.std()), 4)}
        print(f"[merge] {arm} sample={dt_s:.1f}s peak={pk:.2f}GB std={lat_f.std():.4f}", flush=True)
        for h in handles: h.remove()

        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        del lat, lat_f, dec
        torch.cuda.empty_cache()

    if "T" in decs:
        latT = torch.load(out / "T_latent.pt", weights_only=False).float()
        for arm in decs:
            if arm == "T":
                continue
            lt = torch.load(out / f"{arm}_latent.pt", weights_only=False).float()
            summary[arm]["lat_rel_to_T"] = round(float((lt - latT).norm() / latT.norm()), 4)
            summary[arm]["psnr_vs_T"] = round(psnr(decs[arm], decs["T"]), 3)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False), flush=True)

    if "T" in decs and len(decs) > 1:
        order = [k for k in ("T", "F", "A", "FA", "FAG") if k in decs]
        labels = {"T": "Teacher M85", "F": "Light SXPL FFN", "A": "TeacherFFN + ASP-X2",
                  "FA": "Light FFN + ASP-X2 27L", "FAG": "+ DTCWT6 guide"}
        h, w, _ = decs["T"][0].shape
        bar = 36
        canvas = Image.new("RGB", (w * len(order), (h + bar) * 3), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        for r, fi in enumerate([0, decs["T"].shape[0] // 2, decs["T"].shape[0] - 1]):
            for c, k in enumerate(order):
                im = Image.fromarray((decs[k][fi] * 255).astype(np.uint8))
                canvas.paste(im, (c * w, r * (h + bar) + bar))
                draw.text((c * w + 8, r * (h + bar) + 10), f"{labels[k]} | frame {fi}", fill=(240, 240, 240))
        canvas.save(out / "MERGE_GALLERY.png")
        print(f"[merge] gallery -> {out/'MERGE_GALLERY.png'}", flush=True)
    eng.unload()


if __name__ == "__main__":
    main()
