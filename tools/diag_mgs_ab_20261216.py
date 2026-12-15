#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MGS start-latent A/B 副作用验证（2026-12-16）。

复用 ng_eval_acceptance 的 nextgen 模型加载 / VAE decode / collage，唯一改动：
采样起点不用 torch.randn，而是从 --start-latent 文件读（MGS 结构调制 latent）。
对 alpha=0.3（含 MGS person_walk 结构）与 alpha=0（纯高斯基线）各跑一次，
同 ckpt / 同 text / 同采样步数，真看图对比。

注意：这是 training-free 推理侧结构先验验证，不改主干/ckpt。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

os_env = __import__("os")
os_env.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
os_env.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os_env.environ.setdefault("SAKIKO_SKIP_TEXT_CROSS_INIT", "1")

import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "model", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ng_eval_acceptance import decode_vae, make_collage, BANDS  # 复用已验证口径


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--start-latent", required=True, help="MGS 结构调制 latent .pt")
    ap.add_argument("--stem", default="b2_000029")
    ap.add_argument("--sample-steps", type=int, default=16)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--gpu-frac", type=float, default=0.80)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    outdir = Path(a.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(a.gpu_frac, device=0)
    from nextgen.config import NextGenConfig
    from nextgen.p5.model import NextGenDualStrand

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = NextGenConfig(**(ck.get("config") or {}))
    cfg.in_channels = 48; cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
    cfg.grad_checkpoint = False
    cfg.selective_checkpoint = False
    model = NextGenDualStrand(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    model.load_state_dict(ck["model"], strict=True)
    print(f"[mgs-ab] model loaded step={ck.get('step')}", flush=True)

    rec = torch.load(a.start_latent, map_location="cpu", weights_only=False)
    z = (rec["latent"] if isinstance(rec, dict) else rec).float().to("cuda", dtype=torch.bfloat16)
    meta = rec.get("meta", {}) if isinstance(rec, dict) else {}
    assert tuple(z.shape) == (1, 48, 4, 28, 48), tuple(z.shape)
    print(f"[mgs-ab] start latent std={float(z.float().std()):.4f} meta={meta}", flush=True)

    txt_dir = ROOT / "model" / "text_emb_umt5_4096_2200_ssc"
    tobj = torch.load(txt_dir / f"{a.stem}.pt", map_location="cpu", weights_only=False)
    text = tobj["text_emb"].to(device="cuda", dtype=torch.bfloat16).view(1, 1, -1).expand(1, 4, -1).contiguous()
    text_ref = text
    ref_lat = torch.load(ROOT / "model" / "latents_pool_b2_20261203" / f"{a.stem}.pt",
                         map_location="cpu", weights_only=False)["latent"].float()

    results = {}
    with torch.inference_mode():
        for bname, stop in BANDS:
            t0 = time.perf_counter()
            x = z.clone()
            sig = torch.ones(1, device="cuda", dtype=torch.float32)
            n = max(1, int(a.sample_steps))
            for j in range(n):
                s_cur = 1.0 - (1.0 - stop) * j / max(1, n)
                s_next = 1.0 - (1.0 - stop) * (j + 1) / max(1, n)
                sig.fill_(s_cur)
                v, _ = model(x, sig, text_emb=text_ref, return_info=True)
                x = x + float(s_next - s_cur) * v * a.guidance
            sig.fill_(stop)
            v, _ = model(x, sig, text_emb=text_ref, return_info=True)
            x0hat = (x - stop * v * a.guidance).float().clamp(-3, 3).cpu()
            finite = bool(torch.isfinite(x0hat).all())
            results[bname] = dict(stop_sigma=stop, latent=x0hat, finite=finite,
                                  sample_seconds=time.perf_counter() - t0)
            print(f"[mgs-ab] band={bname} stop={stop} finite={finite} "
                  f"sec={results[bname]['sample_seconds']:.1f}", flush=True)

    del model
    torch.cuda.empty_cache()
    px = decode_vae([results[b]["latent"] for b, _ in BANDS] + [ref_lat])
    # make_collage: rows[band][sample]，names=[low,mid,high,pure_noise,ref]
    rows = [[px[i]] for i in range(len(BANDS))] + [[px[-1]]]
    collage = make_collage(rows, outdir, a.step)
    metrics = {b: {"finite": results[b]["finite"], "stop_sigma": results[b]["stop_sigma"]}
               for b, _ in BANDS}
    metrics["start_meta"] = meta
    (outdir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[mgs-ab] collage={collage}", flush=True)


if __name__ == "__main__":
    main()
