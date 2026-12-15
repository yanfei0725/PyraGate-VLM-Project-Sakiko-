#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第1步尺度校准：单次前向 + 选择性重算，测 iSARA/去噪对 block18/27 激活的 r_g。

省显存关键：不分两次全前向、不用 retain_graph 把两张图同时挂着。
做法：对每个位置分两次「极小前向」——但模型前向是整图，仍会重算。
改为：一次前向拿到激活与 v，先用 denoise 求梯度（retain_graph=True，
只保留到激活的图、不生成 3.5B 参数 grad），再在同一张图上求 iSARA 梯度。
若显存仍不足，加 --gpu-frac 限制并只测 block18。
"""
import argparse, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "model"))
import torch


def cos(a, b):
    return float(torch.nn.functional.cosine_similarity(
        a.detach().float().reshape(-1)[None], b.detach().float().reshape(-1)[None],
        dim=1, eps=1e-12).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-frac", type=float, default=0.80)
    ap.add_argument("--sigma", type=float, default=0.95)
    ap.add_argument("--weight", type=float, default=1.0,
                    help="iSARA weight for calibration; r_g ∝ weight")
    ap.add_argument("--out", default=str(ROOT / "outputs/frozen_baseline_step11100/calibrate_lambda.json"))
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.gpu_frac, device=0)

    from nextgen.config import NextGenConfig
    from nextgen.p5.model import NextGenDualStrand
    from nextgen.training.mupa_nsh import MUPANSH
    from nextgen.training.isara_native import NextGenISARA
    from nextgen.train import straight_path

    print("[cal] load ckpt", flush=True)
    ck = torch.load(str(ROOT / "outputs/scratch_lr1e5_20261215/ckpt/backbone_step11100.pt"),
                    map_location="cpu", weights_only=False)
    cfg = NextGenConfig(**(ck.get("config") or {}))
    cfg.in_channels = 48; cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
    cfg.grad_checkpoint = True; cfg.selective_checkpoint = True; cfg.checkpoint_every = 1
    model = NextGenDualStrand(cfg).to("cuda", torch.bfloat16).train()
    model.load_state_dict(ck["model"], strict=True)
    isara = NextGenISARA(d_model=cfg.hidden_dim, d_repa=384, text_dim=cfg.text_dim,
                         patch_size=(1, 2, 2)).to("cuda", torch.bfloat16)
    isara.load_state_dict(ck["isara"], strict=True)
    loss_fn = MUPANSH(cfg).to("cuda")
    del ck; torch.cuda.empty_cache()

    ds = ROOT / "model/latents_pool_b2_20261203"
    txt = ROOT / "model/text_emb_umt5_4096_2200_ssc"
    repa = ROOT / "cache/repa_dino_b2_20261204"
    stem = "b2_000029"
    x0 = torch.load(ds / f"{stem}.pt", map_location="cpu", weights_only=False)["latent"].to("cuda", torch.bfloat16)
    temb = torch.load(txt / f"{stem}.pt", map_location="cpu", weights_only=False)["text_emb"].to("cuda", torch.bfloat16)
    text = temb.view(1, 1, -1).expand(1, 4, -1).contiguous()

    torch.manual_seed(7 + int(round(a.sigma * 100)))
    noise = torch.randn_like(x0)
    xt, target = straight_path(x0, noise, torch.full((1,), a.sigma, device="cuda"))
    sig = torch.full((1,), a.sigma, device="cuda")

    caps = {}
    def mk(name):
        def fn(mod, inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            caps[name] = t
        return fn
    hs = [model.blocks[18].register_forward_hook(mk("block18")),
          model.blocks[27].register_forward_hook(mk("block27")),
          model.out_proj.register_forward_hook(mk("proj_out"))]
    print("[cal] forward", flush=True)
    v, info = model(xt, sig, text_emb=text, return_info=True)
    for h in hs: h.remove()
    l_den = loss_fn(v.float(), target.float(), sig).total
    print("[cal] denoise loss=%.5f, build isara" % float(l_den.detach()), flush=True)
    l_isa, st = isara(info, x0, text, sig, str(ds / f"{stem}.pt"), str(repa),
                     4000, weight=a.weight, trd_weight=1.0, warmup=50, level="full")
    print("[cal] isara loss=%.6f trd=%.6f" % (float(l_isa.detach()), st.get("trd", 0)), flush=True)

    inputs = [caps["block18"], caps["block27"], caps["proj_out"]]
    # 关键：denoise 先 grad，retain_graph 只留这一张图；不堆第二张全前向图
    g_den = torch.autograd.grad(l_den, inputs, retain_graph=True, allow_unused=True)
    print("[cal] denoise grad done", flush=True)
    g_isa = torch.autograd.grad(l_isa, inputs, retain_graph=False, allow_unused=True)
    print("[cal] isara grad done", flush=True)

    row = dict(sigma=a.sigma, weight=a.weight, isa_loss=float(l_isa.detach()),
               trd=st.get("trd"), crepa=st.get("crepa"),
               den_loss=float(l_den.detach()), positions={})
    for name, gi, gd in zip(("block18", "block27", "proj_out"), g_isa, g_den):
        if gi is None or gd is None:
            row["positions"][name] = None; continue
        ni, nd = float(gi.float().norm()), float(gd.float().norm())
        row["positions"][name] = dict(n_isa=ni, n_den=nd,
                                      r_g=ni / (nd + 1e-12), c_g=cos(gi, gd))
    print("[cal] RESULT", json.dumps(row, ensure_ascii=False), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps([row], ensure_ascii=False, indent=2), encoding="utf-8")
    print("[cal] DONE ->", a.out, flush=True)


if __name__ == "__main__":
    main()
