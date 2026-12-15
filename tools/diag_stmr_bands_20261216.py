#!/usr/bin/env python3
"""STMR 阶段 2 诊断（2026-12-16）：真图 vs 模型预测的四频带分解。

把 latent [B,C,F,H,W] 按 (1,2,2) patch 做 2D 正交 Haar，得四个子带图：
  LL/LH/HL/HH，每个 [B,C,F,H/2,W/2]。
对每个子带测：
  - energy_share: 子带能量 / 总能量
  - autocorr: 子带图相邻 token 的空间自相关（H/W 方向均值）
对比真图 latent 与模型预测 x0hat（teacher-forcing sigma=0.85），
直接回答「结构丢在哪个频带」——把 P0/P2 的权重级结论推进到信号级。

多样本（默认 6 个）、纯 inference_mode、不 backward。
输出 outputs/diag_stmr_bands.json。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("SAKIKO_SKIP_TEXT_CROSS_INIT", "1")

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))

PF, PH, PW = 1, 2, 2


def haar_bands(x: torch.Tensor):
    """[B,C,F,H,W] -> dict(subband -> [B,C,F,H/2,W/2]) 正交 2x2 Haar。"""
    b, c, f, h, w = x.shape
    nf, nh, nw = f // PF, h // PH, w // PW
    p = x.reshape(b, c, nf, PF, nh, PH, nw, PW)
    p = p[:, :, :, 0]                      # [B,C,nf,nh,PH,nw,PW]
    a = p[:, :, :, :, 0, :, 0].float()
    bb = p[:, :, :, :, 0, :, 1].float()
    cc = p[:, :, :, :, 1, :, 0].float()
    dd = p[:, :, :, :, 1, :, 1].float()
    return {
        "LL": (a + bb + cc + dd) * 0.5,
        "LH": (a - bb + cc - dd) * 0.5,
        "HL": (a + bb - cc - dd) * 0.5,
        "HH": (a - bb - cc + dd) * 0.5,
    }


def band_stats(x: torch.Tensor) -> dict:
    bands = haar_bands(x)
    es = {k: float(v.pow(2).mean()) for k, v in bands.items()}
    tot = sum(es.values()) + 1e-12
    out = {"energy_share": {k: round(v / tot, 6) for k, v in es.items()}}
    ac = {}
    for k, v in bands.items():
        # 相邻 token 自相关（沿 H 和 W 子带网格）
        ch = []
        if v.shape[-2] > 1:
            aa = v[..., :-1, :]; bb = v[..., 1:, :]
            aa = aa - aa.mean(dim=(-2, -1), keepdim=True)
            bb = bb - bb.mean(dim=(-2, -1), keepdim=True)
            num = (aa * bb).mean(dim=(-2, -1))
            den = (aa.pow(2).mean(dim=(-2, -1)) * bb.pow(2).mean(dim=(-2, -1))).clamp_min(1e-12).sqrt()
            ch.append(float((num / den).mean()))
        if v.shape[-1] > 1:
            aa = v[..., :, :-1]; bb = v[..., :, 1:]
            aa = aa - aa.mean(dim=(-2, -1), keepdim=True)
            bb = bb - bb.mean(dim=(-2, -1), keepdim=True)
            num = (aa * bb).mean(dim=(-2, -1))
            den = (aa.pow(2).mean(dim=(-2, -1)) * bb.pow(2).mean(dim=(-2, -1))).clamp_min(1e-12).sqrt()
            ch.append(float((num / den).mean()))
        ac[k] = round(sum(ch) / max(1, len(ch)), 6)
    out["autocorr"] = ac
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/auto_loop_20261215/B9b/ckpt/backbone_step14272.pt")
    ap.add_argument("--stems", default="b2_000029,b2_000000,b2_000003,b2_000007,b2_000012,b2_000020")
    ap.add_argument("--sigma", type=float, default=0.85)
    ap.add_argument("--gpu-frac", type=float, default=0.7)
    ap.add_argument("--out", default="outputs/diag_stmr_bands.json")
    a = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(a.gpu_frac, device=0)
    from nextgen.config import NextGenConfig
    from nextgen.p5.model import NextGenDualStrand

    ck = torch.load(ROOT / a.ckpt, map_location="cpu", weights_only=False, mmap=True)
    cfg = NextGenConfig(**(ck.get("config") or {}))
    cfg.in_channels = 48; cfg.patch_t, cfg.patch_h, cfg.patch_w = PF, PH, PW
    cfg.grad_checkpoint = False; cfg.selective_checkpoint = False
    model = NextGenDualStrand(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    model.load_state_dict(ck["model"], strict=True)
    print(f"[stmr] loaded step={ck.get('step')}", flush=True)

    ds = ROOT / "model" / "latents_pool_b2_20261203"
    txt_dir = ROOT / "model" / "text_emb_umt5_4096_2200_ssc"
    stems = [s.strip() for s in a.stems.split(",") if s.strip()]

    result = {"config": dict(ckpt=a.ckpt, sigma=a.sigma, stems=stems), "samples": {}}
    with torch.inference_mode():
        for stem in stems:
            fp = ds / f"{stem}.pt"
            tp = txt_dir / f"{stem}.pt"
            if not (fp.is_file() and tp.is_file()):
                print(f"[stmr][skip] {stem} missing", flush=True)
                continue
            obj = torch.load(fp, map_location="cpu", weights_only=False)
            tobj = torch.load(tp, map_location="cpu", weights_only=False)
            x0 = obj["latent"].to(device="cuda", dtype=torch.bfloat16)
            text = tobj["text_emb"].to(device="cuda", dtype=torch.bfloat16).view(1, 1, -1).expand(1, 4, -1).contiguous()
            B = x0.shape[0]
            s = a.sigma
            sig = torch.full((B,), s, device="cuda", dtype=torch.float32)
            g = torch.Generator(device="cuda").manual_seed(11)
            noise = torch.randn(x0.shape, generator=g, device="cuda", dtype=torch.bfloat16)
            xt = (1 - s) * x0 + s * noise
            v = model(xt, sig, text_emb=text, return_info=False)
            x0hat = xt - s * v
            rec = {
                "true": band_stats(x0.cpu()),
                "pred": band_stats(x0hat.detach().cpu()),
                # 对照组：排除「加噪口径假象」。xt 是模型输入(=0.15*x0+0.85*noise)，
                # noise 是纯高斯。两者的高频能量占比若也~20%，说明预测的高频能量
                # 是继承输入，不算模型主动放大；但高频自相关仍应对比结构。
                "noisy_input": band_stats(xt.detach().cpu()),
                "pure_noise": band_stats(noise.detach().cpu()),
            }
            result["samples"][stem] = rec
            print(f"[stmr] {stem} true_ac={rec['true']['autocorr']} "
                  f"pred_ac={rec['pred']['autocorr']} "
                  f"noisy_ac={rec['noisy_input']['autocorr']}", flush=True)

    # 汇总：跨样本平均
    if result["samples"]:
        keys = ["LL", "LH", "HL", "HH"]
        summ = {}
        for side in ("true", "pred", "noisy_input", "pure_noise"):
            if side not in next(iter(result["samples"].values())):
                continue
            summ[side] = {
                "energy_share": {k: round(sum(s[side]["energy_share"][k] for s in result["samples"].values()) / len(result["samples"]), 6) for k in keys},
                "autocorr": {k: round(sum(s[side]["autocorr"][k] for s in result["samples"].values()) / len(result["samples"]), 6) for k in keys},
            }
        result["summary"] = summ
        print(f"[stmr] SUMMARY true={summ['true']}", flush=True)
        print(f"[stmr] SUMMARY pred={summ['pred']}", flush=True)

    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stmr] out={out}", flush=True)


if __name__ == "__main__":
    main()
