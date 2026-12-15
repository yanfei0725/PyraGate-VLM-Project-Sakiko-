#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DAR / Structured Residual 诊断（2026-12-15，只读，不训练）。

测主干跨层残差流是否命中 DAR 论文的三个病征：
  1) 幅度单调膨胀：每层输出 RMS、增量比 ‖h_l - h_{l-1}‖ / ‖h_{l-1}‖
  2) 块间冗余：相邻层 token 余弦、与首/中/末层的 token 余弦
  3) 空间信息逐层流失：每层 token 空间选择性（邻位余弦 - 远位余弦）、
     layout_corr_vs_true_patch
  4) 反向梯度衰减：对 out_proj 输出做 dummy MSE，测每层输出梯度范数

用法：
  HIP_VISIBLE_DEVICES=1 python tools/diag_residual_flow_20261215.py \
      --ckpt outputs/.../backbone_step10600.pt --out outputs/diag_residual_10600.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "1")
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model"))

STEM = "b2_000029"
SIGMAS = (0.15, 0.50, 0.85, 1.00)


def cos(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))


def token_cos_mean(a, b):
    """逐 token 余弦的均值；a,b [B,N,D]。"""
    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    return float((a * b).sum(-1).mean())


def spatial_sel(z, nf, nh, nw):
    """z [B,N,D] -> (neighbor_cos, distant_cos, selectivity)。"""
    b, n, d = z.shape
    zt = F.normalize(z.float().view(b, nf, nh, nw, d), dim=-1)
    if nw > 1:
        nb = (zt[:, :, :, :-1] * zt[:, :, :, 1:]).sum(-1).mean()
    else:
        nb = torch.tensor(float("nan"), device=z.device)
    if nw > 8:
        far = (zt[:, :, :, :-8] * zt[:, :, :, 8:]).sum(-1).mean()
    else:
        far = torch.tensor(float("nan"), device=z.device)
    return float(nb), float(far), float(nb - far)


def layout_corr(tok, ref):
    n = tok.shape[1]
    a = F.normalize(tok[0].float().reshape(n, -1), dim=-1)
    b = F.normalize(ref[0].float().reshape(n, -1), dim=-1)
    sa, sb = a @ a.T, b @ b.T
    iu = torch.triu_indices(n, n, 1, device=a.device)
    va, vb = sa[iu[0], iu[1]], sb[iu[0], iu[1]]
    va, vb = va - va.mean(), vb - vb.mean()
    return float((va * vb).sum() / (va.norm() * vb.norm()).clamp_min(1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "outputs/scratch_v2f_20261214/ckpt/backbone_step10600.pt"))
    ap.add_argument("--out", default=str(ROOT / "outputs/diag_residual_10600.json"))
    ap.add_argument("--gpu-frac", type=float, default=0.80)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.gpu_frac, device=0)

    from nextgen.config import NextGenConfig
    from nextgen.p5.model import NextGenDualStrand

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = NextGenConfig(**(ck.get("config") or {}))
    cfg.in_channels = 48
    cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
    cfg.grad_checkpoint = False
    cfg.selective_checkpoint = False
    model = NextGenDualStrand(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    model.load_state_dict(ck["model"], strict=True)
    nblk = len(model.blocks)
    flc = getattr(model, "flc_blocks", None)
    nflc = len(flc) if flc is not None else 0
    print(f"[dar] step={ck['step']} blocks={nblk} flc={nflc}", flush=True)

    ds = ROOT / "model/latents_pool_b2_20261203"
    txt = ROOT / "model/text_emb_umt5_4096_2200_ssc"
    obj = torch.load(ds / f"{STEM}.pt", map_location="cpu", weights_only=False)
    tobj = torch.load(txt / f"{STEM}.pt", map_location="cpu", weights_only=False)
    x0 = obj["latent"].to("cuda", dtype=torch.bfloat16)
    text = tobj["text_emb"].to("cuda", dtype=torch.bfloat16).view(1, 1, -1).expand(1, 4, -1).contiguous()
    b, c, f, h, w = x0.shape
    nf, nh, nw = f // cfg.patch_t, h // cfg.patch_h, w // cfg.patch_w
    ref = x0.float().reshape(b, c, nf, cfg.patch_t, nh, cfg.patch_h, nw, cfg.patch_w) \
        .permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, nf * nh * nw, -1)

    # hook 每个 block 与 flc_block 的输出，记录 [B,N,D]
    caps = {"block": {}, "flc": {}}
    hs = []

    def mk(kind, i):
        def fn(mod, inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            if t.dim() == 4:  # [B,F,N,D]
                t = t.permute(0, 2, 1, 3).reshape(t.shape[0], -1, t.shape[-1])
            caps[kind][i] = t.detach()
        return fn

    for i in range(nblk):
        hs.append(model.blocks[i].register_forward_hook(mk("block", i)))
    for i in range(nflc):
        hs.append(flc[i].register_forward_hook(mk("flc", i)))

    res = {}
    for s in SIGMAS:
        torch.manual_seed(11)
        noise = torch.randn_like(x0)
        xt = (1.0 - s) * x0 + s * noise
        sig = torch.full((1,), float(s), device="cuda", dtype=torch.float32)
        with torch.inference_mode():
            v, info = model(xt, sig, text_emb=text, return_info=True)
        seq = [(f"b{i}", caps["block"][i]) for i in range(nblk)]
        if nflc:
            seq += [(f"f{i}", caps["flc"][i]) for i in range(nflc)]
        # 按执行顺序交错：block i 后接 flc i
        order = []
        for i in range(nblk):
            order.append((f"b{i}", caps["block"][i]))
            if nflc:
                order.append((f"f{i}", caps["flc"][i]))
        rows = []
        prev = None
        z0 = order[0][1]
        for k, (name, z) in enumerate(order):
            rms = float(z.float().pow(2).mean().sqrt())
            if prev is not None:
                inc = float((z.float() - prev.float()).norm() /
                            prev.float().norm().clamp_min(1e-12))
            else:
                inc = 0.0
            nb, far, sel = spatial_sel(z, nf, nh, nw)
            rows.append(dict(
                layer=name, rms=rms, inc_ratio=inc,
                cos_prev=token_cos_mean(z, prev) if prev is not None else 1.0,
                cos_first=token_cos_mean(z, z0),
                neighbor_cos=nb, distant_cos=far, selectivity=sel,
                layout_corr=layout_corr(z, ref),
            ))
            prev = z
        res[f"sigma_{s:.2f}"] = dict(
            v_norm=float(v.float().norm()),
            rows=rows,
            cos_last_first=token_cos_mean(order[-1][1], z0),
        )
        last = rows[-1]
        print(f"[dar] sigma={s:.2f} last_rms={last['rms']:.3f} "
              f"cos_prev={last['cos_prev']:.3f} sel={last['selectivity']:.4f} "
              f"lc={last['layout_corr']:.4f}", flush=True)

    # ★ 2026-12-15 修复：四量数据在梯度段之前先落盘。
    #   梯度段需第二次完整前向 + retain_grad，实测 OOM 崩在此段，
    #   旧版写盘在最后导致主体数据全部丢失、进程卡死数小时。
    _out = Path(a.out)
    _out.parent.mkdir(parents=True, exist_ok=True)
    _out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[dar] 四量已落盘={_out}", flush=True)

    # 梯度段默认跳过：需显式 PYRAGATE_NG_DAR_GRAD=1 才跑。
    if os.environ.get("PYRAGATE_NG_DAR_GRAD", "0").strip() != "1":
        print("[dar] 梯度段跳过（需 PYRAGATE_NG_DAR_GRAD=1）", flush=True)
        return

    # 反向梯度范数：dummy MSE on v vs noise，测每层输出梯度
    for hh in hs:
        hh.remove()
    hs = []
    grad_norms = {}
    for i in range(nblk):
        def mkg(i):
            def fn(mod, inp, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                t.retain_grad()
                grad_norms[("b", i)] = t
            return fn
        hs.append(model.blocks[i].register_forward_hook(mkg(i)))
    model.zero_grad(set_to_none=True)
    torch.manual_seed(11)
    noise = torch.randn_like(x0)
    s = 0.85
    xt = (1.0 - s) * x0 + s * noise
    sig = torch.full((1,), float(s), device="cuda", dtype=torch.float32)
    v, _ = model(xt, sig, text_emb=text, return_info=True)
    loss = F.mse_loss(v.float(), (noise - x0).float())
    # ★ 2026-12-15 修复：loss.backward() 会为 3.49B 全部参数生成 .grad，
    #   实测与激活叠加达 17.6GB 触发 HIP 静默 spill（不是 OOM，是慢 8 倍）。
    #   只需每层激活的梯度范数，用 autograd.grad 只回传到 retained 激活，
    #   参数 grad 完全不物化。保留 PYRAGATE_NG_DAR_FULL_BWD=1 回滚旧路径。
    if os.environ.get("PYRAGATE_NG_DAR_FULL_BWD", "0").strip() == "1":
        loss.backward()
        g = {f"b{i}": (float(t.grad.float().norm()) if t.grad is not None else 0.0)
             for (k, i), t in sorted(grad_norms.items())}
    else:
        items = sorted(grad_norms.items())
        acts = [t for (k, i), t in items]
        gs = torch.autograd.grad(loss, acts, retain_graph=False, allow_unused=True)
        g = {f"b{i}": (float(gr.float().norm()) if gr is not None else 0.0)
             for ((k, i), t), gr in zip(items, gs)}
    res["grad_sigma_0.85"] = g
    print("[dar] grad norms: " + " ".join(
        f"b{i}={g.get(f'b{i}', 0):.3e}" for i in (0, 5, 10, 17, 18, 24, 30, 35)), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[dar] out={out}", flush=True)


if __name__ == "__main__":
    main()
