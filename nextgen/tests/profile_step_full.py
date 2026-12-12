"""完整训练步的 Kernel Census + 六阶段拆分 profiling（对齐生产配置）。

对应用户 2026-12-12 要求：把一个 step 拆成
  Pipeline(数据) / Forward(主干) / iSARA / Backward(含 checkpoint 重算) /
  Gradient(scale/clip/finite) / Optimizer(SNOR)
并统计：kernel 数量、<10us 小 kernel、layout conversion(transpose/contiguous/copy)、
CPU-GPU 同步、临时张量分配、GPU 空转。

用法（Windows ROCm 真机，生产配置）：
  HIP_VISIBLE_DEVICES=1 <venv>/python.exe -u nextgen/tests/profile_step_full.py \
      --resume outputs/ng_prod/ckpt/backbone_step2000.pt \
      --ledger outputs/ng_prod/ledger.json --checkpoint-every 2 --isara-level lite
"""
from __future__ import annotations

import os
import sys
import time
import argparse
import statistics
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nextgen.config import NextGenConfig
from nextgen.p5.model import NextGenDualStrand
from nextgen.training.mupa_nsh import MUPANSH
from nextgen.training.isara_native import NextGenISARA
from nextgen.train_production import (
    build_sampler, load_one, load_ckpt, straight_path, make_optimizer_local,
    D_REPA, REPA_CACHE, SEED,
)


def ev(device):
    """兼容占位：Windows ROCm 上 CUDAEvent.record 会触发 hipGetDeviceProperties 段错误，
    因此纯计时分支改用 time.perf_counter + synchronize。"""
    return None


def el(a, b):
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default="")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--checkpoint-every", type=int, default=2)
    ap.add_argument("--isara-level", default="lite")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--no-profiler", action="store_true",
                    help="只做纯 Event 计时（不开 torch.profiler），拿真实阶段 wall time")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    dev = torch.device("cuda", 0)
    cfg = NextGenConfig()
    cfg.in_channels = 48
    cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
    cfg.mupa_nsh_on = True
    cfg.r4_blapo = True
    cfg.selective_checkpoint = True
    cfg.checkpoint_every = max(1, args.checkpoint_every)

    print("[prof] building model...", flush=True)
    model = NextGenDualStrand(cfg).to(device=dev, dtype=torch.bfloat16).train()
    isara = NextGenISARA(d_model=cfg.hidden_dim, d_repa=D_REPA,
                         text_dim=cfg.text_dim,
                         patch_size=(cfg.patch_t, cfg.patch_h, cfg.patch_w)).to(
                             device=dev, dtype=torch.bfloat16)
    loss_fn = MUPANSH(cfg).to(device=dev)
    params = list(model.parameters()) + list(isara.parameters())
    opt_name, opt = make_optimizer_local(params, cfg, model, lr=1e-4)
    ledger = args.ledger or "outputs/ng_prod/ledger.json"
    if args.resume:
        load_ckpt(args.resume, model, isara, opt, dev)
    sampler = build_sampler(ledger, 2, args.seed)
    print(f"[prof] opt={opt_name} ckpt_every={cfg.checkpoint_every} "
          f"isara={args.isara_level} model_exec_paths="
          f"{sorted({m.exec_path for m in model.modules() if hasattr(m,'exec_path')})}", flush=True)

    phases = {k: [] for k in ("pipeline", "forward", "isara", "backward", "gradient", "optimizer")}

    def one_step(step, do_profile=False):
        # 纯 perf_counter + synchronize 计时（避开 CUDAEvent 在 Windows ROCm 的段错误）
        torch.cuda.synchronize(dev)
        t_pipe0 = time.perf_counter()
        latents, texts, files = [], [], []
        for _ in range(args.micro_batch):
            f = sampler.next_file()
            lat, txt, fp = load_one(f, dev)
            latents.append(lat); texts.append(txt); files.append(fp)
        x0 = torch.cat(latents, 0)
        text = torch.stack(texts).unsqueeze(1).expand(-1, 4, -1).contiguous()
        b = x0.shape[0]
        sigma_v = 0.5
        sigma = torch.full((b,), sigma_v, device=dev, dtype=torch.float32)
        noise = torch.randn_like(x0)
        xt, target = straight_path(x0, noise, sigma)
        torch.cuda.synchronize(dev)
        t_pipe1 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        t_f0 = time.perf_counter()
        v, info = model(xt, sigma, text_emb=text, return_info=True)
        mupa_out = loss_fn(v.float(), target.float(), sigma)
        loss = mupa_out.total
        torch.cuda.synchronize(dev)
        t_f1 = time.perf_counter()

        if args.isara_level != "off":
            is_loss, _ = isara(info, x0, text, sigma, files[0], str(REPA_CACHE),
                               step, weight=0.20, trd_weight=1.0, warmup=50,
                               level=args.isara_level)
            loss = loss + is_loss
        torch.cuda.synchronize(dev)
        t_i1 = time.perf_counter()

        loss.backward()
        torch.cuda.synchronize(dev)
        t_b1 = time.perf_counter()

        # gradient 阶段：本生产链路无显式 clip（SNOR 内融合 finite/scale）
        t_g1 = time.perf_counter()

        opt.step()
        torch.cuda.synchronize(dev)
        t_o1 = time.perf_counter()

        if not do_profile:
            return
        phases["pipeline"].append((t_pipe1 - t_pipe0) * 1000)
        phases["forward"].append((t_f1 - t_f0) * 1000)
        phases["isara"].append((t_i1 - t_f1) * 1000)
        phases["backward"].append((t_b1 - t_i1) * 1000)
        phases["gradient"].append((t_g1 - t_b1) * 1000)
        phases["optimizer"].append((t_o1 - t_g1) * 1000)
        del x0, text, xt, target, noise, v, info, loss, mupa_out

    # warmup
    for s in range(args.warmup):
        one_step(s, do_profile=False)

    torch.cuda.reset_peak_memory_stats()

    if args.no_profiler:
        # 纯 Event 计时：每步前先同步，保证事件时间戳不被上一步残余 kernel 污染
        for i in range(args.iters):
            torch.cuda.synchronize(dev)
            one_step(1000 + i, do_profile=True)
        print("\n=== 六阶段中位耗时（纯 Event，无 profiler 干扰）(ms) ===")
        for k, vals in phases.items():
            if vals:
                print(f"  {k:10s} median={statistics.median(vals):8.2f}ms  "
                      f"all={[round(x,1) for x in vals]}")
        tot = sum(statistics.median(v) for v in phases.values() if v)
        print(f"  {'TOTAL':10s} median={tot:8.2f}ms")
        print(f"  peak_alloc = {torch.cuda.max_memory_allocated()/1e9:.2f}GB")
        return

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        for i in range(args.iters):
            one_step(1000 + i, do_profile=True)

    print("\n=== 六阶段中位耗时 (ms) ===")
    for k, vals in phases.items():
        if vals:
            print(f"  {k:10s} median={statistics.median(vals):8.2f}ms  "
                  f"all={[round(x,1) for x in vals]}")

    ka = prof.key_averages()
    rows_dev = sorted(((e.self_device_time_total, e.count, e.key) for e in ka), reverse=True)
    total_kernel_time = sum(r[0] for r in rows_dev)
    print(f"\n=== Kernel Census ===")
    print(f"  distinct kernel types : {len(rows_dev)}")
    print(f"  total kernel launches : {sum(r[1] for r in rows_dev)}")
    print(f"  total device time     : {total_kernel_time/1000:.1f}ms (over {args.iters} iters)")
    small = [(t, c, k) for t, c, k in rows_dev if c > 0 and (t / max(c, 1)) < 10]
    print(f"  <10us small kernel types: {len(small)}")
    for t, c, k in small[:12]:
        print(f"      avg={t/max(c,1):.1f}us n={c} {k[:60]}")
    print("  --- top 20 by device time ---")
    for t, c, k in rows_dev[:20]:
        print(f"      {t/1000:8.1f}ms n={c:5d} {k[:62]}")
    # layout conversion / sync hints
    layout_keys = ("contiguous", "copy", "transpose", "permute", "to", "cudaStreamSynchronize")
    lk = [(e.key, e.count, e.self_device_time_total + e.self_cpu_time_total)
          for e in ka if any(x in e.key.lower() for x in layout_keys)]
    print("  --- layout/sync candidates ---")
    for k, c, t in sorted(lk, key=lambda z: -z[2])[:12]:
        print(f"      {t/1000:8.1f}ms n={c:5d} {k[:62]}")

    print(f"\n  peak_alloc = {torch.cuda.max_memory_allocated()/1e9:.2f}GB")


if __name__ == "__main__":
    main()
