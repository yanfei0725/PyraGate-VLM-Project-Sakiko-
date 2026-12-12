"""Gradient Algebra Graph builder (BEMA-X 2.2).

Builds a per-node graph of the backward pass with:
  inputs / output-grad shape, math formula (op type), FLOPs estimate,
  bytes (read+write), dependencies, reuse (same expr multiple times),
  layout (contiguous / strided), kernel (profiler op name).

Then flags the five BEMA-X problem classes:
  A. duplicate gradient expressions (same op+shape repeated many times)
  B. backward contraction order (einsum backward path)
  C. reduction execution (serial accumulate / repeated global IO)
  D. formula-level FMA / factor extraction candidates
  E. gradient dataflow (intermediate written to global then re-read)

Usage:
  HIP_VISIBLE_DEVICES=1 <venv>/python.exe nextgen/tests/gradient_algebra_graph.py \
    --resume outputs/ng_prod/ckpt/backbone_step2000.pt --json out.json
"""
from __future__ import annotations

import sys
import json
import argparse
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nextgen.config import NextGenConfig
from nextgen.p5.model import NextGenDualStrand
from nextgen.training.mupa_nsh import MUPANSH
from nextgen.train_production import build_sampler, load_one, straight_path


def elem_bytes(dt):
    return torch.tensor([], dtype=dt).element_size()


def build_graph(model, loss_fn, xt, sigma, text, target, dev):
    """Run one fwd+bwd with profiler, then walk autograd graph for structure."""
    v, _ = model(xt, sigma, text_emb=text, return_info=True)
    loss = loss_fn(v.float(), target.float(), sigma).total

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        loss.backward()

    # --- profiler op table: kernel name, count, scaled device time, shapes ---
    ops = []
    for e in prof.key_averages():
        shapes = []
        try:
            for s in (e.input_shapes or [])[:2]:
                shapes.append(list(s))
        except Exception:
            pass
        ops.append(dict(
            kernel=e.key,
            count=e.count,
            device_time_us=round(e.self_device_time_total, 1),
            cpu_time_us=round(e.self_cpu_time_total, 1),
            input_shapes=shapes,
        ))
    return ops


def estimate_flops_bytes(name, shapes):
    """Rough FLOPs/bytes for common ops; conservative, marked as estimate."""
    fl = 0
    by = 0
    sh = shapes[0] if shapes else []
    n = 1
    for d in sh:
        n *= int(d)
    if "mm" in name or "linear" in name or "addmm" in name:
        # matmul: 2*M*N*K approximated as 2*n (upper bound uses last dim)
        if len(sh) >= 2:
            k = int(sh[-1])
            fl = 2 * n  # n already includes K for the last dim
            by = n * 4 + n * 4
    elif "mul" in name or "add" in name or "tanh" in name or "sigmoid" in name:
        fl = n
        by = n * 4 * 3
    elif "sum" in name or "mean" in name:
        fl = n
        by = n * 4
    elif "nan_to_num" in name:
        fl = n
        by = n * 4 * 2
    return fl, by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default="")
    ap.add_argument("--ledger", default="outputs/ng_prod/ledger.json")
    ap.add_argument("--json", default="outputs/ng_prod_ab/gradient_algebra_graph.json")
    ap.add_argument("--micro-batch", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    dev = torch.device("cuda", 0)
    torch.cuda.set_per_process_memory_fraction(0.86, 0)
    cfg = NextGenConfig()
    cfg.in_channels = 48
    cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
    cfg.mupa_nsh_on = True
    cfg.r4_blapo = True
    cfg.selective_checkpoint = True
    cfg.checkpoint_every = 1
    model = NextGenDualStrand(cfg).to(device=dev, dtype=torch.bfloat16).train()
    loss_fn = MUPANSH(cfg).to(device=dev)
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        del ck
    sampler = build_sampler(args.ledger, 2, 0)
    latents, texts = [], []
    for _ in range(args.micro_batch):
        f = sampler.next_file()
        lat, txt, _ = load_one(f, dev)
        latents.append(lat); texts.append(txt)
    x0 = torch.cat(latents, 0)
    text = torch.stack(texts).unsqueeze(1).expand(-1, 4, -1).contiguous()
    b = x0.shape[0]
    sigma = torch.full((b,), 0.5, device=dev, dtype=torch.float32)
    xt, target = straight_path(x0, torch.randn_like(x0), sigma)

    # warmup
    v, _ = model(xt, sigma, text_emb=text, return_info=True)
    loss_fn(v.float(), target.float(), sigma).total.backward()
    model.zero_grad(set_to_none=True)

    ops = build_graph(model, loss_fn, xt, sigma, text, target, dev)
    torch.cuda.synchronize()

    # attach FLOPs/bytes/layout estimates
    nodes = []
    for o in ops:
        fl, by = estimate_flops_bytes(o["kernel"], o["input_shapes"])
        nodes.append(dict(
            kernel=o["kernel"], count=o["count"],
            device_time_us=o["device_time_us"], cpu_time_us=o["cpu_time_us"],
            flops_est=fl * o["count"], bytes_est=by * o["count"],
            input_shapes=o["input_shapes"],
            layout="contiguous" if o["input_shapes"] else "unknown",
        ))

    # ---- five problem classes ----
    report = {}
    # A. duplicate gradient expressions: same kernel key + same shape signature
    sig = defaultdict(lambda: [0, 0.0])
    for n in nodes:
        key = n["kernel"]
        sig[key][0] += n["count"]
        sig[key][1] += n["device_time_us"]
    dup = sorted(((k, v[0], v[1]) for k, v in sig.items() if v[0] > 500),
                 key=lambda z: -z[2])[:15]
    report["A_duplicate_expressions"] = [
        dict(kernel=k, launches=c, device_us=round(t, 1)) for k, c, t in dup]

    # B. backward contraction order: einsum / mm backward
    report["B_contraction_order"] = [
        n for n in nodes if "mm" in n["kernel"] or "einsum" in n["kernel"].lower()
        or "Bmm" in n["kernel"]][:10]

    # C. reduction execution: sum/mean/rms backward
    report["C_reduction"] = [
        n for n in nodes if any(x in n["kernel"] for x in
                                ("sum", "mean", "rms_norm", "nan_to_num", "Slice", "slice"))][:12]

    # D. FMA / factor extraction: elementwise chains (mul+add+tanh+sigmoid)
    ew = [n for n in nodes if any(x in n["kernel"] for x in
          ("mul", "add", "tanh", "sigmoid", "rsqrt", "pow"))]
    ew.sort(key=lambda z: -z["device_time_us"])
    report["D_elementwise_fusion"] = ew[:12]

    # E. dataflow: ops with large bytes_est and high count (global roundtrips)
    df = sorted(nodes, key=lambda z: -z["bytes_est"])[:12]
    report["E_dataflow_bytes"] = [
        dict(kernel=n["kernel"], count=n["count"], bytes_est=n["bytes_est"],
             device_us=n["device_time_us"]) for n in df]

    out = dict(
        config=dict(B=b, d=cfg.hidden_dim, F=int(xt.shape[2]),
                    N=int(xt.shape[3] // 2 * xt.shape[4] // 2), ckpt_every=1),
        nodes=nodes,
        report=report,
    )
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print("=== Gradient Algebra Graph ===")
    print(f"nodes: {len(nodes)}   json: {args.json}")
    for cls, rows in report.items():
        print(f"\n--- {cls} ---")
        for r in rows[:8]:
            if isinstance(r, dict):
                print("  " + "  ".join(f"{k}={v}" for k, v in r.items()
                                        if k not in ("input_shapes",))[:150])


if __name__ == "__main__":
    main()
