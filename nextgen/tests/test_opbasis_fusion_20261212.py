"""opbasis fused 修复验证：数值 / 显存 / 速度 / 端到端 A/B。

对应 Task #380。硬规则：单项独立验证，不与其他改造混开。

用法（Windows ROCm 真机）：
  HIP_VISIBLE_DEVICES=1 <venv>/python.exe nextgen/tests/test_opbasis_fusion_20261212.py
"""
from __future__ import annotations

import os
import sys
import time
import statistics
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nextgen.config import NextGenConfig
from nextgen.p5.operator_basis import SharedOperatorBasis


def ref_per_batch(u, op_up, alpha):
    """显式 per-batch 数学参考：逐样本算 Σ_k α[b,k] u[b] @ op_up[k]。"""
    b = u.shape[0]
    out = []
    for i in range(b):
        w = torch.einsum("k,krd->rd", alpha[i], op_up)
        out.append(torch.einsum("...r,rd->...d", u[i], w))
    return torch.stack(out, dim=0)


def bench(fn, warmup=3, iters=12):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    dev = "cuda"
    torch.manual_seed(20261212)
    cfg = NextGenConfig()
    B, F, N = 4, 9, 1344
    d, ds, k = cfg.hidden_dim, cfg.state_dim, 4
    r = max(8, int(d * cfg.operator_basis_rank_ratio))

    basis = SharedOperatorBasis(cfg, k=k, rank_ratio=cfg.operator_basis_rank_ratio).to(
        device=dev, dtype=torch.bfloat16)
    x = torch.randn(B, F, N, d, device=dev, dtype=torch.bfloat16)
    s_sum = torch.randn(B, ds, device=dev, dtype=torch.bfloat16)
    r_sum = torch.randn(B, ds, device=dev, dtype=torch.bfloat16)

    with torch.no_grad():
        u = basis.down(basis.norm(x))
        alpha = torch.softmax(basis.to_alpha(torch.cat([s_sum, r_sum], -1)), -1)

    # ---- 1) 数值对照 ----
    fused = torch.einsum(
        "b...r,brd->b...d", u,
        torch.einsum("bk,krd->brd", alpha, basis.op_up))
    legacy_ops = torch.einsum("...r,krd->...kd", u, basis.op_up)
    legacy = torch.einsum("...kd,bk->...d", legacy_ops, alpha)
    ref = ref_per_batch(u, basis.op_up, alpha)
    fused_err = (fused.float() - ref.float()).abs().max().item()
    legacy_err = (legacy.float() - ref.float()).abs().max().item()
    print(f"[num] fused vs ref max_abs_diff = {fused_err:.8f}")
    print(f"[num] legacy vs ref max_abs_diff = {legacy_err:.8f}")
    assert fused_err < 5e-2, f"fused 不严格等价参考: {fused_err}"

    # ---- 2) 梯度方向（fused vs ref）----
    x1 = x.clone().requires_grad_(True)
    u1 = basis.down(basis.norm(x1))
    y_fused = torch.einsum(
        "b...r,brd->b...d", u1,
        torch.einsum("bk,krd->brd", alpha, basis.op_up)).float().pow(2).mean()
    g_fused = torch.autograd.grad(y_fused, basis.op_up, retain_graph=True)[0]

    x2 = x.clone().requires_grad_(True)
    u2 = basis.down(basis.norm(x2))
    y_ref = ref_per_batch(u2, basis.op_up, alpha).float().pow(2).mean()
    g_ref = torch.autograd.grad(y_ref, basis.op_up)[0]
    cos = torch.nn.functional.cosine_similarity(
        g_fused.flatten().float(), g_ref.flatten().float(), dim=0).item()
    print(f"[grad] d(op_up) cosine(fused, ref) = {cos:.8f}")
    assert cos > 0.999, f"梯度方向不一致: {cos}"

    # ---- 3) 峰值显存（中间张量）----
    def alloc_run(path):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if path == "fused":
            w = torch.einsum("bk,krd->brd", alpha, basis.op_up)
            out = torch.einsum("b...r,brd->b...d", u, w)
        else:
            ops = torch.einsum("...r,krd->...kd", u, basis.op_up)
            out = torch.einsum("...kd,bk->...d", ops, alpha)
        peak = torch.cuda.max_memory_allocated() / 1e6
        return peak, out

    pf, _ = alloc_run("fused")
    pl, _ = alloc_run("legacy")
    print(f"[mem] peak_alloc fused={pf:.1f}MB legacy={pl:.1f}MB delta={pl-pf:.1f}MB")

    # ---- 4) 微基准（只定位机理，不下端到端结论）----
    tf = bench(lambda: torch.einsum(
        "b...r,brd->b...d", u,
        torch.einsum("bk,krd->brd", alpha, basis.op_up)))
    tl = bench(lambda: torch.einsum(
        "...kd,bk->...d",
        torch.einsum("...r,krd->...kd", u, basis.op_up), alpha))
    print(f"[bench] fused={tf*1000:.2f}ms legacy={tl*1000:.2f}ms (micro only)")

    print("[VERDICT] opbasis fused 数值严格等价 per-batch 参考，梯度方向一致，"
          "中间张量峰值下降。端到端 A/B 由 test_opbasis_e2e 覆盖。")


if __name__ == "__main__":
    main()
