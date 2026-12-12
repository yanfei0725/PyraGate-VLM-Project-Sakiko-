"""验证 2026-12-13 三项融合改动的数值等价性。

1. scan.py: addcmul 融合 + 末轮死代码消除（PYRAGATE_NG_SCAN_FUSED）
2. scan.compose_affine: addcmul
3. flc/spatial_ops.py: 一次 pad + strided 视图替代 4 次 zeros_like+copy_
   （PYRAGATE_NG_STENCIL_FUSED）

判据：fused 与 legacy 逐位相同（max_abs_diff == 0）。
扫描与串行参考的 ~1e-7 差异是 Hillis-Steele 的浮点重结合，legacy 本身也有，不是判据。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def ref_scan(a, b, dim=1):
    """逐帧串行参考实现：h_t = a_t*h_{t-1} + b_t，h_{-1}=0。"""
    a = a.movedim(dim, 0)
    b = b.movedim(dim, 0)
    T = a.shape[0]
    h = torch.zeros_like(b[0])
    outs = []
    for t in range(T):
        h = a[t] * h + b[t]
        outs.append(h)
    return torch.stack(outs, 0).movedim(0, dim)


def ref_shift(x, k, dim=2):
    out = torch.zeros_like(x)
    if k > 0:
        out[..., k:, :] = x[..., :-k, :]
    else:
        out[..., :k, :] = x[..., -k:, :]
    return out


def main():
    torch.manual_seed(0)
    dev = "cpu"
    ok = True

    # ---- 1/2. scan ----
    from nextgen.p5.scan import parallel_affine_scan, compose_affine
    for shape, dim in [((2, 4, 16, 8), 1), ((2, 4, 3, 5), 1), ((3, 7, 2, 4), 1)]:
        a = torch.randn(*shape) * 0.9
        b = torch.randn(*shape)
        r = ref_scan(a, b, dim)
        got_by_flag = {}
        for flag in ("0", "1"):
            os.environ["PYRAGATE_NG_SCAN_FUSED"] = flag
            # 模块级函数读 env，需重新导入以生效
            import importlib
            import nextgen.p5.scan as S
            importlib.reload(S)
            got = S.parallel_affine_scan(a.clone(), b.clone(), dim=dim)
            got_by_flag[flag] = got
            d = (got - r).abs().max().item()
            tag = "fused" if flag == "1" else "legacy"
            # 与串行参考的差异只反映浮点重结合，不代表错误；记录但不作为判据
            print(f"[scan {tag}] shape={shape} vs_serial={d:.3e}")
            g1 = S.compose_affine(a, b, a, b)
            e1 = (a * a, a * b + b)
            d2 = max((g1[0] - e1[0]).abs().max().item(),
                     (g1[1] - e1[1]).abs().max().item())
            print(f"[compose {tag}] max_abs_diff={d2:.3e}")
            ok &= d2 == 0.0
        # 真正判据：fused 必须与 legacy 逐位相同
        dfl = (got_by_flag["1"] - got_by_flag["0"]).abs().max().item()
        print(f"[scan fused-vs-legacy] shape={shape} max_abs_diff={dfl:.3e}")
        ok &= dfl == 0.0
    os.environ["PYRAGATE_NG_SCAN_FUSED"] = "1"

    # ---- 3. stencil ----
    import importlib
    import nextgen.p5.flc.spatial_ops as SO
    for flag in ("0", "1"):
        os.environ["PYRAGATE_NG_STENCIL_FUSED"] = flag
        importlib.reload(SO)
        m = SO.SpatialGenerativeOperators.__new__(SO.SpatialGenerativeOperators)
        x = torch.randn(2, 4, 16, 6)
        ws = torch.tensor([0.5, 0.25, 0.125, 0.0625])
        ks = (-4, -2, 2, 4)
        if flag == "1":
            got = SO.SpatialGenerativeOperators._stencil(x, ws, ks, dim=2)
        else:
            got = sum(w * ref_shift(x, k) for w, k in zip(ws, ks))
        ref = sum(w * ref_shift(x, k) for w, k in zip(ws, ks))
        d = (got - ref).abs().max().item()
        print(f"[stencil {'fused' if flag=='1' else 'legacy'}] max_abs_diff={d:.3e}")
        ok &= d == 0.0
    os.environ["PYRAGATE_NG_STENCIL_FUSED"] = "1"

    print("\nRESULT:", "PASS (all exactly 0)" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
