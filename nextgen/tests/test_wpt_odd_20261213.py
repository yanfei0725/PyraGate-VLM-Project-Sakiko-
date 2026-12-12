"""WPT 合成对奇数 token 尺寸的回归测试（2026-12-13）。

背景（真 bug）：`node_wpt.synthesize_leaves` 调用 `ilwt2` 时没传 orig_h/orig_w，
是全部 7 个 ilwt2 调用点里唯一漏的。`lwt2` 对奇数尺寸 replicate-pad 到偶数再减半
（30 -> 15 -> pad 16 -> 8），合成时 `ilwt2` 还原成 16，而上一层 `ll` 是 15，
于是 `RuntimeError: The size of tensor a (16) must match the size of tensor b (15)`。

B2 的 latent 是 28x48（全偶数，两层 14/7 与 24/12），永远触发不到，所以这个 bug
藏了很久；B3 的 latent 是 30x44 -> token 15x22，高度 15 是奇数，第一次分解就炸。

修法：新增 `_dim_at(orig, lv)`（ceil 迭代，与 lwt2 的 pad-then-halve 口径一致），
合成每一层时传父层真实尺寸。

诚实边界：奇数尺寸下被 pad 的那一行在裁剪时被丢弃，Haar 正交下误差均摊到四个
子带，所以是**近似可逆**（实测 ~1e-7，fp32 舍入级），不是逐位可逆。

运行：HIP_VISIBLE_DEVICES=1 python nextgen/tests/test_wpt_odd_20261213.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nextgen.p6.amfr.node_wpt import (
    NodeBatchedWPT,
    _dim_at,
    materialize_leaves,
    synthesize_leaves,
)


class _Cfg:
    wpt_on = True
    node_batched_wpt = True
    wpt_levels = 2
    wpt_max_leaves = 16


# 偶数 = 训练用的 B2 几何；奇数 = B3 的 token 几何与更极端的边界
CASES = [(14, 24), (28, 48), (8, 8), (15, 22), (30, 44), (7, 9), (13, 17)]
TOL = 1e-5


def main() -> int:
    torch.manual_seed(0)
    bad = []

    print("[dim_at] ceil 迭代，必须与 lwt2 的 pad-then-halve 一致")
    for o in (14, 15, 22, 24, 28, 30, 44):
        chain = [_dim_at(o, lv) for lv in range(3)]
        print(f"  orig={o:>2}  lv0..2={chain}")

    print("\n[roundtrip] 完整 WPT 分解 -> 合成")
    for h, w in CASES:
        x = torch.randn(2, 3, h, w)
        mod = NodeBatchedWPT(_Cfg())
        packet = mod.forward(x)
        rec = mod.synthesize(packet).reshape(x.shape)
        err = float((rec - x).abs().max())
        ok = err <= TOL
        if not ok:
            bad.append((h, w, err))
        print(f"  {h:>2}x{w:<2} leaves={len(packet.leaves):<2} "
              f"maxabs={err:.3e}  {'PASS' if ok else 'FAIL'}")

    print("\n[shape] 合成结果必须精确回到原始 HxW（这是原 bug 的直接断言）")
    for h, w in CASES:
        x = torch.randn(1, 2, h, w)
        mod = NodeBatchedWPT(_Cfg())
        packet = mod.forward(x)
        rec = mod.synthesize(packet)
        got = tuple(rec.shape[-2:])
        ok = got == (h, w)
        if not ok:
            bad.append((h, w, f"shape {got} != {(h, w)}"))
        print(f"  {h:>2}x{w:<2} -> {got}  {'PASS' if ok else 'FAIL'}")

    print("\n[single_level] levels=1 也走同一条 ilwt2 路径")


    class _Cfg1(_Cfg):
        wpt_levels = 1

    for h, w in [(15, 22), (30, 44)]:
        x = torch.randn(1, 2, h, w)
        mod = NodeBatchedWPT(_Cfg1())
        rec = mod.synthesize(mod.forward(x)).reshape(x.shape)
        err = float((rec - x).abs().max())
        ok = err <= TOL
        if not ok:
            bad.append((h, w, f"levels=1 {err}"))
        print(f"  {h:>2}x{w:<2} levels=1 maxabs={err:.3e}  {'PASS' if ok else 'FAIL'}")

    print("\n[leaf_subset] 只给部分叶子（DP 会这样选），未选频带补零")
    x = torch.randn(1, 2, 15, 22)
    leaves = materialize_leaves(x, ["L", "V", "LL"])
    rec = synthesize_leaves(leaves, (15, 22))
    got = tuple(rec.shape[-2:])
    ok = got == (15, 22)
    if not ok:
        bad.append((15, 22, f"subset shape {got}"))
    print(f"  subset ['L','V','LL'] -> {got}  {'PASS' if ok else 'FAIL'}")

    print()
    if bad:
        print(f"RESULT: FAIL ({len(bad)} case(s))")
        for b in bad:
            print("  ", b)
        return 1
    print("RESULT: PASS (all) — 奇数与偶数尺寸均可合成，误差在 fp32 舍入级")
    return 0


if __name__ == "__main__":
    sys.exit(main())
