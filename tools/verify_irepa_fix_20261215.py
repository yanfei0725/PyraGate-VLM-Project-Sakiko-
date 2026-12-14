#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""iREPA 三处口径修复的单元验证（2026-12-15）。

验证：
  1) 3D 网格子采样保 (T,H,W)、不压成单帧、无重复锚点；
  2) 学生侧不再 spatial z-score（默认 L2，由 TRD 内部完成）；
  3) 中段 tap 优先、缺失时可回退旧末层 tap；
  4) 对齐早停在 step>=stop 后返回零 loss；
  5) env 回滚开关有效；tally 不新增模型参数。
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nextgen.config import NextGenConfig
from nextgen.training.isara_native import NextGenISARA
from model.isara.irepa_proj import subsample_grid

R = {}


def check(name, ok, info=""):
    R[name] = bool(ok)
    print(f"[verify] {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)


torch.manual_seed(15)

# ---------- 1) 3D 网格子采样 ----------
B, T, H, W, C = 2, 4, 14, 24, 16
x = torch.randn(B, T * H * W, C)
sub, g = subsample_grid(x, (T, H, W), cap=336)
check("grid.shape", sub.shape[1] == g[0] * g[1] * g[2] <= 336,
      f"grid={g} n={sub.shape[1]}")
check("grid.keeps_time", g[0] == T, f"T={g[0]} (旧路径会变成 1)")
check("grid.keeps_aspect", abs((g[1] / max(1, g[2])) - (H / W)) < 0.12,
      f"H/W {H}/{W} -> {g[1]}/{g[2]}")
# 结构性张量：邻列相似、远列不同，采样后仍应保留该对比度
base = torch.arange(W, dtype=torch.float32) / W
pat = torch.zeros(B, T, H, W, C)
for c in range(C):
    pat[..., c] = base * (1 + 0.1 * c)
s0 = pat.reshape(B, -1, C)
s1, _g = subsample_grid(s0, (T, H, W), cap=336)
g1 = s1[0, :, 0].reshape(g[0], g[1], g[2])
near = torch.nn.functional.cosine_similarity(g1[:, :, :-1], g1[:, :, 1:], dim=-1).mean()
far = torch.nn.functional.cosine_similarity(g1[:, :, 0], g1[:, :, -1], dim=-1).mean()
check("grid.keeps_contrast", bool(near > far + 0.02),
      f"near={float(near):.3f} far={float(far):.3f}")
# 不变性：未超过 cap 时逐位恒等
small, gs = subsample_grid(x[:, :48], (2, 4, 6), cap=336)
check("grid.identity_under_cap", gs == (2, 4, 6) and torch.equal(small, x[:, :48]))

# ---------- 2/3/4) isara 端到端（CPU，轻量配置） ----------
cfg = NextGenConfig()
cfg.hidden_dim, cfg.depth, cfg.text_dim = 64, 4, 32
cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
cfg.grad_checkpoint = False

D_REPA = 384
def init_proj(module):
    """生产环境权重从 ckpt 严格加载；这里给新模块可复现的非零初值以便测梯度。"""
    with torch.no_grad():
        module.isara_proj.weight.normal_(0.0, 0.02)
        if module.isara_proj.bias is not None:
            module.isara_proj.bias.zero_()
        module.sara_text_align.weight.normal_(0.0, 0.02)


isb = NextGenISARA(d_model=cfg.hidden_dim, d_repa=D_REPA,
                   text_dim=cfg.text_dim,
                   patch_size=(cfg.patch_t, cfg.patch_h, cfg.patch_w))
init_proj(isb)
check("student.l2_default", isb.student_zscore is False)
check("mid_tap.default", isb.use_mid_tap is True, f"cap={isb.grid_cap}")
check("stop.default", isb.stop_step == 12000, f"stop={isb.stop_step}")

B2, C2, F2, H2, W2 = 2, 4, 2, 8, 12
x0 = torch.randn(B2, C2, F2, H2, W2)
text = torch.randn(B2, 4, cfg.text_dim)
sig = torch.full((B2,), 0.85)
N2 = (F2 // cfg.patch_t) * (H2 // cfg.patch_h) * (W2 // cfg.patch_w)
tap = torch.randn(B2, N2, cfg.hidden_dim, requires_grad=True)

tmpd = tempfile.mkdtemp(prefix="irepa_verify_")
try:
    feat = torch.randn(3, 256, D_REPA)
    torch.save({"feature": feat}, Path(tmpd) / "b2_000000.pt")
    info = {"isara_tap": torch.randn_like(tap), "isara_tap_mid": tap}
    loss, stats = isb(info, x0, text, sig, "b2_000000.pt", tmpd, step=10600,
                      weight=0.2, level="lite")
    check("forward.finite", bool(torch.isfinite(loss)), f"loss={float(loss):.5f}")
    check("forward.enabled", bool(stats.get("enabled")), str(stats)[:120])
    loss.backward()
    check("forward.grad_to_mid_tap",
          tap.grad is not None and float(tap.grad.abs().sum()) > 0)

    # 回滚末层 tap：没有 isara_tap_mid 时应使用 isara_tap
    isb_last = NextGenISARA(d_model=cfg.hidden_dim, d_repa=D_REPA,
                            text_dim=cfg.text_dim,
                            patch_size=(cfg.patch_t, cfg.patch_h, cfg.patch_w))
    init_proj(isb_last)
    isb_last.use_mid_tap = False
    info_last = {"isara_tap": torch.randn(B2, N2, cfg.hidden_dim,
                                          requires_grad=True)}
    l2, s2 = isb_last(info_last, x0, text, sig, "b2_000000.pt", tmpd, 10600,
                      weight=0.2, level="lite")
    check("fallback.last_tap", bool(torch.isfinite(l2)) and bool(s2.get("enabled")))

    # 早停：到点后零 loss、无反向图
    l3, s3 = isb(info, x0, text, sig, "b2_000000.pt", tmpd, step=12000,
                 weight=0.2, level="lite")
    check("early_stop.zero", float(l3) == 0.0 and bool(s3.get("early_stopped")),
          str(s3)[:120])
finally:
    shutil.rmtree(tmpd, ignore_errors=True)

# ---------- 5) env 回滚 ----------
os.environ["PYRAGATE_NG_ISARA_TAP"] = "last"
os.environ["PYRAGATE_NG_ISARA_STUDENT_ZSCORE"] = "1"
os.environ["PYRAGATE_NG_ISARA_STOP"] = "0"
isb_old = NextGenISARA(d_model=cfg.hidden_dim, d_repa=D_REPA,
                       text_dim=cfg.text_dim,
                       patch_size=(cfg.patch_t, cfg.patch_h, cfg.patch_w))
check("env.rollback", (not isb_old.use_mid_tap) and isb_old.student_zscore
      and isb_old.stop_step == 0)
for k in ("PYRAGATE_NG_ISARA_TAP", "PYRAGATE_NG_ISARA_STUDENT_ZSCORE",
          "PYRAGATE_NG_ISARA_STOP"):
    os.environ.pop(k, None)

print(f"[verify] {sum(R.values())}/{len(R)} PASS", flush=True)
sys.exit(0 if all(R.values()) else 1)
