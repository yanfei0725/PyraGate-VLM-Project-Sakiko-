"""按调用点归因 torch.cat / nan_to_num / zeros_like / fill 的真实开销。

不依赖 profiler 的 input_shapes（ROCm 上为空），直接在 Python 层挂桩统计
「谁调了多少次、每次多大」。用于定位 Gradient Algebra Graph 里
aten::cat 613ms / sanitize 链 581ms 的具体来源。

用法：
  HIP_VISIBLE_DEVICES=1 <venv>/python.exe nextgen/tests/attrib_cat_sanitize.py
"""
from __future__ import annotations

import sys
import collections
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nextgen.config import NextGenConfig
from nextgen.p5.model import NextGenDualStrand
from nextgen.training.mupa_nsh import MUPANSH
from nextgen.train_production import build_sampler, load_one, straight_path

CALLS = collections.defaultdict(lambda: [0, 0])  # key -> [count, elems]
_orig_cat = torch.cat
_orig_ntn = torch.nan_to_num
_orig_zeros_like = torch.zeros_like


def _site(skip: int = 2) -> str:
    # 手写 frame 走链，比 traceback.extract_stack 快两个数量级（后者会读源码行）
    f = sys._getframe(skip)
    for _ in range(6):
        if f is None:
            break
        p = f.f_code.co_filename.replace("\\", "/")
        if "/nextgen/" in p or "/model/" in p:
            return f"{p.split('/nextgen/')[-1]}:{f.f_lineno}"
        f = f.f_back
    return "?"


def cat(tensors, *a, **kw):
    if torch.is_tensor(tensors):
        tensors = [tensors]
    n = sum(t.numel() for t in tensors if torch.is_tensor(t))
    k = "cat@" + _site()
    CALLS[k][0] += 1
    CALLS[k][1] += n
    return _orig_cat(tensors, *a, **kw)


def ntn(t, *a, **kw):
    CALLS["nan_to_num@" + _site()][0] += 1
    CALLS["nan_to_num@" + _site()][1] += t.numel()
    return _orig_ntn(t, *a, **kw)


def zeros_like(t, *a, **kw):
    CALLS["zeros_like@" + _site()][0] += 1
    CALLS["zeros_like@" + _site()][1] += t.numel()
    return _orig_zeros_like(t, *a, **kw)


def main():
    torch.manual_seed(0)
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
    ck = torch.load("outputs/ng_prod/ckpt/backbone_step2000.pt", map_location="cpu",
                    weights_only=False)
    model.load_state_dict(ck["model"], strict=False)
    del ck

    sampler = build_sampler("outputs/ng_prod/ledger.json", 2, 0)
    lat, txt = [], []
    for _ in range(2):
        f = sampler.next_file()
        a, b, _ = load_one(f, dev)
        lat.append(a); txt.append(b)
    x0 = torch.cat(lat, 0)
    text = torch.stack(txt).unsqueeze(1).expand(-1, 4, -1).contiguous()
    sigma = torch.full((x0.shape[0],), 0.5, device=dev, dtype=torch.float32)
    xt, target = straight_path(x0, torch.randn_like(x0), sigma)

    # warmup（不统计）
    v, _ = model(xt, sigma, text_emb=text, return_info=True)
    loss_fn(v.float(), target.float(), sigma).total.backward()
    model.zero_grad(set_to_none=True)
    CALLS.clear()

    torch.cat = cat
    torch.nan_to_num = ntn
    torch.zeros_like = zeros_like
    try:
        v, _ = model(xt, sigma, text_emb=text, return_info=True)
        loss = loss_fn(v.float(), target.float(), sigma).total
        loss.backward()
    finally:
        torch.cat = _orig_cat
        torch.nan_to_num = _orig_ntn
        torch.zeros_like = _orig_zeros_like

    print(f"{'site':58s} {'count':>7s} {'elems':>14s}")
    for k, (c, n) in sorted(CALLS.items(), key=lambda kv: -kv[1][1])[:30]:
        print(f"{k[:58]:58s} {c:7d} {n:14,d}")
    tot = sum(v[0] for k, v in CALLS.items() if k.startswith("cat@"))
    tel = sum(v[1] for k, v in CALLS.items() if k.startswith("cat@"))
    print(f"\ncat total: {tot} calls, {tel:,} elems "
          f"(bf16 ~{tel*2/1e9:.2f} GB copied)")
    nt = sum(v[0] for k, v in CALLS.items() if k.startswith("nan_to_num@"))
    print(f"nan_to_num total: {nt} calls")


if __name__ == "__main__":
    main()
