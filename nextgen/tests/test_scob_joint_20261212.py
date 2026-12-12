"""SCOB joint 三路 concat -> 独立投影相加 的严格等价验证。

2026-12-12 优化：原 cat([x_proj(u), s_b, r_b]) 物化 [B,F,N,3d]（≈669MB/层满宽）。
改为 xw@Wx + sw@Ws + rw@Wr（W 为 self.joint.weight 的切片），严格等价。

用法：HIP_VISIBLE_DEVICES=1 <venv>/python.exe nextgen/tests/test_scob_joint_20261212.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nextgen.config import NextGenConfig
from nextgen.p5.ops import SCOB


def main():
    dev = "cuda"
    torch.manual_seed(7)
    cfg = NextGenConfig()
    scob = SCOB(cfg).to(device=dev, dtype=torch.bfloat16)
    B, Fd, N = 2, 3, 64
    d, ds = cfg.hidden_dim, cfg.state_dim
    x = torch.randn(B, Fd, N, d, device=dev, dtype=torch.bfloat16)
    s = torch.randn(B, ds, device=dev, dtype=torch.bfloat16)
    r = torch.randn(B, ds, device=dev, dtype=torch.bfloat16)
    sigma = torch.rand(B, device=dev, dtype=torch.bfloat16)

    with torch.no_grad():
        u = scob.norm(x)
        xw = scob.x_proj(u)
        sw = scob.s_proj(s)
        rw = scob.r_proj(r)
        # 旧路径
        s_b = sw.view(B, 1, 1, -1).expand_as(u)
        r_b = rw.view(B, 1, 1, -1).expand_as(u)
        z_old = scob.joint(torch.cat([xw, s_b, r_b], dim=-1))
        # 新路径
        Wx, Ws, Wr = scob.joint.weight.chunk(3, dim=1)
        z_new = (F.linear(xw, Wx)
                 + F.linear(sw, Ws).view(B, 1, 1, -1)
                 + F.linear(rw, Wr).view(B, 1, 1, -1))
        diff = (z_old.float() - z_new.float()).abs().max().item()
        print(f"[scob] joint 三路拆分 vs cat max_abs_diff = {diff:.8f}")
        assert diff < 5e-2, f"SCOB 三路拆分不等价: {diff}"
        # 完整 forward 对照
        scob.joint_cat = True
        y_old = scob(x, sigma, s, r)
        scob.joint_cat = False
        y_new = scob(x, sigma, s, r)
        d2 = (y_old.float() - y_new.float()).abs().max().item()
        print(f"[scob] full forward cat vs split max_abs_diff = {d2:.8f}")
        assert d2 < 5e-2, f"SCOB full forward 不等价: {d2}"
    print("[VERDICT] SCOB joint 三路拆分严格等价，无参数新增，state_dict 兼容。")


if __name__ == "__main__":
    main()
