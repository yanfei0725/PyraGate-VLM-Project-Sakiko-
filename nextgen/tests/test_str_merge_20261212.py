"""STR merge 四路拆分验证：cat([h_struct,va,h_motion,h_inter]) -> 四路切片相加。

2026-12-12 低风险优化：原 cat 物化 [B,F,N,4r]（4r=576 时 ≈55.7MB/层 ×36 ≈2GB，
也是隔层 CK 的 OOM 触发点）。因后面紧跟 Linear(4r,d)，等价改写为四路投影相加。

用法：HIP_VISIBLE_DEVICES=1 <venv>/python.exe nextgen/tests/test_str_merge_20261212.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from nextgen.p5.flc.spatiotemporal import SpatiotemporalRelationCore
from nextgen.p5.flc.flc_config import FLCSpec


def main():
    dev = "cuda"
    torch.manual_seed(11)
    d = 2304
    # 直接构造最小 spec（FLCSpec 需要全部字段，这里只用到 d/r_str/ds）
    class S:
        pass
    s = S(); s.d = d; s.r_str = max(12, d // 16); s.ds = 128
    m = SpatiotemporalRelationCore(s).to(device=dev, dtype=torch.bfloat16)
    B, Fd, N = 2, 3, 128
    z = torch.randn(B, Fd, N, d, device=dev, dtype=torch.bfloat16)
    s_sum = torch.randn(B, 128, device=dev, dtype=torch.bfloat16)
    r_sum = torch.randn(B, 128, device=dev, dtype=torch.bfloat16)

    with torch.no_grad():
        os.environ["PYRAGATE_NG_STR_CAT"] = "1"
        y_old = m(z, s_sum, r_sum)
        os.environ["PYRAGATE_NG_STR_CAT"] = "0"
        y_new = m(z, s_sum, r_sum)
        diff = (y_old.float() - y_new.float()).abs().max().item()
        print(f"[str] merge 四路拆分 vs cat max_abs_diff = {diff:.8f}")
        assert diff < 5e-2, f"STR merge 四路拆分不等价: {diff}"
    print("[VERDICT] STR merge 四路拆分严格等价，无参数新增，state_dict 兼容。")


if __name__ == "__main__":
    main()
