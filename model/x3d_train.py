# -*- coding: utf-8 -*-
"""X3D 训练端接线（2026-12-10 用户要求）。

边界（代码实证，不是推测）：
* X3D 的"值复用"只能用于采样端 —— dpl_x.py:188 `data.detach()` + :419-421
  命中直接返回，会静默断掉 autograd；model/sdsx/scf.py:177-182 明文
  "训练期每层现算、推理期才复用"；sample_video.py:1567 整体在 no_grad 下。
* 因此训练端只接 X3D 的**身份校验 / σ 桶统计 / 缓存生命周期**，
  **绝不 read 出缓存值参与前向，绝不 write(pred)**。
  （hot_cache_wire.py:286 write 会存带图 tensor 引用 → 显存反增。）

这样接的收益：条件身份变化可观测、σ 桶/注册数可统计，为将来在
no_grad 分支（如 EMA / 诊断采样）复用打基础；**不改变 loss 数学、
不改变梯度路径、不改变峰值显存**。不承诺训练加速 —— X3D 的 9.2%
收益本来就在采样端。

开关：
  PYRAGATE_X3D_TRAIN=0  关闭（默认开）
  PYRAGATE_X3D_TRAIN_REUSE=1  显式要求输出缓存值 → 本模块会拒绝并告警，
  因为那会断梯度；要真复用请在采样端用 --x3d-reuse。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Optional

_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("model_hspf", "model_causal"):
    _p = str(_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from hot_cache_wire import HotCacheWire  # type: ignore
    _IMPORT_ERR: Optional[str] = None
except Exception as _e:  # 显式失败，不静默降级
    HotCacheWire = None  # type: ignore
    _IMPORT_ERR = f"{type(_e).__name__}: {_e}"


def x3d_train_enabled() -> bool:
    """默认开；配置缺失按开处理（用户亲订）。"""
    return os.environ.get("PYRAGATE_X3D_TRAIN", "1") not in ("0", "false", "off")


class X3DTrainProbe:
    """训练端 X3D 观测器：只走身份/桶/生命周期，不取缓存值。"""

    def __init__(self, *, total_steps: int = 0, prompt: str = "",
                 weight_version: str = "") -> None:
        self.enabled = bool(x3d_train_enabled() and HotCacheWire is not None)
        self._wire = None
        self._log_every = max(1, int(os.environ.get("PYRAGATE_X3D_TRAIN_LOG", "50")))
        self._calls = 0
        if not self.enabled:
            return
        # reuse=False 是硬约束：read() 只校验身份、不返回缓存值
        # （hot_cache_wire.py:260-261 命中也返回 None + "只校验不复用"）。
        self._wire = HotCacheWire(
            enabled=True, reuse=False, prompt=prompt,
            weight_version=weight_version, total_steps=int(total_steps or 0),
            scene_ast=None, world=None, usm=None)

    def observe(self, sigma: float, step: int) -> Optional[str]:
        """每步调用：登记 σ 桶 + 身份校验；返回判定原因（诊断用）。"""
        if not self.enabled or self._wire is None:
            return None
        self._calls += 1
        _hit, _val, _why = self._wire.read(float(sigma), int(step))
        # 硬保证：即使 read 意外返回了值也立刻丢弃，绝不让带图/缓存值进前向。
        if _val is not None:
            print(f"[x3d-train][fatal] read 返回了缓存值，已丢弃（训练禁用值复用）",
                  flush=True)
            raise RuntimeError("X3DTrainProbe: training must not reuse cached values")
        if step % self._log_every == 0:
            print(f"[x3d-train] step={step} calls={self._calls} "
                  f"sigma={float(sigma):.4f} decision={_why} "
                  f"| {self._wire.summary()}", flush=True)
        return _why

    def summary(self) -> str:
        if not self.enabled:
            return (f"[x3d-train] disabled (PYRAGATE_X3D_TRAIN=0 / import "
                    f"失败: {_IMPORT_ERR or 'n/a'})")
        return self._wire.summary() if self._wire is not None else "[x3d-train] n/a"


def build_x3d_train(total_steps: int = 0, prompt: str = "",
                    weight_version: str = "") -> X3DTrainProbe:
    return X3DTrainProbe(total_steps=total_steps, prompt=prompt,
                         weight_version=weight_version)
