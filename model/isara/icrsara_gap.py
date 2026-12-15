"""ICRSARA-GAP — 在原 iSARA 基础上的统一对外命名与状态自检层（2026-12-16）。

命名契约（用户亲订）
-------------------
在**原本的 iSARA 实现之上**整合，不另起炉灶、不重复实现计算：

  iSARA 原有四件（保留，env 向后兼容，不改键名）：
    - iREPA 空间投影 / 网格对齐        model/isara/irepa_proj.py
    - SARA-lite 显著性 + OR pair 路由  model/isara/sara_router.py
    - TRD token-relation 蒸馏          model/isara/combined_loss.py
    - CREPA 跨帧对齐（"C"）            model/isara/crepa_proxy.py
    - GPA 生成路径代理对齐（"GAP"）    model/isara/gpa_policy.py
  新并入两件：
    - RouteREPA 通道软路由              nextgen/p5/model.py (routerep_on)
    - FreqPrior 频域噪声先验            model/isara/freqprior.py

  对外统一叫 **ICRSARA-GAP**；不再使用 b/s/A 三字母缩写（BSA）；
  内部环境变量前缀 PYRAGATE_NG_ISARA_* / ISARA_* / PYRAGATE_NG_ROUTEREP_* /
  PYRAGATE_NG_ICRSARA_FP_* 保持向后兼容，旧 ckpt/脚本/日志仍可用。

本模块职责：命名门面 + 只读 config_snapshot/describe，供启动日志与自检使用。
真实计算仍在各组件原文件中，接入点：
  训练对齐 isara_native.py:compute_isara_loss
  软路由   nextgen/p5/model.py:forward
  采样先验 tools/sample_video.py / diag_freqprior（经 freqprior.refine_if_enabled）

honesty note：B6 实测「对齐方向」整体不改善 rollout 成像；P0/P2/P2b 把生成
质量问题定位到 Patch Embed 高频参数增长慢，不在对齐/先验支路。故 ICRSARA-GAP
是命名与整理，不是质量修复；FreqPrior 默认关，不得用单样本人形图宣称为改进。
"""
from __future__ import annotations

import os
from typing import Any

from . import freqprior as _freqprior


def _on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "on"}


def config_snapshot() -> dict[str, Any]:
    """返回 ICRSARA-GAP 当前生效配置（只读，无副作用）。用于启动日志/自检。"""
    return {
        "name": "ICRSARA-GAP",
        # —— 原 iSARA 四件 ——
        "irepa_proj": True,                       # iREPA 恒接（irepa_proj.conv_project）
        "sara_route": True,                       # SARA-lite OR 路由恒接（sara_router）
        "trd_mode": os.environ.get("PYRAGATE_NG_ISARA_TRD", "gram"),
        "grid_align": _on("PYRAGATE_NG_ISARA_GRID_ALIGN", "1"),
        "crepa_weight": float(os.environ.get("ISARA_CREPA_WEIGHT", "0") or 0),
        "gpa_align_path": os.environ.get("ISARA_ALIGN_PATH", "forward"),
        "gpa_proxy_sigma_max": float(os.environ.get("ISARA_PROXY_SIGMA_MAX", "0.3")),
        # —— 新并入两件 ——
        "routerep_on": _on("PYRAGATE_NG_ROUTEREP", "0"),
        "router_layers": os.environ.get("PYRAGATE_NG_ROUTEREP_LAYERS", "12,18"),
        "router_scale_init": os.environ.get("PYRAGATE_NG_ROUTEREP_SCALE_INIT", "zero"),
        "freqprior": _freqprior.config_snapshot(),
    }


def describe() -> str:
    c = config_snapshot()
    fp = c["freqprior"]
    return (
        f"ICRSARA-GAP [iREPA+SARA-lite+TRD({c['trd_mode']})+"
        f"CREPA(w={c['crepa_weight']})+GAP(path={c['gpa_align_path']})] "
        f"RouteREPA(on={c['routerep_on']},layers={c['router_layers']},"
        f"init={c['router_scale_init']}) "
        f"FreqPrior(on={fp['enabled']},cos={fp['cos_theta']},cut={fp['cutoff']})"
    )


def components() -> list[str]:
    """ICRSARA-GAP 包含的组件名（对外清单，去掉 b/s/A 缩写）。"""
    return ["iREPA", "SARA-lite", "TRD", "CREPA", "GPA", "RouteREPA", "FreqPrior"]


__all__ = ["config_snapshot", "describe", "components"]
