"""ICRSARA-GAP: 在原 iSARA 基础上整合 iREPA + SARA-lite + TRD + CREPA + GPA
+ RouteREPA + FreqPrior 的统一对齐/先验框架（2026-12-16）。

旧的 b/s/A 缩写（BSA 稀疏注意力）不再对外导出；相关文件保留仅供旧路径
(model/train_staged.py、attn_backend.py) 兼容，nextgen 生产路径不依赖。
新代码统一走 icrsara_gap 门面。
"""
from . import crepa_proxy, dataset_repa, gpa_policy, irepa_proj, sara_router, combined_loss  # noqa: F401
from . import freqprior, icrsara_gap  # noqa: F401
from .icrsara_gap import components, config_snapshot, describe  # noqa: F401

__all__ = [
    "crepa_proxy",
    "dataset_repa",
    "gpa_policy",
    "irepa_proj",
    "sara_router",
    "combined_loss",
    "freqprior",
    "icrsara_gap",
    "components",
    "config_snapshot",
    "describe",
]
