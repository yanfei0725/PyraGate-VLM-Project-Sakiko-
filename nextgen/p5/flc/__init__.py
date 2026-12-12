"""P5/FLC-300：快速学习与生成核心（ACR + STR + DSG + SGO + MFR）。"""
from .flc_config import FLCSpec, build_spec
from .cross_depth import CrossDepthRetrieval
from .spatiotemporal import SpatiotemporalRelationCore
from .dual_state import DualStrandGenerativeState
from .spatial_ops import SpatialGenerativeOperators
from .multiscale import MultiScaleFormation
from .flc_block import FLCBlock

__all__ = [
    "FLCSpec", "build_spec", "CrossDepthRetrieval", "SpatiotemporalRelationCore",
    "DualStrandGenerativeState", "SpatialGenerativeOperators",
    "MultiScaleFormation", "FLCBlock",
]
