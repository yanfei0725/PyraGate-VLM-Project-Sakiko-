"""P5 Generative Computation — SDS 双链 S/R 主干。

唯一保留的架构身份：S 结构链 + R 时空链。
两链不共享参数、只交换压缩状态，不使用完整 [B,N,D] token 交换。
"""
from .model import NextGenDualStrand

__all__ = ["NextGenDualStrand"]
