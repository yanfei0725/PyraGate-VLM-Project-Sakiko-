"""P6 AMFR：Adaptive Multi-Representation Frequency Reconstruction.

当前实现：DCT-II（正交）、Haar LWT（可逆）。
候选未实现：WPT/SPRS、DTCWT/CDDWT 方向相位（见需求矩阵 A7/A8）。
注意：f-loss 默认 0.10 含 per-frame 2D FFT；不能声称"主干无 FFT"。
"""
from .dct import dct_1d, idct_1d, dct_2d, idct_2d
from .lwt import lwt2, ilwt2

__all__ = ["dct_1d", "idct_1d", "dct_2d", "idct_2d", "lwt2", "ilwt2"]
