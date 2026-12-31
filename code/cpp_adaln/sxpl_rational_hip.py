# -*- coding: utf-8 -*-
"""Native HIP host wrapper for sxpl_native_fusion._fused_bias_rat_id."""
from __future__ import annotations
import ctypes, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V105 = r"K:\ai\_engines\PyraGate-V105\PyraGate-VLM-Project-Sakiko--1.0.5\code"
if V105 not in sys.path:
    sys.path.insert(0, V105)
from sageattention.rocm.native import build as _build  # noqa: E402
from sageattention.rocm.native import hip as _hip      # noqa: E402

_SRC = "sxpl_rational.hip"
_HDR = ["hip_prelude.h"]
_OPTS = ["-O3", "-std=c++17"]
_MOD = None


class _RatArgs(ctypes.Structure):
    _fields_ = [("Z", ctypes.c_void_p), ("Bias", ctypes.c_void_p),
                ("Out", ctypes.c_void_p), ("total", ctypes.c_int),
                ("DG", ctypes.c_int), ("G", ctypes.c_int), ("has_bias", ctypes.c_int),
                ("A0", ctypes.c_float), ("A1", ctypes.c_float), ("A2", ctypes.c_float),
                ("A3", ctypes.c_float), ("A4", ctypes.c_float), ("A5", ctypes.c_float),
                ("D1", ctypes.c_float), ("D2", ctypes.c_float), ("D3", ctypes.c_float),
                ("MU", ctypes.c_float), ("INV_S", ctypes.c_float),
                ("U_CLAMP", ctypes.c_float)]


def _load():
    global _MOD
    if _MOD is not None:
        return _MOD
    dev = torch.cuda.current_device()
    import sageattention.rocm.native.sage as _S
    arch = _S._device_arch(dev)
    code, _ = _build.code_object(
        _SRC, _HDR, arch, _OPTS, "SXPL ChebRational HIP kernel",
        source_dir=HERE + os.sep + "src")
    _MOD = _hip.Module(code, dev)
    return _MOD


def bias_rat(zraw, bias, coef, inplace=True):
    """zraw:[B,N,G,DG] bf16; bias:[G,DG] or None; coef = NativeRationalActivator._coefs[li].
    coef tuple: (A0..A5, D1..D3, MU, INV_S, U_CLAMP) — 12 floats."""
    zraw = zraw.contiguous()
    B, N, G, DG = zraw.shape
    total = B * N * G * DG
    out = zraw if inplace else torch.empty_like(zraw)
    has_bias = bias is not None
    bptr = bias.contiguous().data_ptr() if has_bias else 0
    a = _RatArgs(zraw.data_ptr(), bptr, out.data_ptr(), total, DG, G, int(has_bias),
                 *[float(x) for x in coef[:12]])
    _load().launch("sxpl_bias_rat_hip", ((total // 4 + 255) // 256, 1, 1), 256, (a,))
    return out


class HipRationalActivator:
    """与 NativeRationalActivator 同接口的 HIP 后端。"""

    def __init__(self, rat, clenshaw=True):
        assert clenshaw, "HIP backend uses Clenshaw/Horner; set PYRAGATE_NATIVE_CLENSHAW=1"
        self.rat = rat
        a_eff = (rat.a / rat.tscale).detach()
        d = __import__("torch.nn.functional", fromlist=["softplus"]).softplus(rat.b.detach())
        self._coefs = []
        for li in range(rat.n_layers):
            ae, bd = a_eff[li, 0], d[li, 0]
            self._coefs.append((
                float(ae[0]), float(ae[1]), float(ae[2]),
                float(ae[3]), float(ae[4]), float(ae[5]),
                float(bd[0]), float(bd[1]), float(bd[2]),
                float(rat.mu[li, 0]),
                1.0 / (float(rat.sigma[li, 0]) + rat.eps),
                float(rat.u_clamp),
            ))

    def __call__(self, zraw, bias, li, chunk_n, inplace=True):
        return bias_rat(zraw, bias, self._coefs[int(li) % len(self._coefs)], inplace=inplace)
