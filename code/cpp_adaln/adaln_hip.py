# -*- coding: utf-8 -*-
"""Native HIP AdaLN modulation path (hipRTC, no MSVC toolchain).

一次性 HIP kernel 族，替代原生 WanAttentionBlock 里的：
  LayerNorm + modulate(x2) + residual gate addcmul(x2) + UAM Δ/旋转 + per-block hooks
"""
from __future__ import annotations
import ctypes, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
V105 = r"K:\ai\_engines\PyraGate-V105\PyraGate-VLM-Project-Sakiko--1.0.5\code"
if V105 not in sys.path:
    sys.path.insert(0, V105)
from sageattention.rocm.native import build as _build  # noqa: E402
from sageattention.rocm.native import hip as _hip      # noqa: E402

_SRC = "adaln_native.hip"
_HDR = ["hip_prelude.h"]
_OPTS = ["-O3", "-std=c++17"]
_MOD = None


class _NormArgs(ctypes.Structure):
    _fields_ = [("X", ctypes.c_void_p), ("Weight", ctypes.c_void_p),
                ("Shift", ctypes.c_void_p),
                ("Scale", ctypes.c_void_p), ("DG", ctypes.c_void_p),
                ("DB", ctypes.c_void_p), ("Cos", ctypes.c_void_p),
                ("Sin", ctypes.c_void_p), ("Out", ctypes.c_void_p),
                ("L", ctypes.c_int), ("eps", ctypes.c_float),
                ("has_uam", ctypes.c_int), ("has_rot", ctypes.c_int)]


class _GateArgs(ctypes.Structure):
    _fields_ = [("X", ctypes.c_void_p), ("Y", ctypes.c_void_p),
                ("Gate", ctypes.c_void_p), ("Out", ctypes.c_void_p),
                ("total", ctypes.c_int), ("C", ctypes.c_int), ("L", ctypes.c_int)]


class _MergeArgs(ctypes.Structure):
    _fields_ = [("Mod", ctypes.c_void_p), ("E0", ctypes.c_void_p),
                ("Delta", ctypes.c_void_p), ("E", ctypes.c_void_p),
                ("B", ctypes.c_int), ("total", ctypes.c_int), ("C", ctypes.c_int)]


def _load():
    global _MOD
    if _MOD is not None:
        return _MOD
    dev = torch.cuda.current_device()
    import sageattention.rocm.native.sage as _S
    arch = _S._device_arch(dev)
    code, _ = _build.code_object(
        _SRC, _HDR, arch, _OPTS, "Native AdaLN modulation HIP kernels",
        source_dir=HERE + os.sep + "src")
    _MOD = _hip.Module(code, dev)
    return _MOD


def norm_mod(x, weight, shift, scale, eps=1e-6, dg=None, db=None, cos=None, sin=None, out=None):
    """x:[B,L,3072] bf16; weight:[3072] bf16; shift/scale:[B,3072] bf16;
    dg/db:[B,3072] fp32; cos/sin:[B,1536] fp32 -> out:[B,L,3072] bf16 (reusable)."""
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.shape[-1] == 3072
    x = x.contiguous()
    B, L, C = x.shape
    if out is None:
        out = torch.empty_like(x)
    has_rot = int(cos is not None and sin is not None)
    has_uam = int(dg is not None and db is not None)
    p = lambda t: 0 if t is None else t.data_ptr()
    a = _NormArgs(p(x), p(weight), p(shift), p(scale), p(dg), p(db), p(cos), p(sin),
                  out.data_ptr(), L, float(eps), has_uam, has_rot)
    _load().launch("adaln_norm_mod_kernel", (B * L, 1, 1), 256, (a,))
    return out


def res_gate(x, y, gate, out=None):
    """x,y:[B,L,C] bf16; gate:[B,C] bf16 -> out = addcmul(x, y, 1+gate)."""
    x, y = x.contiguous(), y.contiguous()
    B, L, C = x.shape
    if out is None:
        out = torch.empty_like(x)
    total = B * L * C
    a = _GateArgs(x.data_ptr(), y.data_ptr(), gate.data_ptr(), out.data_ptr(), total, C, L)
    _load().launch("adaln_res_gate_kernel", ((total + 255) // 256, 1, 1), 256, (a,))
    return out


def e_merge(mod, e0, delta=None, out=None):
    """mod:[6,C] bf16; e0:[B,1,6,C] bf16; delta:[B,6,C] fp32 -> out:[B,6,C] bf16."""
    B = e0.shape[0]
    C = mod.shape[-1]
    total = B * 6 * C
    if out is None:
        out = torch.empty((B, 6, C), dtype=torch.bfloat16, device=e0.device)
    p = lambda t: 0 if t is None else t.data_ptr()
    a = _MergeArgs(p(mod), p(e0), p(delta), out.data_ptr(), B, total, C)
    _load().launch("adaln_e_merge_kernel", ((total + 255) // 256, 1, 1), 256, (a,))
    return out
