#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ComfyUI 缺失原生加速扩展时的最小导入兼容层（2026-12-11）。

背景
----
本机 ComfyUI fork 的两个编译扩展都装不上：

* comfy_aimdo   —— requirements.txt 固定 0.5.5，全 tree 找不到；
* comfy_kitchen —— 同样缺失。

它们在 ComfyUI 里被十余个核心文件在 **模块导入期** 无条件 import，
因此哪怕只用纯 Python 的 Wan2.2 VAE（comfy.sd.VAE / comfy.ldm.wan.vae2_2），
也会在 import comfy.sd 时直接 ModuleNotFoundError。

实测结论（2026-12-11，RX 7900 XT / ROCm）
----------------------------------------
补上最小导入桩后：

* comfy.sd / comfy.utils 导入成功；
* 蜂鸟 Wan2.2 VAE（196 张量）加载成功；
* decode_tiled_3d([1,48,4,28,48], tile 32/32, overlap 8) 输出
  [1,3,13,448,768]，全有限；
* 整个加载+解码过程 **一次桩调用都没发生**（aimdo_enabled 保持 False）。

⇒ 这些扩展在这条路径上只承担加速/显存统计，不参与 VAE 数值计算。
桩一律"调用即报错"，绝不返回近似值，避免静默产出坏图。

用法
----
在 import comfy.sd **之前** 调用 install_comfy_compat()。

回滚
----
PYRAGATE_COMFY_STUB=0 完全关闭本兼容层，恢复到原始 ModuleNotFoundError
行为（便于确认"到底是扩展缺失还是别的故障"）。
"""
import importlib.util
import os
import sys
import types

_OFF = ("0", "false", "no", "off")

# comfy_aimdo：任何未显式放行的属性访问都硬报错。
_AIMDO_MODULES = (
    "comfy_aimdo",
    "comfy_aimdo.host_buffer",
    "comfy_aimdo.control",
    "comfy_aimdo.model_vbar",
    "comfy_aimdo.torch",
    "comfy_aimdo.storage",
    "comfy_aimdo.model_mmap",
    "comfy_aimdo.malloc_graph",
    "comfy_aimdo.vram_buffer",
)

# comfy_kitchen：抛 ImportError 让 comfy/quant_ops.py 自己的 try/except
# 走原生降级分支（fp8/fp4 不可用，bf16 VAE 不受影响）。
_KITCHEN_MODULES = (
    "comfy_kitchen",
    "comfy_kitchen.tensor",
)

_installed = False


def enabled() -> bool:
    return str(os.environ.get("PYRAGATE_COMFY_STUB", "1")).strip().lower() not in _OFF


def _has(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _module(name: str, exc_type, label: str):
    m = types.ModuleType(name)
    # inspect 会用 __file__ 反查源码；给一个真实存在形式的路径，
    # 否则 torch.library 注册 fake op 时会炸（实测踩过）。
    m.__file__ = "/tmp/pyragate_comfy_compat_" + name.replace(".", "_") + ".py"
    m.__path__ = []

    def _missing(attr, _n=name, _e=exc_type, _l=label):
        raise _e(
            "[comfy-compat] %s 原生扩展缺失，未实现的调用：%s.%s"
            "（安装 %s 或保持 PYRAGATE_COMFY_STUB=1 走兼容路径）"
            % (_l, _n, attr, _l)
        )

    m.__getattr__ = _missing
    sys.modules[name] = m
    return m


def install_comfy_compat(verbose: bool = True) -> bool:
    """装最小导入桩。返回本次是否真的装了桩。

    幂等：重复调用只会打印一次；真实扩展存在时什么也不做。
    """
    global _installed
    if _installed:
        return False
    if not enabled():
        if verbose:
            print("[comfy-compat] PYRAGATE_COMFY_STUB=0，兼容层已关闭（原始行为）", flush=True)
        return False

    need_aimdo = not _has("comfy_aimdo")
    need_kitchen = not _has("comfy_kitchen")
    if not need_aimdo and not need_kitchen:
        return False

    if need_aimdo:
        for name in _AIMDO_MODULES:
            if name not in sys.modules:
                _module(name, RuntimeError, "comfy-aimdo")
    if need_kitchen:
        for name in _KITCHEN_MODULES:
            if name not in sys.modules:
                _module(name, ImportError, "comfy-kitchen")
        # attention.py 在导入期无条件调用这个函数；让加速特性保持关闭。
        ck = sys.modules["comfy_kitchen"]
        ck.int8_attention_is_available = lambda: False

    _installed = True
    if verbose:
        missing = []
        if need_aimdo:
            missing.append("comfy-aimdo")
        if need_kitchen:
            missing.append("comfy-kitchen")
        print(
            "[comfy-compat] 缺失 %s，已装最小导入桩；原生加速关闭，"
            "VAE 数值路径不变；回滚 PYRAGATE_COMFY_STUB=0"
            % ", ".join(missing),
            flush=True,
        )
    return True
