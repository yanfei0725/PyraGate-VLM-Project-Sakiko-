#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""向后兼容垫片：主干模块已于 2026-11-30 正式改名为 ``sakiko.py``。

本文件保留仅为兼容历史脚本/工具里的大量 ``from uvit3d import ...`` /
``import uvit3d`` 引用（含 checkpoint config 里的 eval 命名空间）。

实现要点：
- 把 ``sys.modules[__name__]`` 直接绑定到真正的 ``sakiko`` 模块对象，
  使 ``uvit3d`` 与 ``sakiko`` 是**同一个模块实例**（不只是符号拷贝）。
  这样 module-level 可变状态（ROPE 缓存、全局 warning-once 集合等）共享，
  ``import uvit3d as A`` 后访问私有符号 / 模块变量也全部有效。
- 新代码请直接用 ``from sakiko import ...``。

红线：本垫片零逻辑，不改训练/loss/ckpt，不改变任何行为。
"""
from __future__ import annotations

import importlib
import sys

_sakiko = importlib.import_module("sakiko")
# 让 uvit3d 与 sakiko 指向同一模块对象（共享所有全局状态与私有符号）
sys.modules[__name__] = _sakiko
