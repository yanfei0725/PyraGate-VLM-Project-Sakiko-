# -*- coding: utf-8 -*-
"""物理层 A/B 共享世界状态容器 W_t = {G_t, M_t, L_t, R_t}。

按设计方案「A 与 B 之间受控信息交互、共享几何—材质—光照状态」：
  - A(STGM) 在 block 12 后更新 G_t 与运动关系；
  - B(LMR) 在 block 16 后读取 A 的 G_t，更新 M/L/R；
  - 不做跨 token 的昂贵全局交叉注意力，只沿残差流传递紧凑低维状态。

容器零可训练参数，纯状态载体；不挂载到主干 named_parameters 以保持参数账干净。
"""
import torch


class WorldStateAB:
    def __init__(self):
        self.G = None   # 几何状态 [B,N,4*gdim]
        self.M = None   # 材质状态 [B,N,4*gdim]
        self.L = None   # 光照/MPLI 状态
        self.R = None   # 反射/辐照缓存
        self.meta = {}

    def clear(self):
        self.G = self.M = self.L = self.R = None
        self.meta.clear()

    def put(self, key, value):
        setattr(self, key, value)

    def get(self, key, default=None):
        return getattr(self, key, default)
