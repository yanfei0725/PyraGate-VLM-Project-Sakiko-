"""MGS-G4：Kakeya–KLS 几何约束层（零可训练参数，纯解析）。

设计原则（来自设计稿 §7）：约束全部前移到**世界编译期**，不进逐帧路径。
  · 不新增逐帧计算 / 不新增 GPU kernel launch
  · 不新增完整轨迹扫描 / 不做全局 SVD-QR
  · 所有统计量复用 IR 构造时已有的轨迹节点与实体位置

本包不依赖 torch，只用 numpy，可在 CPU 上零显存运行。
渲染器仅用于验收测试（低分辨率草稿），不是主训练路径的一部分。
"""

__all__ = [
    "core", "geometry", "math_constraints", "motion", "rendering", "verification",
]

__version__ = "g4.0"
