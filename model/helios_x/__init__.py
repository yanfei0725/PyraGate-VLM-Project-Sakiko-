"""HELIOS-X 统一计算体系 · 可插拔能力包。

七个能力子系统 + 集成入口，全部默认关闭 / 不接入老前向：

  ueir        HX1 · 统一可执行中间表示（九类对象 / Schema / Compiler / Verifier）
  world       HX2 · 唯一世界状态（四快照 + commit + 四套→一套迁移）
  core        HX3 · 六计算核心（不持有状态，只输出 StateDelta）
  exec        HX3 · 两共享系统（Shared Tensor Execution / Backward Scheduler）
  pae         HX4 · 原生双路径音频扩展（Native-First / External-Optional）
  gcf2        HX5 · 知识分解稀疏生成计算（共享基底 / 稀疏执行 / 结构构造）
  projection  HX7 · 功能投影 + 冻结计算块继承（Procrustes / OT，非蒸馏）

设计约束（必须遵守）：
  * import 无副作用：不读环境变量、不写文件、不实例化模型、不建权重。
  * 不修改任何生产源码、不改老 ckpt 行为、不接老前向。
  * 新模块不含训练权重（无训练）；参数零/恒等起步，接入不改老输出。
  * 论文收益数字均为外部报告，未在本模型实测。

用法：
    import helios_x
    print(helios_x.CAPABILITIES)          # 能力清单
    from helios_x.ueir import UEIREntity  # 按需取用，不触发其他子系统
"""

__version__ = "1.0.0-helios-x"
HELIOS_X_VERSION = __version__

# 能力清单（纯数据，无副作用）
CAPABILITIES = {
    "ueir": "HX1 · UEIR 九类对象 + Schema/Compiler/Verifier",
    "world": "HX2 · 唯一世界状态 + 四套→一套迁移",
    "core": "HX3 · 六计算核心接口（不持有状态）",
    "exec": "HX3 · Shared Tensor Execution + Backward Scheduler",
    "pae": "HX4 · PAE 原生双路径音频（Native + External）",
    "gcf2": "HX5 · GCF-2 知识分解稀疏生成计算",
    "projection": "HX7 · 功能投影 + 冻结计算块继承（Procrustes/OT，非蒸馏）",
}

# 新模块权重边界：诚实声明——无训练权重，不提供伪造权重。
WEIGHT_POLICY = {
    "has_pretrained_weights": False,
    "reason": "UEIR/PAE/GCF-2 为新架构模块，未训练；随机初始化张量不作为权重交付。",
    "zero_init_default": True,
    "production_ckpt_compat": "算子重构严格等价，老 ckpt 直接可用（见 COMPLETE_DELIVERY.md）。",
}

# 可选导入：某个子系统缺失时不影响其余子系统可用。
_SUBMODULES = {}
for _name in ("ueir", "world", "core", "exec", "pae", "gcf2", "projection"):
    try:
        _SUBMODULES[_name] = __import__(
            "helios_x." + _name, fromlist=["*"]
        )
    except Exception as _e:  # pragma: no cover - 缺依赖时仅记录，不抛
        _SUBMODULES[_name] = None

ueir = _SUBMODULES.get("ueir")
world = _SUBMODULES.get("world")
core = _SUBMODULES.get("core")
exec = _SUBMODULES.get("exec")  # noqa: A001 - 子系统名就叫 exec
pae = _SUBMODULES.get("pae")
gcf2 = _SUBMODULES.get("gcf2")
projection = _SUBMODULES.get("projection")

AVAILABLE_SUBMODULES = tuple(
    k for k, v in _SUBMODULES.items() if v is not None
)


def status():
    """返回能力可用性状态（纯查询，无副作用）。"""
    return {
        "version": __version__,
        "available": list(AVAILABLE_SUBMODULES),
        "missing": [k for k, v in _SUBMODULES.items() if v is None],
        "capabilities": dict(CAPABILITIES),
        "weight_policy": dict(WEIGHT_POLICY),
    }


__all__ = [
    "HELIOS_X_VERSION", "CAPABILITIES", "WEIGHT_POLICY",
    "ueir", "world", "core", "exec", "pae", "gcf2", "projection",
    "AVAILABLE_SUBMODULES", "status",
]
