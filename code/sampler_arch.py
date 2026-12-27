# -*- coding: utf-8 -*-
"""三层采样方法架构：单一真相源 + 正交/互斥硬校验（2026-12-27）.

层次划分（用户亲订，见 SAMPLER_THREE_LAYER_ARCH_20261227.md）：
  L1 多步积分更新规则（互斥核心，四选一，回答「用历史速度怎么算下一步」）：
      - rpu_x2    : RPU-Solver-X2 = UniPC-2M 主积分 + 历史差商高阶修正 + 单一有理阻尼
                    + 自适应虚拟阶 2-6（默认 E4_fast，显式归 unipc2m 规则族 L1_FAMILY；
                    0 额外 NFE，见 RPU_SOLVER_X2_VERDICT_20261227.md）
      - euler     : 一阶单步（冻结基线/回退；TeDiO 仅在该路径生效）
      - unipc2m   : UniPC order=2 multistep predictor-corrector（已实现）
      - flow_wls  : 加权最小二乘(WLS)拟合替代多项式插值（自研，已实现+真图验收；
                    线性档 deg=1 稳、抛物线档 deg=2 有偏亮伪影不接默认，见 FLOW_WLS_VERDICT_20261227.md）
    与更新规则正交的一个维度是 sigma 网格：
      - native    : 原生 simple/linear sigma 网格（不做 Karras 重排；UniPC 2M 所倡导）
      - karras    : Karras 噪声重排（ComfyUI 原生 scheduler="karras"，rho=7；Flow-WLS 仍只允许 native）
    ★ 关键冲突：flow_wls 与 unipc2m 是「替代」不是「叠加」。正确组合是
      「原生 sigma 网格 + Flow-WLS 的 WLS 积分规则接管更新」，而非同时启用两套公式。
  L2 步内自审（与 L1 正交，可叠加；同一噪声层级 t 内 Predict→Perturb→再预测）：
      - self_refining : 不确定度 mask 只精修动态区（Self-Refining Video Sampling, arXiv 2601.18577 ICML 2026；
                        P&P 内循环，已实现，见 SELF_REFINING_VERDICT_20261227.md）
  L3 采样轨迹引导/校正（可与 L1/L2 叠加，但彼此需协调，建议逐个加入）：
      - sadrift : 少步速度历史漂移校正 + 局部随机精炼（自研，预留）
      - flowmo  : 原版梯度 FlowMo（arXiv 2506.01144 NeurIPS25；单卡 20GB OOM，未落地，--flowmo 会被拒绝）
      - flowmo_shrink : 免梯度轻量档（已实现并真图验收，见 FLOWMO_LITE_VERDICT_20261227.md）
"""
from __future__ import annotations

# 各层合法取值
# L1 显式枚举 4 项：rpu_x2 是 unipc2m 规则族下的显式子类型（增强而非独立积分族），
# 必须能被架构校验/日志/meta 单独识别，不能隐身挂在 unipc2m 名下。
L1_UPDATE_RULES = ("euler", "unipc2m", "flow_wls", "rpu_x2")
# 规则族归属：rpu_x2 ∈ unipc2m 族（UniPC-2M 主积分 + 差商高阶 + 有理阻尼）
L1_FAMILY = {"euler": "euler", "unipc2m": "unipc2m", "flow_wls": "flow_wls", "rpu_x2": "unipc2m"}
SIGMA_GRIDS = ("native", "karras")
L2_FLAGS = ("self_refining",)
L3_FLAGS = ("sadrift", "flowmo", "flowmo_shrink")

# 实现状态（避免把「预留」当成已实现）
IMPLEMENTED = {
    "euler": True, "unipc2m": True, "flow_wls": True, "rpu_x2": True,
    "native": True, "karras": True,        # karras 由 ComfyUI scheduler="karras" 真正生成（rho=7）
    "self_refining": True, "sadrift": False,
    "flowmo": False,                        # 原版梯度 FlowMo（单卡 OOM）未落地，--flowmo 必须被拒绝
    "flowmo_shrink": True,                  # 免梯度轻量档 flowmo_shrink 已落地并真图验收
}

# L1 互斥组：同一时刻只允许一个更新规则，禁止双公式
L1_MUTEX = frozenset(L1_UPDATE_RULES)


def validate_stack(update_rule="euler", sigma_grid="native",
                   self_refining=False, sadrift=False, flowmo=False,
                   flowmo_shrink=False,
                   allow_l3_coexist=False, strict_impl=True):
    """校验三层组合合法性，返回规范化配置 dict。违反互斥/正交规则直接抛 ValueError。

    flowmo（原版梯度 FlowMo，未实现）与 flowmo_shrink（免梯度轻量档，已实现）是两个独立开关，
    不再共用一个状态：传 flowmo=True 在 strict_impl 下会被 NotImplementedError 拒绝。
    """
    if update_rule not in L1_UPDATE_RULES:
        raise ValueError(f"L1 update_rule 必须是 {L1_UPDATE_RULES} 之一，收到 {update_rule!r}")
    if sigma_grid not in SIGMA_GRIDS:
        raise ValueError(f"sigma_grid 必须是 {SIGMA_GRIDS} 之一，收到 {sigma_grid!r}")

    # L1 与 sigma 网格正交；但 Flow-WLS 的口径明确是「跑在原生 sigma 网格上」
    if update_rule == "flow_wls" and sigma_grid != "native":
        raise ValueError("Flow-WLS 按口径应运行在原生 sigma 网格(native)上，"
                         "用 WLS 规则接管更新；不支持叠加 Karras 重排")

    # L3 两方法同开增加归因难度，默认拒绝（可显式 allow_l3_coexist 解除）
    if sadrift and (flowmo or flowmo_shrink) and not allow_l3_coexist:
        raise ValueError("L3 的 SADrift 与 FlowMo 都修改每步更新方向，建议逐个加入做归因；"
                         "若确需同开请显式 allow_l3_coexist=True")

    # 实现状态检查（防止未实现算子被误当作已验证）
    requested = [update_rule, sigma_grid]
    if self_refining:
        requested.append("self_refining")
    if sadrift:
        requested.append("sadrift")
    if flowmo:
        requested.append("flowmo")
    if flowmo_shrink:
        requested.append("flowmo_shrink")
    if strict_impl:
        not_impl = [k for k in requested if not IMPLEMENTED.get(k, False)]
        if not_impl:
            raise NotImplementedError(f"以下方法已归入架构但尚未实现：{not_impl}；"
                                      "当前 euler / unipc2m / flow_wls(线性档) / rpu_x2 / "
                                      "flowmo_shrink(免梯度轻量档) / self_refining / native 已落地并真图验收")

    return {
        "L1": {"update_rule": update_rule, "family": L1_FAMILY[update_rule],
               "sigma_grid": sigma_grid,
               "mutex_group": sorted(L1_MUTEX), "exclusive": True},
        "L2": {"self_refining": bool(self_refining), "orthogonal_to_L1": True},
        "L3": {"sadrift": bool(sadrift), "flowmo": bool(flowmo),
               "flowmo_shrink": bool(flowmo_shrink),
               "coexist": bool(sadrift and (flowmo or flowmo_shrink)),
               "coordinate_required": True},
    }


def describe():
    """返回三层架构的人类可读摘要（用于文档/日志核对）。"""
    return {
        "L1_update_rule_mutex": list(L1_UPDATE_RULES),
        "L1_rule_family": dict(L1_FAMILY),
        "sigma_grid_orthogonal": list(SIGMA_GRIDS),
        "key_conflict": "flow_wls XOR unipc2m/rpu_x2；正确组合=native sigma 网格 + flow_wls 规则；rpu_x2 属 unipc2m 族增强",
        "L2_orthogonal_addon": list(L2_FLAGS),
        "L3_guidance_coordinate": list(L3_FLAGS),
        "implemented": [k for k, v in IMPLEMENTED.items() if v],
        "reserved": [k for k, v in IMPLEMENTED.items() if not v],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(describe(), indent=1, ensure_ascii=False))
    assert validate_stack("euler")["L1"]["update_rule"] == "euler"
    assert validate_stack("unipc2m", "native")["L1"]["update_rule"] == "unipc2m"
    # rpu_x2 是 unipc2m 规则族下的显式子类型，必须能被单独识别
    _rp = validate_stack("rpu_x2", "native")["L1"]
    assert _rp["update_rule"] == "rpu_x2" and _rp["family"] == "unipc2m"
    # karras 已真正实现（ComfyUI scheduler="karras"），允许；RPU-X2 直接使用传入 sigma 序列，同样允许
    assert validate_stack("rpu_x2", "karras")["L1"]["sigma_grid"] == "karras"
    # flowmo 原版梯度档未实现：--flowmo 必须被拒绝；flowmo_shrink 放行
    try:
        validate_stack("euler", "native", flowmo=True)
        raise AssertionError("should reject gradient flowmo (not implemented)")
    except NotImplementedError:
        pass
    assert validate_stack("euler", "native", flowmo_shrink=True)["L3"]["flowmo_shrink"] is True
    # flow_wls 与 unipc2m/rpu_x2 互斥由单值枚举保证；flow_wls 只配 native
    try:
        validate_stack("flow_wls", "karras", strict_impl=False)
        raise AssertionError("should reject flow_wls + karras")
    except ValueError:
        pass
    try:
        validate_stack("euler", sadrift=True, flowmo=True, strict_impl=False)
        raise AssertionError("should reject L3 coexist by default")
    except ValueError:
        pass
    print("ARCH_CHECKS_OK")
