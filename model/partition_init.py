#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""分区初始化（Partition Initialization）—— 新实验从旧 ckpt 选择性继承权重。

用户方案（2026-12-02）：
    "保留低噪声已经训好的模块，其他全部初始化重新开始训练，建议采用分区初始化"

设计红线
--------
1. KEEP 分区：从旧 ckpt 逐 key 恢复（低噪声已训好的能力）。
2. FRESH 分区：**key 不进入 load_state_dict**，让模型构造时的初始化值原样保留。
   等价于"全新初始化"，但不生成 7GB 中间 ckpt。
3. Optimizer / EMA / train_state 一律丢弃：新实验从 step 1、零动量开始。
4. 分区规则基于实测 state_dict（1725 tensors / 3,652,972,704 params），
   不靠模块名猜测；规则必须覆盖全部 key 且无重叠。

分区表（默认策略 "default"）
---------------------------
KEEP（继承低噪声已训权重）：
  SharedStem         enc_blocks / dec_blocks / patchify / patch_sub / aa_filter /
                     t_embed / cond_proj / ada_embedder
  RenderingStrand    sds_core.*.r_attn / r_norm / r_gate / r_ffn + comm_*（跨链桥）
  StructureStrand    sds_core.*.s_attn / s_norm / s_gate / s_ffn
  FFN                enc/dec 的 ffn + sds_core 的 s_ffn/r_ffn（与上面重叠，
                     单列用于梯度审计口径）
  FullGatedHead      full_head.* 除 high_sigma_scale.*
  SemanticDualHead   dual_sem_head.*
  SyntaxCompiler     syntax_compiler.* 除 gate

FRESH（全新初始化）：
  HighNoiseGate      full_head.high_sigma_scale.*     —— "单独检查高噪声 Gate"
  SyntaxGate         syntax_compiler.gate             —— "重新校准噪声调度"
  HSTStructure       msp / msm_encoder / srf / ast_scene_inject / scene_prior /
                     helios_struct_mem / sds_merge / sds_unify / sds_coarse_merge
                     —— "新增 HST 结构预测头 全新初始化"
  HighNoiseCond      snr_mlp / band_mlp / freqrouter / vlm_injector /
                     style_encoder / crossmodal / ref_align_encoder / global_moe /
                     helios_ebm_gate / _ebm_s_proj
                     —— "新增高噪声条件模块 全新初始化"
  Legacy             head.*（旧 OutputHead，不参与前向）
  Misc               ref_proj / ref_gate / ref_norm / latent_refine 等

策略 "stem-only"：只 KEEP SharedStem + FFN，双链和三头全部 FRESH（更激进的对照）。
策略 "all-fresh"：全部 FRESH（等价于不 resume，仅保留本工具的审计能力）。

用法（train_staged.py）：
    --resume <old_ckpt> --partition-init [--partition-policy default|stem-only|all-fresh]

本模块不 import torch；只处理 state_dict 的 key 字符串与 CPU 张量字典。
"""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from typing import Dict, Iterable, List, Tuple

# ---------------------------------------------------------------------------
# 分区规则（有序：先判 FRESH 例外，再判 FRESH 前缀，再判 KEEP 前缀）
# ---------------------------------------------------------------------------

# 精确 FRESH 例外（比 KEEP 前缀优先）
_FRESH_EXCEPTIONS: Tuple[Tuple[str, str], ...] = (
    ("full_head.high_sigma_scale.", "HighNoiseGate"),
    ("syntax_compiler.gate", "SyntaxGate"),
)

# KEEP 前缀 → 分区名
_KEEP_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("enc_blocks.", "SharedStem/FFN"),
    ("dec_blocks.", "SharedStem/FFN"),
    ("patchify.", "SharedStem"),
    ("patch_sub.", "SharedStem"),
    ("aa_filter", "SharedStem"),
    ("t_embed.", "SharedStem"),
    ("cond_proj.", "SharedStem"),
    ("ada_embedder.", "SharedStem"),
    ("sds_core.", "RenderingStrand/StructureStrand/FFN"),
    ("full_head.", "FullGatedHead"),
    ("dual_sem_head.", "SemanticDualHead"),
    ("syntax_compiler.", "SyntaxCompiler"),
)

# FRESH 前缀 → 分区名
_FRESH_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("msp.", "HSTStructure"),
    ("msm_encoder.", "HSTStructure"),
    ("srf.", "HSTStructure"),
    ("ast_scene_inject.", "HSTStructure"),
    ("scene_prior.", "HSTStructure"),
    ("helios_struct_mem.", "HSTStructure"),
    ("sds_merge.", "HSTStructure"),
    ("sds_unify.", "HSTStructure"),
    ("sds_coarse_merge.", "HSTStructure"),
    ("snr_mlp.", "HighNoiseCond"),
    ("band_mlp.", "HighNoiseCond"),
    ("freqrouter.", "HighNoiseCond"),
    ("vlm_injector.", "HighNoiseCond"),
    ("style_encoder.", "HighNoiseCond"),
    ("crossmodal.", "HighNoiseCond"),
    ("ref_align_encoder.", "HighNoiseCond"),
    ("global_moe.", "HighNoiseCond"),
    ("helios_ebm_gate.", "HighNoiseCond"),
    ("_ebm_s_proj", "HighNoiseCond"),
    ("head.", "Legacy"),
    ("ref_proj.", "Misc"),
    ("ref_gate", "Misc"),
    ("ref_norm.", "Misc"),
    ("latent_refine.", "Misc"),
)

KEEP_PARTITIONS = frozenset({
    "SharedStem", "SharedStem/FFN", "RenderingStrand/StructureStrand/FFN",
    "FullGatedHead", "SemanticDualHead", "SyntaxCompiler",
})

POLICIES = ("default", "stem-only", "all-fresh")

_FIRST_PREFIX = "sds_core."

# 2026-12-02：挂在既有 KEEP 容器内部的新模块，key 形如
# ``sds_core.3.r_hafb.out_proj.weight`` —— 前缀规则会把它们误判成 KEEP。
# 这里用"包含"匹配把它们强制划到 FRESH（新模块必须全新初始化）。
_FRESH_CONTAINS: Tuple[Tuple[str, str], ...] = (
    (".r_hafb.", "HAFB"),
    (".r_hgm.", "HGMFFN"),
    # 2026-12-02 HOM-3：HGMFused 的 mix.* 是全新分支（原 HGConvGLU 四投影仍 KEEP）。
    (".mix.", "HGMFFN"),
    (".mix_", "HGMFFN"),
    # FusedLNGRN 的 weight/bias 与 nn.LayerNorm 同名 -> KEEP；
    # 新增的 grn.gamma/.beta 必须 FRESH，否则会被判成 KEEP 缺失告警。
    (".grn.gamma", "FusedLNGRN"),
    (".grn.beta", "FusedLNGRN"),
    (".hgm_ffn.", "HGMFFN"),
    (".dyt.", "DyT"),
    (".dyt_", "DyT"),
    (".unified_cond.", "UnifiedMod"),
)


def _match(key: str, rules: Iterable[Tuple[str, str]]):
    for prefix, label in rules:
        if key.startswith(prefix):
            return label
    return None


def _match_contains(key: str, rules: Iterable[Tuple[str, str]]):
    for token, label in rules:
        if token in key:
            return label
    return None


def classify_key(key: str, policy: str = "default") -> Tuple[str, str]:
    """返回 (action, partition)：action ∈ {"KEEP", "FRESH"}。"""
    if policy not in POLICIES:
        raise ValueError(f"未知 partition policy: {policy}")
    if policy == "all-fresh":
        return "FRESH", "Misc"

    # FRESH 例外优先（高噪声 Gate / Syntax gate）
    label = _match(key, _FRESH_EXCEPTIONS)
    if label:
        return "FRESH", label

    # 挂在 KEEP 容器内部的新模块（HAFB / HGM-FFN / DyT / UnifiedMod）
    label = _match_contains(key, _FRESH_CONTAINS)
    if label:
        return "FRESH", label

    label = _match(key, _FRESH_PREFIXES)
    if label:
        return "FRESH", label

    label = _match(key, _KEEP_PREFIXES)
    if label:
        # stem-only：只继承 SharedStem/FFN，双链与三头全部 FRESH
        if policy == "stem-only" and not key.startswith(
                ("enc_blocks.", "dec_blocks.")):
            return "FRESH", label
        return "KEEP", label

    # 未列入规则的一律 FRESH（保守：新模块默认全新初始化）
    return "FRESH", "Misc"


def build_plan(model_keys: Iterable[str], policy: str = "default") -> Dict[str, object]:
    """为模型 state_dict 的 key 集合生成分区计划。"""
    assignments: "OrderedDict[str, Tuple[str, str]]" = OrderedDict()
    by_partition: Dict[str, Dict[str, int]] = defaultdict(lambda: {"KEEP": 0, "FRESH": 0})
    n_keep = n_fresh = 0
    for k in model_keys:
        action, part = classify_key(k, policy)
        assignments[k] = (action, part)
        by_partition[part][action] += 1
        if action == "KEEP":
            n_keep += 1
        else:
            n_fresh += 1
    return {
        "policy": policy,
        "assignments": assignments,
        "by_partition": dict(by_partition),
        "n_keep": n_keep,
        "n_fresh": n_fresh,
        "n_total": n_keep + n_fresh,
    }


def filter_state_dict(ckpt_sd: Dict[str, object], plan: Dict[str, object],
                      model_sd=None):
    """按 plan 过滤旧 ckpt：只保留 KEEP 且形状匹配的 key。

    传入 model_sd 时会做形状校验：KEEP 但形状已变的 key 自动降级为 FRESH
    （无法继承旧权重，保持模型构造时的全新初始化），并同步更新 plan。
    这避免"trainer 侧独立形状检查 fatal"与"分区初始化语义"冲突：
    分区继承只适用于形状一致的老模块，新增/改形的头必须全新初始化。

    返回 (filtered_sd, stats)。FRESH key 不写入 filtered_sd，
    load_state_dict(strict=False) 会保留模型初始化值。
    model_sd=None 时保持旧行为（仅键级过滤，向后兼容）。
    """
    assign = plan["assignments"]
    filtered: "OrderedDict[str, object]" = OrderedDict()
    stats = {
        "keep_found": 0, "keep_missing": 0, "keep_shape_bad": 0,
        "fresh_dropped": 0, "unexpected_in_ckpt": 0,
        "shape_bad_keys": [], "missing_keys": [],
    }

    def _demote_to_fresh(k, old_part):
        """KEEP → FRESH（形状不匹配），同步 plan 计数与分区归属。"""
        assign[k] = ("FRESH", "ShapeMismatch")
        by = plan.setdefault("by_partition", {})
        if old_part in by and by[old_part].get("KEEP", 0) > 0:
            by[old_part]["KEEP"] -= 1
        by.setdefault("ShapeMismatch", {"KEEP": 0, "FRESH": 0})["FRESH"] += 1
        plan["n_keep"] = max(0, plan.get("n_keep", 0) - 1)
        plan["n_fresh"] = plan.get("n_fresh", 0) + 1

    for k, v in ckpt_sd.items():
        info = assign.get(k)
        if info is None:
            stats["unexpected_in_ckpt"] += 1
            continue
        action, part = info
        if action == "FRESH":
            stats["fresh_dropped"] += 1
            continue
        # KEEP：形状校验。形状已变 → 降级 FRESH，绝不把形状不符的旧权重塞进模型。
        if (model_sd is not None and k in model_sd
                and tuple(v.shape) != tuple(model_sd[k].shape)):
            stats["keep_shape_bad"] += 1
            if len(stats["shape_bad_keys"]) < 12:
                stats["shape_bad_keys"].append(k)
            _demote_to_fresh(k, part)
            continue
        filtered[k] = v
        stats["keep_found"] += 1
    for k, (action, _p) in assign.items():
        if action == "KEEP" and k not in ckpt_sd:
            stats["keep_missing"] += 1
            if len(stats["missing_keys"]) < 12:
                stats["missing_keys"].append(k)
    return filtered, stats


def format_report(plan: Dict[str, object], stats: Dict[str, object]) -> str:
    lines = [
        "[partition-init] policy=%s" % plan["policy"],
        "[partition-init] %d tensors: KEEP=%d  FRESH=%d" % (
            plan["n_total"], plan["n_keep"], plan["n_fresh"]),
    ]
    for part in sorted(plan["by_partition"]):
        c = plan["by_partition"][part]
        lines.append("  %-42s KEEP=%-5d FRESH=%d" % (part, c["KEEP"], c["FRESH"]))
    lines += [
        "[partition-init] load: keep_found=%d keep_missing=%d shape_bad=%d "
        "fresh_dropped=%d unexpected=%d" % (
            stats["keep_found"], stats["keep_missing"], stats["keep_shape_bad"],
            stats["fresh_dropped"], stats["unexpected_in_ckpt"]),
    ]
    if stats["missing_keys"]:
        lines.append("[partition-init] KEEP 缺失样例: %s" % stats["missing_keys"])
    if stats.get("shape_bad_keys"):
        lines.append("[partition-init] KEEP 形状不匹配→降级 FRESH（架构更新预期）: %s"
                     % stats["shape_bad_keys"])
    lines.append("[partition-init] optimizer/EMA/train_state 已丢弃；新实验从 step 1 开始")
    return "\n".join(lines)


def audit_fresh_initialized(model, ckpt_sd, policy: str = "default") -> Dict[str, object]:
    """验证：FRESH key 的模型当前值确实不同于 ckpt（即未被旧权重覆盖）。

    应在 load_state_dict 之后调用；若某 FRESH key 与旧权重相同，说明分区失效。
    """
    sd = model.state_dict()
    plan = build_plan(sd.keys(), policy)
    same: List[str] = []
    checked = 0
    for k, (action, _p) in plan["assignments"].items():
        if action != "FRESH" or k not in ckpt_sd or k not in sd:
            continue
        a, b = sd[k], ckpt_sd[k]
        if tuple(a.shape) != tuple(b.shape):
            continue
        checked += 1
        try:
            if bool((a.float() == b.float()).all()):
                same.append(k)
        except Exception:
            pass
    return {
        "checked": checked,
        "identical_to_old": same,
        "ok": len(same) == 0,
    }


__all__ = [
    "POLICIES", "KEEP_PARTITIONS", "classify_key", "build_plan",
    "filter_state_dict", "format_report", "audit_fresh_initialized",
]
