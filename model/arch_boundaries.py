# -*- coding: utf-8 -*-
"""架构候选的统一边界注册表与只读审计入口。

为什么需要这个文件（2026-12-02）：
    本轮新增了 ASP / N3D / S-R 条件配置 / 共享投影 / SDS↔HWM 直连 / SPB /
    NASR / partial 侧车 / ASTree 采样接线，加上原有的 HWM/EBM 辅助损失，
    这些开关散落在 `sakiko.py`、`sample_video.py`、`unified_wiring.py` 三处。
    "默认关闭"如果只靠注释承诺，下一次改动很容易静默破坏。这里把它们
    收成一份可机读的契约，并提供 `audit()` 做静态/CPU 核验。

这条链**只读**：不 import torch、不改模型、不跑 GPU、不接触 ckpt。
所以它可以在任何时刻安全执行，用于在训练/采样前确认边界仍在。

输出分三档：
    PASS      契约成立
    DRIFT     契约被改动，需要人工确认（默认不作为硬失败）
    BREAK     契约破坏（默认关闭被打开、严格 Null 泄漏、partial 泄场景）
    WARN      契约成立但存在已知缺口（例如 NASR 外部步号无生产者）
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

__all__ = [
    "SWITCHES", "GUARDS", "SwitchSpec", "audit", "audit_frozen_files",
    "audit_switch_defaults", "audit_nasr_step", "audit_null_contract",
    "audit_partial_contract", "audit_wiring",
]

ROOT = Path(__file__).resolve().parents[1]


class SwitchSpec:
    """一条开关契约。"""

    __slots__ = ("name", "expected", "where", "consumer", "note")

    def __init__(self, name: str, expected: Any, where: str,
                 consumer: str, note: str = "") -> None:
        self.name = name
        self.expected = expected
        self.where = where
        self.consumer = consumer
        self.note = note

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "expected": self.expected,
                "where": self.where, "consumer": self.consumer,
                "note": self.note}


# ---------------- 唯一真源：所有新开关的期望默认值 ----------------
SWITCHES: List[SwitchSpec] = [
    SwitchSpec("sr_cond_mode", "legacy", "model/sakiko.py:UViT3DConfig",
               "sakiko.py:4273", "split 才启用 S/R 分离条件"),
    SwitchSpec("sr_shared_proj_enabled", False, "model/sakiko.py:UViT3DConfig",
               "sakiko.py:4278", "共享 trunk + 双出口，出口零初始化"),
    SwitchSpec("sds_hwm_direct", False, "model/sakiko.py:UViT3DConfig",
               "sakiko.py:4285", "世界状态绕过 ASTSceneInject 池化直连"),
    SwitchSpec("nasr_enabled", False, "model/sakiko.py:UViT3DConfig",
               "sakiko.py:4254", "路由 out_gate 零初始化"),
    SwitchSpec("spb_enabled", False, "model/sakiko.py:UViT3DConfig",
               "sakiko.py:4297", "无 spb_targets 时只有对齐损失，不能宣称受训"),
    SwitchSpec("plan_cond_enabled", False, "model/sakiko.py:UViT3DConfig",
               "sakiko.py:4309", "SemanticWorldPlan 节点/边投影，零门控"),
]

# 训练侧开关：由源码 AST 提取（store_true 默认 False）
TRAINING_SWITCHES = {
    "--dual-prior": False,
}

# 非布尔但同样是硬约束的量
GUARDS: Dict[str, Any] = {
    "nasr_cap_s_lt_1": True,
    "nasr_cap_r_lt_1": True,
    "strict_null_init_sigma": 1.0,
    "dual_prior_uncond_cond_zero": True,
}

# 采样侧开关：由 CLI 默认值静态提取，不 import sample_video（避免 torch）
SAMPLING_SWITCHES = {
    "--astree": False,               # 显式 opt-in，且只是静态意图调度
    "--asp-plan": False,             # ASP 编译 prompt -> SemanticWorldPlan 注入
    "--generation-mode": "legacy",   # unconditional / partial 才走严格路径
}


def _read(rel: str, root: Path) -> str:
    p = root / rel
    if not p.is_file():
        raise FileNotFoundError(rel)
    return p.read_text(encoding="utf-8")


def _result(status: str, **kw: Any) -> Dict[str, Any]:
    out = {"status": status}
    out.update(kw)
    return out


# ---------------- 1. 冻结文件哈希 ----------------
def audit_frozen_files(root: Path = ROOT) -> Dict[str, Any]:
    lock_path = root / "artifacts" / "BASELINE_SDS_FROZEN.json"
    if not lock_path.is_file():
        return _result("DRIFT", reason="冻结锁文件不存在",
                       files={}, detail="artifacts/BASELINE_SDS_FROZEN.json 缺失")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    want = lock.get("baseline_file_sha256", {})
    files: Dict[str, Dict[str, Any]] = {}
    for rel, digest in want.items():
        p = root / rel
        if not p.is_file():
            files[rel] = _result("DRIFT", reason="文件缺失", want=digest, got=None)
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        files[rel] = _result("PASS" if got == digest else "DRIFT",
                             want=digest, got=got,
                             reason="" if got == digest else "相对冻结快照已改动")
    n_drift = sum(1 for v in files.values() if v["status"] != "PASS")
    return _result("PASS" if n_drift == 0 else "DRIFT", files=files,
                   n_total=len(files), n_drift=n_drift,
                   detail=("全部与 v4 冻结哈希一致" if n_drift == 0 else
                           f"{n_drift}/{len(files)} 个冻结文件已漂移；"
                           "本轮 sakiko.py 为新开关接线，需用户确认后才可解除冻结"))


# ---------------- 2. 开关默认值 ----------------
def _config_defaults(root: Path) -> Dict[str, Any]:
    """用 AST 取 UViT3DConfig 的字面量默认值，不 import torch。"""
    tree = ast.parse(_read("model/sakiko.py", root))
    out: Dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "UViT3DConfig":
            continue
        for stmt in node.body:
            if (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
                    and stmt.value is not None):
                try:
                    out[stmt.target.id] = ast.literal_eval(stmt.value)
                except (ValueError, TypeError):
                    pass
    return out


def audit_switch_defaults(root: Path = ROOT) -> Dict[str, Any]:
    defaults = _config_defaults(root)
    rows: Dict[str, Dict[str, Any]] = {}
    for spec in SWITCHES:
        if spec.name not in defaults:
            rows[spec.name] = _result("DRIFT", reason="配置字段不存在",
                                      expected=spec.expected, got=None)
            continue
        got = defaults[spec.name]
        ok = got == spec.expected
        rows[spec.name] = _result("PASS" if ok else "BREAK",
                                  expected=spec.expected, got=got,
                                  where=spec.where, consumer=spec.consumer,
                                  reason="" if ok else "默认开启，违反 opt-in 契约")

    cli = _read("tools/sample_video.py", root)
    cli_rows: Dict[str, Dict[str, Any]] = {}
    for flag, expected in SAMPLING_SWITCHES.items():
        m = re.search(r'add_argument\(\s*["\']' + re.escape(flag) + r'["\']', cli)
        if m is None:
            cli_rows[flag] = _result("DRIFT", reason="CLI 参数缺失",
                                     expected=expected, got=None)
            continue
        window = cli[m.start():m.start() + 240]
        if re.search(r'action\s*=\s*["\']store_true["\']', window):
            got: Any = False
        else:
            d = re.search(r'default\s*=\s*([^,)]+)', window)
            if d is None:
                cli_rows[flag] = _result("DRIFT", reason="未显式声明默认值",
                                         expected=expected, got=None)
                continue
            raw = d.group(1).strip()
            try:
                got = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                got = raw
        ok = got == expected
        cli_rows[flag] = _result("PASS" if ok else "BREAK",
                                 expected=expected, got=got,
                                 reason="" if ok else "采样侧默认开启")

    train_src = _read("model/train_staged.py", root)
    for flag, expected in TRAINING_SWITCHES.items():
        m = re.search(r'add_argument\(\s*["\']' + re.escape(flag) + r'["\']', train_src)
        if m is None:
            cli_rows[flag] = _result("DRIFT", reason="训练 CLI 参数缺失",
                                     expected=expected, got=None)
            continue
        window = train_src[m.start():m.start() + 240]
        got = False if re.search(r'action\s*=\s*["\']store_true["\']', window) else "<expr>"
        ok = got == expected
        cli_rows[flag] = _result("PASS" if ok else "BREAK", expected=expected, got=got,
                                 reason="" if ok else "训练侧双先验默认开启")

    n_break = sum(1 for v in list(rows.values()) + list(cli_rows.values())
                  if v["status"] == "BREAK")
    return _result("BREAK" if n_break else "PASS", model=rows, sampling=cli_rows,
                   n_break=n_break,
                   detail=("所有新开关默认关闭" if n_break == 0 else
                           f"{n_break} 个开关默认打开，禁止作为基线行为"))


# ---------------- 3. NASR 步号生产者 ----------------
def audit_nasr_step(root: Path = ROOT) -> Dict[str, Any]:
    train = _read("model/train_staged.py", root)
    producer = re.search(r"(?:self|model)\._train_step\s*=", train)
    sakiko = _read("model/sakiko.py", root)
    consumer = "_train_step" in sakiko
    if producer:
        return _result("PASS", producer=producer.group(0), consumer=consumer,
                       detail="训练循环写入 _train_step，NASR warmup 使用真实步数")
    return _result("WARN", producer=None, consumer=consumer,
                   step_source="internal_counter_fallback",
                   detail=("train_staged.py 无 _train_step 生产者（该文件在冻结清单）。"
                           "NASR 已改为显式 fallback 内部计数并在诊断里标记 step_source；"
                           "若要使用真实 warmup，需在训练侧写入步号并经用户解除冻结后接线。"))


# ---------------- 4. 严格 Null 采样契约 ----------------
_NULL_MARKERS = {
    "null_flag": "strict_null = args.generation_mode == \"unconditional\"",
    "drop_vlm": "_vlm_hidden = None if strict_null or pooled_only",
    "drop_scene": "compiled_scene=None if strict_null or pooled_only",
    "drop_ref": "ref_latent=None if strict_null or pooled_only",
    "zero_budget": "crossmodal_budget=0.0 if strict_null or pooled_only",
    "suppress_semantic_heads": '"msp", "gspx", "syntax_compiler"',
    "reject_init_latent": "args.init_sigma != 1.0",
}


def audit_null_contract(root: Path = ROOT) -> Dict[str, Any]:
    src = _read("tools/sample_video.py", root)
    found = {k: (v in src) for k, v in _NULL_MARKERS.items()}
    missing = [k for k, ok in found.items() if not ok]
    # 初始 latent 必须是标准正态：validate_candidate_args 里必须同时拒绝
    # --init-latent 并要求 init_sigma==1，且 main() 真的调用了这个校验函数。
    start = src.find("def validate_candidate_args")
    init_block = ""
    if start >= 0:
        tail = src[start + 1:]
        nxt = tail.find("\ndef ")
        init_block = tail[:nxt] if nxt >= 0 else tail
    init_ok = (
        'mode == "unconditional"' in init_block
        and "args.init_latent" in init_block
        and "args.init_sigma != 1.0" in init_block
        and "validate_candidate_args(args)" in src
    )
    found["reject_init_latent_in_null"] = init_ok
    if not init_ok:
        missing.append("reject_init_latent_in_null")
    return _result("BREAK" if missing else "PASS", markers=found, missing=missing,
                   detail=("严格 Null 路径各条件均清空" if not missing else
                           f"严格 Null 契约缺项: {missing}"))


# ---------------- 5. partial 侧车契约 ----------------
def audit_partial_contract(root: Path = ROOT) -> Dict[str, Any]:
    src = _read("model/partial_sidecar.py", root)
    checks = {
        "pointer_only": "compiled_scene_path" in src and "pooled_text_path" in src,
        "reject_scene_fields": "assert_no_scene_leak" in src and "raise" in src,
        "pooled_only": "pooled_text_path is required" in src,
    }
    missing = [k for k, ok in checks.items() if not ok]
    # 运行期断言：partial 条件遇到场景字段必须报错
    runtime: Optional[str] = None
    try:
        import sys
        sys.path.insert(0, str(root / "model"))
        from partial_sidecar import assert_no_scene_leak  # type: ignore
        try:
            assert_no_scene_leak({"compiled_scene": object()})
        except ValueError:
            runtime = "PASS"
        else:
            runtime = "BREAK"
            missing.append("runtime_reject_scene")
    except Exception as exc:                      # pragma: no cover - 环境缺依赖
        runtime = f"SKIP:{type(exc).__name__}"
    return _result("BREAK" if missing else ("PASS" if runtime == "PASS" else runtime),
                   static=checks, runtime=runtime, missing=missing,
                   detail=("partial 只存指针且拒绝场景字段" if not missing else
                           f"partial 契约缺项: {missing}；主训练链仍未消费侧车"))


# ---------------- 6. 模块消费者（孤儿扫描） ----------------
# 名字别名：生产入口可能通过下游包装模块间接消费（如 plan_cond 消费 SemanticWorldPlan）。
_CONSUMER_ALIASES = {
    "semantic_world_plan": ("semantic_world_plan", "semantic_plan"),
}

_CONSUMERS = {
    "semantic_world_plan": "已接 SDS opt-in（plan_cond_enabled）",
    "dual_prior_tasks": "已接 train_staged opt-in（--dual-prior）",
    "asp_compiler": "已接 sample_video opt-in（--asp-plan，从真 prompt 编译）",
    "n3d_view": "已由 plan_cond_proj 从同一 WorldStateEncoding 派生消费",
    "spb": "已接 SDS opt-in（spb_enabled）",
    "nasr": "已接 SDS opt-in（nasr_enabled）",
    "sds_hwm_bridge": "已接 SDS opt-in（sds_hwm_direct）",
    "sr_shared_proj": "已接 SDS opt-in（sr_shared_proj_enabled）",
    "plan_cond_proj": "已接 SDS opt-in（plan_cond_enabled）",
    "partial_sidecar": "已接 train_staged opt-in（--partial-sidecar）",
    "astree_denoise_loop": "已接 sample_video opt-in（--astree）",
}


def audit_wiring(root: Path = ROOT) -> Dict[str, Any]:
    """只把活跃主链文件算作生产消费者；备份/旧分支/本审计器不算。"""
    # 只有这些是真正的热路径入口；model/ 下其他候选模块互相 import 不算生产接线。
    prod_files = {
        "model/sakiko.py", "model/train_staged.py", "model/train_backbone.py",
        "model_hspf/unified_wiring.py", "tools/sample_video.py",
    }
    backup_markers = ("model_a2/", "model_a2_v2/", "model_pau/",
                      "model_ftoe/", "model_v7_backup", "selftest_cleanup")
    rows: Dict[str, Dict[str, Any]] = {}
    for name in _CONSUMERS:
        prod: List[str] = []
        cand: List[str] = []
        for p in root.rglob("*.py"):
            rel = p.relative_to(root).as_posix()
            if (rel.startswith("tests/") or rel == f"model/{name}.py"
                    or rel == "model/arch_boundaries.py"
                    or any(b in rel for b in backup_markers)):
                continue
            is_entry = rel in prod_files or rel.startswith("tools/launch_")
            if not (rel.startswith(("model/", "model_hspf/", "tools/")) or is_entry):
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            names = _CONSUMER_ALIASES.get(name, (name,))
            if any(re.search(r"\b" + re.escape(n) + r"\b", text) for n in names):
                (prod if is_entry else cand).append(rel)
        rows[name] = _result("PASS" if prod else "WARN",
                             production=sorted(prod)[:8],
                             candidates=sorted(cand)[:8],
                             note=_CONSUMERS[name])
    n_unwired = sum(1 for v in rows.values() if v["status"] != "PASS")
    return _result("WARN" if n_unwired else "PASS", modules=rows,
                   n_unwired=n_unwired,
                   detail=(f"{n_unwired} 个模块无生产消费者（候选/仅测试）；"
                           "不得宣称已进入训练主链"))


# ---------------- 汇总 ----------------
def audit(root: Path = ROOT) -> Dict[str, Any]:
    sections = {
        "switch_defaults": audit_switch_defaults(root),
        "frozen_files": audit_frozen_files(root),
        "nasr_step": audit_nasr_step(root),
        "null_contract": audit_null_contract(root),
        "partial_contract": audit_partial_contract(root),
        "wiring": audit_wiring(root),
    }
    hard = [k for k, v in sections.items() if v["status"] == "BREAK"]
    return {"status": "BREAK" if hard else "PASS", "hard_failures": hard,
            "sections": sections,
            "summary": ("边界契约成立（含已知 WARN/DRIFT，需人工确认）"
                        if not hard else f"边界被破坏: {hard}")}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
