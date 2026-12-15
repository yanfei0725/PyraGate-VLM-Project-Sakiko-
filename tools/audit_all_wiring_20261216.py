#!/usr/bin/env python3
"""全架构接线审计（2026-12-16）：逐模块判定训练/推理/ckpt/默认开关。

覆盖用户失效链全部环节 + 生产路径所有已知模块。静态取证，输出
outputs/audit_all_wiring_20261216.json，报告见 docs/ALL_WIRING_AUDIT_20261216.md。
标注为「静态证据 + 待验证」，不宣称根因。
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "audit_all_wiring_20261216.json"


def read(rel: str) -> str:
    f = ROOT / rel
    return f.read_text(encoding="utf-8", errors="replace") if f.is_file() else ""


def imports_of(src: str) -> set[str]:
    out = set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            out.add("." * (n.level or 0) + (n.module or ""))
    return out


# 待查模块：(名字, 源码文件, 在 model.py forward 中的关键字, 训练入口 import 关键字)
MODULES = [
    ("PatchEmbed/STMR", "nextgen/p5/stmr_patch.py", "stmr_on", "PYRAGATE_NG_STMR_PATCH"),
    ("S3R 共享残差", "nextgen/p5/s3r.py", "self.s3r(", "s3r_on"),
    ("FLC 五算子", "nextgen/p5/flc/flc_block.py", "self.flc_blocks[", "flc_on"),
    ("DualStrandBlock/SXPL", "nextgen/p5/block.py", "self.blocks[", "DualStrandBlock"),
    ("AMFR 频率重建", "nextgen/p6/amfr/amfr.py", "self.amfr(", "amfr_on"),
    ("RouteREPA 软路由", "nextgen/p5/model.py", "self.routerep_on", "PYRAGATE_NG_ROUTEREP"),
    ("iSARA/CREPA/GPA", "nextgen/training/isara_native.py", "isara_tap", "NextGenISARA"),
    ("MUPA-NSH 主损失", "nextgen/training/mupa_nsh.py", "N/A(loss)", "MUPANSH"),
    ("XPredAux", "nextgen/training/xpred_aux.py", "N/A(loss)", "XPredAux"),
    ("GradStructAux", "nextgen/training/gradstruct_aux.py", "N/A(loss)", "GradStructAux"),
    ("BandAutocorrAux", "nextgen/training/bandac_aux.py", "N/A(loss)", "BandAutocorrAux"),
    ("PatchVarLoss", "nextgen/training/patch_var.py", "N/A(loss)", "PatchVarLoss"),
    ("LayoutLoss", "nextgen/training/layout_loss.py", "N/A(loss)", "LayoutLoss"),
    ("P1 SIC", "nextgen/p1/sic.py", "SIC(", "SIC"),
    ("P2 PWIS/WorldState", "nextgen/p2/pwis.py", "PWIS(", "PWIS"),
    ("P3 GSP", "nextgen/p3/gsp.py", "GSP(", "GSP"),
    ("P4 AGO", "nextgen/p4/ago.py", "AGO(", "AGO"),
    ("MGS 几何约束", "mgs/__init__.py", "compile_world", "mgs"),
    ("MGS→Sakiko 桥", "mgs/bridge_sakiko.py", "bridge_sakiko", "mgs.bridge_sakiko"),
]

# 生产入口
TRAIN = read("nextgen/train_production.py")
MODEL = read("nextgen/p5/model.py")
SAMPLE = read("tools/sample_video.py")
sys_src = read("nextgen/runtime/system.py")


def find_in(src: str, *keys: str) -> bool:
    return any(k in src for k in keys)


def main():
    rows = []
    for name, src_rel, fwd_key, train_key in MODULES:
        src = read(src_rel)
        in_train = find_in(TRAIN, train_key) if train_key else False
        in_model_fwd = find_in(MODEL, fwd_key) if fwd_key not in ("N/A(loss)",) else False
        # sample 判定只认真实命令行/import 引用；"GSP(" 等模糊关键字会误命中。
        _sample_keys = [k for k in (fwd_key, train_key)
                        if k and k not in ("N/A(loss)",) and
                        (k.startswith("--") or "bridge" in k or "mgs" in k.lower())]
        in_sample = any(k in SAMPLE for k in _sample_keys)
        in_sys = find_in(sys_src, train_key)
        # 默认开关
        m = re.search(r"PYRAGATE_NG_[A-Z_]+\",\s*\"([01])\"", src)
        default = m.group(1) if m else "n/a"
        # 有效接入口径：训练入口直接用 OR 主干 forward 调用（后者随训练反传）。
        # 辅助损失 N/A(loss) 用 in_train_production 即可。
        effective = in_train or (in_model_fwd and fwd_key != "N/A(loss)")
        rows.append({
            "module": name,
            "source_exists": bool(src),
            "in_train_production": in_train,
            "in_model_forward": in_model_fwd,
            "effective_in_training": effective,
            "in_sample_video": in_sample,
            "in_runtime_system_only": in_sys and not in_train,
            "env_default": default,
        })
    verdict = {
        "audit": "all architecture wiring (2026-12-16)",
        "legend": "in_train_production = imported/used by train_production.py; "
                  "in_model_forward = called in p5/model.py forward path; "
                  "in_sample_video = referenced by inference script",
        "rows": rows,
        "not_in_production": [r["module"] for r in rows
                              if not r["effective_in_training"] and not r["in_sample_video"]],
    }
    # MGS 桥经 --start-latent 文件接入推理，不是代码 import；单独标注
    for r in rows:
        if r["module"].startswith("MGS"):
            r["note"] = "inference-only via --start-latent file, not code import"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'module':26} {'train':>6} {'fwd':>6} {'eff':>6} {'default':>8}")
    for r in rows:
        print(f"{r['module']:26} {str(r['in_train_production']):>6} "
              f"{str(r['in_model_forward']):>6} {str(r['effective_in_training']):>6} "
              f"{r['env_default']:>8}")
    print("\nNOT IN PRODUCTION:", ", ".join(verdict["not_in_production"]))
    print(f"saved -> {OUT}")


if __name__ == "__main__":
    main()
