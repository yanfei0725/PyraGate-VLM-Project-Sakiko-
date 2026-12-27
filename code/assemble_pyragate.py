# -*- coding: utf-8 -*-
"""PyraGate-Sakiko V1.0 Preview mini —— 对外型号定义与装配校验入口.

用途：
  1) 定义唯一对外型号身份，避免被下游误当作原版 Wan2.2 / M85 骨架；
  2) 在加载前硬校验骨架配置，防止误识别/误加载其它 DiT 骨架；
  3) 明确区分「ComfyUI 骨架检测探针维度 14336」与「自研 BDLR-SXPL FFN 宽度 12800」；
  4) 装配裁剪 backbone + 自研替换模块（ASP-X² / BDLR-SXPL FFN / DTCWT6Guide / rational / LiveLight）。

说明：DiT 外壳骨架（cross-attn / embedding / norm / head / modulation / patchify /
RoPE / L22-24 self-attn）与 Wan2.2-T2V-5B 协议兼容，因此 ComfyUI 的
model_detection 会将其识别为 WAN22_T2V 并读出探针 ffn_dim=14336。这是骨架
协议识别，不是本模型的真实身份或 FFN 宽度。本文件是唯一权威型号声明。
"""
from __future__ import annotations
import os, re, json
from pathlib import Path

# ---- 唯一对外型号身份 ----
MODEL_ID = "PyraGate-Sakiko-V1.0-Preview-mini"
MODEL_NAME = "PyraGate-Sakiko V1.0 Preview mini"
LICENSE = "LicenseRef-MITNC-1.1"
TOTAL_PARAMS = 4_558_147_469

# ---- 骨架协议（与 Wan2.2-T2V-5B DiT 外壳兼容） ----
SKELETON = {
    "num_layers": 30,
    "dim": 3072,
    "num_heads": 24,
    "in_dim": 48,
    # 仅用于 ComfyUI 检测的占位探针 blocks.0.ffn.0.weight.shape[0]；
    # 该权重不参与前向，绝不代表自研 FFN 宽度。
    "skeleton_probe_ffn_dim": 14336,
}

# ---- 自研模块真实规格 ----
PYRAGATE_SPEC = {
    "ffn_type": "BDLR-SXPL",
    "ffn_width": 12800,          # 自研 BDLR SXPL FFN 核心宽度（m=width=12800）
    "ffn_layers": 30,
    "asp_x2_layers": 27,         # PLAN = 0..21, 25..29
    "retained_backbone_attn": [22, 23, 24],
    "dtcwt6_guide_layers": [13, 14, 15],
    "livelight_params": 999809,
}

BACKBONE_FILE = f"{MODEL_ID}.safetensors"
ASP_PLAN = list(range(0, 22)) + list(range(25, 30))


def identity() -> dict:
    """供下游 / ComfyUI 自定义节点读取的权威型号信息。"""
    return {
        "model_id": MODEL_ID,
        "model_name": MODEL_NAME,
        "license": LICENSE,
        "total_params": TOTAL_PARAMS,
        "skeleton": dict(SKELETON),
        "pyragate": dict(PYRAGATE_SPEC),
        "note": (
            "ComfyUI model_detection reports WAN22_T2V with ffn_dim=14336 from the "
            "probe key blocks.0.ffn.0.weight; that is a skeleton detection constant "
            "only. The real PyraGate FFN is BDLR-SXPL with width=12800."
        ),
    }


def verify(weights_dir: str | Path, strict: bool = True) -> dict:
    """只读 safetensors 头部，硬校验骨架与型号 metadata。不加载张量数据。

    返回 identity()；strict=True 时任何不匹配直接抛错，避免误识别后继续运行。
    """
    from safetensors import safe_open
    wdir = Path(weights_dir)
    backbone = wdir / BACKBONE_FILE
    if not backbone.exists():
        raise FileNotFoundError(f"missing backbone: {backbone}")

    with safe_open(str(backbone), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = set(f.keys())
        probe_shape = f.get_slice("blocks.0.ffn.0.weight").get_shape()
        # 用保留的教师 self-attn (L22) 推断 dim；用 patch_embedding 推断 in_dim
        q_shape = f.get_slice("blocks.22.self_attn.q.weight").get_shape()
        block_ids = sorted({int(m.group(1)) for k in keys
                            if (m := re.match(r"blocks\.(\d+)\.", k))})

    dim = q_shape[0]
    probe_ffn_dim = probe_shape[0]
    checks = {
        "num_layers": (len(block_ids) == SKELETON["num_layers"], len(block_ids)),
        "dim": (dim == SKELETON["dim"], dim),
        "skeleton_probe_ffn_dim": (probe_ffn_dim == SKELETON["skeleton_probe_ffn_dim"], probe_ffn_dim),
        "model_id": (meta.get("model_id") == MODEL_ID, meta.get("model_id")),
        "pyragate_ffn_width": (meta.get("pyragate_ffn_width") == str(PYRAGATE_SPEC["ffn_width"]),
                               meta.get("pyragate_ffn_width")),
        "total_params": (meta.get("total_params") == str(TOTAL_PARAMS), meta.get("total_params")),
        "license": (meta.get("license") == LICENSE, meta.get("license")),
    }
    bad = {k: v[1] for k, v in checks.items() if not v[0]}
    if strict and bad:
        raise ValueError(f"skeleton/model identity mismatch: {bad}; expected {SKELETON} / {MODEL_ID}")
    # 装配完整性：自研模块齐全
    need = ["asp_x2", "ffn_bdlr", "dtcwt6_guide.pt", "rational.pt", "livelight_analytic.pt"]
    missing = [n for n in need if not (wdir / n).exists()]
    if strict and missing:
        raise FileNotFoundError(f"missing self-developed modules: {missing}")

    ident = identity()
    ident["verified"] = True
    ident["checks"] = {k: v[1] for k, v in checks.items()}
    ident["weights_dir"] = str(wdir)
    return ident


def stamp_comfy_model(mp, ident: dict | None = None):
    """把权威型号身份写入 ComfyUI ModelPatcher，供前端/节点显示，防误认。

    不改动任何权重或前向计算，仅附加元数据标记。
    """
    ident = ident or identity()
    opts = getattr(mp, "model_options", None)
    if opts is None:
        return mp
    opts["pyragate_model_id"] = ident["model_id"]
    opts["pyragate_model_name"] = ident["model_name"]
    opts["pyragate_total_params"] = ident["total_params"]
    opts["pyragate_ffn_type"] = ident["pyragate"]["ffn_type"]
    opts["pyragate_ffn_width"] = ident["pyragate"]["ffn_width"]
    opts["skeleton_probe_ffn_dim"] = ident["skeleton"]["skeleton_probe_ffn_dim"]
    return mp


def assemble(weights_dir: str | Path, device: str = "cuda", dtype=None):
    """完整装配：裁剪 backbone + 自研替换模块，返回带型号标记的 ComfyUI ModelPatcher。

    依赖运行环境的 comfy / torch / 自研模块源码（见 code/ 目录与本包 README）。
    """
    import torch
    import comfy.sd
    import comfy.utils
    from _infer_merge_sxpl_attn import SXPLCoreAdapter, _make_core, attach_grid_hook, GUIDE_LAYERS, make_guide
    from _infer_accel import apply_all
    from asp_x2 import ASPX2Attention

    wdir = Path(weights_dir)
    ident = verify(wdir, strict=True)
    backbone = wdir / BACKBONE_FILE
    sd, meta = comfy.utils.load_torch_file(str(backbone), return_metadata=True)
    mp = comfy.sd.load_diffusion_model_state_dict(sd, model_options={}, metadata=meta, disable_dynamic=True)
    mods = dict(mp.model.named_modules())
    pref = "diffusion_model."

    # 27L ASP-X² 替换 self-attn
    for li in ASP_PLAN:
        st_sd = torch.load(wdir / "asp_x2" / f"asp_x2_L{li:02d}_fa1_dag_all.pt",
                           map_location="cpu", weights_only=True)
        rr = st_sd["qkv.Vs"].shape[1] / SKELETON["dim"]
        att = ASPX2Attention(dim=SKELETON["dim"], num_heads=SKELETON["num_heads"],
                             eps=1e-6, impl="sdpa", r_ratio=rr,
                             dynamic_slots=False, qkv_share="joint").to(device, dtype)
        att.load_state_dict(st_sd, strict=True)
        att.eval()
        for p in att.parameters():
            p.requires_grad_(False)
        mods[f"{pref}blocks.{li}"].self_attn = att

    # DTCWT6Guide
    gsd = torch.load(wdir / "dtcwt6_guide.pt", map_location=device, weights_only=False)
    guides = {}
    for li in GUIDE_LAYERS:
        g = make_guide()
        g.load_state_dict(gsd[str(li)], strict=True)
        g.float()
        for p in g.parameters():
            p.requires_grad_(False)
        guides[li] = g

    # 30L BDLR-SXPL FFN + DTCWT6Guide 旁路
    rat = torch.load(wdir / "rational.pt", map_location=device, weights_only=False)
    import sxplcore_rational as SR
    SR.install_rational(rat)
    for l in range(SKELETON["num_layers"]):
        core_sd = torch.load(wdir / "ffn_bdlr" / f"L{l:02d}.pt", map_location="cpu", weights_only=False)
        ad = SXPLCoreAdapter(_make_core(core_sd), guide=guides.get(l)).to(device, dtype)
        for p in ad.parameters():
            p.requires_grad_(False)
        mods[f"{pref}blocks.{l}"].ffn = ad
        attach_grid_hook(mods[f"{pref}blocks.{l}"], ad)

    apply_all(mp.model)
    stamp_comfy_model(mp, ident)
    return mp, ident


if __name__ == "__main__":
    import argparse, sys
    here = Path(__file__).resolve().parent.parent / "weights"
    ap = argparse.ArgumentParser(description="Verify PyraGate-Sakiko V1.0 Preview mini weights")
    ap.add_argument("--weights", default=str(here))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    ident = verify(a.weights, strict=True)
    if a.json:
        print(json.dumps(ident, indent=2, ensure_ascii=False))
    else:
        print(f"MODEL: {ident['model_name']} ({ident['model_id']})")
        print(f"TOTAL PARAMS: {ident['total_params']:,}")
        print(f"SKELETON: {ident['skeleton']}")
        print(f"PYRAGATE:  {ident['pyragate']}")
        print("VERIFIED OK — ComfyUI WAN22_T2V / ffn_dim=14336 is skeleton probe only; real BDLR-SXPL width=12800")
