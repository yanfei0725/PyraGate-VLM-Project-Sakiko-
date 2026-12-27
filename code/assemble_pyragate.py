# -*- coding: utf-8 -*-
"""PyraGate-Sakiko V1.0 Preview mini —— 对外型号定义、装配校验与独立装配入口.

用途：
  1) 定义唯一对外型号身份，避免被下游误当作原版 Wan2.2 / M85 骨架；
  2) 在加载前硬校验骨架配置与权重清单，防止误识别/误加载其它 DiT 骨架；
  3) 明确区分「ComfyUI 骨架检测探针维度 14336」与「自研 BDLR-SXPL FFN 宽度 12800」；
  4) 装配裁剪 backbone + 自研替换模块（ASP-X² / BDLR-SXPL FFN / DTCWT6Guide / rational / LiveLight）。

说明：DiT 外壳骨架（cross-attn / embedding / norm / head / modulation / patchify /
RoPE / L22-24 self-attn）与 Wan2.2-T2V-5B 协议兼容，因此 ComfyUI 的
model_detection 会将其识别为 WAN22_T2V 并读出探针 ffn_dim=14336。这是骨架
协议识别，不是本模型的真实身份或 FFN 宽度。本文件是唯一权威型号声明。

独立装配（不依赖内部研究脚本/教师权重/私有缓存）：
    python assemble_pyragate.py --weights ../weights --json     # 仅校验
    from assemble_pyragate import assemble
    mp, ident = assemble("../weights", device="cuda")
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
    "livelight_layers": [0, 1, 2, 3, 4, 5],
}

BACKBONE_FILE = f"{MODEL_ID}.safetensors"
ASP_PLAN = list(range(0, 22)) + list(range(25, 30))
# 分层自适应 r 清单（与 ASP_X2_FINAL_30LAYER_PLAN.md 一致）
ASP_R_RATIO = {}
for _li in (0, 1, 2, 3, 4, 5, 6, 7, 8, 20, 27):
    ASP_R_RATIO[_li] = 0.30
for _li in (9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 25, 26, 28, 29):
    ASP_R_RATIO[_li] = 0.45
for _li in (19, 21):
    ASP_R_RATIO[_li] = 0.60

# ---- 自研模块装配所需常量（原先散落在内部研究脚本里，现内联到公开装配入口） ----
D, NH, G = SKELETON["dim"], SKELETON["num_heads"], 8
GUIDE_LAYERS = tuple(PYRAGATE_SPEC["dtcwt6_guide_layers"])
C_CH = 64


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


def _expected_module_files(wdir: Path):
    """返回自研模块权重清单 [(相对路径, 期望形状校验函数或 None)]。"""
    items = []
    for li in ASP_PLAN:
        items.append((f"asp_x2/asp_x2_L{li:02d}_fa1_dag_all.pt", li))
    for li in range(SKELETON["num_layers"]):
        items.append((f"ffn_bdlr/L{li:02d}.pt", None))
    for n in ("dtcwt6_guide.pt", "rational.pt", "livelight_analytic.pt"):
        items.append((n, None))
    return items


def verify(weights_dir: str | Path, strict: bool = True) -> dict:
    """硬校验骨架、型号 metadata 与自研模块权重清单。不加载进 GPU。

    检查项：30 层块 ID 精确为 0..29 / dim=3072 / 24 heads（QKVO 方阵形状）/
    in_dim=48（patch_embedding）/ probe ffn=14336 / 型号 metadata /
    27 个 ASP-X² 权重逐个存在且 r 比例与清单一致 / 30 个 FFN 权重逐个存在 /
    DTCWT6 / rational / LiveLight 可加载。

    strict=True 时任何不匹配直接抛错；strict=False 时返回 ident 但
    `verified=False` 并在 `bad` / `missing` 中列出问题（不会假装通过）。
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
        # 用保留的教师 self-attn (L22) 推断 dim / 头数形状；用 patch_embedding 推断 in_dim
        q_shape = tuple(f.get_slice("blocks.22.self_attn.q.weight").get_shape())
        k_shape = tuple(f.get_slice("blocks.22.self_attn.k.weight").get_shape())
        v_shape = tuple(f.get_slice("blocks.22.self_attn.v.weight").get_shape())
        o_shape = tuple(f.get_slice("blocks.22.self_attn.o.weight").get_shape())
        pe_shape = tuple(f.get_slice("patch_embedding.weight").get_shape())
        block_ids = sorted({int(m.group(1)) for k in keys
                            if (m := re.match(r"blocks\.(\d+)\.", k))})

    dim = q_shape[0]
    probe_ffn_dim = probe_shape[0]
    attn_shapes_ok = (len(q_shape) == 2 and len(k_shape) == 2 and len(v_shape) == 2
                      and len(o_shape) == 2
                      and q_shape == (dim, dim) and k_shape == (dim, dim)
                      and v_shape == (dim, dim) and o_shape == (dim, dim))
    in_dim_ok = (len(pe_shape) == 5 and pe_shape[0] == dim
                 and pe_shape[1] == SKELETON["in_dim"])
    checks = {
        "block_ids_exact_0_29": (block_ids == list(range(SKELETON["num_layers"])), block_ids[:3]),
        "num_layers": (len(block_ids) == SKELETON["num_layers"], len(block_ids)),
        "dim": (dim == SKELETON["dim"], dim),
        "attn_qkvo_shapes": (attn_shapes_ok, q_shape),
        "in_dim": (in_dim_ok, list(pe_shape)),
        "skeleton_probe_ffn_dim": (probe_ffn_dim == SKELETON["skeleton_probe_ffn_dim"], probe_ffn_dim),
        "model_id": (meta.get("model_id") == MODEL_ID, meta.get("model_id")),
        "model_name": (meta.get("model_name") == MODEL_NAME, meta.get("model_name")),
        "pyragate_ffn_width": (meta.get("pyragate_ffn_width") == str(PYRAGATE_SPEC["ffn_width"]),
                               meta.get("pyragate_ffn_width")),
        "total_params": (meta.get("total_params") == str(TOTAL_PARAMS), meta.get("total_params")),
        "license": (meta.get("license") == LICENSE, meta.get("license")),
    }
    bad = {k: v[1] for k, v in checks.items() if not v[0]}

    # 自研模块权重清单：存在 + 可加载 + 形状/比例符合
    import torch
    missing, bad_modules = [], {}
    for rel, li in _expected_module_files(wdir):
        fp = wdir / rel
        if not fp.exists():
            missing.append(rel)
            continue
        try:
            sd = torch.load(str(fp), map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001
            bad_modules[rel] = f"load failed: {type(e).__name__}: {e}"
            continue
        if li is not None:
            # ASP-X²：r 比例须与分层清单一致
            try:
                r = int(sd["qkv.Vs"].shape[1])
                exp_r = int(round(SKELETON["dim"] * ASP_R_RATIO[li]))
                if r != exp_r:
                    bad_modules[rel] = f"r={r} != expected {exp_r} (r_ratio={ASP_R_RATIO[li]})"
            except Exception as e:  # noqa: BLE001
                bad_modules[rel] = f"missing qkv.Vs: {e}"

    if strict and (bad or missing or bad_modules):
        raise ValueError(f"model integrity check failed: bad={bad} missing={missing[:6]} "
                         f"bad_modules={dict(list(bad_modules.items())[:6])}")

    ident = identity()
    ident["verified"] = not bool(bad or missing or bad_modules)
    ident["checks"] = {k: v[1] for k, v in checks.items()}
    ident["bad"] = bad
    ident["missing"] = missing
    ident["bad_modules"] = bad_modules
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


# ---------------------------------------------------------------------------
# 公开装配辅助（原内部研究脚本 _infer_merge_sxpl_attn / sxpl_teacher_init 依赖已去除）
# ---------------------------------------------------------------------------
def _make_guide(device, dtype):
    from dtcwt6_guide import DTCWT6Guide
    return DTCWT6Guide(d=D, c_ch=C_CH, k=5).to(device, dtype)


def _define_adapter():
    import torch

    class _SXPLCoreAdapter(torch.nn.Module):
        def __init__(self, core, guide=None):
            super().__init__()
            object.__setattr__(self, "_core", core)
            self.grid = (9, 15, 22)
            self.guide = guide

        def set_grid(self, f, h, w):
            self.grid = (int(f), int(h), int(w))

        def forward(self, x, *args, **kwargs):
            # FFN 槽返回残差 delta, 由块加残差 x + delta
            y = self._core(x, grid=self.grid) - x
            if self.guide is not None:
                self.guide.float()
                with torch.autocast(device_type="cuda", enabled=False):
                    delta, g = self.guide(y.float())
                y = y + (g.to(y.dtype) * delta.to(y.dtype))
            return y

    return _SXPLCoreAdapter


def attach_grid_hook(blk, adapter):
    def hook(mod, args, kwargs):
        to = kwargs.get("transformer_options", {}) or {}
        gs = to.get("grid_sizes", None)
        if gs is not None:
            try:
                adapter.set_grid(gs[0], gs[1], gs[2])
            except Exception:
                pass
        return None
    return blk.register_forward_pre_hook(hook, with_kwargs=True)


def _make_core(ck, device, dtype):
    import torch
    import sxpl_teacher_init as STI
    from sxpl_core import SXPLConfig
    m = int(ck["m"])
    cfg = SXPLConfig(dim=D, groups=G, group_dim=64, enabled=True)
    mod = STI.build_full(cfg, hidden=m, groups=G, device="cpu", dtype=dtype)
    mod.functional.layer_idx = int(ck["li"])

    mod.functional.out = torch.nn.Identity()
    mod.functional.skip_out = True
    sd = ck["state"]
    # BDLR 模式: spatial.out / coupling.s_from_f / coupling.f_from_s 的 B,U,V
    if "spatial.out.B" in sd or "spatial.out.U" in sd:
        from sxplcore_rational import BlockDiagLowRankLinear
        for parent, attr, prefix in ((mod.spatial, "out", "spatial.out"),
                                     (mod.coupling, "s_from_f", "coupling.s_from_f"),
                                     (mod.coupling, "f_from_s", "coupling.f_from_s")):
            bk = prefix + ".B"
            uk = prefix + ".U"
            nb = int(sd[bk].shape[0])
            rank = int(sd[uk].shape[1])
            setattr(parent, attr, BlockDiagLowRankLinear(D, n_blocks=nb, rank=rank, dtype=dtype))
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"L{ck['li']} 加载不齐: missing={missing[:8]} unexpected={unexpected[:8]}")
    assert sum(p.numel() for p in mod.parameters()) == sum(v.numel() for v in sd.values())
    mod.spatial.skip = False
    mod.coupling.skip = False
    return mod.to(device, dtype).eval()


def _apply_livelight(mods, pref, device, ckpt):
    """把 LiveLight ~1M 适配器真正挂到浅层 cross-attn（L0-L5），gate=1 默认启用。

    与 unified_engine.apply_livelight 同一实现（livelight_adapter.apply_livelight），
    保证公开装配入口与采样入口的 LiveLight 行为一致。
    """
    import torch
    import livelight_adapter as LL
    E = {"mods": mods, "pref": pref,
         "cond": [[torch.zeros(1, device=device)]]}
    layers = list(PYRAGATE_SPEC["livelight_layers"])
    restore, state = LL.apply_livelight(E, light=LL.DEFAULT_LIGHT, ckpt=str(ckpt),
                                        layers=layers, strength=1.0, gate=1.0)
    return restore, state


def count_params(mp) -> int:
    """按装配后的实际模块重新统计参数量（用于核对 TOTAL_PARAMS）。

    注意 SXPLCoreAdapter 用 object.__setattr__ 持有 `_core`（不注册为子模块，
    避免重复登记/state_dict 膨胀），因此需单独累加其参数。
    """
    import torch
    model = getattr(mp, "model", mp)
    n = int(sum(p.numel() for p in model.parameters()))
    for m in model.modules():
        core = getattr(m, "_core", None)
        if isinstance(core, torch.nn.Module):
            n += int(sum(p.numel() for p in core.parameters()))
    return n


def assemble(weights_dir: str | Path, device: str = "cuda", dtype=None):
    """完整装配：裁剪 backbone + 自研替换模块 + LiveLight，返回带型号标记的 ModelPatcher。

    只依赖 comfy / torch 与 code/ 下公开模块（asp_x2 / sxpl_core / sxplcore_rational /
    sxpl_teacher_init / s1_exdf_dtcwt6_all / livelight_adapter / _infer_accel），
    不加载教师权重、不依赖内部研究脚本或私有缓存目录。
    """
    import torch
    import comfy.sd
    import comfy.utils
    from _infer_accel import apply_all
    from asp_x2 import ASPX2Attention

    wdir = Path(weights_dir)
    ident = verify(wdir, strict=True)
    backbone = wdir / BACKBONE_FILE
    sd, meta = comfy.utils.load_torch_file(str(backbone), return_metadata=True)
    mp = comfy.sd.load_diffusion_model_state_dict(sd, model_options={"dtype": dtype},
                                                metadata=meta, disable_dynamic=True)
    mods = dict(mp.model.named_modules())
    pref = "diffusion_model."
    dtype = dtype or torch.bfloat16

    # 27L ASP-X² 替换 self-attn（分层 r）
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
        g = _make_guide(device, dtype)
        g.load_state_dict(gsd[str(li)], strict=True)
        g.float()
        for p in g.parameters():
            p.requires_grad_(False)
        guides[li] = g

    # 30L BDLR-SXPL FFN + DTCWT6Guide 旁路
    import sxplcore_rational as SR
    rat = SR.load_rational(str(wdir / "rational.pt")).to(device)
    SR.install_rational(rat)
    Adapter = _define_adapter()
    for l in range(SKELETON["num_layers"]):
        core_sd = torch.load(wdir / "ffn_bdlr" / f"L{l:02d}.pt", map_location="cpu", weights_only=False)
        ad = Adapter(_make_core(core_sd, device, dtype), guide=guides.get(l)).to(device, dtype)
        for p in ad.parameters():
            p.requires_grad_(False)
        mods[f"{pref}blocks.{l}"].ffn = ad
        attach_grid_hook(mods[f"{pref}blocks.{l}"], ad)

    # 推理加速（bf16 RoPE / cross-attn KV cache）
    apply_all(mp.model)

    # LiveLight ~1M 光照适配器（默认启用，gate=1）
    ll_restore, ll_state = _apply_livelight(mods, pref, device, wdir / "livelight_analytic.pt")
    ident["livelight"] = {"installed": True, "n_params": ll_state["n_params"],
                          "layers": ll_state["layers"], "gate": ll_state["gate_eff"]}
    ident["restore_livelight"] = ll_restore

    # 装配后按实际模块重算参数量并核对
    n_asm = count_params(mp)
    ident["assembled_params"] = n_asm
    if n_asm != TOTAL_PARAMS:
        raise ValueError(f"assembled parameter count {n_asm:,} != TOTAL_PARAMS {TOTAL_PARAMS:,}")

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
        print(f"VERIFIED: {ident['verified']}")
        print("VERIFIED OK — ComfyUI WAN22_T2V / ffn_dim=14336 is skeleton probe only; real BDLR-SXPL width=12800")
