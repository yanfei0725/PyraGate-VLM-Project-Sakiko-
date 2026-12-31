# -*- coding: utf-8 -*-
"""PyraGate-Sakiko V1.0 Flash (4.2B FAGCC + LiveLight E1b) 权威型号定义与独立装配入口。

在 V1.0 Preview mini (4.5581B) 基础上：
  - 30 层教师 cross-attn (1,133,015,040 参) 替换为 CrossX1(r=922, 793,497,600 参)
    + 30 层共享 CrossX1Cond(rank=64, gate=0.1, 393,217 参) => FAGCC 4,219,023,245 参
  - LiveLight E1b 解析系数 8 维低维光照基底 (98,304 参, FAGCC 基座 CFG 标定),
    默认 light=NEUTRAL 时系数全 0 -> 逐位透传、零开销；可通过 light 参数打开。
主干总参数 4,219,023,246 (4.2190B)；旁挂 LiveLight E1b 98,304 参不计入主干账（与 V1.0 Preview mini 的 LiveLight 999,809 同口径）。

独立装配（不依赖内部研究脚本/教师权重/私有缓存）：
    python assemble_flash.py --weights ../weights --json
    from assemble_flash import assemble
    mp, ident = assemble("../weights", device="cuda", light=DEFAULT_LIGHT)
"""
from __future__ import annotations
import os, re, json, importlib, sys
from pathlib import Path

MODEL_ID = "PyraGate-Sakiko-V1.0-Flash"
MODEL_NAME = "PyraGate-Sakiko V1.0 Flash"
LICENSE = "LicenseRef-MITNC-1.1"
FAGCC_PARAMS = 4_219_023_246  # 实测 count_params: FAGCC 4,219,023,245 + 共享 cond gate 标量 1
LIVELIGHT_E1B_PARAMS = 98_304  # 旁挂闭包适配器（与 V1.0 Preview mini LiveLight 同口径，不计入主干参数账）
TOTAL_PARAMS = FAGCC_PARAMS  # 4,219,023,246（磁盘权重/verify metadata 口径，不变）
# V1.1 N7 确定性死权重剥离：推理路径 cond=None、StateUpdate 用 scale，
# 每层 functional.cond_down(49152)+cond_up(1024)+update.log_alpha(1)=50177 参不被调用。
DEAD_PER_LAYER = 50177
DEAD_STRIP_PARAMS = DEAD_PER_LAYER * 30  # 1,505,310（≈2.87 MiB BF16）
ACTIVE_PARAMS = TOTAL_PARAMS - DEAD_STRIP_PARAMS  # 4,217,517,936（装配后活跃参数账）

SKELETON = {"num_layers": 30, "dim": 3072, "num_heads": 24, "in_dim": 48,
            "skeleton_probe_ffn_dim": 14336}
PYRAGATE_SPEC = {
    "ffn_type": "BDLR-SXPL", "ffn_width": 12800, "ffn_layers": 30,
    "asp_x2_layers": 27, "retained_backbone_attn": [22, 23, 24],
    "dtcwt6_guide_layers": [13, 14, 15],
    "cross_attn": "FAGCC: 30L CrossX1(r=922) + shared CrossX1Cond(rank=64,gate=0.1)",
    "fagcc_params": FAGCC_PARAMS,
    "livelight": "E1b analytic-coeff 8D basis (FAGCC-calibrated)",
    "livelight_params": LIVELIGHT_E1B_PARAMS,
    "livelight_layers": [0, 1, 2, 3, 4, 5],
    "modulation_guidance": "TextModProj(4096->128->18432) injected into time_projection AdaLN (default on)",
    "modulation_guidance_params": 2883584,
    "uam_adaln2": "UAM-AdaLN 2.0 zero-init structured AdaLN delta (opt-in, PYRAGATE_UAM=1)",
    "uam_fused": "FusedAdaLN Triton kernel taking over AdaLN modulate + UAM 2.0 (opt-in, PYRAGATE_UAM_FUSED=1)",
    "ab_physical": "A(STGM)@block12 + B(LMR)@block16 zero-init physical residual layers (opt-in, PYRAGATE_AB=1)",
    "ab_physical_params": 59335152,
    "release_version": "v1.1.1-flash",
}
BACKBONE_FILE = f"{MODEL_ID}.safetensors"
ASP_PLAN = list(range(0, 22)) + list(range(25, 30))
ASP_R_RATIO = {}
for _li in (0, 1, 2, 3, 4, 5, 6, 7, 8, 20, 27):
    ASP_R_RATIO[_li] = 0.30
for _li in (9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 25, 26, 28, 29):
    ASP_R_RATIO[_li] = 0.45
for _li in (19, 21):
    ASP_R_RATIO[_li] = 0.60

D, NH, G = SKELETON["dim"], SKELETON["num_heads"], 8
GUIDE_LAYERS = tuple(PYRAGATE_SPEC["dtcwt6_guide_layers"])
C_CH = 64
DEFAULT_LIGHT = (0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0)  # 中性光 = 逐位透传
DEFAULT_STRENGTH = 0.10


def identity() -> dict:
    return {
        "model_id": MODEL_ID, "model_name": MODEL_NAME, "license": LICENSE,
        "total_params": TOTAL_PARAMS, "skeleton": dict(SKELETON),
        "pyragate": dict(PYRAGATE_SPEC),
        "note": ("ComfyUI model_detection reports WAN22_T2V ffn_dim=14336 (skeleton probe). "
                 "Real FFN is BDLR-SXPL width=12800; cross-attn is FAGCC CrossX1+CrossX1Cond."),
    }


def _expected_module_files(wdir: Path):
    items = []
    for li in ASP_PLAN:
        items.append((f"asp_x2/asp_x2_L{li:02d}_fa1_dag_all.pt", li))
    for li in range(SKELETON["num_layers"]):
        items.append((f"ffn_bdlr/L{li:02d}.pt", None))
        items.append((f"cross_x1/L{li:02d}.pt", None))
    for n in ("dtcwt6_guide.pt", "rational.pt", "cross_x1_cond_shared.pt", "livelight_e1b_facco.pt"):
        items.append((n, None))
    return items


def verify(weights_dir: str | Path, strict: bool = True, load_modules: bool = True) -> dict:
    from safetensors import safe_open
    wdir = Path(weights_dir)
    backbone = wdir / BACKBONE_FILE
    if not backbone.exists():
        raise FileNotFoundError(f"missing backbone: {backbone}")
    with safe_open(str(backbone), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = set(f.keys())
        probe_shape = f.get_slice("blocks.0.ffn.0.weight").get_shape()
        q_shape = tuple(f.get_slice("blocks.22.self_attn.q.weight").get_shape())
        k_shape = tuple(f.get_slice("blocks.22.self_attn.k.weight").get_shape())
        v_shape = tuple(f.get_slice("blocks.22.self_attn.v.weight").get_shape())
        o_shape = tuple(f.get_slice("blocks.22.self_attn.o.weight").get_shape())
        pe_shape = tuple(f.get_slice("patch_embedding.weight").get_shape())
        block_ids = sorted({int(m.group(1)) for k in keys
                            if (m := re.match(r"blocks\.(\d+)\.", k))})
    dim = q_shape[0]
    attn_shapes_ok = all(len(s) == 2 and s == (dim, dim) for s in (q_shape, k_shape, v_shape, o_shape))
    in_dim_ok = (len(pe_shape) == 5 and pe_shape[0] == dim and pe_shape[1] == SKELETON["in_dim"])
    no_teacher_cross = not any(".cross_attn." in k for k in keys)
    checks = {
        "block_ids_exact_0_29": (block_ids == list(range(SKELETON["num_layers"])), block_ids[:3]),
        "num_layers": (len(block_ids) == SKELETON["num_layers"], len(block_ids)),
        "dim": (dim == SKELETON["dim"], dim),
        "attn_qkvo_shapes": (attn_shapes_ok, q_shape),
        "in_dim": (in_dim_ok, list(pe_shape)),
        "skeleton_probe_ffn_dim": (probe_shape[0] == SKELETON["skeleton_probe_ffn_dim"], probe_shape[0]),
        "no_teacher_cross_attn": (no_teacher_cross, no_teacher_cross),
        "model_id": (meta.get("model_id") == MODEL_ID, meta.get("model_id")),
        "total_params": (meta.get("total_params") == str(TOTAL_PARAMS), meta.get("total_params")),
        "license": (meta.get("license") == LICENSE, meta.get("license")),
    }
    bad = {k: v[1] for k, v in checks.items() if not v[0]}
    import torch
    missing, bad_modules = [], {}
    for rel, li in _expected_module_files(wdir):
        fp = wdir / rel
        if not fp.exists():
            missing.append(rel); continue
        if not load_modules:
            # 轻量模式：只查存在性，不反序列化（装配时会在真正加载处做 strict 校验）
            continue
        try:
            sd = torch.load(str(fp), map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001
            bad_modules[rel] = f"load failed: {type(e).__name__}: {e}"; continue
        if li is not None:
            try:
                r = int(sd["qkv.Vs"].shape[1])
                exp_r = int(round(SKELETON["dim"] * ASP_R_RATIO[li]))
                if r != exp_r:
                    bad_modules[rel] = f"r={r} != expected {exp_r}"
            except Exception as e:  # noqa: BLE001
                bad_modules[rel] = f"missing qkv.Vs: {e}"
    if strict and (bad or missing or bad_modules):
        raise ValueError(f"integrity failed: bad={bad} missing={missing[:6]} bad_modules={dict(list(bad_modules.items())[:6])}")
    ident = identity()
    ident["verified"] = not bool(bad or missing or bad_modules)
    ident["checks"] = {k: v[1] for k, v in checks.items()}
    ident["bad"] = bad; ident["missing"] = missing; ident["bad_modules"] = bad_modules
    ident["weights_dir"] = str(wdir)
    return ident


def stamp_comfy_model(mp, ident: dict | None = None):
    ident = ident or identity()
    opts = getattr(mp, "model_options", None)
    if opts is None: return mp
    for k in ("pyragate_model_id", "pyragate_model_name", "pyragate_total_params",
              "pyragate_ffn_type", "pyragate_ffn_width", "skeleton_probe_ffn_dim"):
        opts[k] = ident["total_params"] if k == "pyragate_total_params" else (
            ident["model_id"] if k == "pyragate_model_id" else
            ident["model_name"] if k == "pyragate_model_name" else
            ident["pyragate"]["ffn_type"] if k == "pyragate_ffn_type" else
            ident["pyragate"]["ffn_width"] if k == "pyragate_ffn_width" else
            ident["skeleton"]["skeleton_probe_ffn_dim"])
    return mp


def _make_guide(device, dtype):
    from dtcwt6_guide import DTCWT6Guide
    return DTCWT6Guide(d=D, c_ch=C_CH, k=5).to(device, dtype)


def _define_adapter():
    import torch
    class _SXPLCoreAdapter(torch.nn.Module):
        def __init__(self, core, guide=None):
            super().__init__()
            object.__setattr__(self, "_core", core)
            self.grid = (9, 15, 22); self.guide = guide
        def set_grid(self, f, h, w): self.grid = (int(f), int(h), int(w))
        def forward(self, x, *args, **kwargs):
            # 原地减：core 返回新张量，`- x` 会再分配一份完整 [B,N,D] 激活（720P b=1 464MB）。
            # 逐位等价（y - x 就地写回），省一份全量激活。
            y = self._core(x, grid=self.grid)
            if y is x:
                y = torch.zeros_like(x)
            else:
                y.sub_(x)
            if self.guide is not None:
                self.guide.float()
                with torch.autocast(device_type="cuda", enabled=False):
                    if (hasattr(self.guide, "add_residual_inplace")
                            and os.environ.get("PYRAGATE_DTCWT6_FAST", "1") != "0"):
                        # 分块原地：等价 y += g * guide(y)，省 fp32 全量中间（720P ~1.7GB）
                        self.guide.add_residual_inplace(y, grid=getattr(self, 'grid', None))
                    else:
                        delta, g = self.guide(y.float())
                        y.add_(g.to(y.dtype) * delta.to(y.dtype))
            return y
    return _SXPLCoreAdapter


def attach_grid_hook(blk, adapter):
    def hook(mod, args, kwargs):
        to = kwargs.get("transformer_options", {}) or {}
        gs = to.get("grid_sizes", None)
        if gs is not None:
            try: adapter.set_grid(gs[0], gs[1], gs[2])
            except Exception: pass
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
    mod.functional.out = torch.nn.Identity(); mod.functional.skip_out = True
    sd = ck["state"]
    if "spatial.out.B" in sd or "spatial.out.U" in sd:
        from sxplcore_rational import BlockDiagLowRankLinear
        for parent, attr, prefix in ((mod.spatial, "out", "spatial.out"),
                                     (mod.coupling, "s_from_f", "coupling.s_from_f"),
                                     (mod.coupling, "f_from_s", "coupling.f_from_s")):
            nb = int(sd[prefix + ".B"].shape[0]); rank = int(sd[prefix + ".U"].shape[1])
            setattr(parent, attr, BlockDiagLowRankLinear(D, n_blocks=nb, rank=rank, dtype=dtype))
    missing, unexpected = mod.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"L{ck['li']} 加载不齐: missing={missing[:8]} unexpected={unexpected[:8]}")
    assert sum(p.numel() for p in mod.parameters()) == sum(v.numel() for v in sd.values())
    # V1.1/N7 确定性死权重剥离（磁盘权重不动，仅装配后内存模型移除）：
    #   - FunctionalRipple.forward(cond=None) 不读 cond_down/cond_up（_SXPLCoreAdapter 不传 cond）
    #   - STI.install() 已把 StateUpdate.forward 换成用 self.scale，不读 log_alpha
    # 三参数前向逐位等价；回滚：PYRAGATE_STRIP_DEAD=0
    if os.environ.get("PYRAGATE_STRIP_DEAD", "1") != "0":
        delattr(mod.functional, "cond_down")
        delattr(mod.functional, "cond_up")
        delattr(mod.update, "log_alpha")
    mod.spatial.skip = False; mod.coupling.skip = False
    return mod.to(device, dtype).eval()


def count_params(mp) -> int:
    import torch
    model = getattr(mp, "model", mp)
    n = int(sum(p.numel() for p in model.parameters()))
    for m in model.modules():
        core = getattr(m, "_core", None)
        if isinstance(core, torch.nn.Module):
            n += int(sum(p.numel() for p in core.parameters()))
    return n


def _apply_fagcc(mods, pref, wdir, device, dtype):
    import torch
    from cross_x1 import CrossX1
    from cross_x1_cond import CrossX1Cond
    csd = torch.load(wdir / "cross_x1_cond_shared.pt", map_location="cpu", weights_only=False)
    shared = None  # 30 层真正共享同一套 cond 参数（1 份 393,216 参）
    ranks = []
    for l in range(SKELETON["num_layers"]):
        orig_ca = mods[f"{pref}blocks.{l}"].cross_attn
        obj = torch.load(wdir / "cross_x1" / f"L{l:02d}.pt", map_location="cpu", weights_only=False)
        sd = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
        sd = {k: v.to(device, dtype) for k, v in sd.items()}
        rl = int(sd["Vs_q"].shape[1])
        ranks.append(rl)
        w = CrossX1(orig_ca, r=rl, dtype=dtype, device=device, init_sd=sd)
        w.to(device, dtype).eval()
        cm = CrossX1Cond(w, rank=int(csd["rank"])).to(device, dtype)
        cm.layer_id = l   # V1.1/P3：绑定层号，供共享分层路由器读取 alpha_l
        if shared is None:
            with torch.no_grad():
                cm.w1.weight.copy_(csd["w1.weight"].to(device, dtype))
                cm.w2.weight.copy_(csd["w2.weight"].to(device, dtype))
                cm.set_gate(csd["gate"].to(device))
            shared = (cm.w1, cm.w2, cm.gate)
        else:
            cm.w1, cm.w2, cm.gate = shared
        cm.eval()
        for p in cm.parameters(): p.requires_grad_(False)
        mods[f"{pref}blocks.{l}"].cross_attn = cm
    return {"enabled": True, "layers": list(range(30)), "r": max(ranks), "ranks": ranks,
            "cond_rank": int(csd["rank"]), "cond_gate": float(csd["gate"]),
            "cond_shared": True}


def assemble(weights_dir: str | Path, device: str = "cuda", dtype=None,
             light=DEFAULT_LIGHT, strength=DEFAULT_STRENGTH):
    import torch
    import comfy.sd, comfy.utils
    from _infer_accel import apply_all
    from asp_x2 import ASPX2Attention
    wdir = Path(weights_dir)
    # V1.0.3 P2：装配阶段合并校验 —— 这里只做「不反序列化 .pt」的轻量校验
    # （骨架 safetensors 元数据 + 文件存在性），逐层 .pt 的形状校验由随后
    # 真正加载时的 load_state_dict(strict=True) 承担，避免 60 个文件读两遍。
    ident = verify(wdir, strict=True, load_modules=False)
    backbone = wdir / BACKBONE_FILE
    dtype = dtype or torch.bfloat16
    sd, meta = comfy.utils.load_torch_file(str(backbone), return_metadata=True)
    # V1.1/N7 骨架探针瘦身兼容：ComfyUI model_detection.py:743 只读
    # blocks.0.ffn.0.weight.shape[0](=14336) 识别 WAN22_T2V；磁盘探针可压到
    # [14336,1](28KiB) 等极小占位。装配时在内存补齐完整 [14336,3072] 供骨架
    # Linear 加载，随后 30 层 FFN 全部替换为 BDLR-SXPL，探针数值不参与前向。
    # 完整 [14336,3072] 磁盘权重保持原样、逐位不变（零行为差异）。
    _pk = "blocks.0.ffn.0.weight"
    if _pk in sd:
        _p = sd[_pk]
        _need = (SKELETON["skeleton_probe_ffn_dim"], SKELETON["dim"])
        if tuple(_p.shape) != _need and int(_p.shape[0]) == SKELETON["skeleton_probe_ffn_dim"]:
            sd[_pk] = torch.zeros(_need, dtype=_p.dtype, device=_p.device)
    mp = comfy.sd.load_diffusion_model_state_dict(sd, model_options={"dtype": dtype},
                                                  metadata=meta, disable_dynamic=True)
    # 公开装配的 diffusion_model.dtype 默认继承 fp16，与 bf16 权重不一致会让采样流被
    # cast 成 Half 并在 bf16 权重上 matmul 报错；这里与权重 dtype 对齐。
    try:
        mp.model.diffusion_model.dtype = dtype
    except Exception:
        pass
    mods = dict(mp.model.named_modules())
    pref = "diffusion_model."

    for li in ASP_PLAN:
        st_sd = torch.load(wdir / "asp_x2" / f"asp_x2_L{li:02d}_fa1_dag_all.pt",
                           map_location="cpu", weights_only=True)
        rr = st_sd["qkv.Vs"].shape[1] / SKELETON["dim"]
        att = ASPX2Attention(dim=SKELETON["dim"], num_heads=SKELETON["num_heads"],
                             eps=1e-6, impl="sdpa", r_ratio=rr,
                             dynamic_slots=False, qkv_share="joint").to(device, dtype)
        att.load_state_dict(st_sd, strict=True); att.eval()
        for p in att.parameters(): p.requires_grad_(False)
        mods[f"{pref}blocks.{li}"].self_attn = att

    gsd = torch.load(wdir / "dtcwt6_guide.pt", map_location=device, weights_only=False)
    guides = {}
    for li in GUIDE_LAYERS:
        g = _make_guide(device, dtype); g.load_state_dict(gsd[str(li)], strict=True)
        g.float()
        for p in g.parameters(): p.requires_grad_(False)
        guides[li] = g

    import sxplcore_rational as SR
    rat = SR.load_rational(str(wdir / "rational.pt")).to(device); SR.install_rational(rat)
    # V1.0.1 Sakiko Native Fusion：零新增参数、免训练的推理融合，默认开启
    # （恒等耦合特化 + Clenshaw/Horner + in-place token 分块）。回滚：PYRAGATE_NATIVE_FUSION=0
    if os.environ.get("PYRAGATE_NATIVE_FUSION", "1").strip().lower() not in ("0", "false", "no", "off"):
        import sxpl_native_fusion as NF
        nf = NF.install_native_fusion(rat)
        ident["native_fusion"] = nf
    else:
        NF = None
    # Native Fusion v2：SpatialRipple 精确 depthwise 3x3x3 kernel + FWHT 专用 kernel
    # （均零新增参数、免训练、与 FP32 真值逐位等价）。回滚：PYRAGATE_SPATIAL_FUSION=0 / PYRAGATE_FWHT_FUSION=0
    if os.environ.get("PYRAGATE_SPATIAL_FUSION", "1").strip().lower() not in ("0", "false", "no", "off"):
        import sxpl_spatial_fusion as SF
        ident["spatial_fusion"] = SF.install_spatial_fusion()
    if os.environ.get("PYRAGATE_FWHT_FUSION", "1").strip().lower() not in ("0", "false", "no", "off"):
        import fwht_fusion as FF
        ident["fwht_fusion"] = FF.install_fwht_fusion()
    Adapter = _define_adapter()
    for l in range(SKELETON["num_layers"]):
        core_sd = torch.load(wdir / "ffn_bdlr" / f"L{l:02d}.pt", map_location="cpu", weights_only=False)
        ad = Adapter(_make_core(core_sd, device, dtype), guide=guides.get(l)).to(device, dtype)
        for p in ad.parameters(): p.requires_grad_(False)
        mods[f"{pref}blocks.{l}"].ffn = ad
        attach_grid_hook(mods[f"{pref}blocks.{l}"], ad)

    # V1.0.3 P0：装配期一次性判定每层恒等耦合标志（消除每层每步 .cpu() 同步）
    if NF is not None:
        ident["identity_flags"] = NF.warm_identity_flags(mp.model)

    # V1.0.3 P2：SXPL 真 tile streaming（按帧分块 + 空间 halo 精确卷积），
    # 必须装在 install_native_fusion 之后（包裹 core_native）。回滚：PYRAGATE_TILE_STREAM=0
    if os.environ.get("PYRAGATE_TILE_STREAM", "1").strip().lower() not in ("0", "false", "no", "off"):
        import sxpl_tile_stream as TS
        ident["tile_stream"] = TS.install_tile_stream()
    # V1.0.3 P1：ASP-X² / Sakiko 自研注意力的 RoPE 快速核接线（回滚：PYRAGATE_ROPE_FAST=0）
    import rope_fast as RF
    ident["rope_fast"] = RF.install_rope_fast()
    # V1.0.3：SageAttention-ROCm 8-bit self-attn 接到公开装配路径（此前仅内部路径有）
    import sage_attn_fusion as SGF
    ident["sage_attn"] = SGF.apply_sage_attn(mp)
    # V1.0.3 P2：CFG 顺序执行（激活峰值近似减半；回滚：PYRAGATE_SEQ_CFG=0）
    import seq_cfg as SC2
    ident["seq_cfg"] = SC2.install_seq_cfg()

    apply_all(mp.model)
    ident["fagcc"] = _apply_fagcc(mods, pref, wdir, device, dtype)

    # SNAO Runtime Patch：P1 RoPE 频率缓存 / P2 文本 embedding 身份缓存 / P3 CrossX1 多槽 KV LRU
    # 严格逐位等价、免训练；均由环境变量控制，可单独关闭。
    try:
        import snao_runtime_cache as SNAO
        ident["snao"] = SNAO.install_all(importlib.import_module("cross_x1_cond"))
        SNAO.install_text_cache_instances(mp)
    except Exception as e:  # noqa: BLE001
        ident["snao"] = {"enabled": False, "error": f"{type(e).__name__}: {e}"}

    # V1.1.1-flash：C++/HIP 整条 AdaLN 调制路径（opt-in: PYRAGATE_ADALN_HIP=1）。
    # 3 个原生 HIP kernel 接管 LayerNorm+scale/shift+UAM Δ+residual gate，
    # 零额外全尺寸临时张量；默认关闭时与 v1.1.0 逐位等价。
    try:
        from pathlib import Path as _P
        _cpp = str(_P(__file__).resolve().parent / "cpp_adaln")
        if _cpp not in sys.path:
            sys.path.insert(0, _cpp)
        import adaln_hip_install as AHI
        _hip, ident["adaln_hip"] = AHI.install_default(mp.model.diffusion_model, device=device)
    except Exception as e:  # noqa: BLE001
        ident["adaln_hip"] = {"installed": False, "error": f"{type(e).__name__}: {e}"}

    import livelight_e1b_adapter as LLB
    ll_restore, ll_state = LLB.apply_livelight_e1b(
        {"mods": mods, "pref": pref, "cond": [[torch.zeros(1, device=device)]]},
        light=light, ckpt=str(wdir / "livelight_e1b_facco.pt"),
        strength=strength)
    ident["livelight"] = {"installed": True, "base": ll_state["base"],
                          "n_params": ll_state["n_params"], "strength": ll_state["strength"],
                          "light": ll_state["light"], "enabled": ll_state["enabled"]}
    ident["restore_livelight"] = ll_restore

    n_asm = count_params(mp)
    ident["assembled_params"] = n_asm
    # V1.1/N7：装配期剥离死权重后活跃参数账 = ACTIVE_PARAMS；
    # PYRAGATE_STRIP_DEAD=0 回滚时仍应精确等于磁盘权重账 TOTAL_PARAMS。
    strip_dead = os.environ.get("PYRAGATE_STRIP_DEAD", "1") != "0"
    # CrossX1 rank 压缩时按实际加载的每层 rank 扣减账目（默认 922 全层 = 0 扣减）
    _ranks = ident.get("fagcc", {}).get("ranks", [922] * SKELETON["num_layers"])
    cross_saved = 6 * D * sum(922 - int(r) for r in _ranks)
    expected_params = (ACTIVE_PARAMS if strip_dead else TOTAL_PARAMS) - cross_saved
    ident["dead_strip"] = {"enabled": strip_dead,
                           "stripped_params": DEAD_STRIP_PARAMS if strip_dead else 0,
                           "cross_rank_saved": cross_saved,
                           "expected_params": expected_params,
                           "disk_params": TOTAL_PARAMS}
    if n_asm != expected_params:
        raise ValueError(f"assembled parameter count {n_asm:,} != expected {expected_params:,} "
                         f"(PYRAGATE_STRIP_DEAD={int(strip_dead)}, cross_saved={cross_saved:,})")

    # V1.1 Modulation Guidance：默认启用，旁挂 TextModProj 注入 AdaLN 文本语义。
    # P 不挂进主干 named_modules（不计入 count_params 参数账，与 LiveLight E1b 同口径）。
    import modguid_module as MGM
    mg, mg_info = MGM.install_default(
        mp.model.diffusion_model, wdir,
        device=device, dtype=torch.float32)
    ident["modguid"] = mg_info
    ident["restore_modguid"] = mg.remove if mg is not None else (lambda: None)

    # V1.1 FusedAdaLN / UAM-AdaLN 2.0：二者互斥。
    # PYRAGATE_UAM_FUSED=1 装 Triton 融合核接管 AdaLN modulate（零初值短路逐位等价）；
    # 否则 PYRAGATE_UAM=1 装未融合零初值增量分支；两者默认均关闭，逐位等价。
    # 均不挂主干 named_modules（不动 4,217,517,936 参数账），可 remove() 回退。
    _fused_on = os.environ.get("PYRAGATE_UAM_FUSED", "0").strip().lower() not in ("0", "false", "no", "off")
    if _fused_on:
        import uam_fused_adaln as UF
        uf, uf_info = UF.install_default(mp.model.diffusion_model, wdir,
                                         device=device, dtype=dtype)
        ident["uam_fused"] = uf_info
        ident["restore_uam_fused"] = uf.remove if uf is not None else (lambda: None)
        ident["uam_adaln2"] = {"installed": False, "reason": "superseded_by_fused"}
        ident["restore_uam"] = lambda: None
    else:
        import uam_adaln_module as UAM
        uam, uam_info = UAM.install_default(
            mp.model.diffusion_model, wdir,
            device=device, dtype=torch.float32)
        ident["uam_adaln2"] = uam_info
        ident["restore_uam"] = uam.remove if uam is not None else (lambda: None)
        ident["uam_fused"] = {"installed": False, "reason": "env"}
        ident["restore_uam_fused"] = lambda: None

    # V1.1 A/B 物理层（opt-in）：A(STGM) 插在 block12 后、B(LMR) 插在 block16 后；
    # 默认 PYRAGATE_AB=0 完全旁路、逐位等价；PYRAGATE_AB=1 需 weights/ab_physical.pt。
    # A/B 参数独立管理，不进主干命名树与 4,217,517,936 参数账。
    _ab_on = os.environ.get("PYRAGATE_AB", "0").strip().lower() not in ("0", "false", "no", "off")
    if _ab_on:
        import ab_physical_install as ABI
        ab_ckpt = wdir / "ab_physical.pt"
        if not ab_ckpt.exists():
            raise FileNotFoundError(f"PYRAGATE_AB=1 requires {ab_ckpt}")
        ab = ABI.install_ab(mp.model.diffusion_model, mp.model.model_sampling,
                            enabled=True, device=device, dtype=dtype)
        ab.load(str(ab_ckpt))
        _pr = ab.param_report()
        ident["ab_physical"] = {"installed": True, "ckpt": ab_ckpt.name,
                                "A_params": _pr["A_params"], "B_params": _pr["B_params"],
                                "A6_params": _pr["A6_params"], "insert": _pr["insert"],
                                "a6_enabled": bool(ab.A6.enabled)}
        ident["restore_ab"] = ab.remove
    else:
        ident["ab_physical"] = {"installed": False, "reason": "env"}
        ident["restore_ab"] = lambda: None

    stamp_comfy_model(mp, ident)
    return mp, ident


if __name__ == "__main__":
    import argparse
    here = Path(__file__).resolve().parent.parent / "weights"
    ap = argparse.ArgumentParser(description="Verify PyraGate-Sakiko V1.0 Flash weights")
    ap.add_argument("--weights", default=str(here))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    ident = verify(a.weights, strict=True)
    if a.json:
        print(json.dumps(ident, indent=2, ensure_ascii=False))
    else:
        print(f"MODEL: {ident['model_name']} ({ident['model_id']})")
        print(f"TOTAL PARAMS: {ident['total_params']:,}")
        print(f"PYTHON: FAGCC 30L CrossX1(r=922)+CrossX1Cond + LiveLight E1b (98,304)")
        print(f"VERIFIED: {ident['verified']}")
