"""nextgen 生产训练入口：新模型 + 新优化器(SNOR) + 真实 b2 数据 + iSARA + ckpt 续训.

与 nextgen/train.py（合成数据 A/B）不同，这个入口：
  * 用真实 b2 latent (1,48,4,28,48) + text_emb(4096) + DINO repa 缓存，通过账本发牌；
  * 优化器默认 SNOR/BLAPO（原生 HIP kernel），PYRAGATE_NG_R4_BLAPO=0 回滚原生 Adafactor；
  * iSARA 默认开（iREPA+SARA-TRD+CREPA+GPA），NEXTGEN_ISARA=0 回滚；
  * 每 --save-every 步落 ckpt，--resume 可从任意 ckpt 续训；
  * 启动日志逐项打印实际开关状态（默认+可回滚+日志可见硬规则）。

运行（Windows ROCm）：
  set HIP_VISIBLE_DEVICES=1
  python -m nextgen.train_production --steps 2000 --micro-batch 4 --accum 1 \
      --out outputs/ng_prod --save-every 100
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from nextgen.config import NextGenConfig                      # noqa: E402
from nextgen.p5.model import NextGenDualStrand                # noqa: E402
from nextgen.training.mupa_nsh import MUPANSH                 # noqa: E402
from nextgen.training.isara_native import NextGenISARA, isara_enabled  # noqa: E402
from nextgen.training.teacher_targets import TeacherTargetStore  # noqa: E402
from nextgen.training import loss_schedule as sched           # noqa: E402
from nextgen.resource_guard import RamGuard, apply_gpu_cap  # noqa: E402

DS1 = _ROOT / "model" / "latents_pool_b2_20261203"
TEXT_EMB = _ROOT / "model" / "text_emb_umt5_4096_2200_ssc"
REPA_CACHE = _ROOT / "cache" / "repa_dino_b2_20261204"
# B2/B3 两套池子布局不同：B3 的文本在 model/text_pool_b3_*（同 key "text_emb"），
# REPA 在 cache/repa_dino_b3_*。--data-dir/--text-dir/--repa-cache 支持逗号分隔多目录，
# 训练时按文件 stem 反查所属目录（b2_* 走 b2，纯数字走 b3），合并成一个账本。
DATA_DIRS: list[Path] = [DS1]
TEXT_DIRS: list[Path] = [TEXT_EMB]
REPA_DIRS: list[Path] = [REPA_CACHE]
_TEXT_INDEX: dict[str, Path] = {}
_REPA_INDEX: dict[str, Path] = {}
DATA_LABEL = "latents_pool_b2_20261203"
D_REPA = 384                     # DINOv2 repa cache feature dim (feature (3,256,384))
SEED = 20261212


def split_dirs(spec: str) -> list[Path]:
    return [Path(x.strip()) for x in str(spec).split(",") if x.strip()]


def index_dirs(dirs: list[Path]) -> dict[str, Path]:
    """stem -> 所属目录。b2_* 与纯数字文件名不冲突，setdefault 保序。"""
    idx: dict[str, Path] = {}
    for d in dirs:
        for p in d.glob("*.pt"):
            idx.setdefault(p.stem, d)
    return idx


def text_path_for(stem: str) -> Path:
    d = _TEXT_INDEX.get(stem)
    if d is None:
        raise FileNotFoundError(f"[prod][fatal] 文本池找不到 stem={stem} "
                                f"（已索引 {len(_TEXT_INDEX)} 条）")
    return d / f"{stem}.pt"


def repa_dir_for(fpath: str) -> str:
    d = _REPA_INDEX.get(Path(fpath).stem)
    return str(d if d is not None else REPA_DIRS[0])


def _env_on(name: str, default: bool = True) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() not in {"0", "false", "no", "off"}


def straight_path(x0, noise, sigma):
    s = sigma.view(-1, *([1] * (x0.dim() - 1))).to(x0.dtype)
    return (1 - s) * x0 + s * noise, noise - x0


def log_switches(cfg, args, opt_name, model=None, isara=None):
    print("[prod] === enabled report ===", flush=True)
    print(f"[prod] model=NextGenDualStrand params~3.49B shape/micro={args.micro_batch} "
          f"in_channels={cfg.in_channels} patch=({cfg.patch_t},{cfg.patch_h},{cfg.patch_w})",
          flush=True)
    print(f"[prod] optimizer={opt_name} accum={args.accum} effective_batch="
          f"{args.micro_batch * args.accum}", flush=True)
    print(f"[prod] isara={isara_enabled()} level={args.isara_level} "
          "(full=iREPA+TRD+GPA+CREPA / lite=iREPA+TRD / off; rollback NEXTGEN_ISARA=0)",
          flush=True)
    if isara is not None:
        print(f"[prod][irepa-fix] mid_tap={isara.use_mid_tap} "
              f"tap_layer={getattr(model, 'isara_tap_layer', -1)} "
              f"student_zscore={isara.student_zscore} grid_cap={isara.grid_cap} "
              f"align_stop={isara.stop_step}", flush=True)
    if model is not None:
        print(f"[prod][cand] raw_bypass={getattr(model, 'raw_bypass_on', False)} "
              f"aniso={getattr(model, 'aniso_on', False)} "
              f"routerep={getattr(model, 'routerep_on', False)} "
              f"router_layers={list(getattr(model, 'router_layers', ()))} "
              f"router_rank={getattr(model, 'router_rank', 0)} "
              f"raw_scale={getattr(model, 'raw_gain_scale', 1.0):g} "
              f"norm_fp32={getattr(model, 'norm_fp32_on', False)} "
              f"params={model.count_params():,}", flush=True)
    print(f"[prod] loss=MUPA-NSH-TD on={cfg.mupa_nsh_on} (rollback PYRAGATE_NG_MUPA_NSH=0)",
          flush=True)
    print(f"[prod] ckpt_every={cfg.checkpoint_every} selective={cfg.selective_checkpoint} "
          f"grad_checkpoint={cfg.grad_checkpoint}", flush=True)
    # 改进项开关自证（43 项 / 5 批）。日志里能看到哪些真的启用，避免"以为开了"。
    try:
        from .improvements import report as _impr_report
        for _ln in _impr_report().splitlines():
            print(_ln, flush=True)
    except Exception as _e:  # noqa: BLE001
        print(f"[impr][warn] report 失败: {_e}", flush=True)
    # loss hook 明细（阶段 3）：每项的开关、权重、是否已注册
    try:
        from .improvements.losses import report as _lh_report
        for _ln in _lh_report().splitlines():
            print(_ln, flush=True)
    except Exception as _e:  # noqa: BLE001
        print(f"[loss-hook][warn] report 失败: {_e}", flush=True)
    # DCT 后端自证：确认默认走的是 HIP 融合 kernel 还是回退 torch
    try:
        from .p6.amfr.dct import backend as _dct_backend
        print(f"[dct] backend={_dct_backend()}", flush=True)
    except Exception as _e:  # noqa: BLE001
        print(f"[dct][warn] backend 探测失败: {_e}", flush=True)
    # 阶段 8 #41 DCT 域稀疏注意力：默认关，日志里写明原因与实测误差
    try:
        from .improvements.attn_dct import report as _a41
        print(_a41(), flush=True)
    except Exception as _e:  # noqa: BLE001
        print(f"[stage8][warn] attn_dct report 失败: {_e}", flush=True)
    # 执行范式优化启用状态（2026-12-12）：默认新路径，env 可回滚
    _opbasis_paths = sorted({m.exec_path for m in model.modules()
                             if hasattr(m, "exec_path")}) if model is not None else []
    _scob_cat = any(getattr(m, "joint_cat", False) for m in model.modules()) if model is not None else False
    _layer_san = any(getattr(m, "layer_sanitize", False) for m in model.modules()) if model is not None else False
    print(f"[prod] exec_paths opbasis={_opbasis_paths} scob_joint_cat={_scob_cat} "
          f"layer_sanitize={_layer_san} str_cat="
          f"{os.environ.get('PYRAGATE_NG_STR_CAT','0')}", flush=True)
    print(f"[prod] data={[str(d) for d in DATA_DIRS]} "
          f"text={[str(d) for d in TEXT_DIRS]} repa={[str(d) for d in REPA_DIRS]}",
          flush=True)


def build_sampler(ledger_path, max_passes, seed):
    sys.path.insert(0, str(_ROOT / "model"))
    from sample_budget import PassLimitedSampler, load_ledger
    files: list[str] = []
    for d in DATA_DIRS:
        files.extend(glob.glob(str(d / "*.pt")))
    files = sorted(files)
    if not files:
        raise RuntimeError(f"[prod][fatal] 无 latent: {[str(d) for d in DATA_DIRS]}")
    counts = load_ledger(ledger_path, files, max_passes)
    sampler = PassLimitedSampler(files, counts, max_passes, seed=seed,
                                 ledger_path=ledger_path, save_every=50,
                                 dataset=DATA_LABEL)
    return sampler


def load_one(fpath, device):
    obj = torch.load(fpath, map_location="cpu", weights_only=False)
    latent = obj["latent"].to(device=device, dtype=torch.bfloat16)  # (1,48,4,H,W)
    stem = Path(fpath).stem
    tobj = torch.load(text_path_for(stem), map_location="cpu", weights_only=False)
    text = tobj["text_emb"].to(device=device, dtype=torch.bfloat16)  # (4096,)
    return latent, text, fpath


def make_optimizer_local(params, cfg, model, lr=1e-4):
    """SNOR/BLAPO 默认；PYRAGATE_NG_R4_BLAPO=0 回滚原生 Adafactor。"""
    use_snor = _env_on("PYRAGATE_NG_R4_BLAPO", True) and bool(getattr(cfg, "r4_blapo", True))
    if use_snor:
        from nextgen.train import make_optimizer
        cfg2 = NextGenConfig(); cfg2.r4_blapo = True; cfg2.snor_adafactor = False
        cfg2.a8bit = False
        return "SNOR/BLAPO", make_optimizer(params, cfg2, lr=lr, model=model)
    from nextgen.train import make_optimizer
    cfg2 = NextGenConfig(); cfg2.r4_blapo = False; cfg2.snor_adafactor = False
    cfg2.a8bit = False
    return "native-Adafactor", make_optimizer(params, cfg2, lr=lr, model=model)


def _file_sig(p: Path) -> dict:
    """缓存身份：只对 index.json 这类小文件算 SHA256，避免扫 100GB 特征。"""
    if not p.exists():
        return {"path": str(p), "exists": False}
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": str(p), "exists": True, "bytes": p.stat().st_size,
            "sha256": h.hexdigest()[:32]}


def build_cache_manifest(data_dirs, text_dirs, repa_dirs) -> dict:
    """P0-E 缺口：把数据/教师/VAE 版本写进 ckpt，杜绝"新缓存续旧 ckpt"。

    只记录身份与规模，不扫内容；latent 目录无 index，用 count+首尾文件名。
    支持多池（b2+b3 合并训练），逐目录记录，配对校验按整体。
    """
    if isinstance(data_dirs, (str, Path)):
        data_dirs = [Path(data_dirs)]
    if isinstance(text_dirs, (str, Path)):
        text_dirs = [Path(text_dirs)]
    if isinstance(repa_dirs, (str, Path)):
        repa_dirs = [Path(repa_dirs)]
    lat_entries = []
    for d in data_dirs:
        lat = sorted(glob.glob(str(Path(d) / "*.pt")))
        lat_entries.append({"dir": str(d), "n": len(lat),
                            "first": Path(lat[0]).name if lat else None,
                            "last": Path(lat[-1]).name if lat else None})
    return {
        "latent": {"dirs": lat_entries, "n": sum(e["n"] for e in lat_entries)},
        "text_index": [_file_sig(Path(d) / "index.json") for d in text_dirs],
        "repa_index": [_file_sig(Path(d) / "index.json") for d in repa_dirs],
        "text_encoder": os.environ.get("PYRAGATE_TEXT_ENCODER", "UMT5-XXL"),
        "vae": os.environ.get("PYRAGATE_VAE_ID", "hummingbird-lightweight"),
    }


def ledger_snapshot(path) -> dict:
    """采样器游标在 ledger 文件里，不在 ckpt。记录哈希+issued 以便配对校验。"""
    p = Path(path)
    if not p.exists():
        return {"path": str(p), "exists": False}
    snap = {"path": str(p), "exists": True}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        snap.update(issued=d.get("issued"), n=d.get("n"),
                    max_passes=d.get("max_passes"), dataset=d.get("dataset"))
    except Exception as e:
        snap["parse_error"] = str(e)
    snap["sha256"] = _file_sig(p).get("sha256")
    return snap


def save_ckpt(path, model, isara, opt, step, cfg, args, loss, extra=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    # 单个 ckpt≈7GB（3.49B bf16 权重），必须滚动删除，否则 2000 步 × 每 100 步 = 140GB。
    keep = max(1, int(getattr(args, "keep_ckpt", 2)))
    def _step_num(p):
        import re as _re
        m = _re.search(r"step(\d+)", p.name)
        return int(m.group(1)) if m else -1
    olds = sorted(path.parent.glob("backbone_step*.pt"), key=_step_num)
    for old in olds[:-max(0, keep - 1)]:
        try:
            old.unlink()
            print(f"[prod] ckpt GC removed {old.name}", flush=True)
        except OSError:
            pass
    payload = dict(
        model={k: v.detach().cpu() for k, v in model.state_dict().items()},
        isara={k: v.detach().cpu() for k, v in isara.state_dict().items()},
        optimizer=opt.state_dict(), step=int(step), loss=float(loss),
        config=cfg.to_dict(),
        args=dict(micro_batch=args.micro_batch, accum=args.accum,
                  ledger=args.ledger, max_passes=args.max_passes,
                  recipe=args.recipe, data_dir=str(DS1)),
        rng_state=torch.get_rng_state().cpu(), architecture="NextGenDualStrand+ISARA",
        # P0-E：以下四项以前缺失，导致 resume 后调度重置/缓存错配无法发现
        loss_schedule=(extra or {}).get("loss_schedule"),
        scheduler_state=(extra or {}).get("scheduler_state"),
        cache_manifest=(extra or {}).get("cache_manifest"),
        ledger_snapshot=(extra or {}).get("ledger_snapshot"),
        precision=dict(srua=os.environ.get("SNOR_PRECISION_MODE", "selective_master"),
                       identity_residual=str(os.environ.get(
                           "PYRAGATE_NG_IDENTITY_RESIDUAL", "1"))),
    )
    tmp = path.with_suffix(".tmp")
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(path))
    print(f"[prod] ckpt saved step={step} -> {path}", flush=True)


def trim_host_memory(tag: str = "") -> None:
    """把已释放但仍被进程工作集扣住的页还给操作系统。

    7GB ckpt 用 torch.load 读进来后即使 `del`，CPython + 分配器也不会把内存还给
    OS，RSS 会一直停在 ~8.4GB；Windows 上这会直接把 available 压到 1~2GB，
    让 resource_guard 误判成危险状态（实测 available=1.31GB 而 RSS 里 7GB 是死的）。
    EmptyWorkingSet 是官方 API，只回收「已不再使用」的页，不会影响活对象。
    """
    import gc, os as _os
    if str(_os.environ.get("PYRAGATE_NG_TRIM", "1")).strip().lower() in {"0", "false", "no", "off"}:
        return
    gc.collect()
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
        psapi.EmptyWorkingSet.restype = wintypes.BOOL
        ok = psapi.EmptyWorkingSet(k32.GetCurrentProcess())
        try:
            import psutil
            a = psutil.virtual_memory().available / 1e9
            print(f"[prod] trim_host_memory{(' ' + tag) if tag else ''}: "
                  f"EmptyWorkingSet={bool(ok)} available={a:.2f}GB", flush=True)
        except ImportError:
            pass
    except Exception as e:
        print(f"[prod][warn] trim_host_memory skipped: {e}", flush=True)


def _remap_opt_state_for_new_params(opt, sd):
    """把旧 optimizer state_dict 适配到「组尾追加了新参数」的当前优化器。

    背景（2026-12-15 审计发现）：任何新增模块参数（s3r / raw_bypass / router 等）
    都会让 BLAPO 某个 param_group 变大，PyTorch 的 load_state_dict 直接抛
    "parameter group ... doesn't match the size" 并被 except 吞成 skip，
    结果整个优化器状态（含 SRUA 残差）全部丢失。这里按组内前缀匹配恢复旧参数
    状态，新参数留空状态，保证续训只多出新参数、不重置旧状态。
    """
    cur_groups = opt.param_groups
    sav_groups = sd.get("param_groups") or []
    if len(cur_groups) != len(sav_groups):
        raise ValueError(f"group count mismatch: ckpt={len(sav_groups)} cur={len(cur_groups)}")
    old_to_new = {}
    new_groups = []
    nid = 0
    for ci, (cg, sg) in enumerate(zip(cur_groups, sav_groups)):
        cparams = list(cg["params"])
        sparams = list(sg["params"])
        if len(sparams) > len(cparams):
            raise ValueError(f"group {ci}: ckpt params {len(sparams)} > current {len(cparams)}")
        mapped = []
        for i in range(len(cparams)):
            if i < len(sparams):
                old_to_new[sparams[i]] = nid
            mapped.append(nid)
            nid += 1
        ng = dict(sg)
        ng["params"] = mapped
        new_groups.append(ng)
    state = {}
    for k, v in (sd.get("state") or {}).items():
        if k in old_to_new:
            state[old_to_new[k]] = v
    out = {"state": state, "param_groups": new_groups}
    if "_srua" in sd:
        out["_srua"] = sd["_srua"]
    # native BLAPO arena 状态按参数名导出/恢复，新增参数缺状态时自动跳过
    if "_native" in sd:
        out["_native"] = sd["_native"]
    return out


def load_ckpt(path, model, isara, opt, device, expect_manifest=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    try:
        model.load_state_dict(ck["model"], strict=True)
    except RuntimeError as e:
        # 新增 R1 alpha_a 后，旧 ckpt 不含这些 key。只允许"缺 alpha_a"这一种
        # 不严格加载；其它缺失仍然报错，避免掩盖真正的结构不匹配。
        sd = ck["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        # 允许缺失的白名单：
        #   alpha_a   —— R1 恒等残差新增（36 个）
        #   cond_impr. —— 条件注入改进新增；输出层零初始化，缺失等价于"增量=0"，
        #                 与旧路径逐位等价，所以安全
        def _ok_missing(k: str) -> bool:
            # 注意 key 形如 "blocks.7.cond_impr.down.weight"，不是以 cond_impr 开头
            # 2026-12-14 S3R：新增统一残差，gate 零初始化，缺失时 forward 逐位等价旧路径
            if k.startswith("s3r."):
                return True
            # 2026-12-15 候选：RouteREPA router / AnisoFlow w / raw-state bypass
            if k.startswith("routers."):
                return True
            # 2026-12-15 RouteREPA 重测：align scale 零初始化，旧 ckpt 缺失等价关闭
            if k.startswith("router_align_scale."):
                return True
            if k in {"aniso_w_raw", "raw_w", "raw_ga", "raw_gb"}:
                return True
            return k.endswith("alpha_a") or ".cond_impr." in k
        bad_missing = [k for k in missing if not _ok_missing(k)]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"[prod][fatal] ckpt 结构不匹配 missing={bad_missing[:6]} "
                f"unexpected={list(unexpected)[:6]}") from e
        print(f"[prod][warn] ckpt 缺 {len(missing)} 个新增参数（alpha_a / cond_impr），"
              f"已用初始化值补齐（零增量，等价旧路径）", flush=True)
    if "isara" in ck and ck["isara"]:
        isara.load_state_dict(ck["isara"], strict=True)
    if opt is not None and "optimizer" in ck:
        try:
            opt.load_state_dict(ck["optimizer"])
            print("[prod] optimizer state restored", flush=True)
        except Exception as e:
            try:
                opt.load_state_dict(_remap_opt_state_for_new_params(opt, ck["optimizer"]))
                print(f"[prod][warn] optimizer state partially restored "
                      f"(new params keep empty state): {type(e).__name__}", flush=True)
            except Exception as e2:
                print(f"[prod][warn] optimizer state skip: {e2}", flush=True)
    # P0-E 缺口修复：以前只保存不恢复。不恢复会让 resume 后第一批 noise 不同，
    # 严格复现实验直接失效。
    if ck.get("rng_state") is not None:
        try:
            torch.set_rng_state(ck["rng_state"])
            print("[prod] rng_state restored", flush=True)
        except Exception as e:
            print(f"[prod][warn] rng_state restore failed: {e}", flush=True)
    # 缓存/账本配对校验：不一致只 WARN，不阻断（缓存可有意升级），但必须可见。
    if expect_manifest is not None and ck.get("cache_manifest") is not None:
        old = ck["cache_manifest"]
        for key in ("text_index", "repa_index"):
            o = old.get(key) or []
            n = expect_manifest.get(key) or []
            if isinstance(o, dict):
                o = [o]
            if isinstance(n, dict):
                n = [n]
            os_ = [x.get("sha256") for x in o if isinstance(x, dict) and x.get("sha256")]
            ns_ = [x.get("sha256") for x in n if isinstance(x, dict) and x.get("sha256")]
            if os_ and ns_ and os_ != ns_:
                print(f"[prod][WARN] cache manifest mismatch {key}: "
                      f"ckpt={os_} now={ns_} "
                      f"(用新缓存续旧 ckpt，监督目标可能已变)", flush=True)
        if old.get("latent", {}).get("n") != expect_manifest.get("latent", {}).get("n"):
            print(f"[prod][WARN] latent count mismatch: "
                  f"ckpt={old.get('latent', {}).get('n')} "
                  f"now={expect_manifest.get('latent', {}).get('n')}", flush=True)
    meta = dict(rng_state=ck.get("rng_state"),
                loss_schedule=ck.get("loss_schedule"),
                scheduler_state=ck.get("scheduler_state"),
                cache_manifest=ck.get("cache_manifest"),
                ledger_snapshot=ck.get("ledger_snapshot"),
                precision=ck.get("precision"))
    out = (int(ck.get("step", 0)), ck.get("config"), ck.get("args"), meta)
    del ck
    trim_host_memory("after-load-ckpt")
    return out


# #28 DCT 频带项的失败告警去重标记（模块级，避免 main() 里用 global）
_FREQ_WARNED: list = []
# #67 等变投影的失败告警去重
_EQ_WARNED: list = []


def main():
    global DS1, TEXT_EMB, REPA_CACHE, DATA_LABEL
    global DATA_DIRS, TEXT_DIRS, REPA_DIRS, _TEXT_INDEX, _REPA_INDEX
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--until-step", type=int, default=0)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--out", default="outputs/ng_prod")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--keep-ckpt", type=int, default=2,
                    help="rolling ckpt retention; each ckpt ~7GB")
    ap.add_argument("--resume", default="")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--data-dir", default=str(DS1),
                    help="latent 池目录，逗号分隔可合并多池（b2+b3 共用一个账本）")
    ap.add_argument("--text-dir", default=str(TEXT_EMB),
                    help="文本嵌入目录，逗号分隔；按 stem 自动匹配")
    ap.add_argument("--repa-cache", default=str(REPA_CACHE),
                    help="REPA DINOv2 特征缓存目录，逗号分隔；按 stem 自动匹配")
    # 2026-12-15 用户硬规矩：每个素材最多用 4 遍；超了由外层脚本解码新素材。
    ap.add_argument("--max-passes", type=int, default=4)
    ap.add_argument("--checkpoint-every", type=int, default=2,
                    help="block checkpoint stride; 1=every layer (lower activation memory)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--isara-weight", type=float, default=0.20)
    ap.add_argument("--isara-level", choices=["full", "lite", "off"], default="full",
                    help="full=iREPA+TRD+GPA+CREPA; lite=iREPA+TRD (cheaper); off=disabled")
    ap.add_argument("--huber-delta", type=float, default=1.0,
                    help="MUPA 真Huber δ；>1 拓宽二次区，补 velocity 幅度（默认1=原口径）")
    # ---- 离线教师蒸馏（残差旁支）：教师模型不进显存，只读预生成 target ----
    ap.add_argument("--teacher-targets", default="",
                    help="离线教师 target 根目录（含 video/{stem}.pt 与/或 semantic.pt）；"
                         "空=纯 NSPH-V，不启用蒸馏")
    ap.add_argument("--teacher-window", type=int, default=1000,
                    help="λ 退火窗口（相对接入步）；窗口结束后教师彻底退场")
    ap.add_argument("--teacher-lam", type=float, default=0.15,
                    help="蒸馏项峰值权重 λ_max，余弦退火到 0")
    ap.add_argument("--teacher-video-w", type=float, default=1.0,
                    help="画面教师（WAN2.2）在蒸馏项内的相对权重")
    ap.add_argument("--teacher-sem-w", type=float, default=0.3,
                    help="语义教师（URSA-0.6B）在蒸馏项内的相对权重")
    ap.add_argument("--sigma-schedule",
                    choices=["legacy", "balanced", "balanced_ln"], default="legacy",
                    help="legacy=原40/15/20/25；balanced=提高高噪档占比（但会被 "
                         "NG_TS_LOGITNORMAL 绕过）；balanced_ln=logit-normal 与 4 档 "
                         "均匀 50/50 混合，保证满噪档保底覆盖（2026-12-14 推荐）")
    ap.add_argument("--recipe", choices=["v2", "legacy"], default="v2",
                    help="v2=按分阶段损失调度（0/300/1000/2000/5000）切 iSARA 等级与权重；"
                         "legacy=固定 --isara-level/--isara-weight")
    ap.add_argument("--from-scratch", action="store_true",
                    help="显式声明从随机初始化开始；与 --resume 互斥，防误续旧 ckpt")
    ap.add_argument("--lr-schedule", choices=["none", "cosine", "warmup_cosine"],
                    default="none",
                    help="none=恒定 LR；cosine=到 until 步余弦退火到 10%%；"
                         "warmup_cosine=线性预热到 --warmup-steps 再余弦退火")
    ap.add_argument("--warmup-steps", type=int, default=300,
                    help="warmup_cosine 的线性预热步数（从 lr*0.01 线性升到 lr），按全局步数计")
    ap.add_argument("--total-steps", type=int, default=0,
                    help="★ 余弦退火的绝对计划总步数（全局步数口径）。"
                         "0=退回旧口径（until-start_step，续训会重算周期，已证实错误）。"
                         "续训必须显式传计划总步数，例如 6000；warmup 也按全局步数。"
                         "回滚：不传此参数（旧行为）")
    ap.add_argument("--gpu-frac", type=float, default=0.86,
                    help="hard per-process GPU memory fraction (0.86 -> ~18.4GB of 21.5GB)")
    ap.add_argument("--ram-sys-frac", type=float, default=0.86,
                    help="abort if host RAM used exceeds this fraction")
    ap.add_argument("--ram-rss-cap", type=float, default=20.0,
                    help="abort if this process RSS exceeds N GB")
    args = ap.parse_args()
    assert torch.version.hip, "Windows ROCm box only"

    # ---- 数据源绑定（支持 b2+b3 合并）：必须在 build_sampler / load_one 之前生效 ----
    DATA_DIRS = split_dirs(args.data_dir)
    TEXT_DIRS = split_dirs(args.text_dir)
    REPA_DIRS = split_dirs(args.repa_cache)
    DS1 = DATA_DIRS[0]
    TEXT_EMB = TEXT_DIRS[0]
    REPA_CACHE = REPA_DIRS[0]
    DATA_LABEL = "+".join(d.name for d in DATA_DIRS)
    for _p, _n in ([(d, "latent") for d in DATA_DIRS]
                   + [(d, "text") for d in TEXT_DIRS]
                   + [(d, "repa") for d in REPA_DIRS]):
        if not _p.exists():
            raise SystemExit(f"[prod][fatal] {_n} 目录不存在: {_p}")
    _TEXT_INDEX = index_dirs(TEXT_DIRS)
    _REPA_INDEX = index_dirs(REPA_DIRS)
    _data_files = [p for d in DATA_DIRS for p in d.glob("*.pt")]
    _miss_t = [p.name for p in _data_files if p.stem not in _TEXT_INDEX]
    _miss_r = [p.name for p in _data_files if p.stem not in _REPA_INDEX]
    print(f"[prod] pool merged: data={[d.name for d in DATA_DIRS]} "
          f"n={len(_data_files)} text_index={len(_TEXT_INDEX)} "
          f"repa_index={len(_REPA_INDEX)} missing_text={len(_miss_t)} "
          f"missing_repa={len(_miss_r)}", flush=True)
    if _miss_t or _miss_r:
        print(f"[prod][WARN] 缺文本样例={_miss_t[:3]} 缺REPA样例={_miss_r[:3]}", flush=True)

    # ---- hard resource caps: never crash the host ----
    apply_gpu_cap(args.gpu_frac)
    guard = RamGuard(sys_frac=args.ram_sys_frac, rss_cap_gb=args.ram_rss_cap, every=5)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ledger = args.ledger or str(out / "ledger.json")
    until = args.until_step or args.steps
    cfg = NextGenConfig()
    # real b2 latent native shape: (B,48,4,28,48); patch (1,2,2) -> nf=2,nh=14,nw=24
    cfg.in_channels = 48
    cfg.patch_t, cfg.patch_h, cfg.patch_w = 1, 2, 2
    cfg.mupa_nsh_on = True
    cfg.mupa_huber_delta = float(args.huber_delta)   # 补幅度：拓宽Huber二次区
    cfg.r4_blapo = True
    cfg.selective_checkpoint = True
    cfg.checkpoint_every = max(1, int(args.checkpoint_every))

    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda", 0)
    print("[prod] building NextGenDualStrand...", flush=True)
    model = NextGenDualStrand(cfg).to(device=device, dtype=torch.bfloat16)
    # 2026-12-15 BF16 亚 ULP 更新修复：候选参数与 RMSNorm/LayerNorm weight 保留
    # FP32 主副本（前向入口 cast 回 bf16）。不改变主干其余 3.49B 参数的精度。
    _n_prom = model.promote_precision_params() if hasattr(model, "promote_precision_params") else 0
    if _n_prom:
        print(f"[prod][precision] promoted {_n_prom} tensors to FP32 master "
              f"(candidates + norm weights; rollback PYRAGATE_NG_NORM_FP32=0)", flush=True)
    model.train()
    isara = NextGenISARA(d_model=cfg.hidden_dim, d_repa=D_REPA,
                         text_dim=cfg.text_dim,
                         patch_size=(cfg.patch_t, cfg.patch_h, cfg.patch_w)).to(
                             device=device, dtype=torch.bfloat16)
    loss_fn = MUPANSH(cfg).to(device=device)
    # 2026-12-14 MSS：固定 Haar 多尺度监督（零参数）+ InfoNoise 采样分配（纯 host）
    from nextgen.training.mss import MultiScaleSupervision
    from nextgen.training.info_noise import InfoNoise
    from nextgen.training.layout_loss import LayoutLoss
    from nextgen.training.patch_var import PatchVarLoss
    from nextgen.training.dispersive import (disp_enabled as _disp_enabled,
                                             disp_lambda as _disp_lam,
                                             dispersive_loss as _dispersive_loss)
    from nextgen.training.xpred_aux import XPredAux
    from nextgen.training.gradstruct_aux import GradStructAux
    from nextgen.training.bandac_aux import BandAutocorrAux
    mss_fn = MultiScaleSupervision(cfg).to(device=device)
    info_noise = InfoNoise(cfg)
    layout_fn = LayoutLoss(cfg)
    patchvar_fn = PatchVarLoss(cfg)
    # 2026-12-15 高噪段 x-pred 辅助（默认关，PYRAGATE_NG_XPRED_AUX=1 开）
    xpred_fn = XPredAux()
    # 2026-12-15 高频空间结构一致性（默认关，PYRAGATE_NG_GRADSTRUCT=1 开）
    gradstruct_fn = GradStructAux()
    # 2026-12-16 高频子带空间自相关（默认关，PYRAGATE_NG_BANDAC=1 开）
    bandac_fn = BandAutocorrAux()
    print(f"[prod] S3R on={getattr(cfg, 's3r_on', True)} "
          f"MSS on={mss_fn.on} w={mss_fn.w} InfoNoise={info_noise.report()} "
          f"Dispersive on={_disp_enabled()} lambda={_disp_lam():.3f} "
          f"Layout on={layout_fn.on} lambda={layout_fn.lam} "
          f"PatchVar on={patchvar_fn.on} lambda={patchvar_fn.lam} "
          f"XPred on={xpred_fn.on} u>={xpred_fn.u_min} w={xpred_fn.weight} "
          f"GradStruct on={gradstruct_fn.on} u>={gradstruct_fn.u_min} w={gradstruct_fn.weight} "
          f"BandAC on={bandac_fn.on} u>={bandac_fn.u_min} w={bandac_fn.weight} bands={bandac_fn.bands} "
          "(PYRAGATE_NG_XPRED_AUX=1 / PYRAGATE_NG_GRADSTRUCT=1 / PYRAGATE_NG_BANDAC=1 to enable)",
          flush=True)
    params = list(model.parameters()) + list(isara.parameters())
    opt_name, opt = make_optimizer_local(params, cfg, model, lr=args.lr)

    start_step = 0
    cur_manifest = build_cache_manifest(DATA_DIRS, TEXT_DIRS, REPA_DIRS)
    if args.from_scratch and args.resume:
        raise SystemExit("[prod][fatal] --from-scratch 与 --resume 互斥")
    if args.from_scratch:
        print("[prod] FROM SCRATCH: 随机初始化，不继承任何热启动权重；账本应为空", flush=True)
    if args.resume:
        start_step, ck_cfg, _, ck_meta = load_ckpt(
            args.resume, model, isara, opt, device, expect_manifest=cur_manifest)
        print(f"[prod] resumed from step={start_step}", flush=True)
        if ck_meta.get("loss_schedule"):
            print(f"[prod] ckpt loss_schedule={ck_meta['loss_schedule']}", flush=True)
        if ck_meta.get("ledger_snapshot"):
            print(f"[prod] ckpt ledger={ck_meta['ledger_snapshot']}", flush=True)
    if args.lr_schedule == "none":
        # 2026-12-15：load_ckpt 的 opt.load_state_dict 会恢复 ckpt 里的 param_group lr，
        # 覆盖命令行 --lr。恒定 lr 模式必须显式覆盖，否则 --lr 测试无效。
        for g in opt.param_groups:
            g["lr"] = float(args.lr)
        print(f"[prod] lr_schedule=none -> constant lr={args.lr:.2e} "
              f"(overrides restored param_group lr)", flush=True)
    if until <= start_step:
        raise ValueError(f"[prod][fatal] until_step({until}) <= resume_step({start_step})；"
                         f"续训时 --steps 必须是目标总步数（如从2000续到5000传 --steps 5000）")
    log_switches(cfg, args, opt_name, model, isara)
    print(f"[prod] recipe={args.recipe} stage0={sched.describe(0)}", flush=True)
    print(f"[prod] cache_manifest={json.dumps(cur_manifest, ensure_ascii=False)}", flush=True)

    lr_sched = None
    if args.lr_schedule in ("cosine", "warmup_cosine"):
        # warmup_cosine：线性预热（lr*0.01 -> lr，持续 warmup_steps）再余弦退火到 10%。
        # 为什么必须预热：3.49B 从零训练，冷启动期梯度方向不准，直接用 lr=2.5e-4
        # 会让前几十步把 patch embed / out_proj 打乱；而 lr=1e-4 恒定 + 600 步
        # 又走不出初始态（实测 cos(v,t)=0.22，模型约等于输出零）。
        # LambdaLR 的乘子作用于 opt 的初始 lr。
        if args.lr_schedule == "warmup_cosine":
            _wu = max(1, int(args.warmup_steps))
            # ★ 2026-12-14 修正：余弦周期必须绑定「绝对计划总步数」，不能是本会话
            #   剩余步数。旧代码 `_total = until - start_step`，而 load_state_dict()
            #   恢复的 last_epoch 是全局步数（例如 4500）——于是
            #   p = (4500-300)/(1500-300) = 3.5 被 clamp 到 1，整个续训会话都
            #   停在 eta_min=2.5e-5（基础 lr 的 1/10）。实测 step6000 ckpt 的
            #   scheduler_state 就是 last_epoch=6000 / _last_lr=2.5e-05。
            #   这与 loss 在 4000 步后走平 2000 步吻合。
            #   传 --total-steps 6000 使用全局口径；不传则保留旧行为（可回滚）。
            # 优先用显式 --total-steps；否则从 ckpt 自动继承上次写入的计划总步数；
            # 两者都没有才退回旧的 SESSION 口径（可回滚）。
            _plan = int(args.total_steps) if args.total_steps > 0 else 0
            if _plan <= 0 and args.resume:
                try:
                    _plan = int(ck_meta.get("planned_total_steps") or 0)
                except (TypeError, ValueError):
                    _plan = 0
            _total = max(1, _plan if _plan > 0 else until - start_step)
            _eta = 0.1
            _global = _plan > 0

            def _lr_lambda(s):
                # LambdaLR 传入的 s 就是 scheduler.last_epoch。
                # 恢复后它是全局步数，因此 warmup 与退火都按全局口径计算。
                g = int(s)
                if g < _wu:
                    return 0.01 + 0.99 * (g / _wu)
                p = min(1.0, (g - _wu) / max(1, _total - _wu))
                return _eta + (1.0 - _eta) * 0.5 * (1.0 + math.cos(math.pi * p))

            lr_sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
            print(f"[prod] lr_schedule=warmup_cosine lr={args.lr:.2e} "
                  f"warmup={_wu} total={_total} eta_min={args.lr * _eta:.2e} "
                  f"basis={'GLOBAL(--total-steps)' if _global else 'SESSION(legacy)'}",
                  flush=True)
        else:
            _plan = int(args.total_steps) if args.total_steps > 0 else 0
            if _plan <= 0 and args.resume:
                try:
                    _plan = int(ck_meta.get("planned_total_steps") or 0)
                except (TypeError, ValueError):
                    _plan = 0
            _tmax = max(1, _plan if _plan > 0 else until - start_step)
            lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=_tmax, eta_min=args.lr * 0.1)
            print(f"[prod] lr_schedule=cosine T_max={_tmax} "
                  f"eta_min={args.lr * 0.1:.2e} "
                  f"basis={'GLOBAL(--total-steps)' if _plan > 0 else 'SESSION(legacy)'}",
                  flush=True)
        if args.resume:
            _ss = ck_meta.get("scheduler_state")
            if _ss:
                try:
                    lr_sched.load_state_dict(_ss)
                    print("[prod] lr_scheduler state restored", flush=True)
                except Exception as e:
                    print(f"[prod][warn] lr_scheduler restore failed: {e}", flush=True)

    # ---- 离线教师蒸馏（残差旁支）：教师模型不加载，只读预生成 target ----
    teacher = None
    if args.teacher_targets:
        teacher = TeacherTargetStore(
            args.teacher_targets, window=args.teacher_window, start_step=start_step,
            lam_max=args.teacher_lam, video_w=args.teacher_video_w,
            sem_w=args.teacher_sem_w, device=device)
        if not teacher.enabled:
            print(f"[prod][teacher] WARN 目录无可用 target，已关闭: {args.teacher_targets}",
                  flush=True)
            teacher = None
        else:
            print(f"[prod][teacher] video={teacher.has_video} "
                  f"semantic={teacher.has_semantic} window={args.teacher_window} "
                  f"lam_max={args.teacher_lam} start_step={start_step}"
                  f"（λ 按相对步余弦退火，窗口结束即退场）", flush=True)
    else:
        print("[prod][teacher] off（纯 NSPH-V，无蒸馏项）", flush=True)

    sampler = build_sampler(ledger, args.max_passes, args.seed)
    print(f"[prod] sampler files={len(sampler.files) if hasattr(sampler, 'files') else '?'} "
          f"ledger={ledger} issued={getattr(sampler, 'issued', '?')}", flush=True)

    def _ck_extra(step_now):
        # planned_total_steps 必须随 ckpt 落盘：续训时 scheduler 的 lambda 闭包
        # 要用绝对总步数，不能拿「本次会话剩余步数」重算（已证实在 6000 步
        # 续训里把最后 1500 步的 lr 钉死在 eta_min）。
        return dict(loss_schedule=sched.weights(step_now),
                    scheduler_state=(lr_sched.state_dict() if lr_sched is not None else None),
                    planned_total_steps=(int(args.total_steps) if args.total_steps > 0
                                         else int(until)),
                    cache_manifest=cur_manifest,
                    ledger_snapshot=ledger_snapshot(ledger))

    # 同质 batch 分桶：按文件名前缀判断几何，避免一个 batch 内混 28x48 与 30x44。
    _buf: dict[str, list[str]] = {"b2": [], "b3": []}
    _exhausted = [False]

    def _pool_key(fpath: str) -> str:
        return "b2" if Path(fpath).stem.startswith("b2_") else "b3"

    def take_batch(n: int) -> list[str]:
        for key in ("b2", "b3"):
            if len(_buf[key]) >= n:
                out = _buf[key][:n]
                del _buf[key][:n]
                return out
        while not _exhausted[0]:
            try:
                f = sampler.next_file()
            except SystemExit:
                _exhausted[0] = True
                break
            _buf[_pool_key(f)].append(f)
            for key in ("b2", "b3"):
                if len(_buf[key]) >= n:
                    out = _buf[key][:n]
                    del _buf[key][:n]
                    return out
        for key in ("b2", "b3"):
            if _buf[key]:
                out = _buf[key]
                _buf[key] = []
                return out
        return []

    # sigma 采样（legacy 40/15/20/25；balanced 提高高噪档占比）
    cuts = (0.40, 0.55, 0.75) if args.sigma_schedule == "legacy" else (0.20, 0.40, 0.65)
    # 2026-12-14 InfoNoise：4 档均匀路径的 cuts 由 info_noise 动态提供（默认开）。
    # logit-normal 主路径不变，避免一次改动两个采样机制；窗口结束才更新分布。
    _INFO_ON = bool(getattr(cfg, "info_noise_on", True)) and info_noise.on

    # #8 时间步采样改 logit-normal（SD3 式）。动机：4 档均匀在 σ→0 和 σ→1 两端
    # 浪费预算（两端对生成质量贡献小），而中段是可学区间。
    #
    # ★★★ 2026-12-14 实测纠正（这是 1500 步采样出噪声的真正根因）：
    #   原默认 m=+0.30, s=0.90 实测分布是
    #     低噪[0,0.3) 10.0%  中噪[0.3,0.7) 62.8%  高噪[0.7,0.95) 27.0%  满噪[0.95,1] 0.2%
    #     P(σ>0.9) = 1.76%
    #   而采样必须从 σ=1.0 出发。teacher-forcing 实测（step1500 ckpt）：
    #     sigma0=0.15 rel_err=0.275 cos=0.962   ← 低噪区学得很好
    #     sigma0=0.50 rel_err=0.882 cos=0.706
    #     sigma0=0.85 rel_err=1.521 cos=0.349   ← 崩
    #     sigma0=1.00 rel_err=1.943 cos=0.082   ← 完全崩
    #   ⇒ 模型在 σ≈1 区域从未获得足够监督，采样起点就崩，后面全是噪声。
    #   另一个后果：`--sigma-schedule balanced` 的 cuts 被这条分支完全绕过，
    #   等于命令行开关静默失效（违反「开关必须真实生效」硬规矩）。
    #
    # 修正（三条都做）：
    #   1) 默认 m 从 +0.30 改为 -0.60：把质量移到高噪端。
    #   2) s 从 0.90 改为 1.20：加宽尾部，让 σ→1 有真实覆盖。
    #   3) 新增 `--sigma-schedule balanced_ln`：logit-normal 与 4 档均匀按 50/50 混合，
    #      保证每档都有保底覆盖（尤其满噪档），不再依赖正态尾部的偶然采样。
    #   回滚：NG_TS_LOGITNORMAL=0（回到纯 4 档均匀）。
    try:
        from .improvements import logit_normal_sigma as _lns  # noqa: F401
        from .improvements import on as _on8
        _LN = _on8("NG_TS_LOGITNORMAL", "1")
        _LN_M = float(os.environ.get("NG_TS_LN_M", "-0.60"))
        _LN_S = float(os.environ.get("NG_TS_LN_S", "1.20"))
    except Exception:  # noqa: BLE001
        _LN, _LN_M, _LN_S = False, 0.0, 1.0
    # 是否把 logit-normal 与 4 档均匀混合（balanced_ln）
    _LN_MIX = _LN and (args.sigma_schedule == "balanced_ln")

    def _sigma_for(step_i: int, a_i: int) -> float:
        # 2026-12-14 InfoNoise：开启时直接接管采样（否则默认 logit-normal 绕过）。
        if _INFO_ON:
            return info_noise.sample(step_i, a_i, seed=int(args.seed))
        if _LN_MIX:
            # 50/50：偶数 micro-step 走 4 档均匀（保底覆盖），奇数走 logit-normal
            if (step_i + a_i) % 2 == 0:
                r = random.Random(step_i * 53 + a_i * 11 + 5).random()
                if r < cuts[0]: return random.Random(step_i * 7 + 1).uniform(0, 0.3)
                if r < cuts[1]: return random.Random(step_i * 7 + 2).uniform(0.3, 0.7)
                if r < cuts[2]: return random.Random(step_i * 7 + 3).uniform(0.7, 0.95)
                return random.Random(step_i * 7 + 4).uniform(0.95, 1.0)
        if _LN:
            # 用 Box-Muller 从两个确定性均匀数生成正态，保证可复现
            u1 = random.Random(step_i * 61 + a_i * 7 + 1).random()
            u2 = random.Random(step_i * 67 + a_i * 7 + 2).random()
            z = math.sqrt(-2.0 * math.log(max(u1, 1e-9))) * math.cos(2.0 * math.pi * u2)
            return float(1.0 / (1.0 + math.exp(-(_LN_M + _LN_S * z))))
        if a_i == 0:
            r = random.Random(step_i + args.seed).random()
            if r < cuts[0]: return random.Random(step_i * 7 + 1).uniform(0, 0.3)
            if r < cuts[1]: return random.Random(step_i * 7 + 2).uniform(0.3, 0.7)
            if r < cuts[2]: return random.Random(step_i * 7 + 3).uniform(0.7, 0.95)
            return random.Random(step_i * 7 + 4).uniform(0.95, 1.0)
        r = random.Random(step_i * 31 + a_i).random()
        if r < cuts[0]: return random.Random(step_i * 37 + a_i).uniform(0.0, 0.3)
        if r < cuts[1]: return random.Random(step_i * 41 + a_i).uniform(0.3, 0.7)
        if r < cuts[2]: return random.Random(step_i * 43 + a_i).uniform(0.7, 0.95)
        return random.Random(step_i * 47 + a_i).uniform(0.95, 1.0)

    dts, losses = [], []
    done_step = start_step
    t_start = time.perf_counter()
    # 阶段 6 #67 等变投影的节流参数（默认开、每 200 步、strength 0.1 部分混合）
    _eq_on = os.environ.get("NG_EQUIV_GROUP", "1").strip().lower() not in (
        "0", "false", "off", "no")
    try:
        _eq_every = max(1, int(os.environ.get("NG_EQUIV_EVERY", "200")))
    except ValueError:
        _eq_every = 200
    for step in range(start_step, until):
        guard.check(step, "loop-top")
        # 分阶段配方：iSARA 等级/权重按 step 切换（v2）；legacy 固定用命令行值。
        _stage = sched.stage_of(step)
        _isara_level = args.isara_level if args.recipe == "legacy" else _stage.isara_level
        _isara_scale = 1.0 if args.recipe == "legacy" else _stage.isara_scale
        # 同质 batch：b2/b3 空间尺寸不同（28x48 vs 30x44），一个 batch 内只放同一几何。
        # 抽样仍来自合并账本的同一条 shuffle 序列，只是按文件名前缀分桶，
        # 保证每条素材最多 max_passes 次、且不会因为跨池拼 batch 而浪费样本。
        files = take_batch(args.micro_batch)
        if not files:
            print(f"[prod] 数据池耗尽，提前在 step={step} 收尾", flush=True)
            break
        latents, texts = [], []
        for fpath in files:
            lat, txt, _fp = load_one(fpath, device)
            latents.append(lat); texts.append(txt)
        x0 = torch.cat(latents, dim=0)
        text = torch.stack(texts).unsqueeze(1).expand(-1, 4, -1).contiguous()
        sv = _sigma_for(step, 0)
        sigma = torch.full((x0.shape[0],), sv, device=device, dtype=torch.float32)
        xt, target = straight_path(x0, torch.randn_like(x0), sigma)

        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        total_loss = None
        distill_info = dict(lam=0.0, video=0.0, sem=0.0, active=False)
        for _a in range(args.accum):
            if _a > 0:
                _files = take_batch(args.micro_batch)
                if not _files:
                    break
                _lats, _txts = [], []
                for _fp in _files:
                    _lat, _txt, _ = load_one(_fp, device)
                    _lats.append(_lat); _txts.append(_txt)
                _x0 = torch.cat(_lats, dim=0)
                _text = torch.stack(_txts).unsqueeze(1).expand(-1, 4, -1).contiguous()
                _sv = _sigma_for(step, _a)
                _sigma = torch.full((_x0.shape[0],), _sv, device=device,
                                    dtype=torch.float32)
                _xt, _target = straight_path(_x0, torch.randn_like(_x0), _sigma)
            else:
                _x0, _text, _sigma, _xt, _target, _files = x0, text, sigma, xt, target, files
            v, info = model(_xt, _sigma, text_emb=_text, return_info=True)
            mupa_out = loss_fn(v.float(), _target.float(), _sigma)
            loss = mupa_out.total
            # 2026-12-14 MSS：固定 Haar 多尺度监督（复用 MUPA 逐样本尺度 s_i）
            if mss_fn.on:
                _mss, _mss_detail = mss_fn(v, _target, mupa_out.scale,
                                           want_detail=(step % 200 == 0))
                if _mss is not None:
                    loss = loss + _mss
                    if _mss_detail and _a == 0:
                        _ds = " ".join(f"{k}={v:.5f}" for k, v in _mss_detail.items())
                        print(f"[prod][mss] step {step} {_ds}", flush=True)
            # 2026-12-15 x-pred 高噪段辅助：x0hat=x_u-u·v，权重1/u²，只在 u>=0.7。
            # 默认关；开时给高噪段速度场一个显式的空间结构目标（对抗条件均值收缩）。
            if xpred_fn.on:
                _xloss, _xdetail = xpred_fn(v, _xt, _x0, _sigma,
                                            want_detail=(step % 200 == 0))
                if _xloss is not None:
                    loss = loss + _xloss
                    if _a == 0 and _xdetail:
                        _ds = " ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in _xdetail.items())
                        print(f"[prod][xpred] step {step} {_ds}", flush=True)
            # 2026-12-15 高频空间结构一致性：∇_HW x0hat ≈ ∇_HW x0，
            # 逼 patch 内高频有边缘/纹理结构，而非随机噪声（因果实验已证此为成像关键）。
            if gradstruct_fn.on:
                _gloss, _gdetail = gradstruct_fn(v, _xt, _x0, _sigma,
                                                 want_detail=(step % 200 == 0))
                if _gloss is not None:
                    loss = loss + _gloss
                    if _a == 0 and _gdetail:
                        _ds = " ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in _gdetail.items())
                        print(f"[prod][gradstruct] step {step} {_ds}", flush=True)
            # 2026-12-16 高频子带空间自相关：约束 x0hat 的 LH/HL 子带自相关≈真图，
            # 直接针对四频带诊断的高频自相关恢复率仅 1.6%（低频 87%）。
            if bandac_fn.on:
                _bloss, _bdetail = bandac_fn(v, _xt, _x0, _sigma,
                                             want_detail=(step % 200 == 0))
                if _bloss is not None:
                    loss = loss + _bloss
                    if _a == 0 and _bdetail:
                        _ds = " ".join(f"{k}={v:.5f}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in _bdetail.items())
                        print(f"[prod][bandac] step {step} {_ds}", flush=True)
            # 2026-12-14 晚 LayoutLoss：主干 token 空间布局对齐真 patch。
            # 诊断依据是 σ=1 主干 layout_corr≈0.01 而输出头低噪可达 0.907。
            if layout_fn.on:
                _lloss, _ldetail = layout_fn(
                    info.get("isara_tap"), _x0, _sigma,
                    want_detail=(step % 200 == 0))
                if _lloss is not None:
                    loss = loss + _lloss
                    if _a == 0 and _ldetail:
                        _ds = " ".join(f"{k}={v:.5f}" for k, v in _ldetail.items())
                        print(f"[prod][layout] step {step} {_ds}", flush=True)
            # 2026-12-14 晚 PatchVarLoss：patch 内/间方差比配平。
            if patchvar_fn.on:
                _pvloss, _pvdetail = patchvar_fn(
                    _xt, v, _x0, _sigma, want_detail=(step % 200 == 0))
                if _pvloss is not None:
                    loss = loss + _pvloss
                    if _a == 0 and _pvdetail:
                        _ds = " ".join(f"{k}={v:.5f}" for k, v in _pvdetail.items())
                        print(f"[prod][patchvar] step {step} {_ds}", flush=True)
            # 2026-12-14 Dispersive Loss（arXiv 2506.09027）：教师无关的表示正则。
            # 对症 out_proj 跨位置梯度余弦 0.79 的表征塌缩；零参数、开销可忽略。
            # 独立于 iSARA：用 info['disp_tap']，回滚 NEXTGEN_ISARA 仍生效。
            if _disp_enabled():
                _dtap = info.get("disp_tap")
                if _dtap is not None:
                    _dloss, _ddetail = _dispersive_loss(_dtap)
                    loss = loss + _dloss
                    if _a == 0 and step % 200 == 0:
                        _ds = " ".join(f"{k}={v:.5f}" for k, v in _ddetail.items()
                                       if isinstance(v, (int, float)))
                        print(f"[prod][disp] step {step} {_ds}", flush=True)
            if isara_enabled():
                is_loss, _st = isara(info, _x0, _text, _sigma, _files[0],
                                     repa_dir_for(_files[0]), step,
                                     weight=args.isara_weight * _isara_scale,
                                     trd_weight=1.0, warmup=50,
                                     level=_isara_level)
                loss = loss + is_loss
            # ---- 阶段 3：loss hook（统一入口，见 nextgen/improvements/losses.py）----
            # 每一项有独立开关与独立权重，失败会告警一次（不再静默），
            # 并且每 200 步打印各项数值 —— 日志能自证"它真的在算"。
            # ★ 历史教训：#28 DCT 频带项原来用裸 `except: pass`，而 `_dct_mat`
            #   少一行 `import math`，导致它每一步都抛 NameError 被吞掉，
            #   20 步 A/B 里这一项**从未执行**却显示开关为 ON。
            try:
                from .improvements import losses as _losses
                _lh_total, _lh_detail = _losses.collect(
                    info, model, v, _target, want_detail=(step % 200 == 0))
                if _lh_total is not None:
                    loss = loss + _lh_total
                if _lh_detail:
                    _ds = " ".join(f"{k}={v:.5f}" for k, v in _lh_detail.items())
                    print(f"[prod][loss-hook] step {step} {_ds}", flush=True)
            except Exception as _e:  # noqa: BLE001
                if not _FREQ_WARNED:
                    _FREQ_WARNED.append(1)
                    print(f"[prod][warn] loss-hook 未生效（后续不再提示）: "
                          f"{type(_e).__name__}: {_e}", flush=True)
            # ---- 离线教师蒸馏项（残差旁支）----
            # 教师 target 按文件 stem 对齐当前 micro-batch，不是按 step 乱取；
            # λ 已乘在蒸馏项内，NSPH-V 基础目标不受影响。
            if teacher is not None:
                _stems = [Path(_fp).stem for _fp in _files]
                _s_view = _sigma.detach().float().reshape(
                    -1, *([1] * (_xt.dim() - 1))).to(_xt.dtype)
                _x0s = _xt - _s_view * v
                _vt = teacher.video_targets(_stems, device, _x0s.dtype)
                _stg = teacher.semantic_targets(_stems, device, torch.float32)
                _ss = None
                if _stg is not None:
                    _ps = info.get("flc", {}).get("pra_state")
                    if torch.is_tensor(_ps):
                        _ss = _ps.float().reshape(_ps.shape[0], -1)
                _dl, distill_info = teacher.distill_loss(step, _x0s, _vt, _ss, _stg)
                loss = loss + _dl
            loss = loss / args.accum
            total_loss = loss if total_loss is None else total_loss + loss
        total_loss.backward()
        torch.cuda.synchronize(device)
        opt.step()
        if lr_sched is not None:
            lr_sched.step()
        # ---- 阶段 6 #67：周期性等变投影（Reynolds / D4）----
        # 用周期投影而不是每步算：投影是权重上的操作，与计算图无关，
        # 每步做纯属浪费；每 NG_EQUIV_EVERY 步做一次，摊销成本为 0。
        # 默认 strength=0.1 的**部分**混合，不是硬约束（视频 latent 没有严格 D4 对称性）。
        if _eq_on and step % _eq_every == 0:
            try:
                from .improvements.equiv import project_all as _eq_proj
                print(f"[prod] {_eq_proj(model)}", flush=True)
            except Exception as _e:  # noqa: BLE001
                if not _EQ_WARNED:
                    _EQ_WARNED.append(1)
                    print(f"[prod][warn] #67 等变投影未生效: "
                          f"{type(_e).__name__}: {_e}", flush=True)
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        step_loss = float(total_loss.detach())
        dts.append(dt); losses.append(step_loss)
        # 2026-12-14 InfoNoise：只读已有 step_loss（无新同步/反传），窗口结束更新分布
        if _INFO_ON:
            info_noise.observe(sv, step_loss)
            if info_noise.should_update(step):
                _ind = info_noise.update()
                if _ind:
                    print(f"[prod][info-noise] step {step} probs={_ind['info_noise_probs']} "
                          f"means={_ind['info_noise_means']}", flush=True)
        trd_now = float(isara.last_stats.get("trd", 0)) if isara_enabled() else 0.0
        guard.check(step, "post-step")
        if step % 10 == 0 or step == start_step:
            # 幅度诊断：pred/target 范数比。目标应→1；之前只有0.28-0.57导致生成全噪点。
            # 纯统计，detach、不同步（只用 .item() 一次在最终日志点，符合每步≤1同步）。
            with torch.no_grad():
                vr = float(torch.linalg.vector_norm(v.float()).item()) / max(
                    float(torch.linalg.vector_norm(target.float()).item()), 1e-8)
            print(f"[step {step}] loss={step_loss:.6f} dt={dt:.3f}s "
                  f"isara_trd={trd_now:.5f} amp={vr:.3f} sigma={sv:.3f} "
                  f"stage={_stage.name if args.recipe == 'v2' else 'legacy'} "
                  f"isara={_isara_level}x{_isara_scale:.2f}"
                  + (f" t_lam={distill_info.get('lam', 0.0):.4f}"
                     f" t_vid={distill_info.get('video', 0.0):.4f}"
                     f" t_sem={distill_info.get('sem', 0.0):.4f}"
                     if teacher is not None else ""), flush=True)
        if args.save_every > 0 and (step + 1) % args.save_every == 0 and step + 1 < until:
            save_ckpt(out / f"ckpt/backbone_step{step + 1}.pt",
                      model, isara, opt, step + 1, cfg, args, step_loss,
                      extra=_ck_extra(step + 1))
        del total_loss, v, xt, target, x0, text, latents, texts, files
        done_step = step + 1
    save_ckpt(out / f"ckpt/backbone_step{done_step}.pt",
              model, isara, opt, done_step, cfg, args, losses[-1] if losses else 0.0,
              extra=_ck_extra(done_step))
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[prod] DONE steps={done_step - start_step} median_dt="
          f"{statistics.median(dts) if dts else 0:.3f}s "
          f"wall={(time.perf_counter() - t_start) / 60:.1f}min "
          f"peak_alloc={peak_gb:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
