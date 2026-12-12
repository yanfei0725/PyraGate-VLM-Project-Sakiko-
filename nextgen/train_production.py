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
from nextgen.resource_guard import RamGuard, apply_gpu_cap  # noqa: E402

DS1 = _ROOT / "model" / "latents_pool_b2_20261203"
TEXT_EMB = _ROOT / "model" / "text_emb_umt5_4096_2200_ssc"
REPA_CACHE = _ROOT / "cache" / "repa_dino_b2_20261204"
# B2/B3 两套池子布局不同：B3 的文本在 model/text_pool_b3_*（同 key "text_emb"），
# REPA 在 cache/repa_dino_b3_*。默认仍是 B2，--data-dir/--text-dir/--repa-cache 覆盖。
DATA_LABEL = "latents_pool_b2_20261203"
D_REPA = 384                     # DINOv2 repa cache feature dim (feature (3,256,384))
SEED = 20261212


def _env_on(name: str, default: bool = True) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() not in {"0", "false", "no", "off"}


def straight_path(x0, noise, sigma):
    s = sigma.view(-1, *([1] * (x0.dim() - 1))).to(x0.dtype)
    return (1 - s) * x0 + s * noise, noise - x0


def log_switches(cfg, args, opt_name, model=None):
    print("[prod] === enabled report ===", flush=True)
    print(f"[prod] model=NextGenDualStrand params~3.49B shape/micro={args.micro_batch} "
          f"in_channels={cfg.in_channels} patch=({cfg.patch_t},{cfg.patch_h},{cfg.patch_w})",
          flush=True)
    print(f"[prod] optimizer={opt_name} accum={args.accum} effective_batch="
          f"{args.micro_batch * args.accum}", flush=True)
    print(f"[prod] isara={isara_enabled()} level={args.isara_level} "
          "(full=iREPA+TRD+GPA+CREPA / lite=iREPA+TRD / off; rollback NEXTGEN_ISARA=0)",
          flush=True)
    print(f"[prod] loss=MUPA-NSH-TD on={cfg.mupa_nsh_on} (rollback PYRAGATE_NG_MUPA_NSH=0)",
          flush=True)
    print(f"[prod] ckpt_every={cfg.checkpoint_every} selective={cfg.selective_checkpoint} "
          f"grad_checkpoint={cfg.grad_checkpoint}", flush=True)
    # 执行范式优化启用状态（2026-12-12）：默认新路径，env 可回滚
    _opbasis_paths = sorted({m.exec_path for m in model.modules()
                             if hasattr(m, "exec_path")}) if model is not None else []
    _scob_cat = any(getattr(m, "joint_cat", False) for m in model.modules()) if model is not None else False
    _layer_san = any(getattr(m, "layer_sanitize", False) for m in model.modules()) if model is not None else False
    print(f"[prod] exec_paths opbasis={_opbasis_paths} scob_joint_cat={_scob_cat} "
          f"layer_sanitize={_layer_san} str_cat="
          f"{os.environ.get('PYRAGATE_NG_STR_CAT','0')}", flush=True)
    print(f"[prod] data={DS1} text={TEXT_EMB} repa={REPA_CACHE}", flush=True)


def build_sampler(ledger_path, max_passes, seed):
    sys.path.insert(0, str(_ROOT / "model"))
    from sample_budget import PassLimitedSampler, load_ledger
    files = sorted(glob.glob(str(DS1 / "*.pt")))
    if not files:
        raise RuntimeError(f"[prod][fatal] 无 b2 latent: {DS1}")
    counts = load_ledger(ledger_path, files, max_passes)
    sampler = PassLimitedSampler(files, counts, max_passes, seed=seed,
                                 ledger_path=ledger_path, save_every=50,
                                 dataset=DATA_LABEL)
    return sampler


def load_one(fpath, device):
    obj = torch.load(fpath, map_location="cpu", weights_only=False)
    latent = obj["latent"].to(device=device, dtype=torch.bfloat16)  # (1,48,4,28,48)
    stem = Path(fpath).stem
    tpath = TEXT_EMB / f"{stem}.pt"
    tobj = torch.load(tpath, map_location="cpu", weights_only=False)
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


def save_ckpt(path, model, isara, opt, step, cfg, args, loss):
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
                  ledger=args.ledger, max_passes=args.max_passes),
        rng_state=torch.get_rng_state().cpu(), architecture="NextGenDualStrand+ISARA",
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


def load_ckpt(path, model, isara, opt, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    if "isara" in ck and ck["isara"]:
        isara.load_state_dict(ck["isara"], strict=True)
    if opt is not None and "optimizer" in ck:
        try:
            opt.load_state_dict(ck["optimizer"])
        except Exception as e:
            print(f"[prod][warn] optimizer state skip: {e}", flush=True)
    out = (int(ck.get("step", 0)), ck.get("config"), ck.get("args"))
    del ck
    trim_host_memory("after-load-ckpt")
    return out


def main():
    global DS1, TEXT_EMB, REPA_CACHE, DATA_LABEL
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
                    help="latent 池目录（B2: latents_pool_b2_20261203 / B3: latents_pool_b3_20261204）")
    ap.add_argument("--text-dir", default=str(TEXT_EMB),
                    help="文本嵌入目录（B2: text_emb_umt5_4096_2200_ssc / B3: text_pool_b3_20261204）")
    ap.add_argument("--repa-cache", default=str(REPA_CACHE),
                    help="REPA DINOv2 特征缓存目录")
    ap.add_argument("--max-passes", type=int, default=2)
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
    ap.add_argument("--sigma-schedule", choices=["legacy", "balanced"], default="legacy",
                    help="legacy=原40/15/20/25；balanced=提高高噪档占比，补sigma=1幅度")
    ap.add_argument("--gpu-frac", type=float, default=0.86,
                    help="hard per-process GPU memory fraction (0.86 -> ~18.4GB of 21.5GB)")
    ap.add_argument("--ram-sys-frac", type=float, default=0.86,
                    help="abort if host RAM used exceeds this fraction")
    ap.add_argument("--ram-rss-cap", type=float, default=20.0,
                    help="abort if this process RSS exceeds N GB")
    args = ap.parse_args()
    assert torch.version.hip, "Windows ROCm box only"

    # ---- 数据源绑定（B2 / B3 两套池子）：必须在 build_sampler / load_one 之前生效 ----
    DS1 = Path(args.data_dir)
    TEXT_EMB = Path(args.text_dir)
    REPA_CACHE = Path(args.repa_cache)
    DATA_LABEL = DS1.name
    for _p, _n in ((DS1, "latent"), (TEXT_EMB, "text"), (REPA_CACHE, "repa")):
        if not _p.exists():
            raise SystemExit(f"[prod][fatal] {_n} 目录不存在: {_p}")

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
    model.train()
    isara = NextGenISARA(d_model=cfg.hidden_dim, d_repa=D_REPA,
                         text_dim=cfg.text_dim,
                         patch_size=(cfg.patch_t, cfg.patch_h, cfg.patch_w)).to(
                             device=device, dtype=torch.bfloat16)
    loss_fn = MUPANSH(cfg).to(device=device)
    params = list(model.parameters()) + list(isara.parameters())
    opt_name, opt = make_optimizer_local(params, cfg, model, lr=args.lr)

    start_step = 0
    if args.resume:
        start_step, ck_cfg, _ = load_ckpt(args.resume, model, isara, opt, device)
        print(f"[prod] resumed from step={start_step}", flush=True)
    if until <= start_step:
        raise ValueError(f"[prod][fatal] until_step({until}) <= resume_step({start_step})；"
                         f"续训时 --steps 必须是目标总步数（如从2000续到5000传 --steps 5000）")
    log_switches(cfg, args, opt_name, model)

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
    dts, losses = [], []
    t_start = time.perf_counter()
    for step in range(start_step, until):
        guard.check(step, "loop-top")
        # micro-batch
        latents, texts, files = [], [], []
        for _ in range(args.micro_batch):
            f = sampler.next_file()
            lat, txt, fpath = load_one(f, device)
            latents.append(lat); texts.append(txt); files.append(fpath)
        x0 = torch.cat(latents, dim=0)             # [B,48,4,28,48]
        text = torch.stack(texts).unsqueeze(1).expand(-1, 4, -1).contiguous()  # [B,4,4096]
        b = x0.shape[0]
        # sigma sampling (low-noise weighted, default recipe 0.40/0.15/0.20/0.25)
        r = random.Random(step + args.seed).random()
        # legacy 原配方 vs balanced 补高噪幅度（生成从σ=1起步，高噪档学不足→幅度28%）
        cuts = (0.40, 0.55, 0.75) if args.sigma_schedule == "legacy" else (0.20, 0.40, 0.65)
        if r < cuts[0]: sigma_v = random.Random(step * 7 + 1).uniform(0, 0.3)
        elif r < cuts[1]: sigma_v = random.Random(step * 7 + 2).uniform(0.3, 0.7)
        elif r < cuts[2]: sigma_v = random.Random(step * 7 + 3).uniform(0.7, 0.95)
        else: sigma_v = random.Random(step * 7 + 4).uniform(0.95, 1.0)
        sigma = torch.full((b,), sigma_v, device=device, dtype=torch.float32)
        noise = torch.randn_like(x0)
        xt, target = straight_path(x0, noise, sigma)

        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        total_loss = None
        distill_info = dict(lam=0.0, video=0.0, sem=0.0, active=False)
        # 修正 gradient accumulation：旧写法把 xt/sigma/text 全在循环外生成，
        # accum>1 时等于「同一批数据重复 accum 次」，而且 total_loss 是求和没除
        # accum，梯度整体放大 accum 倍。accum=1（生产默认）时无害，但这是个真 bug。
        # 现在每个 micro-step 重新采样数据与 sigma，并把 loss 除以 accum。
        for _a in range(args.accum):
            if _a > 0:
                _lats, _txts, _files = [], [], []
                for _ in range(args.micro_batch):
                    _f = sampler.next_file()
                    _lat, _txt, _fp = load_one(_f, device)
                    _lats.append(_lat); _txts.append(_txt); _files.append(_fp)
                _x0 = torch.cat(_lats, dim=0)
                _text = torch.stack(_txts).unsqueeze(1).expand(-1, 4, -1).contiguous()
                _r = random.Random(step * 31 + _a).random()
                if _r < cuts[0]: _sv = random.Random(step * 37 + _a).uniform(0.0, 0.3)
                elif _r < cuts[1]: _sv = random.Random(step * 41 + _a).uniform(0.3, 0.7)
                elif _r < cuts[2]: _sv = random.Random(step * 43 + _a).uniform(0.7, 0.95)
                else: _sv = random.Random(step * 47 + _a).uniform(0.95, 1.0)
                _sigma = torch.full((_x0.shape[0],), _sv, device=device,
                                    dtype=torch.float32)
                _xt, _target = straight_path(_x0, torch.randn_like(_x0), _sigma)
            else:
                _x0, _text, _sigma, _xt, _target = x0, text, sigma, xt, target
                _files = files
            v, info = model(_xt, _sigma, text_emb=_text, return_info=True)
            mupa_out = loss_fn(v.float(), _target.float(), _sigma)
            loss = mupa_out.total
            if isara_enabled():
                is_loss, _st = isara(info, _x0, _text, _sigma, _files[0],
                                     str(REPA_CACHE), step,
                                     weight=args.isara_weight,
                                     trd_weight=1.0, warmup=50,
                                     level=args.isara_level)
                loss = loss + is_loss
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
        torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        step_loss = float(total_loss.detach())
        dts.append(dt); losses.append(step_loss)
        trd_now = float(isara.last_stats.get("trd", 0)) if isara_enabled() else 0.0
        guard.check(step, "post-step")
        if step % 10 == 0 or step == start_step:
            # 幅度诊断：pred/target 范数比。目标应→1；之前只有0.28-0.57导致生成全噪点。
            # 纯统计，detach、不同步（只用 .item() 一次在最终日志点，符合每步≤1同步）。
            with torch.no_grad():
                vr = float(torch.linalg.vector_norm(v.float()).item()) / max(
                    float(torch.linalg.vector_norm(target.float()).item()), 1e-8)
            print(f"[step {step}] loss={step_loss:.6f} dt={dt:.3f}s "
                  f"isara_trd={trd_now:.5f} amp={vr:.3f} sigma={sigma_v:.3f}"
                  + (f" t_lam={distill_info.get('lam', 0.0):.4f}"
                     f" t_vid={distill_info.get('video', 0.0):.4f}"
                     f" t_sem={distill_info.get('sem', 0.0):.4f}"
                     if teacher is not None else ""), flush=True)
        if args.save_every > 0 and (step + 1) % args.save_every == 0 and step + 1 < until:
            save_ckpt(out / f"ckpt/backbone_step{step + 1}.pt",
                      model, isara, opt, step + 1, cfg, args, step_loss)
        del total_loss, v, xt, target, noise, x0, text, latents, texts, files
    save_ckpt(out / f"ckpt/backbone_step{until}.pt",
              model, isara, opt, until, cfg, args, losses[-1] if losses else 0.0)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[prod] DONE steps={until - start_step} median_dt="
          f"{statistics.median(dts) if dts else 0:.3f}s "
          f"wall={(time.perf_counter() - t_start) / 60:.1f}min "
          f"peak_alloc={peak_gb:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
