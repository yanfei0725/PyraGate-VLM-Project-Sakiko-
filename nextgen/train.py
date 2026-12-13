"""nextgen 最小训练闭环：完整 step 计时 + 显存统计 + 直线路径 NSPH-V。

完整 step 定义（用户亲订）：包含全部 micro、前向、反向、梯度处理、
optimizer.step()、EMA，结束计时在 EMA 之后。不是 micro-batch 计时。

运行：
  python -m nextgen.train --steps 20 --shape 4 1 9 16 16
"""
from __future__ import annotations

import argparse
import os
import time
import statistics
import torch
import torch.nn.functional as F

from .config import NextGenConfig
from .p5.model import NextGenDualStrand
from .training.nsph_cr import NSPHVCR
from .training.mupa_nsh import MUPANSH
from .training.teacher import TeacherMixer
from .training.pra import PRA
from .training.world_objectives import WorldObjectives, VersionedConditionCache
from .p2.pwis import PWIS


def build(cfg: NextGenConfig, device):
    m = NextGenDualStrand(cfg).to(device)
    # ★默认 MUPA-NSH-TD：无 EMA/零新增参数；PYRAGATE_NG_MUPA_NSH=0 回滚 NSPH-V-CR
    if getattr(cfg, "mupa_nsh_on", True):
        loss_fn = MUPANSH(cfg).to(device)
    else:
        loss_fn = NSPHVCR(cfg).to(device)
    return m, loss_fn


def straight_path(x0, noise, sigma):
    """xt = (1-sigma)x0 + sigma*noise；target = noise - x0。"""
    s = sigma.view(-1, *([1] * (x0.dim() - 1))).to(x0.dtype)
    xt = (1.0 - s) * x0 + s * noise
    target = noise - x0
    return xt, target


def _world_observations(step: int, n: int = 3):
    """训练用确定性世界观测（纯 Python，无 GPU 同步）。真实数据链路接入时替换此函数。"""
    import random
    rng = random.Random(step + 77)
    return [dict(id=f"e{i}", position_world=(rng.random(), rng.random(), rng.random()),
                 velocity=(rng.random() * 0.1, 0.0, 0.0), visibility="visible",
                 position_uncertainty=0.05, identity_confidence=1.0,
                 provenance="train_observation") for i in range(n)]


def _native_adafactor(params, lr: float):
    """Native torch Adafactor with the validated bf16-safe eps setting."""
    import inspect
    sig = inspect.signature(torch.optim.Adafactor.__init__)
    want = dict(lr=lr, beta2_decay=-0.8, eps=(None, 1e-3), d=1.0,
                weight_decay=0.01, foreach=True, maximize=False,
                clip_threshold=1.0, scale_parameter=False,
                relative_step=False, warmup_init=False, beta1=None)
    kwargs = {k: v for k, v in want.items() if k in sig.parameters}
    return torch.optim.Adafactor(params, **kwargs)


def make_optimizer(params, cfg: NextGenConfig, lr: float = 1e-4,
                   model=None, aux_params=None):
    """优化器：原生 torch Adafactor（2026-12-10 用户亲订，覆盖旧的"8bit 默认开"）。

    Adafactor8Bit 已放弃：ROCm/A 卡无原生 kernel，日志明文 `pure-PyTorch fallback`，
    实测"省显存不省时间"（14.12 vs 10.28s/step），且 3B 参数走纯 Python 逐参数路径
    高达 16.4s/step。回滚到 8bit 需显式 PYRAGATE_NG_A8BIT=1。
    """
    if getattr(cfg, "a8bit", False):
        try:
            from adafactor8bit import Adafactor8Bit
            print("[nextgen] optimizer=Adafactor8Bit(显式开启的回滚路径)", flush=True)
            return Adafactor8Bit(
                params, lr=lr, relative_step=False, scale_parameter=False,
                factored=True, quantize=bool(getattr(cfg, "a8bit_quantize", False)),
                min_8bit_size=4096, stochastic_round_writeback=False, weight_decay=0.0,
            )
        except Exception as e:
            print(f"[nextgen] adafactor8bit 不可用，回退原生 Adafactor: {e}", flush=True)
    # 原生 Adafactor：行列分解状态（3B 参数状态仅几十 MB），fp32 因子，无量化。
    # 不同 torch 版本签名不同（2.9 无 clip_threshold/scale_parameter/relative_step），
    # 按实际签名过滤，避免 TypeError。
    #
    # ★ bf16 NaN 根因（2026-12-11 实测）：torch Adafactor 用
    #   update = var_estimate.clamp_(min=eps1*eps1).rsqrt_()。若 eps1=1e-30，
    #   eps1²=1e-60 在 bf16 下下溢成 0 → clamp 失效 → 零方差参数 rsqrt(0)=inf
    #   → 参数在第一步变 NaN（实测 bias/向量等一维参数全部 NaN）。
    #   eps1=None 让 torch 用 torch.finfo(dtype).eps，dtype 自适应、不会被平方下溢。
    # ★性能结论（2026-12-11 profiler + 端到端 20 步 A/B 铁证）：原生 Adafactor 即使
    # foreach=True 仍有每参数 5~6 次 .item() 同步（满宽 23495 次 → opt.step 1.88s）。
    # FastAdafactor 数学等价（20 步逐参数 <1e-4，bf16 零方差无 NaN），孤岛 opt.step
    # 快 6 倍（2.31→0.32s），但端到端反慢 6.88%（3.329→3.558s）——同步只是从
    # optimizer 挪到 step 末尾 drain，GPU 计算总量没减。故默认仍是原生 Adafactor，
    # FastAdafactor 仅作研究对象，需显式 PYRAGATE_NG_FAST_ADAFACTOR=1 才启用。
    # getattr 回退值必须为 False：缺字段的 cfg（旧 ckpt 反序列化/测试 mock）不得
    # 静默启用已被证伪的优化器（违反"默认 + 显式开启 + 日志可见"硬规则）。
    # SNOR native HIP Adafactor：显式开启才生效，默认仍是原生 Adafactor。
    # 数值单测已对齐原生（fp32 rel<3e-8，bf16 完全一致）；性能必须看完整 20 步 A/B。
    if bool(getattr(cfg, "r4_blapo", False)):
        try:
            from snor.r4_blapo import BLAPO, build_blapo_groups
        except ImportError:
            from pyragate.snor.r4_blapo import BLAPO, build_blapo_groups
        defaults = dict(
            lr=lr, beta=0.95, eps=1e-8, eps_w=1e-8, weight_decay=0.01,
            rho=1.0, cap_max=1.0, block_min=1024,
        )
        # ★ 2026-12-13 实测修正：原来不传 t_min/delta_rate，用 BLAPO 内部默认
        #   t_min=1e-8 + delta_rate=0.05。裁剪阈值 T 从 1e-8 起步、每步最多涨 5%，
        #   期间梯度被压成近零 —— 实测相对更新只有 2.86e-08/步。
        #   7557 步同向累积才 2.16e-04，而要显著改变行为需要 ~1e-2，即 35 万步。
        #   症状：模型在训练分布上 cos(v̂,v*)=0.32~0.44、|v̂|/|v*|=0.35~0.50，
        #   loss 在 0.16~0.66 乱跳无下降趋势，采样出噪声。
        #   修正后（t_min=0.05, delta_rate=1.0）实测 1.80e-05/步，差 630 倍，
        #   达 1e-2 只需约 555 步。
        #   回滚：PYRAGATE_NG_BLAPO_TMIN=1e-8 且 PYRAGATE_NG_BLAPO_DRATE=0.05。
        import os as _os_t
        _t_min = float(_os_t.environ.get("PYRAGATE_NG_BLAPO_TMIN", "0.05"))
        _d_rate = float(_os_t.environ.get("PYRAGATE_NG_BLAPO_DRATE", "1.0"))
        defaults.update(t_min=_t_min, delta_rate=_d_rate)
        print(f"[nextgen] BLAPO 阈值: t_min={_t_min:g} delta_rate={_d_rate:g} "
              f"(默认 0.05/1.0 修正冷启动压制；回滚 PYRAGATE_NG_BLAPO_TMIN=1e-8 "
              f"PYRAGATE_NG_BLAPO_DRATE=0.05)", flush=True)
        if model is not None:
            grouped = build_blapo_groups(model, aux_params or (), defaults)
            # BLAPO Adaptive Execution: measured small/fragmented workloads pay
            # ~0.26 s/step in the group-RMS weight-square reduction even with
            # the fused BLAPO-S kernel. Route them to native Adafactor by
            # default; disable with PYRAGATE_NG_R4_BLAPO_NO_SMALL_FALLBACK=1.
            fallback = bool(getattr(cfg, "r4_blapo_small_fallback", True))
            if fallback:
                try:
                    from snor.workload import analyze_groups, small_workload
                except ImportError:
                    from pyragate.snor.workload import analyze_groups, small_workload
                try:
                    import torch as _torch
                    _cu = int(_torch.cuda.get_device_properties(0).multi_processor_count)
                except Exception:
                    _cu = 42
                wl = analyze_groups("nextgen", grouped, cu_count=_cu, worker_cap=512)
                if small_workload(wl):
                    print("[nextgen] optimizer=Adafactor 原生（BLAPO adaptive "
                          f"small-workload fallback: tensors={wl.tensor_count} "
                          f"blocks={wl.total_blocks} params={wl.total_params}）", flush=True)
                    return _native_adafactor(params, lr)
            # SRUA precision fix: BLAPO needs param names to classify small gates.
            # Names are only available from the model; build an id->name map.
            pnames = {}
            if model is not None:
                pnames = {id(p): n for n, p in model.named_parameters()}
            print("[nextgen] optimizer=BLAPO(SGAO-R4 calibrated, groups="
                  + ",".join(g["group_name"] for g in grouped) + ")", flush=True)
            return BLAPO(grouped, lr=lr, param_names=pnames,
                         **{k: v for k, v in defaults.items() if k != "lr"})
        print("[nextgen] optimizer=BLAPO(SGAO-R4 calibrated, flat groups)", flush=True)
        pnames = {id(p): n for n, p in model.named_parameters()} if model is not None else {}
        return BLAPO(params, lr=lr, param_names=pnames,
                     **{k: v for k, v in defaults.items() if k != "lr"})
    if bool(getattr(cfg, "snor_adafactor", False)):
        if bool(getattr(cfg, "fast_adafactor", False)):
            raise RuntimeError("[nextgen] SNOR 与 FastAdafactor 不可同时启用")
        from .snor.native_adafactor import SNORAdafactor
        print("[nextgen] optimizer=SNORAdafactor(native HIP, GPU-resident scalar)", flush=True)
        return SNORAdafactor(
            params, lr=lr, beta2_decay=-0.8, eps=(None, 1e-3), d=1.0,
            weight_decay=0.01, foreach=True, native=True,
        )
    if bool(getattr(cfg, "fast_adafactor", False)):
        from .training.fast_adafactor import FastAdafactor
        print("[nextgen] optimizer=FastAdafactor 实验路径（显式开启，A/B 实测端到端反慢 6.88%）", flush=True)
        return FastAdafactor(params, lr=lr, beta2_decay=-0.8,
                             eps=(None, 1e-3), d=1.0, weight_decay=0.01)
    opt = _native_adafactor(params, lr)
    print("[nextgen] optimizer=Adafactor 原生（回滚路径）", flush=True)
    return opt


def run(cfg: NextGenConfig, shape, steps: int, device, accum: int = 1, warmup: int = 2,
        compile_model: bool = False, use_ema: bool | None = None, no_clip: bool = False,
        teacher_pack_path: str | None = None):
    if use_ema is None:
        use_ema = bool(getattr(cfg, "use_ema", False))   # 默认 Raw，无 EMA
    b, c, f, h, w = shape
    # 形状通道必须与 cfg.in_channels 一致，否则 patch Linear 报 mat1/mat2 不匹配。
    # CLI 自定义 --shape 的 c 与默认 in_channels=16 常常不同，这里显式同步。
    if int(getattr(cfg, "in_channels", c)) != int(c):
        cfg.in_channels = int(c)
    m, loss_fn = build(cfg, device)
    # 只用模型自身的混合精度：权重 bf16
    m = m.to(dtype=torch.bfloat16)
    if compile_model:
        # 减少 Python dispatch：ROCm WSL 上每 kernel ~1.8ms launch 开销是主瓶颈
        m = torch.compile(m, mode="default", dynamic=False)
        print("[nextgen] torch.compile enabled", flush=True)
    pack_path = teacher_pack_path or getattr(cfg, "teacher_pack_dir", "")
    teacher = TeacherMixer.load(pack_path, cfg) if pack_path else TeacherMixer(cfg, [])
    teacher.mctlp.to(device=device, dtype=torch.bfloat16)
    # UTR 完整教师系统：四 Adapter + 四级监督 + 质量过滤 + 版本缓存 + Curriculum + Exit
    from .training.teacher_full import TeacherSystem
    teacher_full = TeacherSystem.from_mixer(teacher, cfg)
    if getattr(cfg, "teacher_full_on", True):
        teacher_full.losses.to(device=device)   # 读出头 fp32，输入统一 float()
    print(f"[nextgen] teacher_pack={teacher.status()} full={teacher_full.status()}", flush=True)
    # PRA：渐进表示获取（只在训练期生效；第三阶段自动退出辅助监督）
    # anchor 摘要维度 = flc_spec.r_acr，不是 hidden_dim
    anchor_dim = getattr(m, "flc_spec", None).r_acr if getattr(m, "flc_enabled", False) else cfg.hidden_dim
    pra = PRA(cfg, in_dim=anchor_dim).to(device)
    print(f"[nextgen] pra={pra.schedule.status()}", flush=True)
    # P2 五个世界目标 + 生成回写（有界辅助；NSPH-V 仍是唯一基础目标）
    world_obj = WorldObjectives(cfg, max_entities=8).to(device)
    world_cache = VersionedConditionCache()
    pwis = PWIS(cfg) if getattr(cfg, "world_state_on", True) else None
    if pwis is not None:
        pwis.wga = pwis.wga.to(device=device, dtype=torch.bfloat16)
    print(f"[nextgen] world_obj={world_obj.on} p2_active={pwis is not None}", flush=True)
    # 优化器覆盖主干 + PRA + WGA + 世界目标读出头（否则这些模块梯度空转）
    from itertools import chain
    aux_params = list(pra.parameters()) + list(world_obj.parameters())
    if getattr(cfg, "teacher_full_on", True):
        aux_params += list(teacher_full.losses.parameters())
    if pwis is not None:
        aux_params += list(pwis.wga.parameters())
    opt = make_optimizer(chain(m.parameters(), aux_params), cfg,
                         model=m, aux_params=aux_params)
    train_params = list(m.parameters()) + aux_params
    ema = None
    ema_parts = None

    # Overlap optimizer GPU work with the step-tail host sync (PRA / logging).
    # Both streams are ordered by events: backward -> optimizer -> next forward.
    _overlap_opt = device.type == "cuda" and os.environ.get(
        "PYRAGATE_NG_OVERLAP_OPT", "1"
    ).strip().lower() not in {"0", "false", "no", "off"}
    opt_stream = torch.cuda.Stream(device=device) if _overlap_opt else None
    bwd_done = torch.cuda.Event() if _overlap_opt else None
    opt_done = torch.cuda.Event() if _overlap_opt else None
    _opt_event_ready = False
    if _overlap_opt:
        print("[nextgen] optimizer-stream-overlap=ON (event ordered)", flush=True)

    times = []
    peaks = []
    # PRA 标量同步间隔：步数门控每步用 Python int（零同步），平台期判定所需
    # 的 loss/stability 每 N 步才同步一次。N=1 保持严格逐步语义；N>1 把日志
    # 读取低频化（平台期本身是 20 步窗口的慢信号，50 步粒度不影响语义）。
    # finite guard / clip / applied-step 不在此列，绝不延迟。
    _pra_log_interval = max(1, int(os.environ.get("PRA_LOG_INTERVAL", "1")))
    _pra_pending = None
    for step in range(steps + warmup):
        if _overlap_opt and _opt_event_ready:
            # Next forward must see updated parameters; wait on optimizer stream only.
            torch.cuda.current_stream(device).wait_event(opt_done)
        torch.manual_seed(step + 1000)
        x0 = torch.randn(b, c, f, h, w, device=device, dtype=torch.bfloat16)
        noise = torch.randn_like(x0)
        sigma = torch.rand(b, device=device)
        text = torch.randn(b, 4, cfg.text_dim, device=device, dtype=torch.bfloat16)
        xt, target = straight_path(x0, noise, sigma)
        # P2 世界步进 + WGA 条件（真进主干，不是旁挂诊断）
        world_pack = None
        if pwis is not None:
            pwis.step(_world_observations(step), dt=1.0)
            world_pack = pwis.build_condition(batch=b, device=device)
            # 版本失效缓存：版本变化后旧条件立即作废，杜绝 T35-07 旧条件污染
            world_cache.put(pwis.state.version, world_pack["cond"],
                            world_pack["condition"])
        pack = teacher_full.sample(step) if getattr(cfg, "teacher_full_on", True) \
            else teacher.sample(step)
        aux_weight = teacher.auxiliary_weight(step) if pack is not None else 0.0

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        t_fb = time.perf_counter()
        for _ in range(accum):
            v, m_info = m(xt, sigma, text, world_cond=world_pack, return_info=True)
            # x0hat = xt - σ·v（直线路径反解），供四类结构化残差；NSPH-V 仍是唯一基础
            s_view = sigma.detach().float().reshape(-1, *([1] * (xt.dim() - 1))).to(xt.dtype)
            x0hat = xt - s_view * v
            cr_out = loss_fn(v.float(), target.float(), sigma,
                             x0hat=x0hat.float(), x0=x0.float(),
                             amfr=getattr(m, "amfr", None),
                             world_cond=(world_pack["cond"].float()
                                         if world_pack is not None else None))
            loss = cr_out.total   # base(NSPH-V) + 四类有界残差
            if pack is not None and aux_weight > 0:
                shaped, _hf = teacher.shape_target(pack)
                shaped = shaped.to(device=device, dtype=torch.float32)
                if shaped.shape == target.shape:
                    teacher_velocity = noise.float() - shaped
                    loss = loss + aux_weight * F.mse_loss(v.float(), teacher_velocity)
                # UTR 四级监督（S/R 双链独立目标，不能共用同一连续目标）
                if getattr(cfg, "teacher_full_on", True):
                    s_feat = m_info.get("flc", {}).get("pra_state")
                    students = dict(latent=x0hat.float())
                    if s_feat is not None and torch.is_tensor(s_feat):
                        students["ir"] = s_feat.float().reshape(b, -1)
                    sup_s = teacher_full.supervise(students, pack, step, strand="s")
                    loss = loss + sup_s["total"].to(loss.dtype)
                    # R 链：用展示/运动侧目标（strand=r），与 S 链不共用
                    sup_r = teacher_full.supervise(students, pack, step, strand="r")
                    loss = loss + 0.5 * sup_r["total"].to(loss.dtype)
            # PRA 辅助项（阶段性，第三阶段为 0；NSPH-V 仍是唯一基础目标）
            pra_out = None
            if pra.enabled:
                pra_out = pra(m_info.get("flc"), x0)
                if pra_out.total_aux.requires_grad:
                    loss = loss + pra_out.total_aux
            # P2 五目标 + 生成回写：有界辅助，NSPH-V 仍是唯一基础目标
            if world_obj.on and world_pack is not None:
                wo = world_obj(world_pack["cond"], pwis.state, generated=v,
                               world_delta=dict(entity=[0.0, 0.0, 0.0, 0.05, 1.0, 1.0]))
                loss = loss + wo.total
            (loss / accum).backward()
        t_clip0 = time.perf_counter()
        # 梯度处理（裁剪）：可 --no-clip 关闭以定位开销
        if not no_clip:
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        t_step0 = time.perf_counter()
        if __import__("os").environ.get("PYRAGATE_NG_DEBUG_PRE_STEP") == "1":
            print(f"[pre-step {step}] loss={loss.item():.6f}", flush=True)
        if _overlap_opt:
            # Grads are produced on the default stream; record them as used by
            # opt_stream so the caching allocator cannot reuse them early.
            for p in train_params:
                if p.grad is not None:
                    p.grad.record_stream(opt_stream)
            bwd_done.record()
            with torch.cuda.stream(opt_stream):
                opt_stream.wait_event(bwd_done)
                opt.step()
            opt_done.record(opt_stream)
            _opt_event_ready = True
        else:
            opt.step()
        t_ema0 = time.perf_counter()
        # EMA（后处理）：逐参数 foreach 就地更新，不做全参数 cat。
        # 原实现每步 torch.cat 全参数 = 额外 6GB 临时分配（81 帧时直接 OOM），
        # 且 .float() 再翻倍到 11.25GiB。bf16 EMA + foreach 无大临时张量。
        if use_ema:
            if _overlap_opt and _opt_event_ready:
                torch.cuda.current_stream(device).wait_event(opt_done)
            with torch.no_grad():
                ps = [p for p in m.parameters() if p.requires_grad]
                if ema_parts is None:
                    ema_parts = [p.detach().clone() for p in ps]
                else:
                    torch._foreach_mul_(ema_parts, 0.999)
                    torch._foreach_add_(ema_parts, ps, alpha=0.001)

        # 教师退出诊断：整 step 一次合并同步，与 PRA 调度一起，不进热路径
        if getattr(cfg, "teacher_full_on", True) and pack is not None:
            teacher_full.exit_check(cr_out.base, loss.detach())
        # PRA 阶段调度：步数门控每步走 Python int（无同步）；平台期统计量
        # 每 _pra_log_interval 步才同步一次。N=1 与旧行为完全等价。
        pra_status = pra.schedule.status()
        if pra.enabled and pra_out is not None:
            _need_sync = (step % _pra_log_interval == 0) or (step == steps + warmup - 1)
            if _need_sync:
                scalars = torch.stack([loss.detach().reshape(()),
                                       pra_out.struct_loss.reshape(()),
                                       pra_out.rel_loss.reshape(()),
                                       pra_out.anchor_stability.mean().reshape(())])
                vals = scalars.cpu().tolist()
                _pra_pending = vals
            if _pra_pending is not None:
                # 步数门控用当前 step（每步准确）；标量用最近一次同步值。
                pra_status = pra.step_schedule(
                    step, _pra_pending[0], _pra_pending[1],
                    _pra_pending[2], _pra_pending[3])
        # 计时同步只在需要打印/记录的那一步做：中间步若每步 synchronize，
        # 会把 GPU 异步执行的尾部等待算进 step，成为纯计时开销（非训练语义）。
        _log_every_step = os.environ.get("PYRAGATE_NG_LOG_EVERY_STEP", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }
        _log_this_step = _log_every_step or (step < 3 or step == steps + warmup - 1)
        _time_this_step = _log_this_step or _pra_log_interval == 1
        if device.type == "cuda" and _time_this_step:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        seg = dict(fb=t_clip0 - t_fb, clip=t_step0 - t_clip0,
                   step=t_ema0 - t_step0, ema=dt - (t_ema0 - t0))
        if device.type == "cuda":
            peaks.append(torch.cuda.max_memory_allocated() / 1024 ** 3)
        if step >= warmup and _time_this_step:
            times.append(dt)
        if _log_this_step:
            print(f"[step {step}] loss={loss.item():.4f} dt={dt:.3f}s "
                  f"peak={peaks[-1] if peaks else 0:.2f}GB "
                  f"| fb={seg['fb']:.2f} clip={seg['clip']:.2f} "
                  f"step={seg['step']:.2f} ema={seg['ema']:.2f} "
                  f"| pra={pra_status['stage']}", flush=True)

    params = sum(p.numel() for p in m.parameters())
    print(f"[nextgen] params={params:,} ({params/1e9:.3f}B)")
    if times:
        vals = sorted(times)[len(times)//2:]
        med = statistics.median(times)
        print(f"[nextgen] step_median={med:.3f}s min={min(times):.3f}s "
              f"n={len(times)} peak_max={max(peaks):.2f}GB" if peaks else
              f"[nextgen] step_median={med:.3f}s")
    return dict(params=params, median=statistics.median(times) if times else None,
                peak=max(peaks) if peaks else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--shape", type=int, nargs=5, default=[2, 16, 9, 16, 16])
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--patch-t", type=int, default=1)
    ap.add_argument("--patch-h", type=int, default=2)
    ap.add_argument("--patch-w", type=int, default=2)
    ap.add_argument("--no-ckpt", action="store_true")
    ap.add_argument("--no-selective-ckpt", action="store_true",
                    help="回滚到每层全量 checkpoint（默认隔层 checkpoint）")
    ap.add_argument("--ckpt-every", type=int, default=None,
                    help="每 N 层 checkpoint 一次；默认 2，1=全量")
    ap.add_argument("--no-ckpt-opt", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--ema", action="store_true",
                    help="显式开启 EMA（默认 Raw 无 EMA，2026-12-10 亲订）")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--no-a8bit-quantize", action="store_true")
    ap.add_argument("--teacher-pack", type=str, default="",
                    help="离线 URSA/UTR Teacher Supervision Pack (.pt)；不传则纯 NSPH-V")
    args = ap.parse_args()

    # 设备：必须在进程启动前设 HIP_VISIBLE_DEVICES=1（隐藏 iGPU，只暴露 RX7900XT），
    # 否则内核按 iGPU arch 编译，首个 .to(bfloat16) 就报 HIP invalid device function。
    # 设置后 torch 内 RX7900XT 的索引为 0，故 --device 默认 0。
    # 实测：不设该变量即用 --device 1 仍会崩（2026-12-11 满宽冒烟）。
    if torch.cuda.is_available():
        dev = torch.device(f"cuda:{args.device}")
        dev_name = torch.cuda.get_device_name(args.device)
    else:
        dev = torch.device("cpu")
        dev_name = "cpu"
    base = NextGenConfig()          # 取默认规模（满宽 3B）
    cfg = NextGenConfig(
        hidden_dim=args.hidden or base.hidden_dim,
        depth=args.depth or base.depth,
        num_heads=args.heads or base.num_heads,
        patch_t=args.patch_t, patch_h=args.patch_h, patch_w=args.patch_w,
        grad_checkpoint=not args.no_ckpt,
        selective_checkpoint=not args.no_selective_ckpt,
        checkpoint_every=args.ckpt_every if args.ckpt_every is not None else base.checkpoint_every,
        a8bit_quantize=not args.no_a8bit_quantize,
    )
    print("[nextgen] config:", cfg.enabled_report(), flush=True)
    print("[nextgen] device:", dev_name, f"(idx={args.device})", flush=True)
    run(cfg, tuple(args.shape), args.steps, dev, accum=args.accum,
        warmup=args.warmup, compile_model=args.compile, use_ema=args.ema,
        no_clip=args.no_clip, teacher_pack_path=args.teacher_pack or None)


if __name__ == "__main__":
    main()
