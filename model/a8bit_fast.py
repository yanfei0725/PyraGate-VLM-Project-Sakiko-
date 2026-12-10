#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Adafactor8Bit 的批量 factored 更新（纯 PyTorch，按 shape 分桶）。

## 为什么需要这个模块

库（adafactor8bit 0.4.6）在 ROCm 上没有可用的融合 kernel，只能走纯 PyTorch
回退路径。该路径对每个参数张量逐个执行 50~60 个 torch op。实测（2026-12-09）：

    [opt-split] step=2966 dispatch(CPU)=12.656s  gpu_tail=0.000s  cpu_ratio=100%

即 **100% CPU 派发瓶颈，GPU 全程空转**。成本结构（真实 ckpt step2968）：

    <4096        1149 张量   0.657s   (24%)   0.572 ms/张量
    4096~64K      212 张量   0.242s          1.141 ms/张量
    64K~1M        584 张量   0.714s          1.222 ms/张量
    1M~16M        150 张量   0.560s          3.731 ms/张量
    >16M           18 张量   0.382s         21.238 ms/张量
    ⇒ 固定开销 ≈ 0.57ms/张量（约 45%），与元素量无关，纯粹是 op 数量。

关键观察：**2530 个张量只有 175 个不同 shape**。把同 shape 的张量堆成
(N, R, C) 批量处理，派发次数从「张量数」降到「桶数」，可降低一个数量级。

## 数学等价性（逐项对照，beta1=None / beta3=None / fira=False）

库 `_fallback_2d_update` 的 else 分支（当前配置实际走这条）：

    step += 1
    beta_val = step ** beta2_decay              # 全局，所有张量相同
    alpha_i  = clamp(rms(p_i), min=eps2) * lr   # per-tensor 标量
    decay_i  = 1 - alpha_i * wd                 # per-tensor 标量（scale_weight_decay=True）
    row_mean = mean(g², -1, keepdim) + eps1
    col_mean = mean(g², -2, keepdim) + eps1
    row_var  = deq(row_var_q); row_var.lerp_(row_mean, beta_val)
    col_var  = deq(col_var_q); col_var.lerp_(col_mean, beta_val)
    row_mean_val = row_var.mean(-2, keepdim).clamp(min=eps1)     # per-tensor 标量
    quant(row_var); quant(col_var)
    inv_row = (row_var / row_mean_val).rsqrt()
    inv_col = col_var.rsqrt()
    update  = g * inv_row * inv_col
    denom_i = clamp(||update_i|| / (sqrt(numel_i) * d), min=1)   # per-tensor 标量
    p_fp32  = p.float() * decay_i
    p_fp32 += (-alpha_i / denom_i) * update
    p.copy_(sr_round_bf16(p_fp32, seed_i, step))

批量版本（N 个同 shape 张量 → (N, R, C)）：

    * `mean(g², -1)` → (N,R,1)，与逐张量结果**逐元素相同**
    * `mean(g², -2)` → (N,1,C)，同上
    * `lerp(beta_val)`：beta_val 全局同值，逐元素相同
    * `row_mean_val = row_var.mean(-2)` → (N,1,1)，每个 slice 独立 reduce，相同
    * `inv_row / inv_col / update`：全 elementwise，相同
    * `denom`：`update.reshape(N,-1).norm(dim=1)` 就是 per-tensor 的 ||update||，相同
    * `alpha`：`p.reshape(N,-1).norm(dim=1)/sqrt(numel)` 就是 per-tensor rms，相同
    * log 量化：同 shape ⇒ 每张量 pad 后长度 P 与块数 nb 相同 ⇒ 拼接后块边界
      与逐张量完全对齐 ⇒ dequant/quant 逐元素相同

**唯一不逐位等价的是 SR 随机流**：库用 per-tensor seed 生成随机数；批量版
用一次 iid uniform（`torch.rand`）切片。SR 的正确性只要求「以概率 prob 进位」，
iid uniform 完全满足，属于**统计等价**。A/B 验证时必须先关 SR 才能逐位比对。
可用 `PYRAGATE_A8BATCH_SR=per_tensor` 退回逐张量 SR（保可复现，慢一些）。

## 保守边界

只有同时满足下列条件才走批量，否则该张量原样交给库的 `_update_param_8bit`：

    * group 里 beta1 is None 且 beta3 is None 且 not enable_fira_for_adafactor
    * grad.dim() >= 2 且 numel >= min_8bit_size（走 factored 且被量化）
    * state 里是 al8/al16 的 *_q/*_scale/*_min_log 布局
    * d > 0，maximize=False，无 apollo

其余（1-D full-rank、<4096 未量化、任何非默认配置）一律走库原路径，
保证「关掉批量 = 完全回到旧行为」。

## 回滚

    PYRAGATE_A8BATCH=0          关闭批量，完全走库原 step()
    PYRAGATE_A8BATCH_SR=per_tensor   保留批量数学，但 SR 逐张量（可复现）
    PYRAGATE_A8BATCH_MAX_ELEMS=24000000   单桶最大元素数（控显存峰值）
"""

from __future__ import annotations

import math
import os
import time

import torch
import torch.nn.functional as F

__all__ = ["fast_step", "batched_enabled", "BATCH_STATS"]

# 诊断计数（供训练日志打印）
BATCH_STATS = {"batched_tensors": 0, "buckets": 0, "fallback_tensors": 0}


def _env_flag(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() not in ("0", "false", "no", "off", "")


def batched_enabled() -> bool:
    return _env_flag("PYRAGATE_A8BATCH", True)


def _max_elems() -> int:
    try:
        return max(1_000_000, int(os.environ.get("PYRAGATE_A8BATCH_MAX_ELEMS", "24000000")))
    except Exception:
        return 24_000_000


def _cpu_quiet_enabled() -> bool:
    """实验开关：opt 段临时降 torch 线程数，减少线程池与 Python 派发互抢。

    实测（tools/bench_cpu_threads.py，隔离基准）默认 8 线程反而最快
    (fast 301ms) → omp1 312ms / omp4 348ms。所以**默认关**，只在能复现
    真实训练抖动（dispatch 5.9/9.1/9.3s）时才开做 A/B。
    """
    return _env_flag("PYRAGATE_A8BATCH_CPU_QUIET", False)


def _cpu_quiet_threads() -> int:
    try:
        return max(1, int(os.environ.get("PYRAGATE_A8BATCH_CPU_THREADS", "1")))
    except Exception:
        return 1


# ---------------------------------------------------------------- 量化 / 反量化

def _deq_batch(sts, prefix):
    """批量反量化 (N, ...) 的 log 量化状态。与库 _log_dequantize_nonneg 逐元素等价。"""
    N = len(sts)
    q = torch.stack([s[f"{prefix}_q"].reshape(-1) for s in sts])            # (N, P)
    scale = torch.stack([s[f"{prefix}_scale"] for s in sts])    # (N, nb)
    ml = torch.stack([s[f"{prefix}_min_log"] for s in sts])     # (N, nb)
    shape = tuple(sts[0][f"{prefix}_shape"])
    pad = int(sts[0][f"{prefix}_pad"])
    P = q.shape[1]
    nb = scale.shape[1]
    bs = P // nb
    if os.environ.get("PYRAGATE_A8BATCH_DEBUG"):
        print(f"[dbg-deq] {prefix} q={tuple(q.shape)} scale={tuple(scale.shape)} "
              f"ml={tuple(ml.shape)} P={P} nb={nb} bs={bs} "
              f"shape={sts[0][f'{prefix}_shape']} pad={sts[0][f'{prefix}_pad']}", flush=True)
    n_levels = 256 if q.dtype == torch.uint8 else 65536
    q_max = n_levels - 1

    q3 = q.view(N, nb, bs)
    is_zero = q3 == 0
    qf = q3.float()
    if q.dtype == torch.int16:
        qf = torch.where(qf < 0, qf + 65536.0, qf)
    logb = (qf - 1.0) * scale.unsqueeze(-1) / (q_max - 1.0) + ml.unsqueeze(-1)
    blocks = torch.pow(2.0, logb)
    blocks = blocks.masked_fill(is_zero, 0.0)
    flat = blocks.reshape(N, P)
    if pad:
        flat = flat[:, :P - pad]
    return flat.reshape((N,) + shape)


def _quant_batch(sts, prefix, tensors, block_size):
    """批量 log 量化并写回 sts。与库 _log_quantize_nonneg 逐元素等价。"""
    N = tensors.shape[0]
    shape = tuple(tensors.shape[1:])
    flat = tensors.reshape(N, -1)
    numel = flat.shape[1]
    pad = (block_size - numel % block_size) % block_size
    if pad:
        flat = F.pad(flat, (0, pad))
    P = flat.shape[1]
    nb = P // block_size
    blocks = flat.view(N, nb, block_size)

    is_zero = blocks == 0
    v_safe = blocks.clamp(min=1e-38)
    logb = torch.log2(v_safe)

    min_log = logb.masked_fill(is_zero, float("inf")).amin(dim=2, keepdim=True)
    max_log = logb.amax(dim=2, keepdim=True)
    min_log = min_log.clamp(min=-126.0)
    min_log = torch.where(min_log >= max_log, max_log - 1.0, min_log)

    scale = (max_log - min_log).clamp(min=1e-12)
    q = (torch.round((logb - min_log) / scale * 254.0) + 1.0).clamp(1, 255)
    # 库把 q 存成 (nb, block_size)，必须保持一致（dequant 靠 view(-1) 兼容两者，
    # 但 torch.equal 的逐位对比要求 shape 也一致）
    q = q.masked_fill(is_zero, 0.0).to(torch.uint8)

    s2 = scale.squeeze(-1)      # (N, nb)
    ml2 = min_log.squeeze(-1)   # (N, nb)
    for i, s in enumerate(sts):
        s[f"{prefix}_q"] = q[i]
        s[f"{prefix}_scale"] = s2[i]
        s[f"{prefix}_min_log"] = ml2[i]
        s[f"{prefix}_shape"] = shape
        s[f"{prefix}_pad"] = pad


# --------------------------------------------------------------------- SR 写回

def _sr_bf16_batch(x, rand):
    """批量 bf16 随机舍入。复刻库 _stochastic_round_bf16_pytorch 的 bit 逻辑。

    x: (N, ...) fp32；rand: 与 x 同 shape 的 [0,1) 均匀随机数。
    """
    orig_shape = x.shape
    xf = x.reshape(-1)
    rf = rand.reshape(-1)
    bits = xf.view(torch.int32).to(torch.int64)

    BF16_MASK = 0xFFFF0000
    LOW_MASK = 0x0000FFFF
    EXP_MASK = 0x7F800000
    MANT_MASK = 0x007FFFFF
    LSB = 0x00010000

    lo_bits = bits & BF16_MASK
    lo = lo_bits.to(torch.int32).view(torch.float32)

    is_inf = (bits & EXP_MASK) == EXP_MASK
    is_nan = is_inf & ((bits & MANT_MASK) != 0)
    has_rem = ((bits & LOW_MASK) != 0) & ~is_nan
    lo_is_inf = (lo_bits & EXP_MASK) == EXP_MASK
    tent_hi = lo_bits + LSB
    hi_would_inf = ((tent_hi & EXP_MASK) == EXP_MASK) & ((tent_hi & MANT_MASK) == 0)
    can_up = has_rem & ~lo_is_inf & ~hi_would_inf

    hi_bits = torch.where(can_up, tent_hi, lo_bits)
    hi = hi_bits.to(torch.int32).view(torch.float32)

    span = hi - lo
    nz = span != 0
    prob = torch.where(nz, (xf - lo) / span, torch.zeros_like(xf))

    round_up = (rf < prob) & can_up
    result = torch.where(round_up, hi_bits, lo_bits)

    SIGN_MASK = 0x80000000
    CANONICAL_NAN = 0x7FC00000
    nan_res = (bits & SIGN_MASK) | CANONICAL_NAN
    result = torch.where(is_nan, nan_res, result)

    return (result >> 16).to(torch.int16).view(torch.bfloat16).view(orig_shape)


# ------------------------------------------------------------- 批量 factored 步

def _can_batch(p, g, st, cfg):
    if p.dim() < 2:
        return False
    # fp16 的批量 SR 未实现，避免静默退化成非随机舍入
    if p.dtype not in (torch.bfloat16, torch.float32):
        return False
    if p.numel() < cfg["min_8bit_size"]:
        return False
    if not st.get("is_quantized", False):
        return False
    if st.get("v_quant_type", "al8") not in ("al8", "al16"):
        return False
    for k in ("row_var_q", "row_var_scale", "row_var_min_log",
              "col_var_q", "col_var_scale", "col_var_min_log"):
        if k not in st:
            return False
    if cfg["beta1"] is not None or cfg["beta3"] is not None:
        return False
    if cfg["enable_fira"]:
        return False
    if cfg["maximize"] or cfg["d"] <= 0:
        return False
    if "apollo_seed" in st:
        return False
    return True


@torch.no_grad()
def _batched_factored(ps, gs, sts, cfg, sr_per_tensor: bool):
    """对一个同 shape 桶执行批量 factored 更新。数学见模块 docstring。"""
    N = len(ps)
    dev = ps[0].device
    shape = tuple(ps[0].shape)
    R, C = shape[-2], shape[-1]
    numel = R * C
    lead = shape[:-2]
    bshape = (N,) + (1,) * len(shape)     # 用于 per-tensor 标量广播

    eps1 = cfg["eps1"]
    eps2 = cfg["eps2"]
    d = cfg["d"]
    lr = cfg["lr"]
    wd = cfg["weight_decay"]
    scale_wd = cfg["scale_weight_decay"]
    beta2_decay = cfg["beta2_decay"]
    block = sts[0].get("block_size", 2048)
    dt = ps[0].dtype
    sr_on = cfg["sr"] and dt in (torch.bfloat16, torch.float16)

    # ---- step / beta_val（全局同值，与原实现 math.pow(step, beta2_decay) 一致）
    step = sts[0]["step"] + 1
    for s in sts:
        s["step"] = step
    beta_val = math.pow(step, beta2_decay)

    # ---- 二阶矩 + 更新方向（批量：op 数大头都在这里）
    g = torch.stack(list(gs)).float()          # (N,)+shape fp32
    gsq = g.square()
    row_mean = gsq.mean(dim=-1, keepdim=True).add_(eps1)   # (N,...,R,1)
    col_mean = gsq.mean(dim=-2, keepdim=True).add_(eps1)   # (N,...,1,C)
    del gsq

    row_var = _deq_batch(sts, "row_var")
    row_var.lerp_(row_mean, beta_val)
    col_var = _deq_batch(sts, "col_var")
    col_var.lerp_(col_mean, beta_val)
    del row_mean, col_mean

    row_mean_val = row_var.mean(dim=-2, keepdim=True).clamp(min=eps1)  # (N,...,1,1)

    _quant_batch(sts, "row_var", row_var, block)
    _quant_batch(sts, "col_var", col_var, block)

    inv_row = (row_var / row_mean_val).rsqrt_()
    inv_col = col_var.rsqrt()

    # ---- 更新方向（批量）：op 数量大头已在此完成
    update = g.mul_(inv_row).mul_(inv_col)                 # (N,)+shape，原地复用 g

    # ---- 逐张量复刻 alpha / decay / denom / 参数应用
    # 关键（2026-12-10 实测）：库的 alpha/denom 用 torch.linalg.vector_norm，
    # 参数应用是 `param.add_(update, alpha=tensor)`。批量 norm 有 1ulp 差异，
    # addcmul_ 与 add_(alpha=tensor) 的 bf16 累加路径也不同（实测更新量级偏差）。
    # 这几步只有 4 个 op/张量，逐张量做仍远低于库原来的 ~55 op/张量。
    sqrt_numel = math.sqrt(numel)
    upd_slices = update.unbind(0)                          # view，零拷贝
    if sr_on:
        from adafactor8bit.optimizer import _stochastic_round_bf16_pytorch as _sr
        for i in range(N):
            p_i = ps[i]
            upd = upd_slices[i]
            alpha_i = torch.linalg.vector_norm(p_i, ord=2, dtype=torch.float32).div(sqrt_numel)
            alpha_i = torch.clamp(alpha_i, min=eps2).mul(lr)
            dec = 1.0 - ((alpha_i if scale_wd else lr) * wd) if wd != 0 else 1.0
            den = torch.clamp(torch.linalg.vector_norm(upd) / (sqrt_numel * d), min=1.0) \
                if d > 0 else torch.ones_like(alpha_i)
            pf = p_i.float()
            pf.mul_(dec)
            pf.add_(upd, alpha=-alpha_i / den)
            if sr_per_tensor:
                out = _sr(pf, seed=int(sts[i].get("sr_seed", 0)), step=step)
            else:
                rnd = torch.rand_like(pf)
                out = _sr_bf16_batch(pf.unsqueeze(0), rnd.unsqueeze(0))[0]
            p_i.copy_(out)
    else:
        for i in range(N):
            p_i = ps[i]
            upd = upd_slices[i]
            alpha_i = torch.linalg.vector_norm(p_i, ord=2, dtype=torch.float32).div(sqrt_numel)
            alpha_i = torch.clamp(alpha_i, min=eps2).mul(lr)
            dec = 1.0 - ((alpha_i if scale_wd else lr) * wd) if wd != 0 else 1.0
            den = torch.clamp(torch.linalg.vector_norm(upd) / (sqrt_numel * d), min=1.0) \
                if d > 0 else torch.ones_like(alpha_i)
            p_i.mul_(dec)
            p_i.add_(upd, alpha=-alpha_i / den)


# -------------------------------------------------------- 1-D full-rank 批量

def _can_batch_1d(p, g, st, cfg):
    """1-D 非量化 full-rank 路径（当前配置下 numel<4096 的张量）。"""
    if p.dim() != 1:
        return False
    if st.get("is_quantized", False):
        return False
    if "variance" not in st or not torch.is_tensor(st["variance"]):
        return False
    if cfg["beta1"] is not None or cfg["beta3"] is not None:
        return False
    if cfg["enable_fira"] or cfg["maximize"]:
        return False
    # use_adam_denom = (not factored) and (beta2 is not None) and (beta3 is None)
    # 当前 factored=True → 恒 False；非默认情形交给库原路径
    if cfg.get("factored") is False:
        return False
    return True


@torch.no_grad()
def _batched_1d(ps, gs, sts, cfg, sr_per_tensor: bool):
    """批量 1-D full-rank：只批 elementwise 的 variance EMA + inv_std，
    最后 alpha/decay/denom/SR 逐张量复刻（保证逐位）。"""
    N = len(ps)
    dev = ps[0].device
    eps1 = cfg["eps1"]
    eps2 = cfg["eps2"]
    d = cfg["d"]
    lr = cfg["lr"]
    wd = cfg["weight_decay"]
    scale_wd = cfg["scale_weight_decay"]
    beta_val = math.pow(cfg["step"], cfg["beta2_decay"])
    eps_sq = max(eps1 * eps1, 1.17549435e-38)   # 库 _LOG_QUANT_FLOOR
    eps_for_grad_sq = eps1                        # use_adam_denom=False
    dt = ps[0].dtype
    sr_on = cfg["sr"] and dt in (torch.bfloat16, torch.float16)

    # step 推进（库在 _update_param_8bit 里每张量各自 +1，值相同）
    for s in sts:
        s["step"] = cfg["step"]

    # ---- 批量：g² → variance EMA → inv_std → update（全 elementwise，逐位等价）
    g = torch.stack(list(gs)).float()                       # (N, L)
    v = torch.stack([s["variance"] for s in sts])          # (N, L) fp32
    v.mul_(1.0 - beta_val).addcmul_(g, g, value=beta_val)
    if eps_for_grad_sq > 0:
        v.add_(beta_val * eps_for_grad_sq)
    update = g.mul_(v.clamp(min=eps_sq).rsqrt_())          # 原地复用 g
    # 写回 variance（逐张量 view，零拷贝）
    v_slices = v.unbind(0)
    for i, s in enumerate(sts):
        s["variance"].copy_(v_slices[i])

    # ---- 逐张量复刻 alpha/decay/denom/应用
    upd_slices = update.unbind(0)
    if sr_on:
        from adafactor8bit.optimizer import _stochastic_round_bf16_pytorch as _sr
    for i in range(N):
        p_i = ps[i]
        upd = upd_slices[i]
        n = upd.numel()
        sqrt_n = math.sqrt(n)
        alpha_i = torch.linalg.vector_norm(p_i, ord=2, dtype=torch.float32).div(sqrt_n)
        alpha_i = torch.clamp(alpha_i, min=eps2).mul(lr)
        dec = 1.0 - ((alpha_i if scale_wd else lr) * wd) if wd != 0 else 1.0
        den = torch.clamp(torch.linalg.vector_norm(upd) / (sqrt_n * d), min=1.0) \
            if d > 0 else torch.ones_like(alpha_i)
        if sr_on:
            pf = p_i.float()
            pf.mul_(dec)
            pf.add_(upd, alpha=-alpha_i / den)
            if sr_per_tensor:
                out = _sr(pf, seed=int(sts[i].get("sr_seed", 0)), step=cfg["step"])
            else:
                out = _sr_bf16_batch(pf.unsqueeze(0), torch.rand_like(pf).unsqueeze(0))[0]
            p_i.copy_(out)
        else:
            p_i.mul_(dec)
            p_i.add_(upd, alpha=-alpha_i / den)


# ------------------------------------------------------------------ 主入口

@torch.no_grad()
def _prof_on() -> bool:
    return str(os.environ.get("PYRAGATE_A8BATCH_PROF", "0")).strip().lower() \
        not in ("0", "false", "no", "off", "")


def _sync_now() -> float:
    """同步取时（GPU 异步，不同步会把时间全记到后面）。"""
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    return time.perf_counter()


def _do_fast_step(opt, sr_per_tensor, max_elems):
    """真正的批量 step 实现（不含线程窗口包装）。"""
    # 复用库的私有入口（保证 state 初始化/迁移逻辑完全一致）
    from adafactor8bit.optimizer import _update_param_8bit

    sr_per_tensor = str(os.environ.get("PYRAGATE_A8BATCH_SR", "per_tensor")).strip().lower() == "per_tensor"
    max_elems = _max_elems()
    if _prof_on():
        # 整个 step 只重置一次，保证 after_opt 的 opt_peak 是真实峰值
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    for group in opt.param_groups:
        params, grads, states = [], [], []
        opt._init_group(group, params, grads, states)
        if not params:
            continue
        eps1, eps2 = group["eps"]
        sr_on = bool(group.get("stochastic_round_writeback", False))
        cfg = {
            "eps1": eps1, "eps2": eps2,
            "d": float(group["d"]), "lr": float(group["lr"]),
            "weight_decay": float(group["weight_decay"]),
            "scale_weight_decay": bool(group.get("scale_weight_decay", True)),
            "beta2_decay": group["beta2_decay"],
            "beta1": group.get("beta1"), "beta3": group.get("beta3"),
            "enable_fira": bool(group.get("enable_fira_for_adafactor", False)),
            "maximize": bool(group.get("maximize", False)),
            "min_8bit_size": int(group.get("min_8bit_size", 4096)),
            "sr": sr_on,
            "factored": bool(group.get("factored", True)),
        }
        # step 用库同样的口径：每张量 state["step"]+1（同组一致，取第一个）
        cfg["step"] = (states[0].get("step", 0) + 1) if states else 1

        # sr_seed 分配（复刻库 step() 的行为，必须逐参数执行且顺序一致）
        for i in range(len(params)):
            if (sr_on and params[i].dtype in (torch.bfloat16, torch.float16)
                    and "sr_seed" not in states[i]):
                states[i]["sr_seed"] = opt._sr_seed_counter
                opt._sr_seed_counter += 1

        # 分桶：1-D full-rank 与 2-D factored 分开
        _pf = _prof_on()
        # 注意：峰值重置**只在本函数入口做一次**（见 _do_fast_step 顶部），
        # 不能在 group 循环内重置，否则第二个 group 会把第一个 group 的峰值抹掉，
        # 打出 "after_opt opt_peak" 远小于内部分段峰值的假数据（已踩过）。
        _t_bucket0 = _sync_now() if _pf else 0.0
        buckets = {}          # 2-D factored，按 shape
        buckets_1d = {}       # 1-D full-rank，按长度
        rest = []
        # 2026-12-10 回退归因：376/1825 个张量走库原路径却吃掉 opt 段 44% 时间，
        # 必须先量清"为什么退"，再决定改哪个准入条件（不许凭推理优化）。
        _why = {"no_grad": 0, "small_2d": 0, "state_mismatch": 0, "other": 0}
        for i, (p, g, st) in enumerate(zip(params, grads, states)):
            if g is None:
                rest.append(i)
                _why["no_grad"] += 1
                continue
            if _can_batch_1d(p, g, st, cfg):
                buckets_1d.setdefault(int(p.numel()), []).append(i)
            elif _can_batch(p, g, st, cfg):
                buckets.setdefault(tuple(p.shape), []).append(i)
            else:
                rest.append(i)
                if p.dim() >= 2 and p.numel() < cfg["min_8bit_size"]:
                    _why["small_2d"] += 1
                elif p.dim() >= 2:
                    _why["state_mismatch"] += 1
                else:
                    _why["other"] += 1
        _single_2d = sum(1 for v in buckets.values() if len(v) == 1)
        _single_1d = sum(1 for v in buckets_1d.values() if len(v) == 1)

        done = set()
        # 2026-12-10「优化器内分桶梯度释放」：论文 Gradient Release 的安全口径。
        # 每个桶/每张量被 optimizer 消费完（批量路径已把 grad 复制进 fp32 工作区）
        # 后立刻断开 p.grad 与本地 grads 引用，让 3.9GB bf16 梯度在 step 过程中
        # 逐步归还，而不是等到 step 末尾。不改 clip/loss/更新顺序。
        # 回滚 PYRAGATE_OPT_GRAD_RELEASE=0。
        _opt_grad_release = str(os.environ.get("PYRAGATE_OPT_GRAD_RELEASE", "1")) \
            .strip().lower() not in ("0", "false", "no", "off")

        def _release_consumed(idxs_):
            if not _opt_grad_release:
                return
            for j in idxs_:
                grads[j] = None
                params[j].grad = None

        _t_1d0 = _sync_now() if _pf else 0.0
        _pk_a = torch.cuda.max_memory_allocated() / 2**30 if _pf else 0.0
        # 2026-12-10 显存修复：单张量桶（大矩阵，如 (18432,3072)=56.6M）原先被
        # `len(chunk) < 2` 判据踢进库原路径，实测把 opt 峰值从 12.19GB 抬到
        # 16.48GB（+4.29GB）。批量路径对 N=1 同样成立（内部逐张量复刻），
        # 且只分配 g/gsq 两份 fp32，远小于库路径的临时量。
        # 回滚：PYRAGATE_A8BATCH_SINGLE=0。
        _allow_single = str(os.environ.get("PYRAGATE_A8BATCH_SINGLE", "0")).strip().lower() \
            not in ("0", "false", "no", "off", "")
        # 单张量上限：批量路径同时持有 g/gsq 两份 fp32，超大张量会 OOM
        # （实测 (18432,3072)=56.6M 在 12.1GB 常驻时申请 452MB 失败）。
        # 超过该阈值的单张量仍走库原路径。调 PYRAGATE_A8BATCH_SINGLE_MAX_ELEMS。
        try:
            _single_max = int(os.environ.get("PYRAGATE_A8BATCH_SINGLE_MAX_ELEMS", "12000000"))
        except ValueError:
            _single_max = 12000000
        # 2026-12-10 实测：库原路径对单个 28.3M 张量要 +4.02GB 瞬时峰值
        # （(9216,3072) 在 k=314 处 max 11.573→15.593），比值 35:1，
        # 来自库内 _V_BUF_CACHE/_M_BUF_CACHE 全局 fp32 工作区 + dequant/SR 临时量。
        # 故把「大张量」改走本模块的批量路径（内存可控），小张量仍留库路径。
        # 模式：big=只接管大张量（默认）；small=只接管小张量；all=全部；off=不接管。
        _single_mode = str(os.environ.get("PYRAGATE_A8BATCH_SINGLE_MODE", "big")).strip().lower()
        _allow_single = _allow_single and _single_mode != "off"

        def _take_single(n_elems: int) -> bool:
            if not _allow_single:
                return False
            if _single_mode == "all":
                return True
            if _single_mode == "big":
                return n_elems > _single_max
            return n_elems <= _single_max

        # ---- 1-D full-rank 桶
        for length, idxs in buckets_1d.items():
            per = max(1, max_elems // max(1, length))
            for s0 in range(0, len(idxs), per):
                chunk = idxs[s0:s0 + per]
                if len(chunk) < 2 and not (length > 0 and _take_single(length)):
                    rest.extend(chunk)
                    continue
                try:
                    _batched_1d([params[i] for i in chunk],
                                [grads[i] for i in chunk],
                                [states[i] for i in chunk], cfg, sr_per_tensor)
                    done.update(chunk)
                    BATCH_STATS["buckets"] += 1
                    BATCH_STATS["batched_tensors"] += len(chunk)
                    _release_consumed(chunk)
                except Exception as e:
                    import traceback
                    print(f"[a8batch][warn] 1-D 桶 len={length} n={len(chunk)} 批量失败，"
                          f"退回逐张量：{type(e).__name__}: {e}", flush=True)
                    if os.environ.get("PYRAGATE_A8BATCH_DEBUG"):
                        traceback.print_exc()
                    rest.extend(chunk)

        _t_2d0 = _sync_now() if _pf else 0.0
        _pk_b = torch.cuda.max_memory_allocated() / 2**30 if _pf else 0.0
        for shape, idxs in buckets.items():
            elems = int(torch.Size(shape).numel())
            per = max(1, max_elems // max(1, elems))
            for s0 in range(0, len(idxs), per):
                chunk = idxs[s0:s0 + per]
                if len(chunk) < 2 and not (elems > 0 and _take_single(elems)):
                    rest.extend(chunk)
                    continue
                try:
                    _batched_factored(
                        [params[i] for i in chunk],
                        [grads[i] for i in chunk],
                        [states[i] for i in chunk],
                        cfg, sr_per_tensor)
                    done.update(chunk)
                    BATCH_STATS["buckets"] += 1
                    BATCH_STATS["batched_tensors"] += len(chunk)
                    _release_consumed(chunk)
                except Exception as e:      # 批量失败 → 该桶退回原路径，绝不静默丢更新
                    import traceback
                    print(f"[a8batch][warn] 桶 shape={shape} n={len(chunk)} 批量失败，"
                          f"退回逐张量：{type(e).__name__}: {e}", flush=True)
                    if os.environ.get("PYRAGATE_A8BATCH_DEBUG"):
                        traceback.print_exc()
                    rest.extend(chunk)

        # 剩余走库原路径
        _t_rest0 = _sync_now() if _pf else 0.0
        _pk_c = torch.cuda.max_memory_allocated() / 2**30 if _pf else 0.0
        _trace_rest = _pf and str(os.environ.get("PYRAGATE_A8BATCH_REST_TRACE", "0")) \
            .strip().lower() not in ("0", "false", "no", "off", "")
        for _k, i in enumerate(rest):
            if _trace_rest and (params[i].numel() > 5_000_000 or _k % 50 == 0):
                torch.cuda.synchronize()
                print(f"[a8rest] k={_k}/{len(rest)} shape={tuple(params[i].shape)} "
                      f"elems={params[i].numel()/1e6:.1f}M "
                      f"dtype={params[i].dtype} "
                      f"q={states[i].get('v_quant_type', '-')} "
                      f"fact={states[i].get('factored', '-')} "
                      f"alloc={torch.cuda.memory_allocated()/2**30:.3f}GB "
                      f"max={torch.cuda.max_memory_allocated()/2**30:.3f}GB",
                      flush=True)
            if i in done:
                continue
            _update_param_8bit(
                params[i], grads[i], states[i],
                d=group["d"], lr=group["lr"], beta1=group.get("beta1"),
                beta2=group["beta2"], beta2_decay=group["beta2_decay"],
                weight_decay=group["weight_decay"], eps1=eps1, eps2=eps2,
                maximize=group["maximize"], relative_step=group["relative_step"],
                scale_parameter=group["scale_parameter"],
                scale_weight_decay=group.get("scale_weight_decay", True),
                block_size=group.get("block_size", 2048),
                m_block_size=group.get("m_block_size", 256),
                use_cuda_kernel=group.get("use_cuda_kernel", True),
                enable_fira_for_adafactor=group.get("enable_fira_for_adafactor", False),
                fira_margin=group.get("fira_margin", 0.01),
                lag_norm=group.get("lag_norm", False),
                momentum_only_1d=group.get("momentum_only_1d", None),
                factored=group.get("factored", True),
                beta3=group.get("beta3"), eps_came=group.get("eps_came", 1e-16),
                bias_correction=group.get("bias_correction"),
                stochastic_round_writeback=sr_on,
            )
            BATCH_STATS["fallback_tensors"] += 1
            _release_consumed((i,))

        if _pf:
            _t_end = _sync_now()
            _pk = torch.cuda.max_memory_allocated() / 2**30
            _e1 = sum(int(params[i].numel()) for v in buckets_1d.values() for i in v)
            _e2 = sum(int(params[i].numel()) for v in buckets.values() for i in v)
            _er = sum(int(params[i].numel()) for i in rest)
            _big = sorted(((int(params[i].numel()), i) for i in rest), reverse=True)[:3]
            print(
                f"[a8opt-prof] bucket={_t_1d0 - _t_bucket0:.3f}s "
                f"1d={_t_2d0 - _t_1d0:.3f}s (n={sum(len(v) for v in buckets_1d.values())} "
                f"elems={_e1/1e6:.1f}M) "
                f"2d={_t_rest0 - _t_2d0:.3f}s (n={sum(len(v) for v in buckets.values())} "
                f"elems={_e2/1e6:.1f}M) "
                f"rest={_t_end - _t_rest0:.3f}s (n={len(rest)} elems={_er/1e6:.1f}M "
                f"top={[(str(tuple(params[i].shape)), round(params[i].numel() / 1e6, 2)) for _, i in _big]}) "
                f"group={_t_end - _t_bucket0:.3f}s "
                f"peak=(after_bucket={_pk_a:.2f} after_1d={_pk_b:.2f} "
                f"after_2d={_pk_c:.2f} after_rest={_pk:.2f}) "
                f"why={_why} single_bucket=({_single_1d},{_single_2d})",
                flush=True)


@torch.no_grad()
def fast_step(opt):
    """完整替代 `opt.step()`（无 closure）。

    默认纯批量；实验开关 PYRAGATE_A8BATCH_CPU_QUIET=1 时在 opt 段临时降
    torch 线程数（默认关——隔离基准证明默认线程数更快，详见
    _cpu_quiet_enabled 文档）。
    """
    BATCH_STATS["batched_tensors"] = 0
    BATCH_STATS["buckets"] = 0
    BATCH_STATS["fallback_tensors"] = 0

    if not batched_enabled():
        opt.step()
        return

    sr_per_tensor = str(os.environ.get("PYRAGATE_A8BATCH_SR", "per_tensor")).strip().lower() == "per_tensor"
    max_elems = _max_elems()

    if not _cpu_quiet_enabled():
        _do_fast_step(opt, sr_per_tensor, max_elems)
        return

    # 实验：临时降线程，结束必须恢复（哪怕异常）
    old = torch.get_num_threads()
    want = _cpu_quiet_threads()
    torch.set_num_threads(want)
    try:
        _do_fast_step(opt, sr_per_tensor, max_elems)
    finally:
        torch.set_num_threads(old)
