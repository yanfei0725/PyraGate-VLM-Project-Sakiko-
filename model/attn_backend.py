"""FlashAttention-2 后端适配层（PyraGate 3D U-DiT；文件名/类名为历史兼容）。

设计约束
--------
1. 用户的红线和上一轮一致：本轮只做纯 CPU 自检，不碰显卡。
2. 真正的 FlashAttention-2 kernel 是 CUDA/ROCm-only，且只吃 fp16/bf16；
   CPU 上不可能"跑真 FA2"。所以这里做的是**显式后端选择与降级链**，
   不把 CPU 上的 math/SDPA 伪装成 FA2。
3. 教师 Wan2.2 的 attention.py 优先 flash_attn_interface(FA3) →
   flash_attn(FA2) → 断言。本机两者都没装，但 torch 2.9.1+rocm7.2.1
   自带 SDPA 的 FLASH_ATTENTION backend（flash_sdp_enabled=True）。
   因此 "flash2" 的实际落地优先级为：
       flash_attn 包 (真 FA2) > SDPA FLASH_ATTENTION > SDPA > math
   在 CPU 上自动降到 math，数值与参考实现对齐（自检验证）。

对外 API
--------
- backend_diagnose(): 环境探测字典（供日志/自检用，不分配 GPU 张量）
- resolve_backend(requested, q=None): (actual, reason)
- attention(q, k, v, is_causal=False, backend="auto", with_info=False,
            bsa_enabled=False, rope_grid=None):
  q/k/v 形状 [B, H, N, D]，返回 [B, H, N, D]
  bsa_enabled=True 且 PYRAGATE_ATTN_BACKEND=bsa 时走可训练 BSA。
"""
from __future__ import annotations

import functools
import os
import sys
import statistics
import time
import warnings

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    _HAS_SDPA_KERNEL = True
except Exception:                                    # pragma: no cover - 老版本 torch
    SDPBackend = None
    sdpa_kernel = None
    _HAS_SDPA_KERNEL = False

_HALF_DTYPES = (torch.float16, torch.bfloat16)
_WARNED: set = set()

try:
    from isara.bsa_attention import bsa_attention as _bsa_attention
    from isara.bsa_attention import vsa2_attention as _vsa2_attention
except ImportError:                                    # 作为 package 导入时
    from .isara.bsa_attention import bsa_attention as _bsa_attention
    from .isara.bsa_attention import vsa2_attention as _vsa2_attention


def set_global_step(step: int) -> None:
    """训练主循环每步调用；BSA 退火调度按 global_step 取值。"""
    try:
        from isara.bsa_attention import set_global_step as _set
    except ImportError:
        from .isara.bsa_attention import set_global_step as _set
    _set(int(step))


# 2026-12-04 真稀疏 BSA：schedule 必须**复用同一实例**，否则 GuardedSchedule
# 的状态（loss/gnorm EMA、boost 回落计数）每个 step 都被重置，质量回退失效。
_SPARSE_SCHED = None

# Triton FA2 命统计：ok=成功走 FA2，fail=调用抛异常回落，skip=前置条件不满足
_FA2_STATS = {"ok": 0, "fail": 0, "skip": 0}
# attention 耗时累计（毫秒），用于给出「attention 占端到端多少」这个论文必需数字。
# 只在 PYRAGATE_ATTN_TIMING=1 时开启，默认零开销。
_ATTN_TIME = {"ms": 0.0, "n": 0, "by_shape": {}}
_TIME_ON = os.environ.get("PYRAGATE_ATTN_TIMING", "0") == "1"


def fa2_stats(verbose: bool = False) -> dict:
    """读取（并可选打印）FA2 命中计数。

    早期版本只累加不输出，导致「日志里看不到 triton_fa2」被误判成没启用，
    实际上 FA2 成功时是静默的。测速/验收必须显式读一次这个计数。
    """
    if verbose:
        s = dict(_FA2_STATS)
        tot = s["ok"] + s["fail"] + s["skip"]
        pct = (100.0 * s["ok"] / tot) if tot else 0.0
        print(f"[triton_fa2] stats ok={s['ok']} fail={s['fail']} "
              f"skip={s['skip']} hit={pct:.1f}%", flush=True)
    return dict(_FA2_STATS)


def fa2_stats_reset() -> None:
    for k in _FA2_STATS:
        _FA2_STATS[k] = 0


def attn_timing(verbose: bool = False) -> dict:
    """attention 累计耗时（毫秒）与按形状分组的前若干项。"""
    if verbose and _ATTN_TIME["n"]:
        t = _ATTN_TIME
        print(f"[attn-timing] 调用={t['n']} 累计={t['ms']:.1f}ms "
              f"单次均值={t['ms']/t['n']:.3f}ms", flush=True)
        top = sorted(t["by_shape"].items(), key=lambda kv: -kv[1][0])[:8]
        for shape, (ms, n) in top:
            print(f"[attn-timing]   {shape:34s} n={n:6d} {ms:9.1f}ms "
                  f"avg={ms/n:.3f}ms", flush=True)
    return {"ms": _ATTN_TIME["ms"], "n": _ATTN_TIME["n"]}


def attn_timing_reset() -> None:
    _ATTN_TIME["ms"] = 0.0
    _ATTN_TIME["n"] = 0
    _ATTN_TIME["by_shape"].clear()


def _bsa_sparse_schedule():
    """按 BSA_TIER 构造并缓存真稀疏 schedule（进程内单例）。"""
    global _SPARSE_SCHED
    if _SPARSE_SCHED is None:
        try:
            from isara.bsa_policy import build_schedule
        except ImportError:
            from .isara.bsa_policy import build_schedule
        tier = os.environ.get("BSA_TIER", "default").strip().lower()
        prog = os.environ.get("BSA_PROGRESSIVE", "1") == "1"
        guard = os.environ.get("BSA_GUARDED", "1") == "1"
        _SPARSE_SCHED = build_schedule(tier, progressive=prog, guarded=guard)
    return _SPARSE_SCHED


def bsa_sparse_reset():
    """切换档位或开始新一轮实验时清掉缓存单例。"""
    global _SPARSE_SCHED
    _SPARSE_SCHED = None


def bsa_sparse_state(step: int | None = None) -> dict | None:
    """返回**真正生效**的 BSA 稀疏状态，供训练日志打印。

    为什么需要这个：train_staged 的日志原本读 AnnealedSparsitySchedule
    （旧调度器，只给日志看），与 bsa_policy 的实际调度是两套实现。
    实测日志显示 bsakv=0.10、实际跑的是 0.60，容易误判「稀疏已生效」。
    """
    if _SPARSE_SCHED is None:
        return None
    try:
        return _SPARSE_SCHED.state(step)
    except Exception:
        return None


def bsa_sparse_observe(**kw):
    """把训练侧信号（loss/gnorm）喂给质量回退机制；无 guarded 时静默忽略。"""
    sch = _SPARSE_SCHED
    if sch is not None and hasattr(sch, "observe"):
        return sch.observe(**kw)
    return None


# ---------------------------------------------------------------------------
# 自适应 BSA：只有实测收益超过阈值才切换，否则维持原生 SDPA。
#
# 动机：实测证明 BSA 的收益完全由序列长度决定 —— 336 token 时多数层负收益
# （gather/scatter 开销 > 省下的计算），1344 token 时 1.8–3.1x，2688 时
# 2.7–8.9x。一刀切开启会让短序列层变慢，所以按形状做一次性微基准。
#
# 开关：PYRAGATE_BSA_ADAPTIVE 默认 1（自动）；设 0 可关闭、恢复旧行为。
# 阈值：BSA_ADAPT_MIN_GAIN=1.10（即 BSA 至少要快 10%）。
# 缓存：按 (q.shape, k.shape, dtype, bias, tier, policy, is_causal) 缓存，
#       每个形状只在首次出现时测一次；训练中形状固定，开销可忽略。
# ---------------------------------------------------------------------------
_BSA_ADAPT_CACHE: dict = {}
_BSA_ADAPT_LOG: list = []

# ---- P0-2 验收埋点（2026-12-08，只读，默认关）----
# 采 Router ms / Sparse Attention ms / Mask Recall / Attention Output Error 中的
# 前两项（后两项需 dense 参考，由独立脚本按需算，不进前向）。
# 只在 PYRAGATE_BSA_BENCH=1 时使用 perf_counter 累计，默认零开销。
_BSA_BENCH = {"on": os.environ.get("PYRAGATE_BSA_BENCH", "0") == "1",
              "router_ms": 0.0, "sparse_ms": 0.0, "calls": 0,
              "by_shape": {}}
_BSA_ROUTE_STATS: list = []


def bsa_bench_stats(verbose: bool = False) -> dict:
    """读取（可选打印）BSA 稀疏执行耗时与路由统计。默认关时返回空计数。"""
    if verbose and _BSA_BENCH["calls"]:
        b = _BSA_BENCH
        print(f"[bsa-bench] 调用={b['calls']} router={b['router_ms']:.1f}ms "
              f"sparse={b['sparse_ms']:.1f}ms "
              f"router均={b['router_ms']/b['calls']:.3f}ms "
              f"sparse均={b['sparse_ms']/b['calls']:.3f}ms", flush=True)
        for shape, v in sorted(b["by_shape"].items(), key=lambda kv: -kv[1][1])[:8]:
            print(f"[bsa-bench]   {shape:30s} n={v[0]:6d} sparse={v[1]:9.1f}ms",
                  flush=True)
    return {"on": _BSA_BENCH["on"], "calls": _BSA_BENCH["calls"],
            "router_ms": _BSA_BENCH["router_ms"],
            "sparse_ms": _BSA_BENCH["sparse_ms"],
            "route_log": [dict(r) for r in _BSA_ROUTE_STATS]}


def bsa_bench_reset() -> None:
    _BSA_BENCH["router_ms"] = 0.0
    _BSA_BENCH["sparse_ms"] = 0.0
    _BSA_BENCH["calls"] = 0
    _BSA_BENCH["by_shape"].clear()
    _BSA_ROUTE_STATS.clear()


def bsa_adaptive_reset() -> None:
    """清空自适应决策缓存（换模型/换档位/重新做实验时调用）。"""
    _BSA_ADAPT_CACHE.clear()
    _BSA_ADAPT_LOG.clear()


def bsa_adaptive_report(verbose: bool = True) -> list:
    """返回（可选打印）自适应决策记录。"""
    if verbose:
        print("[bsa-adaptive] 决策记录（gain>阈值才用 BSA）:", flush=True)
        for r in _BSA_ADAPT_LOG:
            print(f"  {r['key']}  sdpa={r['sdpa_ms']:.3f}ms "
                  f"bsa={r['bsa_ms']:.3f}ms gain={r['gain']:.2f}x "
                  f"→ {'BSA' if r['use_bsa'] else 'SDPA'}", flush=True)
        if not _BSA_ADAPT_LOG:
            print("  (空：未启用或没有 BSA 覆盖层)", flush=True)
    return [dict(r) for r in _BSA_ADAPT_LOG]


def _bsa_bench_ms(fn, warmup: int = 3, rep: int = 10) -> float:
    """CUDA event 计时取中位数；warmup 排除首次 kernel 编译。基准调用在 no_grad 下。"""
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0 = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
        for i in range(rep):
            ev0[i].record()
            fn()
            ev1[i].record()
        torch.cuda.synchronize()
    return statistics.median([e0.elapsed_time(e1)
                              for e0, e1 in zip(ev0, ev1)])


def bsa_adaptive_decide(q, k, v, *, bsa_fn, sched, block_size, scale,
                        policy, rope_grid, attn_bias, is_causal) -> bool:
    """该层是否应走 BSA。首次遇到某形状时实测对比，之后走缓存。

    基线是**线上同一条 SDPA 调用**（含 attn_mask），不是裸 matmul，
    否则会把 router/local bias 的开销算漏，得出虚高的加速比。
    """
    if str(os.environ.get("PYRAGATE_BSA_ADAPTIVE", "1")).lower() in ("0", "false", "no"):
        return True
    if not q.is_cuda:
        return True  # CPU 上无意义，保持旧行为

    tier = os.environ.get("BSA_TIER", "default").strip().lower()
    key = (tuple(q.shape), tuple(k.shape), str(q.dtype),
           None if attn_bias is None else tuple(attn_bias.shape),
           tier, policy, bool(is_causal), int(block_size))
    if key in _BSA_ADAPT_CACHE:
        return _BSA_ADAPT_CACHE[key]

    def _sdpa():
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=0.0,
            is_causal=is_causal, scale=scale)

    def _sparse():
        return bsa_fn(q, k, v, is_causal=is_causal, schedule=sched,
                      block_size=block_size, scale=scale,
                      rope_grid=rope_grid, policy=policy,
                      attn_bias=attn_bias)

    try:
        sdpa_ms = _bsa_bench_ms(_sdpa)
        bsa_ms = _bsa_bench_ms(_sparse)
        gain = sdpa_ms / max(bsa_ms, 1e-6)
    except Exception as _e:  # 计时或 kernel 出错一律保守回退
        sdpa_ms = bsa_ms = 0.0
        gain = 0.0
        warnings.warn(f"[bsa-adaptive] 基准失败，回退 SDPA: {str(_e)[:120]}",
                      RuntimeWarning, stacklevel=2)

    min_gain = float(os.environ.get("BSA_ADAPT_MIN_GAIN", "1.10"))
    use = gain >= min_gain
    _BSA_ADAPT_CACHE[key] = use
    _BSA_ADAPT_LOG.append({"key": str(key), "sdpa_ms": sdpa_ms,
                           "bsa_ms": bsa_ms, "gain": gain,
                           "use_bsa": use, "min_gain": min_gain})
    if len(_BSA_ADAPT_LOG) <= 40:
        print(f"[bsa-adaptive] {tuple(q.shape)} bias="
              f"{None if attn_bias is None else tuple(attn_bias.shape)} "
              f"sdpa={sdpa_ms:.3f}ms bsa={bsa_ms:.3f}ms "
              f"gain={gain:.2f}x → {'BSA' if use else 'SDPA'}", flush=True)
    return use


@functools.lru_cache(maxsize=1)
def sageattn_available() -> bool:
    """ROCm 版 SageAttention（8-bit attention）是否可导入。默认启用，可用 SAKIKO_SAGEATTN=0 关闭。"""
    if str(os.environ.get("SAKIKO_SAGEATTN", "1")).lower() in ("0", "false", "no"):
        return False
    try:
        from sageattention.rocm import sageattn_rocm  # noqa: F401
        return callable(sageattn_rocm)
    except Exception:
        try:
            import sageattention                   # noqa: F401
            return callable(getattr(sageattention, "sageattn", None))
        except Exception:
            return False


def _call_fast_attn(q, k, v, is_causal, softmax_scale):
    """端到端后端对照用：按 PYRAGATE_ATTN_IMPL 选 fast attention 实现。

    默认 hybrid（head_dim<=512 的层用 fa_rdna3，其余用 fa2）——实测端到端
    12.52s vs fa2 13.07s（4.2% 加速，20步同 seed 唯一变量）。
    可选 triton_fa2 / fa_rdna3 / sageattn。回滚：PYRAGATE_ATTN_IMPL=triton_fa2。
    失败返回 None 让调用方回落 MATH SDPA。这是 2026-12-10 三后端 A/B 的可回滚开关。
    """
    impl = str(os.environ.get("PYRAGATE_ATTN_IMPL", "hybrid")).strip().lower()
    # hybrid: 只对"不敏感层"用 fa_rdna3（head_dim<=512、N>=128、bf16/fp16），
    # 其余层（如 head_dim=768 的语义/cross-attn）走 fa2 —— 避免 rdna3 不支持
    # 768 而全局 fallback 到慢 SDPA。这是用户实验3的"替换不敏感层"策略。
    if impl == "hybrid":
        _d = q.shape[-1]
        impl = "fa_rdna3" if (_d <= 512 and q.shape[-2] >= 128
                             and q.dtype in (torch.float16, torch.bfloat16)) \
            else "triton_fa2"
    try:
        if impl == "fa_rdna3":
            try:
                sys.path.insert(0, os.environ.get("PYRAGATE_FLASH_ATTN_PATH", ""))
                from fa_rdna3.interface import flash_attention as _fn
                return _fn(q, k, v, causal=is_causal, softmax_scale=softmax_scale)
            except Exception:
                # rdna3 不支持该 shape（如 GQA/head_dim>512）：回落 fa2 而不是慢 SDPA
                try:
                    from isara.triton_fa2 import fa2_attention as _f
                except ImportError:
                    from .isara.triton_fa2 import fa2_attention as _f
                return _f(q, k, v, is_causal=is_causal, scale=softmax_scale)
        if impl == "sageattn":
            import sageattention as _sa
            return _sa.sageattn(q, k, v, tensor_layout="HND",
                                is_causal=is_causal, sm_scale=softmax_scale)
        # 默认 triton_fa2
        try:
            from isara.triton_fa2 import fa2_attention as _fn2
        except ImportError:
            from .isara.triton_fa2 import fa2_attention as _fn2
        return _fn2(q, k, v, is_causal=is_causal, scale=softmax_scale)
    except Exception as _e:
        if not getattr(_call_fast_attn, "_warned", False):
            print(f"[attn-impl] {impl} FAILED, 回落 SDPA: {str(_e)[:160]}", flush=True)
            _call_fast_attn._warned = True
        return None


@functools.lru_cache(maxsize=1)
def flash2_package_version():
    """flash_attn 包是否可 import。

    注意：本机这个包存在，但 ``flash_attn_2_cuda`` 原生 ROCm/HIP 扩展缺失，
    调用会落入极慢的 Triton Python 实现。因此“可 import”绝不能当作 FA2 可用。
    """
    try:
        import flash_attn                            # noqa: F401
        return str(getattr(flash_attn, "__version__", "unknown"))
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def flash2_native_kernel_available():
    """只有原生 CUDA/HIP 扩展存在时才允许走 flash_attn 包路径。"""
    if flash2_package_version() is None:
        return False
    try:
        import flash_attn_2_cuda                     # noqa: F401
        return True
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def flash3_package_version():
    """flash_attn_interface 包是否可 import（教师 Wan2.2 里的 FA3 优先项）。"""
    try:
        import flash_attn_interface                  # noqa: F401
        return "present"
    except Exception:
        return None


def backend_diagnose() -> dict:
    """只读环境画像。注意：不创建 CUDA 张量、不占显存。"""
    return {
        "torch": torch.__version__,
        "flash_attn_pkg": flash2_package_version(),
        "flash_attn_native_kernel": flash2_native_kernel_available(),
        "flash_attn_interface_pkg": flash3_package_version(),
        "sdpa_kernel_api": _HAS_SDPA_KERNEL,
        "flash_sdp_enabled": bool(torch.backends.cuda.flash_sdp_enabled()),
        "mem_efficient_sdp_enabled": bool(torch.backends.cuda.mem_efficient_sdp_enabled()),
        "math_sdp_enabled": bool(torch.backends.cuda.math_sdp_enabled()),
        "cuda_visible": bool(torch.cuda.is_available()),
    }


def resolve_backend(requested: str, q: torch.Tensor = None):
    """把用户请求解析成 (actual, reason)。

    requested: "flash2" | "auto" | "sdpa" | "math"
    actual:    "fa2_package" | "sdpa_flash" | "sdpa" | "math"
    """
    if requested not in ("flash2", "auto", "sdpa", "math"):
        raise ValueError(f"未知注意力后端: {requested}")

    if requested in ("sdpa", "math"):
        return requested, f"explicit_{requested}"

    device_type = q.device.type if q is not None else (
        "cuda" if torch.cuda.is_available() else "cpu")
    dtype = q.dtype if q is not None else torch.bfloat16

    if device_type != "cuda":
        return "math", "cpu_fallback_no_gpu_kernel"
    if dtype not in _HALF_DTYPES:
        return "math", "flash2_requires_fp16_or_bf16"

    if flash2_native_kernel_available():
        return "fa2_package", "native_flash_attn_kernel"
    allow_triton = str(os.environ.get("PYRAGATE_ALLOW_TRITON_FLASH_ATTN", "0")).lower()
    if flash2_package_version() is not None and allow_triton in ("1", "true", "yes"):
        return "fa2_package", "python_triton_fallback_explicitly_allowed"
    if _HAS_SDPA_KERNEL and torch.backends.cuda.flash_sdp_enabled():
        # 2026-12-08：WSL/Linux 的 ROCm wheel 在 gfx1100 上 SDPA flash/efficient
        # kernel image 实测无效（hipErrorInvalidImage）。若在这里仍返回
        # sdpa_flash，每个 attention 调用都要先抛一次异常再回 MATH，训练会被
        # 异常开销拖垮。所以在 POSIX 上默认直接走安全链；显式
        # PYRAGATE_SDPA_FLASH=1 可回滚到旧探测行为。Windows 保持原路径。
        if os.name != "nt" and str(os.environ.get(
                "PYRAGATE_SDPA_FLASH", "0")).strip().lower() not in (
                "1", "true", "yes"):
            return "sdpa", "wsl_rocm_flash_kernel_invalid_use_math"
        reason = ("flash_attn_pkg_without_native_kernel_skipped"
                  if flash2_package_version() is not None else "torch_sdpa_flash_backend")
        return "sdpa_flash", reason
    return "sdpa", "flash2_backend_unavailable_use_sdpa"


def _warn_once(actual: str, reason: str, requested: str):
    key = (requested, actual, reason)
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(
        f"[attn_backend] 请求 '{requested}' 实际使用 '{actual}' ({reason})；"
        "真 FA2 kernel 仅 CUDA/ROCm + fp16/bf16 可用。",
        RuntimeWarning, stacklevel=3,
    )


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              is_causal: bool = False, backend: str = "auto",
              softmax_scale=None, with_info: bool = False,
              bsa_enabled: bool = False, rope_grid=None, attn_bias=None):
    """统一注意力入口。q/k/v: [B, H, N, D] -> [B, H, N, D]。

    attn_bias：可选的加性 logits bias（[B,H,N,N] 或可广播）。BSA 稀疏路径在选择与
    分块计算时折入；非 BSA 路径透传到 SDPA（flash/fa2 内核不支持 bias 时自动回落
    到 mem-efficient/math，bias 不丢失）。
    """
    # attention 占比计时：PYRAGATE_ATTN_TIMING=1 时用 CUDA event 包住整个入口。
    # 用 event 而不是 time.perf_counter 是因为 HIP 是异步的，同步取时会把
    # kernel 排队时间算进去，得到假的「attention 很慢」。
    if _TIME_ON:
        if with_info:
            _e0 = torch.cuda.Event(enable_timing=True)
            _e1 = torch.cuda.Event(enable_timing=True)
            _e0.record()
            _out = _attention_impl(q, k, v, is_causal, backend, softmax_scale,
                                   with_info, bsa_enabled, rope_grid, attn_bias)
            _e1.record()
            torch.cuda.synchronize()
            _rec_time(_e0, _e1, q)
            return _out
        _e0 = torch.cuda.Event(enable_timing=True)
        _e1 = torch.cuda.Event(enable_timing=True)
        _e0.record()
        _out = _attention_impl(q, k, v, is_causal, backend, softmax_scale,
                               False, bsa_enabled, rope_grid, attn_bias)
        _e1.record()
        torch.cuda.synchronize()
        _rec_time(_e0, _e1, q)
        return _out
    return _attention_impl(q, k, v, is_causal, backend, softmax_scale,
                           with_info, bsa_enabled, rope_grid, attn_bias)


def _rec_time(e0, e1, q) -> None:
    ms = e0.elapsed_time(e1)
    _ATTN_TIME["ms"] += ms
    _ATTN_TIME["n"] += 1
    key = f"{tuple(q.shape)}"
    cur = _ATTN_TIME["by_shape"].get(key, (0.0, 0))
    _ATTN_TIME["by_shape"][key] = (cur[0] + ms, cur[1] + 1)


def _attention_impl(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    is_causal: bool, backend: str, softmax_scale,
                    with_info: bool, bsa_enabled: bool, rope_grid,
                    attn_bias=None):
    # 2026-12-04 BSA：只在显式启用的层上接管；warmup 期间数学等价全注意力。
    _bsa_req = str(os.environ.get("PYRAGATE_ATTN_BACKEND", "full")).lower()
    if bsa_enabled and _bsa_req in ("bsa", "vsa2", "bsa_sparse"):
        _bs_default = "32" if _bsa_req == "vsa2" else "64"
        _bs = int(os.environ.get("BSA_BLOCK_SIZE", _bs_default))
        _adaptive_skip = False
        if _bsa_req == "bsa_sparse":
            # 真稀疏路径：query gather + KV block gather，只算选中部分。
            # 档位/策略全部由环境变量控制，便于三档 A/B 而不改代码：
            #   BSA_TIER=conservative|default|aggressive   (0.76 / 0.60 / 0.40)
            #   BSA_POLICY=baseline|protected               (是否加重要性/连续性保护)
            try:
                from isara.bsa_sparse import bsa_attention_sparse as _bsa_sp
            except ImportError:
                from .isara.bsa_sparse import bsa_attention_sparse as _bsa_sp
            # P1-2 默认 ON 的 stats-only 接线：只记路由统计，不改前向数值。
            # 回滚：PYRAGATE_BSA_ROUTE_CACHE=0。
            try:
                from isara.bsa_route_cache import (
                    RouteCacheEntry, get_global_route_cache)
            except ImportError:
                from .isara.bsa_route_cache import (
                    RouteCacheEntry, get_global_route_cache)
            _route_cache = get_global_route_cache()
            _tier = os.environ.get("BSA_TIER", "default").strip().lower()
            _policy = os.environ.get("BSA_POLICY", "protected").strip().lower()
            _sched = _bsa_sparse_schedule()
            # 自适应：短序列 BSA 通常比 SDPA 慢，实测收益不足阈值就走原生 SDPA。
            # 决策按形状缓存，只在首次出现时计时一次。
            if not bsa_adaptive_decide(
                    q, k, v, bsa_fn=_bsa_sp, sched=_sched,
                    block_size=_bs, scale=softmax_scale, policy=_policy,
                    rope_grid=rope_grid, attn_bias=attn_bias,
                    is_causal=is_causal):
                _adaptive_skip = True
                if with_info:
                    return F.scaled_dot_product_attention(
                        q, k, v, attn_mask=attn_bias, dropout_p=0.0,
                        is_causal=is_causal, scale=softmax_scale), {
                            "requested": backend, "actual": "sdpa",
                            "reason": "adaptive_gain_below_threshold",
                            "adaptive": True, "grid": rope_grid}
            if not _adaptive_skip:
                # P0-2 埋点：只在本机墙钟计时（perf_counter），不改前向数值。
                # 注意这是 CPU 计时且异步 kernel 未同步 → 只作相对参考，
                # 严禁用它替代 CUDA event / profiler 的绝对耗时。
                _bench_on = _BSA_BENCH["on"]
                if _bench_on:
                    import time as _t
                    _t0_bench = _t.perf_counter()
                y = _bsa_sp(q, k, v, is_causal=is_causal,
                            schedule=_sched, block_size=_bs,
                            scale=softmax_scale, rope_grid=rope_grid,
                            policy=_policy, attn_bias=attn_bias)
                if _bench_on:
                    _dt_ms = (_t.perf_counter() - _t0_bench) * 1e3
                    _BSA_BENCH["sparse_ms"] += _dt_ms
                    _BSA_BENCH["calls"] += 1
                    _shp = str(tuple(q.shape))
                    _rec = _BSA_BENCH["by_shape"].setdefault(_shp, [0, 0.0])
                    _rec[0] += 1
                    _rec[1] += _dt_ms
                    if len(_BSA_ROUTE_STATS) < 64:
                        _st_bench = _sched.state()
                        _BSA_ROUTE_STATS.append({
                            "shape": _shp, "tier": _tier, "policy": _policy,
                            "q_keep": _st_bench.get("q_keep"),
                            "kv_keep": _st_bench.get("kv_keep"),
                            "grid": bool(rope_grid),
                            "q_sparse": bool(rope_grid) and str(os.environ.get(
                                "BSA_QSPARSE_FIX", "1")).lower() not in ("0", "false", "no"),
                            "dt_ms": round(_dt_ms, 3)})
                _rc_state = _sched.state()
                _rc_step = int(_rc_state.get("step", 0))
                _rc_layer = abs(hash(tuple(q.shape))) % 100000
                _rc_head_group = int(q.shape[1]) if q.ndim == 4 else -1
                _rc_prev = _route_cache.get(
                    _rc_step + 1, layer_id=_rc_layer, head_group=_rc_head_group)
                _route_cache.put(RouteCacheEntry(
                    step=_rc_step,
                    head_type="spatial" if not rope_grid else "mixed",
                    sparsity_budget=float(_rc_state.get("kv_keep", 0.0)),
                    routing_confidence=float(_rc_state.get("q_keep", 0.0)),
                    selected_blocks=None, block_importance=None),
                    layer_id=_rc_layer, head_group=_rc_head_group)
                if with_info:
                    return y, {"requested": backend, "actual": "bsa_sparse",
                               "reason": "true_sparse_gather_bmm",
                               "tier": _tier, "policy": _policy,
                               "q_keep": _rc_state.get("q_keep"),
                               "kv_keep": _rc_state.get("kv_keep"),
                               "route_cache": {"enabled": _route_cache.enabled,
                                               "reused": _rc_prev is not None},
                               "adaptive": True, "grid": rope_grid}
                return y
        if not _adaptive_skip:
            _fn = _vsa2_attention if _bsa_req == "vsa2" else _bsa_attention
            y = _fn(q, k, v, is_causal=is_causal,
                    block_size=_bs, scale=softmax_scale, rope_grid=rope_grid)
            if with_info:
                return y, {"requested": backend, "actual": _bsa_req,
                           "reason": ("vsa2_approx_fine_router_rebase" if _bsa_req == "vsa2"
                                      else "trainable_bidirectional_sparse_attention"),
                           "grid": rope_grid}
            return y
    # 2026-12-04 Triton FA2：本机 ROCm 的 flash / mem_efficient SDPA 后端在
    # gfx1100 上抛 hipErrorInvalidImage（连 1x2x128x64 bf16 都炸），只有 math
    # 后端可用。Triton 3.8.0 后端实测完全正常，自建 FA2 kernel 已验证 11/11
    # 正确性通过，且 N=5376/D=128 下比 math 后端 matmul 快 3.7x。
    # 优先走这条，避免落到坏掉的 SDPA 分支。
    # 2026-12-08 默认开启：WSL 实测 N=1344/D=128 bf16，MATH SDPA 前向 6.94ms、
    # fwd+bwd 18.65ms；Triton FA2 前向 0.735ms(9.4x)、fwd+bwd 8.33ms(2.2x)，
    # 数值误差 <0.001。训练/采样主力 attention 走这条，绕开坏掉的 SDPA FLASH。
    # 回滚：PYRAGATE_TRITON_FA2=0（回到 MATH SDPA）。attn_bias 非 None 时内核
    # 不支持，自动落到 SDPA 链（不影响带 bias 的层）。
    _fa2_requested = str(os.environ.get("PYRAGATE_TRITON_FA2", "1")).strip().lower() not in (
        "0", "false", "no", "off")
    if (q.is_cuda and q.dtype in _HALF_DTYPES
            and attn_bias is None
            and _fa2_requested):
        # Triton kernel 要求 q/k/v 同 dtype 且为 4 维；不满足就直接回落，
        # 不要拿一个注定失败的调用去试探（每次都要重新编译+抛异常，很慢）。
        _fa2_ok = (q.dim() == 4 and q.dtype == k.dtype == v.dtype)
        if _fa2_ok:
            try:
                y = _call_fast_attn(q, k, v, is_causal, softmax_scale)
                if y is not None:
                    _impl = str(os.environ.get("PYRAGATE_ATTN_IMPL", "hybrid")).lower()
                    _FA2_STATS["ok"] += 1
                    if with_info:
                        return y, {"requested": backend, "actual": _impl,
                                   "reason": f"fast_attn_impl_{_impl}"}
                    return y
                raise RuntimeError("fast attn impl returned None")
            except Exception as _fa2_exc:
                # 完整报错只打第一次，避免刷屏；同时计数便于事后核对命中率。
                _FA2_STATS["fail"] += 1
                if _FA2_STATS["fail"] == 1:
                    import traceback
                    print(f"[triton_fa2] FAILED, 完整报错如下（后续同类失败不再打印）：\n"
                          f"{traceback.format_exc()}", flush=True)
                _warn_once("sdpa", f"triton_fa2_fallback: {str(_fa2_exc)[:160]}", backend)
        else:
            _FA2_STATS["skip"] += 1
    # 2026-12-08 直接用 Triton FA2 替换 SageAttention（不再依赖 sageattention 包）。
    # 实测 gfx1100：SageAttention 比 FA2 慢 1.96~3.42x（N 越大差距越大），
    # 8-bit 量化在本机没有收益，已彻底移除该分支。
    # 这里作为 FA2 的第二道兜底：若前面因条件顺序未执行到 FA2，仍优先 FA2；
    # FA2 失败则继续落到 MATH SDPA。回滚 PYRAGATE_TRITON_FA2=0 时跳过本段，
    # 直接走 MATH，保证历史配方对照纯净。
    if (_fa2_requested and q.is_cuda and q.dtype in _HALF_DTYPES
            and attn_bias is None and q.dim() == 4):
        try:
            y = _call_fast_attn(q, k, v, is_causal, softmax_scale)
            if y is not None:
                _impl = str(os.environ.get("PYRAGATE_ATTN_IMPL", "hybrid")).lower()
                _FA2_STATS["ok"] += 1
                if with_info:
                    return y, {"requested": backend, "actual": _impl,
                               "reason": f"replaced_with_{_impl}"}
                return y
            raise RuntimeError("fast attn impl returned None")
        except Exception as _fa2b_exc:
            _FA2_STATS["fail"] += 1
            _warn_once("sdpa", f"triton_fa2_fallback2: {str(_fa2b_exc)[:160]}", backend)
    actual, reason = resolve_backend(backend, q)
    if backend == "flash2":
        _warn_once(actual, reason, backend)

    # fa2_package / flash 内核不吃任意加性 attn_bias；bias 路径统一回落 SDPA 链，
    # 由 SDPA 后端在 mem-efficient / math 间自动选择，bias 不再被静默丢弃。
    if attn_bias is not None and actual == "fa2_package":
        actual, reason = "sdpa", "bias_unavailable_on_fa2_package"

    if actual == "fa2_package":
        import flash_attn
        q2 = q.transpose(1, 2).contiguous()
        k2 = k.transpose(1, 2).contiguous()
        v2 = v.transpose(1, 2).contiguous()
        y = flash_attn.flash_attn_func(
            q2, k2, v2, dropout_p=0.0,
            softmax_scale=softmax_scale, causal=is_causal)
        y = y.transpose(1, 2).contiguous()
    elif actual == "sdpa_flash":
        if attn_bias is not None:
            # flash kernel 不支持任意加性 bias：直接走默认 SDPA 链（mem-efficient/
            # math），保留 attn_mask；不再像旧回落路径那样丢掉 bias 裸算。
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias, dropout_p=0.0,
                is_causal=is_causal, scale=softmax_scale)
            actual, reason = "sdpa", "bias_unavailable_on_flash"
        else:
            try:
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    y = F.scaled_dot_product_attention(
                        q, k, v, dropout_p=0.0, is_causal=is_causal, scale=softmax_scale)
            except RuntimeError as exc:                 # 驱动/硬件不支持时降级
                # 2026-12-08 修复：原来回落调用裸 SDPA，在 WSL ROCm 上 torch 会
                # 再次自动选中同一个坏掉的 FLASH/EFFICIENT kernel，抛第二次
                # hipErrorInvalidImage 直接把训练打死。必须显式钉死 MATH 后端。
                _warn_once("sdpa", f"sdpa_flash_runtime_fallback: {exc}"[:160], backend)
                if _HAS_SDPA_KERNEL:
                    with sdpa_kernel(SDPBackend.MATH):
                        y = F.scaled_dot_product_attention(
                            q, k, v, attn_mask=attn_bias, dropout_p=0.0,
                            is_causal=is_causal, scale=softmax_scale)
                else:                                   # pragma: no cover
                    y = F.scaled_dot_product_attention(
                        q, k, v, attn_mask=attn_bias, dropout_p=0.0,
                        is_causal=is_causal, scale=softmax_scale)
                actual, reason = "sdpa", "sdpa_flash_runtime_fallback_to_math"
    elif actual == "sdpa":
        # 2026-12-08：WSL/POSIX 上裸 SDPA 会自动选中坏掉的 FLASH 后端
        # (hipErrorInvalidImage)。即使调用方没走 gpu_env_fix，这里也钉死 MATH，
        # 保证任何入口的回滚路径都安全。Windows 保持原行为不动。
        if (os.name != "nt" and _HAS_SDPA_KERNEL and q.is_cuda
                and str(os.environ.get("PYRAGATE_SDPA_FLASH", "0")).strip().lower()
                not in ("1", "true", "yes")):
            with sdpa_kernel(SDPBackend.MATH):
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_bias, dropout_p=0.0,
                    is_causal=is_causal, scale=softmax_scale)
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias, dropout_p=0.0,
                is_causal=is_causal, scale=softmax_scale)
    else:                                            # math：显式强制，便于数值对齐
        if _HAS_SDPA_KERNEL:
            with sdpa_kernel(SDPBackend.MATH):
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_bias, dropout_p=0.0,
                    is_causal=is_causal, scale=softmax_scale)
        else:                                        # pragma: no cover
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias, dropout_p=0.0,
                is_causal=is_causal, scale=softmax_scale)

    if with_info:
        return y, {"requested": backend, "actual": actual, "reason": reason}
    return y
