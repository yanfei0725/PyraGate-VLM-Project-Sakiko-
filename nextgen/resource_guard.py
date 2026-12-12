"""Hard resource caps for production training — never crash the host again.

GPU: torch.cuda.set_per_process_memory_fraction (hard cap, OOM instead of system swap).
Host RAM: psutil virtual_memory + process RSS; abort cleanly before Windows thrashes.
"""
from __future__ import annotations

import gc
import os

import torch


def apply_gpu_cap(frac: float):
    """Set a hard per-process GPU memory fraction [0.1, 0.95]."""
    if not torch.cuda.is_available():
        return
    frac = max(0.1, min(0.95, float(frac)))
    torch.cuda.set_per_process_memory_fraction(frac, device=0)
    free, total = torch.cuda.mem_get_info(0)
    print(f"[guard] GPU hard cap = {frac:.2f} of {total / 1e9:.1f}GB "
          f"(free now {free / 1e9:.1f}GB)", flush=True)


class RamGuard:
    """Abort training (exit 77) if host RAM crosses a hard ceiling.

    Thresholds are fractions of total system RAM, and an absolute process RSS
    ceiling. Check is cheap (one psutil call every N steps).
    """

    def __init__(self, sys_frac: float = 0.88, rss_cap_gb: float = 22.0,
                 warn_frac: float = 0.80, every: int = 5, min_free_gb: float = 2.0):
        self.sys_frac = float(sys_frac)
        self.rss_cap_gb = float(rss_cap_gb)
        self.warn_frac = float(warn_frac)
        self.every = max(1, int(every))
        self.min_free_gb = float(min_free_gb)
        self._warned = False
        try:
            import psutil
            self.p = psutil.Process()
        except ImportError:
            self.p = None

    def check(self, step: int, tag: str = ""):
        if self.p is None or step % self.every:
            return
        vm = self.p.memory_info().rss / 1e9
        import psutil
        mem = psutil.virtual_memory()
        # 判定口径修正：Windows 会主动把空闲页填进 standby/cache，`used%` 长期
        # 停在 90%+ 并不代表会 thrash（实测 96% 时仍有 14GB available）。
        # 真正会拖死主机的是「可用物理内存见底」，所以主判据改成 avail 下限；
        # used% 仅作为「连 available 都算不出来」时的兜底。
        avail_gb = mem.available / 1e9
        sys_used = mem.percent / 100.0
        low_free = avail_gb < self.min_free_gb
        hard = (sys_used >= 0.985) or low_free or (vm >= self.rss_cap_gb)
        if hard:
            gc.collect()
            torch.cuda.empty_cache()
            raise SystemExit(
                f"[guard][ABORT] step={step} {tag}: available={avail_gb:.2f}GB "
                f"(floor {self.min_free_gb}GB), used={sys_used:.1%}, "
                f"process RSS={vm:.2f}GB (cap {self.rss_cap_gb}GB). "
                f"Stopped cleanly to protect the host.")
        if (sys_used >= self.warn_frac or avail_gb < 2 * self.min_free_gb) and not self._warned:
            self._warned = True
            print(f"[guard][warn] available={avail_gb:.2f}GB used={sys_used:.1%} "
                  f"RSS {vm:.2f}GB", flush=True)
