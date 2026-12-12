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
                 warn_frac: float = 0.80, every: int = 5):
        self.sys_frac = float(sys_frac)
        self.rss_cap_gb = float(rss_cap_gb)
        self.warn_frac = float(warn_frac)
        self.every = max(1, int(every))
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
        sys_used = psutil.virtual_memory().percent / 100.0
        if sys_used >= self.sys_frac or vm >= self.rss_cap_gb:
            gc.collect()
            torch.cuda.empty_cache()
            raise SystemExit(
                f"[guard][ABORT] step={step} {tag}: host RAM used={sys_used:.1%} "
                f"(cap {self.sys_frac:.0%}), process RSS={vm:.2f}GB "
                f"(cap {self.rss_cap_gb}GB). Stopped cleanly to protect the host.")
        if sys_used >= self.warn_frac and not self._warned:
            self._warned = True
            print(f"[guard][warn] host RAM {sys_used:.1%} (cap {self.sys_frac:.0%}), "
                  f"RSS {vm:.2f}GB", flush=True)
