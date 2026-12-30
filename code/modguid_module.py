# -*- coding: utf-8 -*-
"""Modulation Guidance（V1.1 默认启用）：把文本池化嵌入注入 AdaLN 调制，使其感知文本。

结构：P = up(down(pooled_text))，TextModProj(rank=128, 4096->128->18432)，
参数 2,883,584（≈2.75 MiB BF16 / 11.0 MiB FP32），不触碰 30 层主干权重。
注入点：dm.time_projection 输出 [B,1,18432]（unflatten(2,(6,3072)) 前）。

生产语义（与 MODGUID_VERDICT.md 真图评估逐位一致）：
  - 捕获真实 cond 分支（CFG 第一个分支）的 context.mean(1) 作为 pooled_text；
  - cond / uncond 两分支注入同一 delta，不改变 CFG 差值结构，只整体赋予 AdaLN 文本语义；
  - P=0 或 alpha=0 时逐位透传；P 推理期固定，免训练。

实测开销（modguid_overhead.json，12 步 euler CFG6 720P）：
  耗时 +0.06s（+0.53%）、峰值显存 +0.01 GiB（≈10 MiB）、latent rel=0.0999。

回滚：PYRAGATE_MODGUID=0；强度：PYRAGATE_MODGUID_ALPHA（默认 1.0）。
"""
import os
import torch
import torch.nn as nn


class TextModProj(nn.Module):
    def __init__(self, d_in=4096, d_out=18432, rank=128):
        super().__init__()
        self.down = nn.Linear(d_in, rank, bias=False)
        self.up = nn.Linear(rank, d_out, bias=False)
        nn.init.zeros_(self.up.weight)  # step0 逐位等价

    def forward(self, pooled):
        return self.up(self.down(pooled))

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class ModGuidInstaller:
    """往 WanModel 注入 Modulation Guidance，返回可移除句柄。"""

    def __init__(self, dm, rank=128, alpha=1.0, device=None, dtype=torch.float32):
        self.dm = dm
        self.alpha = alpha
        self.P = TextModProj(rank=rank).to(device or next(dm.parameters()).device, dtype)
        self.state = {"ctx": None, "pooled": None, "calls": 0}
        self._h_ctx = None
        self._h_tp = None

    def install(self, cond_pooled=None):
        """cond_pooled: 可选显式 [B,4096] 文本池化；None 时自动捕获首个 CFG cond 分支。"""
        dm = self.dm
        state = self.state
        P = self.P
        alpha = self.alpha
        if cond_pooled is not None:
            state["pooled"] = cond_pooled.detach()

        def ctx_hook(mod, args, kwargs):
            ctx = args[2] if len(args) > 2 else kwargs.get("context")
            if torch.is_tensor(ctx):
                state["ctx"] = ctx.detach()

        def tp_hook(mod, args, out):
            state["calls"] += 1
            if state["pooled"] is None:
                ctx = state["ctx"]
                if ctx is None:
                    return out
                # 首个 time_projection 调用来自 CFG 的 positive cond 分支 -> 真实 prompt 文本
                state["pooled"] = ctx.float().mean(dim=1).detach()  # [B,4096]
            pooled = state["pooled"].to(P.down.weight.device)
            delta = P(pooled).to(out.dtype).view(out.shape[0], 1, -1)  # [B,1,18432]
            return out + alpha * delta

        self._h_ctx = dm.register_forward_pre_hook(ctx_hook, with_kwargs=True)
        self._h_tp = dm.time_projection.register_forward_hook(tp_hook)
        return self

    def remove(self):
        if self._h_ctx is not None:
            self._h_ctx.remove(); self._h_ctx = None
        if self._h_tp is not None:
            self._h_tp.remove(); self._h_tp = None

    def zero(self):
        with torch.no_grad():
            nn.init.zeros_(self.P.up.weight)

    def save(self, path):
        torch.save({"P": {k: v.cpu() for k, v in self.P.state_dict().items()},
                    "alpha": self.alpha, "rank": self.P.down.weight.shape[1]}, path)

    def load(self, path):
        sd = torch.load(path, map_location="cpu")
        self.P.load_state_dict(sd["P"])
        self.alpha = sd.get("alpha", 1.0)


DEFAULT_ALPHA = 1.0


def install_default(dm, weights_dir, device=None, dtype=torch.float32):
    """生产装配入口：返回 (installer, info)；PYRAGATE_MODGUID=0 关闭。"""
    if os.environ.get("PYRAGATE_MODGUID", "1").strip().lower() in ("0", "false", "no", "off"):
        return None, {"installed": False, "reason": "env"}
    pfile = os.path.join(str(weights_dir), "modguid_P.pt")
    if not os.path.exists(pfile):
        return None, {"installed": False, "reason": "ckpt_missing"}
    try:
        alpha = float(os.environ.get("PYRAGATE_MODGUID_ALPHA", str(DEFAULT_ALPHA)))
    except Exception:
        alpha = DEFAULT_ALPHA
    mg = ModGuidInstaller(dm, rank=128, alpha=alpha, device=device, dtype=dtype)
    mg.load(pfile)
    mg.alpha = alpha
    mg.install()
    info = {"installed": True, "alpha": alpha, "params": mg.P.param_count(),
            "dtype": "fp32", "ckpt": "modguid_P.pt", "reason": "default"}
    return mg, info
