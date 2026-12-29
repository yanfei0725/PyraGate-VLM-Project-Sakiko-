# -*- coding: utf-8 -*-
"""DTCWT6Guide（自研六方向高频引导）独立公开模块.

从训练脚本 s1_exdf_dtcwt6_all.py 抽出的纯模型定义（不依赖教师权重/训练缓存/内部脚本），
供 assemble_pyragate.py 等公开装配入口直接导入。
六方向复值 Gabor 带通（15/45/75/105/135/165°）+ 动态阈值软掩码 + 学习合成层（替代 2D-IDWT）。
"""
from __future__ import annotations
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

C_CH = 64
D = 3072

DIRECTIONS_DEG = (15, 45, 75, 105, 135, 165)


def _gabor_kernel(size: int, theta_deg: float, device, dtype) -> torch.Tensor:
    """生成复值方向带通核（实部偶对称、虚部奇对称，近似 Hilbert）。"""
    theta = torch.tensor(theta_deg * 3.14159265 / 180.0, device=device, dtype=dtype)
    r = torch.arange(-(size // 2), size // 2 + 1, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    xr = xx * torch.cos(theta) + yy * torch.sin(theta)
    sigma = torch.tensor(size / 4.0, device=device, dtype=dtype)
    env = torch.exp(-(xx * xx + yy * yy) / (2 * sigma * sigma))
    real = env * torch.cos(xr)
    imag = env * torch.sin(xr)
    return torch.complex(real, imag)


class DirectionalComplexBank(nn.Module):
    """六方向复值带通分析，输出每方向 (real, imag) 平面。"""

    def __init__(self, kernel_size: int = 5, directions=DIRECTIONS_DEG):
        super().__init__()
        self.k = int(kernel_size)
        self.directions = tuple(directions)
        self.weights = nn.ParameterDict({
            str(d): nn.Parameter(torch.zeros(1)) for d in self.directions})
        self._wcache = {}

    def _kernel_stack(self, device, dtype):
        """6 方向 × (real, imag) = 12 个核，按 [12, k, k] 缓存（按 device/dtype 键）。"""
        key = ("stack", str(device), dtype)
        w = self._wcache.get(key)
        if w is None:
            ks = []
            for dth in self.directions:
                kern = _gabor_kernel(self.k, dth, device, dtype)
                ks.append(kern.real)
                ks.append(kern.imag)
            w = torch.stack(ks, 0)   # [12, k, k]
            self._wcache[key] = w
        return w

    def weight12(self, device, dtype, channels):
        """合并的 depthwise 卷积权重 [12*C, 1, k, k]（groups=C），供单次 conv2d 使用。

        grouped conv 按输入通道分组：组 c 产出 12 个输出通道，故权重布局为
        out_ch = c*12 + j（j 为 [re0,im0,re1,im1,...] 的核序号）。
        """
        key = ("w12", str(device), dtype, int(channels))
        w = self._wcache.get(key)
        if w is None:
            ks = self._kernel_stack(device, dtype)             # [12, k, k]
            w = ks[None, :, :, :].expand(channels, 12, self.k, self.k) \
                  .reshape(12 * channels, 1, self.k, self.k).contiguous()
            self._wcache[key] = w
        return w

    def forward(self, x: torch.Tensor, direction: int) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B,C,H,W] 实数 -> (real, imag) 复系数平面。"""
        kern = _gabor_kernel(self.k, direction, x.device, x.dtype)
        wr_full = kern.real.unsqueeze(0).unsqueeze(0).expand(x.shape[1], 1, -1, -1)
        wi_full = kern.imag.unsqueeze(0).unsqueeze(0).expand(x.shape[1], 1, -1, -1)
        pad = self.k // 2
        real = F.conv2d(x, wr_full.reshape(x.shape[1], 1, self.k, self.k).to(x.dtype),
                        padding=pad, groups=x.shape[1])
        imag = F.conv2d(x, wi_full.reshape(x.shape[1], 1, self.k, self.k).to(x.dtype),
                        padding=pad, groups=x.shape[1])
        return real, imag


class DTCWT6Guide(nn.Module):
    """自研 DTCWT6 六方向高频提取 + 动态阈值软掩码 + 学习合成层(替代 2D-IDWT) 的残差高频引导。

    step0: g_hf=0 -> delta=0, 严格透传。
    """
    def __init__(self, d=D, c_ch=C_CH, k=5):
        super().__init__()
        self.d, self.c_ch = d, c_ch
        self.down = nn.Linear(d, c_ch)
        self.up = nn.Linear(c_ch, d)
        nn.init.normal_(self.down.weight, std=0.02 / math.sqrt(d)); nn.init.zeros_(self.down.bias)
        nn.init.normal_(self.up.weight, std=0.02 / math.sqrt(c_ch)); nn.init.zeros_(self.up.bias)
        self.bank = DirectionalComplexBank(kernel_size=k, directions=(15, 45, 75, 105, 135, 165))
        # 学习合成层: 6 方向 x (re,im) x c_ch 通道 -> c_ch 通道 (替代 IDWT 合成)
        self.synth = nn.Conv2d(12 * c_ch, c_ch, kernel_size=1, bias=False)
        nn.init.normal_(self.synth.weight, std=0.02 / math.sqrt(12 * c_ch))
        self.g_hf = nn.Parameter(torch.zeros(1))
        self.dirs = self.bank.directions

    def forward(self, y, grid=None):
        if os.environ.get("PYRAGATE_DTCWT6_FAST", "1") != "0":
            return self._forward_fast(y, grid=grid)
        return self._forward_orig(y)

    def _forward_fast(self, y, grid=None):
        """核预计算 + 12 路 depthwise 卷积合并为 1 次 conv2d（等价，零新增参数）。

        原实现每前向重建 6 次 Gabor 核、执行 12 次 conv2d + 1 次 cat；
        这里 12 个核按 (device,dtype,C) 缓存，一次 grouped conv 产出 [B*fl,12C,H,W]，
        再按 (6 方向, re/im, C) 视图做幅度阈值软掩码，省去 12 次调度与 cat 拷贝。
        """
        tok_s = self.down(y)
        dflat = self._mid(tok_s, int(y.shape[1]), grid=grid)
        return self.up(dflat).to(y.dtype), self.g_hf

    def add_residual_inplace(self, y, chunk=4096, grid=None):
        """y += g_hf * delta(y) 原地分块实现（数值等价，大幅省 fp32 全量中间）。

        720P (n=75,600, d=3072) 下原路径 y.float()/delta 各 929MB fp32；这里把
        down / up 两个大投影按 token 分块，中间 Gabor 段只在小通道 c_ch=64 上跑，
        峰值从 ~1.9GB 降到 ~0.2GB。逐元素运算与 y.add_(g.to(y.dtype) *
        delta.to(y.dtype)) 完全一致。
        """
        b, n = y.shape[0], y.shape[1]
        chunk = max(1, int(chunk))
        toks = [self.down(y[:, i:i + chunk].float()) for i in range(0, n, chunk)]
        tok_s = torch.cat(toks, dim=1) if len(toks) > 1 else toks[0]
        dflat = self._mid(tok_s, n, grid=grid)
        gb = self.g_hf.to(y.dtype)
        for i in range(0, n, chunk):
            d = self.up(dflat[:, i:i + chunk])
            y[:, i:i + chunk].add_(gb * d.to(y.dtype))

    def _mid(self, tok_s, n, grid=None):
        """Gabor 六方向分析 + 动态阈值软掩码 + 合成 + 保留低频；全在小通道上。

        grid 语义（P0 动态网格修复）：
          - 只要上游经 attach_grid_hook -> set_grid() 传入有效 (F,H,W)，默认即使用真实
            时空网格，消除非默认分辨率下退化为 (1,1,n) 的错误布局；
          - 强制校验 F*H*W == n，不匹配明确报错，不静默忽略；
          - 默认 720P 的真实网格 (9,15,22) 与旧硬编码一致 -> 逐位等价；
          - 回滚：PYRAGATE_GUIDE_GRID=0 恢复旧硬编码映射（仅调试用）。
        """
        b = tok_s.shape[0]
        force_legacy = os.environ.get("PYRAGATE_GUIDE_GRID", "1") == "0"
        valid_grid = (grid is not None and len(grid) == 3
                      and all(int(x) > 0 for x in grid))
        use_real_grid = valid_grid and not force_legacy
        if use_real_grid:
            fl, hl, wl = int(grid[0]), int(grid[1]), int(grid[2])
        else:
            fl, hl, wl = (9, 15, 22) if n == 2970 else ((9, 7, 8) if n == 504 else (1, 1, n))
        if fl * hl * wl != n:
            raise ValueError(f"[guide] grid {(fl, hl, wl)} 乘积 {fl*hl*wl} != token 数 {n}"
                             f"（上游 grid={grid}, force_legacy={force_legacy}）")
        c = self.c_ch
        s = tok_s.reshape(b, fl, hl, wl, c).permute(0, 1, 4, 2, 3).reshape(b * fl, c, hl, wl)
        s2 = s / (s.float().pow(2).mean(dim=(2, 3), keepdim=True).sqrt() + 1e-6)
        pad = self.bank.k // 2
        w12 = self.bank.weight12(s2.device, s2.dtype, c)      # [12C,1,k,k]，布局 out=c*12+j
        # 首次某卷积 shape 先热身一次并同步（丢弃结果）：ROCm 上 grouped conv 的首次
        # 调用存在冷启动偏差（实测首次与后续差 ~1e-3、偶发 NaN），热身一次后逐位稳定。
        ckey = (int(b * fl), int(c), int(hl), int(wl), str(s2.dtype), str(s2.device))
        warmed = getattr(self, "_warmed", None)
        if warmed is None or ckey not in warmed:
            F.conv2d(torch.zeros_like(s2), w12, padding=pad, groups=c)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._warmed = (warmed or set()) | {ckey}
        o = F.conv2d(s2, w12, padding=pad, groups=c)          # [B*fl, 12C, H, W]
        o6 = o.view(b * fl, c, len(self.dirs), 2, hl, wl)     # [B*fl, C, 6dir, 2(re/im), H, W]
        a = (o6.pow(2).sum(dim=3) + 1e-12).sqrt()             # [B*fl, C, 6, H, W] (re²+im²)
        thr = a.detach().mean(dim=(3, 4), keepdim=True)
        sc = a.detach().std(dim=(3, 4), keepdim=True) + 1e-6
        m = torch.sigmoid((a - thr) / sc)
        masked = (o6 * m.unsqueeze(3)).permute(0, 2, 3, 1, 4, 5) \
                   .reshape(b * fl, 12 * c, hl, wl)           # 还原 (dir,re/im,C) 通道序
        syn = self.synth(masked)
        delta_plane = syn + s
        return delta_plane.reshape(b, fl, c, hl, wl).permute(0, 1, 3, 4, 2).reshape(b, n, c)

    def _forward_orig(self, y):
        # 先在 token 域降维到 c_ch 通道, 再排成帧内 2D 平面 [B*fl, c_ch, hl, wl]
        tok_s = self.down(y)                                  # [B, N, c_ch]
        b, n = tok_s.shape[0], tok_s.shape[1]
        fl, hl, wl = (9, 15, 22) if n == 2970 else ((9, 7, 8) if n == 504 else (1, 1, n))
        meta = (b, fl, hl, wl, self.c_ch)
        s = tok_s.reshape(b, fl, hl, wl, self.c_ch).permute(0, 1, 4, 2, 3).reshape(b * fl, self.c_ch, hl, wl)
        s2 = s / (s.float().pow(2).mean(dim=(2, 3), keepdim=True).sqrt() + 1e-6)  # 归一化使阈值尺度稳定
        masked_planes = []
        for dth in self.dirs:
            re, im = self.bank(s2, dth)
            a = (re.pow(2) + im.pow(2) + 1e-12).sqrt()
            # DTB 精神: 动态阈值软掩码 (每方向按自身幅度分布自适应阈值, 可微)
            thr = a.detach().mean(dim=(2, 3), keepdim=True)
            sc = a.detach().std(dim=(2, 3), keepdim=True) + 1e-6
            m = torch.sigmoid((a - thr) / sc)
            masked_planes.extend([re * m, im * m])
        syn = self.synth(torch.cat(masked_planes, dim=1))     # 合成回 c_ch 平面
        delta_plane = syn + s                                 # 合成高频 + 保留低频
        dflat = delta_plane.reshape(b, fl, self.c_ch, hl, wl).permute(0, 1, 3, 4, 2).reshape(b, n, self.c_ch)
        return self.up(dflat).to(y.dtype), self.g_hf
