#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""自包含小波工具：LWT（提升 Haar）+ WPT（小波包），零外部依赖。

2026-11-29 替代频域 loss 里的 FFT/DCT。只作用于空间 H/W 维，输入 [..., H, W]。
- LWT (Lifting Haar)：正交 Haar，前向/反向纯 tensor 运算，GPU 可回传。
- WPT (Wavelet Packet)：在 LWT 基础上对四个子带继续分解，得到多尺度频带能量。

不引入 pywt。无参数、不进 state_dict，因此可热启动。
"""
import math
import torch

_S = 1.0 / math.sqrt(2.0)


def _as_float(x):
    return x.float() if x.is_floating_point() else x.to(torch.float32)


def _pad_to_levels(x, levels):
    """WPT levels 级要求 H/W 能被 2^levels 整除（H=28 做 3 级需 pad 到 32）。

    用 replicate padding：不丢边缘信息，且无新参数。
    """
    f = 2 ** int(levels)
    h, w = x.shape[-2], x.shape[-1]
    ph, pw = (f - h % f) % f, (f - w % f) % f
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode='replicate')
    return x


def lwt2(x, levels=1):
    """2D 正交 Haar LWT（C 写法：H/W 两级 separable 内联，2026-11-30）。

    x: [..., H, W] -> (LL, LH, HL, HH)，每个 [..., H/2, W/2]。
    前向顺序：H 维 even/odd -> L1,H1；W 维偶奇 -> LL,LH,HL,HH。
    与 _lwt2_legacy_v1 逐点等价（FP32/BF16 max_abs=0），差异只是写法内联，
    数学算子、系数、边界、递归结构完全不变。逆变换 ilwt2 无需修改。
    """
    x = _as_float(x)
    ev = x[..., 0::2, :]
    od = x[..., 1::2, :]
    L1 = (ev + od) * _S
    H1 = (ev - od) * _S
    a = L1[..., :, 0::2]
    b = L1[..., :, 1::2]
    c = H1[..., :, 0::2]
    d = H1[..., :, 1::2]
    LL = (a + b) * _S
    LH = (a - b) * _S
    HL = (c + d) * _S
    HH = (c - d) * _S
    if levels <= 1:
        return LL, LH, HL, HH
    return (lwt2(LL, levels - 1), LH, HL, HH)


def _lwt2_legacy_v1(x, levels=1):
    """替换前的原始写法（回退用），与 lwt2 逐点等价，未删改。"""
    x = _as_float(x)
    even = x[..., 0::2, :]
    odd = x[..., 1::2, :]
    L = (even + odd) * _S
    Hv = (even - odd) * _S
    Le, Lo = L[..., :, 0::2], L[..., :, 1::2]
    He, Ho = Hv[..., :, 0::2], Hv[..., :, 1::2]
    LL = (Le + Lo) * _S
    LH = (Le - Lo) * _S
    HL = (He + Ho) * _S
    HH = (He - Ho) * _S
    if levels <= 1:
        return LL, LH, HL, HH
    return (_lwt2_legacy_v1(LL, levels - 1), LH, HL, HH)


def ilwt2(coeffs):
    """lwt2 的逆变换：coeffs=(LL,LH,HL,HH)，返回重建的 x。

    关键是还原两层交错：
      1) W 维：Le/Lo -> L，He/Ho -> Hv
      2) H 维：even=(L+Hv)*s，odd=(L-Hv)*s，再交错回 x
    """
    LL, LH, HL, HH = coeffs
    Le = (LL + LH) * _S
    Lo = (LL - LH) * _S
    He = (HL + HH) * _S
    Ho = (HL - HH) * _S
    L = torch.stack([Le, Lo], dim=-1).reshape(*Le.shape[:-1], Le.shape[-1] * 2)
    Hv = torch.stack([He, Ho], dim=-1).reshape(*He.shape[:-1], He.shape[-1] * 2)
    even = (L + Hv) * _S
    odd = (L - Hv) * _S
    return torch.stack([even, odd], dim=-2).reshape(
        *even.shape[:-2], even.shape[-2] * 2, even.shape[-1])


def wpt_bands(x, levels=3):
    """小波包分解：返回每个叶子子带的归一化能量（替代 FFT 频谱能量分布）。

    x: [..., H, W] -> dict[str, Tensor]，key 如 'LL','LH','HV','DD'（长度=levels），
    value 为该子带能量占比，形状与 x 去掉末两维一致（通常是 [B] 或 [B,C]）。
    所有叶子尺寸相同，因此 mean 的比例等价于 sum 的比例。
    """
    bands = {}

    def rec(v, path, depth):
        if depth >= levels:
            bands[path] = v.pow(2).mean(dim=(-2, -1))
            return
        LL, LH, HL, HH = lwt2(v, 1)
        rec(LL, path + 'L', depth + 1)
        rec(LH, path + 'H', depth + 1)
        rec(HL, path + 'V', depth + 1)
        rec(HH, path + 'D', depth + 1)

    rec(_pad_to_levels(_as_float(x), levels), '', 0)
    total = None
    for v in bands.values():
        total = v if total is None else total + v
    total = total + 1e-12
    return {k: v / total for k, v in bands.items()}


def wpt_band_ratios(x, levels=3):
    """WPT 版低/中/高频能量占比，替代 x0_band_energy_ratios（仅日志用）。

    按子带路径中非 'L' 字符数分组：0=低、1=中、>=2=高。
    返回 [..., 3]，与旧 FFT 版三元组顺序一致。
    """
    bands = wpt_bands(x, levels=levels)
    acc = {0: None, 1: None, 2: None}
    for k, v in bands.items():
        g = min(sum(1 for ch in k if ch != 'L'), 2)
        acc[g] = v if acc[g] is None else acc[g] + v
    zero = next(iter(bands.values())) * 0.0
    return torch.stack([acc[g] if acc[g] is not None else zero for g in (0, 1, 2)], dim=-1)


def wpt_grid_loss(x, levels=3, hi_paths=None):
    """反网格：惩罚高频子带能量过高（plaid 格子纹集中在高频/对角带）。

    返回 per-sample 标量 [B]（对 C/T 已 mean 后的 x）。
    hi_paths=None 时用 "1 - 最低频LL…L"，等价于全部非最低频叶子能量之和。
    """
    bands = wpt_bands(x, levels=levels)
    if hi_paths is None:
        return (1.0 - bands['L' * levels]).clamp_min(0.0)
    ref = next(iter(bands.values()))
    hi = None
    for p in hi_paths:
        v = bands.get(p)
        if v is None:
            v = torch.zeros_like(ref)
        hi = v if hi is None else hi + v
    return hi


def wpt_band_energy_loss(pred, target, levels=3):
    """替代 x0_fourier_band_loss：匹配 WPT 频带能量占比。

    pred/target: [B,C,T,H,W]。返回标量 loss。
    """
    p = pred.float().mean(dim=(1, 2))  # [B,H,W] 亮度近似
    t = target.float().detach().mean(dim=(1, 2))
    bp = wpt_bands(p, levels=levels)
    bt = wpt_bands(t, levels=levels)
    loss = None
    for k in bp:
        d = (bp[k] - bt[k]).pow(2)
        loss = d if loss is None else loss + d
    return (loss / max(1, len(bp))).mean()


def wpt_local_energy(x, levels=3, eps=1e-12):
    """每个子带的**局部**能量占比图（不做空间平均，这是与 FFT 频谱 loss 的关键区别）。

    x: [B,H,W] 或 [B,C,H,W] -> dict[path -> Tensor[..., h, w]]，
    其中 h=H/2^levels, w=W/2^levels；逐位置所有子带占比之和为 1。
    这样"哪个 patch 的哪一带被均值化"能被直接定位，而不是被全局平均稀释。
    """
    bands = {}

    def rec(v, path, depth):
        if depth >= levels:
            bands[path] = v.pow(2)
            return
        LL, LH, HL, HH = lwt2(v, 1)
        rec(LL, path + 'L', depth + 1)
        rec(LH, path + 'H', depth + 1)
        rec(HL, path + 'V', depth + 1)
        rec(HH, path + 'D', depth + 1)

    rec(_pad_to_levels(_as_float(x), levels), '', 0)
    total = None
    for v in bands.values():
        total = v if total is None else total + v
    total = total + eps
    return {k: v / total for k, v in bands.items()}


def wpt_coeffs(x, levels=3):
    """叶子子带原始系数 dict[path -> [..., h, w]]。

    WPT 树直接复用 lwt2 的 lifting 算子（不另起一套滤波），保证可逆口径统一。
    """
    bands = {}

    def rec(v, path, depth):
        if depth >= levels:
            bands[path] = v
            return
        LL, LH, HL, HH = lwt2(v, 1)
        rec(LL, path + 'L', depth + 1)
        rec(LH, path + 'H', depth + 1)
        rec(HL, path + 'V', depth + 1)
        rec(HH, path + 'D', depth + 1)

    rec(_pad_to_levels(_as_float(x), levels), '', 0)
    return bands


def wpt_pyramid_coeffs(x, levels=3):
    """一次 WPT 分解，同时返回 1/2/3 级全部子带系数（无重复滤波）。

    返回 {level: {path: Tensor[N,h_l,w_l]}}：
      level1: 4 带 [N,14,24]（patch 尺度，能量估计最稳）
      level2: 16 带 [N,7,12]
      level3: 64 带 [N,4,6]（逐系数对齐用，不做统计能量估计）
    """
    out = {l: {} for l in range(1, int(levels) + 1)}

    def rec(v, path, depth):
        if depth >= levels:
            out[levels][path] = v
            return
        LL, LH, HL, HH = lwt2(v, 1)
        lvl = depth + 1
        out[lvl][path + 'L'] = LL
        out[lvl][path + 'H'] = LH
        out[lvl][path + 'V'] = HL
        out[lvl][path + 'D'] = HH
        for child, cpath in ((LL, 'L'), (LH, 'H'), (HL, 'V'), (HH, 'D')):
            rec(child, path + cpath, depth + 1)

    rec(_pad_to_levels(_as_float(x), levels), '', 0)
    return out


def _adapt2d(x, size):
    """把 [N,h,w] 能量图自适应池化到目标网格（用于跨尺度加权）。"""
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    return torch.nn.functional.adaptive_avg_pool2d(
        x.unsqueeze(1), tuple(size)).squeeze(1)


_COLLAPSE_EMA = {}


def x0_wavelet_band_loss(pred, teacher, weight=0.15, levels=3,
                         sigma=None, sigma_weighted=False, eps=1e-8,
                         lambda_e=1.0, lambda_c=0.5,
                         collapse_alpha=0.5, collapse_gain=2.0,
                         collapse_grad_mode='ema', collapse_ema_decay=0.9,
                         collapse_ema_key='default', return_breakdown=False):
    """跨尺度 WPT 细节丢失监督（GPT 意见修正版，零依赖 / 无参数 / 可热启动）。

    核心修正：不再把三层全压在 Level-3 的 24 系数（能量估计 rel_std≈0.29，
    且 112×128 区域比 plaid 灰块大 3 倍，定位不准）。改为按统计可靠性分工，
    一次金字塔分解（wpt_pyramid_coeffs），零重复滤波：

      检测层 Level-1 (14×24, 32×32 原始像素 = patch 尺度, rel_std≈0.08):
        D_p = Σ_b ω_b·max(0, α·E_target,b − E_pred,b)，目标相关阈值，
        只抓相对目标的异常下降，用最稳的估计定位"哪个 patch 塌了"。

      能量层 Level-2 (7×12, 84 系数, rel_std≈0.15):
        逐 patch 逐带 log 能量差，非对称——下降罚 1.5×、上升罚 0.5×。

      结构层 Level-3 (4×6, 逐系数对齐, 不做统计能量估计):
        局部归一化系数图 L1，防止用随机高频噪声骗过能量约束。

    检测层的 collapse map 经 adaptive_avg_pool 下采样，动态放大能量层与
    结构层在坍塌 patch 上的监督权重。所有 sqrt 都在 (var+eps) 内部。
    """
    p = _as_float(pred).reshape(-1, pred.shape[-2], pred.shape[-1])
    t = _as_float(teacher).detach().reshape(-1, teacher.shape[-2], teacher.shape[-1])
    pyr_p = wpt_pyramid_coeffs(p, levels=levels)
    pyr_t = wpt_pyramid_coeffs(t, levels=levels)

    bw = 1.0
    if sigma_weighted and sigma is not None:
        s = _as_float(sigma).reshape(-1).clamp(0.0, 1.0).mean()
        bw = (1.0 - s).pow(2).clamp_min(0.05)

    def _hi(d):
        return {k: v for k, v in d.items() if any(ch != 'L' for ch in k)}

    # ---------- 检测层：Level-1，patch 尺度，最稳 ----------
    d_map = None
    for k, cp in _hi(pyr_p[1]).items():
        ct = pyr_t[1][k]
        omega = 1.0 + 0.25 * sum(1 for ch in k if ch != 'L')
        d_k = omega * (float(collapse_alpha) * ct.pow(2) - cp.pow(2)).clamp_min(0)
        d_map = d_k if d_map is None else d_map + d_k

    # ---------- 能量层：Level-2，84 系数，统计稳定 ----------
    # 三段式非对称（2026-11-29 诊断 B 修正）：
    #   下降         → 1.5×（Plaid 灰块 = 能量丢失，重罚）
    #   小幅上升     → 0.5×（允许合理过冲，避免压制正常纹理）
    #   大幅上升>1.5 → 1.5×（防止模型靠注入高频噪声骗过 Loss）
    # 旧两档式(1.5/0.5)会让 2×噪声 loss 反而低于 1×噪声，等于奖励过冲。
    up_cap = math.log(1.5)
    e_map = None
    for k, cp in _hi(pyr_p[2]).items():
        ct = pyr_t[2][k]
        Ep, Et = cp.pow(2), ct.pow(2)
        omega = 1.0 + 0.25 * sum(1 for ch in k if ch != 'L')
        lr = (Ep + float(eps)).log() - (Et + float(eps)).log()
        e_k = omega * (
            1.5 * lr.clamp(max=0).abs()
            + 0.5 * lr.clamp(min=0.0, max=up_cap)
            + 1.5 * (lr - up_cap).clamp(min=0.0))
        e_map = e_k if e_map is None else e_map + e_k

    # ---------- 结构层：Level-3，逐系数对齐（不需要统计估计） ----------
    s_map = None
    for k, cp in _hi(pyr_p[3]).items():
        ct = pyr_t[3][k]
        omega = 1.0 + 0.25 * sum(1 for ch in k if ch != 'L')
        pm = cp.mean(dim=(-2, -1), keepdim=True)
        tm = ct.mean(dim=(-2, -1), keepdim=True)
        pv = (cp - pm).pow(2).mean(dim=(-2, -1), keepdim=True)
        tv = (ct - tm).pow(2).mean(dim=(-2, -1), keepdim=True)
        pn = (cp - pm) / (pv + float(eps)).sqrt()
        tn = (ct - tm) / (tv + float(eps)).sqrt()
        s_k = omega * (pn - tn).abs()          # [N,h3,w3]，保留逐 patch
        s_map = s_k if s_map is None else s_map + s_k

    # ---------- 坍塌检测动态加权：Level-1 map 下采样到各层 ----------
    ne, ns = max(1, len(_hi(pyr_p[2]))), max(1, len(_hi(pyr_p[3])))
    mode = str(collapse_grad_mode).lower()
    if float(collapse_gain) > 0 and d_map is not None:
        if mode == 'none':
            dd = d_map                      # 梯度可回流：检测器本身成为可优化通道
        elif mode == 'ema':
            # EMA 平滑的检测图（慢变，减少单步噪声但对欺骗仍可微）
            cur = d_map
            key = str(collapse_ema_key)
            old = _COLLAPSE_EMA.get(key)
            if old is None or tuple(old.shape) != tuple(cur.shape):
                old = cur.detach().clone()
            dd = float(collapse_ema_decay) * old + (1.0 - float(collapse_ema_decay)) * cur
            _COLLAPSE_EMA[key] = dd.detach()
        else:  # detach（默认，用户初始倾向）
            dd = d_map.detach()
        we_map = _adapt2d(dd, e_map.shape[-2:])
        ws_map = _adapt2d(dd, s_map.shape[-2:])
        we = 1.0 + float(collapse_gain) * (
            we_map / (we_map.mean() + float(eps))).clamp(max=5.0)
        ws = 1.0 + float(collapse_gain) * (
            ws_map / (ws_map.mean() + float(eps))).clamp(max=5.0)
        e_final = (e_map * we).mean() / ne
        s_final = (s_map * ws).mean() / ns
    else:
        dd = d_map.detach() if d_map is not None else None
        e_final = e_map.mean() / ne
        s_final = s_map.mean() / ns

    total = float(weight) * bw * (
        float(lambda_e) * e_final + float(lambda_c) * s_final)
    if return_breakdown:
        return {
            'loss': total,
            'energy': float(weight) * bw * float(lambda_e) * e_final,
            'struct': float(weight) * bw * float(lambda_c) * s_final,
            'd_map': d_map, 'we_map': we_map if dd is not None else None,
            'e_map': e_map, 's_map': s_map,
        }
    return total


# ---------------------------------------------------------------------------
# DCT-II 实数频谱后端：替代 FFT 的全局能量路由 / 频带分解。
# 正交基按 (n, device, dtype) 缓存；无参数、不进 state_dict，可热启动。
# ---------------------------------------------------------------------------
_DCT_BASIS = {}


def _dct_basis(n, device, dtype):
    key = (int(n), str(device), str(dtype))
    b = _DCT_BASIS.get(key)
    if b is None:
        # 2026-11-30 N8：缓存若在某次 torch.inference_mode() 前向里首次创建，
        # 会成为 inference tensor；后续 backward 用它做 matmul 即触发
        # "Inference tensors cannot be saved for backward"（selftest 真因）。
        # 这里强制普通张量上下文，并在返回前兜底 clone。
        with torch.inference_mode(False), torch.no_grad():
            k = torch.arange(n, device=device, dtype=torch.float64)
            j = torch.arange(n, device=device, dtype=torch.float64)
            B = torch.cos((math.pi / n) * k[:, None] * (j[None, :] + 0.5))
            B[0] = B[0] * (1.0 / math.sqrt(2.0))
            b = (B * math.sqrt(2.0 / n)).to(dtype)
            if b.is_inference():
                b = b.clone()
        _DCT_BASIS[key] = b
    return b


def dct2(x):
    """2D DCT-II：[..., H, W] -> [..., H, W]，实数。输入自动升 fp32，输出回原 dtype。"""
    orig = x.dtype
    v = _as_float(x)
    H, W = v.shape[-2], v.shape[-1]
    BH, BW = _dct_basis(H, v.device, v.dtype), _dct_basis(W, v.device, v.dtype)
    return torch.matmul(torch.matmul(BH, v), BW.transpose(-2, -1)).to(orig)


def idct2(x):
    """dct2 的逆（DCT-III）：[..., H, W] -> [..., H, W]。"""
    orig = x.dtype
    v = _as_float(x)
    H, W = v.shape[-2], v.shape[-1]
    BH, BW = _dct_basis(H, v.device, v.dtype), _dct_basis(W, v.device, v.dtype)
    return torch.matmul(torch.matmul(BH.transpose(-2, -1), v), BW).to(orig)


def dct1_seq(x):
    """1D DCT-II 沿序列维 dim=1：[B, N, C] -> [B, N, C] 实数频谱。

    替代 FreqBranch 里的 torch.fft.rfft(z, dim=1).abs()，无复数。
    """
    orig = x.dtype
    v = _as_float(x)
    n = v.shape[1]
    B = _dct_basis(n, v.device, v.dtype)
    return torch.matmul(B, v).to(orig)


def dct_band_masks(h, w, band_low=0.05, band_mid_high=0.25,
                   device=None, dtype=torch.float32):
    """DCT 域低/中/高频掩码，均 [H, W]（无 FFT 的半平面 + multiplicity）。

    DCT 能量集中在左上角。2026-12-01 P2 修复：DCT 第 k 个系数的物理频率
    是 k/(2N)，因此这里用 k/(2N) 与 FFT 的 cycles/pixel 口径对齐；旧实现
    用 k/N，会把 0.25 的阈值实际放到 0.125 cycles/pixel。
    """
    fy = torch.arange(h, device=device, dtype=dtype).view(-1, 1) / max(2 * h, 1)
    fx = torch.arange(w, device=device, dtype=dtype).view(1, -1) / max(2 * w, 1)
    radial = (fy.pow(2) + fx.pow(2)).sqrt()
    low = (radial <= float(band_low)).to(dtype)
    mid = ((radial > float(band_low)) & (radial <= float(band_mid_high))).to(dtype)
    high = (radial > float(band_mid_high)).to(dtype)
    return low, mid, high


# ---------------------------------------------------------------------------
# 2026-11-30 DTCWPT: Dual-Tree Complex Wavelet Packet Transform
# 两棵实 WPT 树：Tree A = 标准 Haar；Tree B = H/W 各平移 1 采样后的 Haar。
# 两树互为近似 Hilbert 对，叶子复能量 |c|^2 = A^2 + B^2。
# 相比单树 Haar WPT：近似平移不变 + 方向选择性（对棋盘格平移伪影更稳）。
# 无参数、不进 state_dict、GPU 可回传、旧 checkpoint 可热启动。
# ---------------------------------------------------------------------------

def _haar4(v):
    """单次 2D 正交 Haar，返回 4 个子带（复用 lwt2 的口径）。"""
    return lwt2(v, 1)


def _roll2(v, sh=1, sw=1):
    return torch.roll(v, shifts=(int(sh), int(sw)), dims=(-2, -1))


def dtcwpt_pyramid_coeffs(x, levels=3, shift=1):
    """双树复小波包金字塔：一次分解同时返回 1/2/3 级全部子带。

    返回 {level: {path: (a, b)}}，a/b 分别是 Tree A / Tree B 的实系数张量，
    形状与 wpt_pyramid_coeffs 完全一致（level1 [N,14,24] 等），因此上层
    监督逻辑可以直接复用，只需把 `v.pow(2)` 改为 `a.pow(2)+b.pow(2)`。

    两棵树各自递归：Tree A 对自身继续标准 Haar，Tree B 每层先平移再 Haar。
    """
    x = _pad_to_levels(_as_float(x), levels)
    out = {l: {} for l in range(1, int(levels) + 1)}

    def rec(a, b, path, depth):
        if depth >= levels:
            out[levels][path] = (a, b)
            return
        a_LL, a_LH, a_HL, a_HH = _haar4(a)
        b_LL, b_LH, b_HL, b_HH = _haar4(_roll2(b, shift, shift))
        lvl = depth + 1
        for av, bv, ch in ((a_LL, b_LL, 'L'), (a_LH, b_LH, 'H'),
                           (a_HL, b_HL, 'V'), (a_HH, b_HH, 'D')):
            out[lvl][path + ch] = (av, bv)
            rec(av, bv, path + ch, depth + 1)

    rec(x, _roll2(x, shift, shift), '', 0)
    return out


def dtc_energy(pair):
    """复系数 (A,B) 的能量 |c|^2 = A^2 + B^2，形状与 pair[0] 一致。"""
    a, b = pair
    return a.pow(2) + b.pow(2)


def dtcwpt_bands(x, levels=3):
    """叶子归一化复能量 dict，接口与 wpt_bands 一致（日志/占比用）。"""
    pyr = dtcwpt_pyramid_coeffs(x, levels=levels)
    bands = {p: dtc_energy(c).mean(dim=(-2, -1))
             for p, c in pyr[int(levels)].items()}
    total = None
    for v in bands.values():
        total = v if total is None else total + v
    total = total + 1e-12
    return {k: v / total for k, v in bands.items()}


def dtcwpt_band_ratios(x, levels=3):
    """DTCWPT 版低/中/高频能量占比，返回 [..., 3]，与 wpt_band_ratios 同口径。"""
    bands = dtcwpt_bands(x, levels=levels)
    acc = {0: None, 1: None, 2: None}
    for k, v in bands.items():
        g = min(sum(1 for ch in k if ch != 'L'), 2)
        acc[g] = v if acc[g] is None else acc[g] + v
    zero = next(iter(bands.values())) * 0.0
    return torch.stack([acc[g] if acc[g] is not None else zero for g in (0, 1, 2)], dim=-1)


def x0_dtcwpt_band_loss(pred, teacher, weight=0.15, levels=3,
                        sigma=None, sigma_weighted=False, eps=1e-8,
                        lambda_e=1.0, lambda_c=0.5,
                        collapse_alpha=0.5, collapse_gain=2.0,
                        collapse_grad_mode='ema', collapse_ema_decay=0.9,
                        collapse_ema_key='dtcwpt', shift=1,
                        return_breakdown=False):
    """DTCWPT 跨尺度细节监督，三层结构与 x0_wavelet_band_loss 完全对齐。

    唯一差异：子带能量从单树 `v.pow(2)` 换成双树复能量 `a.pow(2)+b.pow(2)`；
    结构层逐系数归一化 L1 改为实部/虚部各算一次取平均，保留相位/方向信息。
    不做任何架构改动，权重/σ 加权/坍塌动态加权口径全部沿用。
    """
    p = _as_float(pred).reshape(-1, pred.shape[-2], pred.shape[-1])
    t = _as_float(teacher).detach().reshape(-1, teacher.shape[-2], teacher.shape[-1])
    pyr_p = dtcwpt_pyramid_coeffs(p, levels=levels, shift=shift)
    pyr_t = dtcwpt_pyramid_coeffs(t, levels=levels, shift=shift)

    bw = 1.0
    if sigma_weighted and sigma is not None:
        s = _as_float(sigma).reshape(-1).clamp(0.0, 1.0).mean()
        bw = (1.0 - s).pow(2).clamp_min(0.05)

    def _hi(d):
        return {k: v for k, v in d.items() if any(ch != 'L' for ch in k)}

    # 检测层 Level-1：复能量差，目标相关阈值
    d_map = None
    for k, cp in _hi(pyr_p[1]).items():
        ct = pyr_t[1][k]
        omega = 1.0 + 0.25 * sum(1 for ch in k if ch != 'L')
        d_k = omega * (float(collapse_alpha) * dtc_energy(ct)
                       - dtc_energy(cp)).clamp_min(0)
        d_map = d_k if d_map is None else d_map + d_k

    # 能量层 Level-2：三段式非对称 log 能量比（与单树版同口径）
    up_cap = math.log(1.5)
    e_map = None
    for k, cp in _hi(pyr_p[2]).items():
        ct = pyr_t[2][k]
        Ep, Et = dtc_energy(cp), dtc_energy(ct)
        omega = 1.0 + 0.25 * sum(1 for ch in k if ch != 'L')
        lr = (Ep + float(eps)).log() - (Et + float(eps)).log()
        e_k = omega * (
            1.5 * lr.clamp(max=0).abs()
            + 0.5 * lr.clamp(min=0.0, max=up_cap)
            + 1.5 * (lr - up_cap).clamp(min=0.0))
        e_map = e_k if e_map is None else e_map + e_k

    # 结构层 Level-3：实部/虚部各自局部归一化 L1，取平均（保留相位方向信息）
    s_map = None
    for k, cp in _hi(pyr_p[3]).items():
        ct = pyr_t[3][k]
        omega = 1.0 + 0.25 * sum(1 for ch in k if ch != 'L')
        acc = None
        for c in (0, 1):
            pm = cp[c].mean(dim=(-2, -1), keepdim=True)
            tm = ct[c].mean(dim=(-2, -1), keepdim=True)
            pv = (cp[c] - pm).pow(2).mean(dim=(-2, -1), keepdim=True)
            tv = (ct[c] - tm).pow(2).mean(dim=(-2, -1), keepdim=True)
            pn = (cp[c] - pm) / (pv + float(eps)).sqrt()
            tn = (ct[c] - tm) / (tv + float(eps)).sqrt()
            one = omega * (pn - tn).abs()
            acc = one if acc is None else acc + one
        s_k = acc * 0.5
        s_map = s_k if s_map is None else s_map + s_k

    ne, ns = max(1, len(_hi(pyr_p[2]))), max(1, len(_hi(pyr_p[3])))
    mode = str(collapse_grad_mode).lower()
    if float(collapse_gain) > 0 and d_map is not None:
        if mode == 'none':
            dd = d_map
        elif mode == 'ema':
            cur = d_map
            key = str(collapse_ema_key)
            old = _COLLAPSE_EMA.get(key)
            if old is None or tuple(old.shape) != tuple(cur.shape):
                old = cur.detach().clone()
            dd = float(collapse_ema_decay) * old + (1.0 - float(collapse_ema_decay)) * cur
            _COLLAPSE_EMA[key] = dd.detach()
        else:
            dd = d_map.detach()
        we_map = _adapt2d(dd, e_map.shape[-2:])
        ws_map = _adapt2d(dd, s_map.shape[-2:])
        we = 1.0 + float(collapse_gain) * (
            we_map / (we_map.mean() + float(eps))).clamp(max=5.0)
        ws = 1.0 + float(collapse_gain) * (
            ws_map / (ws_map.mean() + float(eps))).clamp(max=5.0)
        e_final = (e_map * we).mean() / ne
        s_final = (s_map * ws).mean() / ns
    else:
        e_final = e_map.mean() / ne
        s_final = s_map.mean() / ns

    total = float(weight) * bw * (
        float(lambda_e) * e_final + float(lambda_c) * s_final)
    if return_breakdown:
        return {
            'loss': total,
            'energy': float(weight) * bw * float(lambda_e) * e_final,
            'struct': float(weight) * bw * float(lambda_c) * s_final,
            'd_map': d_map, 'e_map': e_map, 's_map': s_map,
        }
    return total


if __name__ == '__main__':
    torch.manual_seed(0)
    x = torch.randn(2, 3, 28, 48, requires_grad=True)
    c = lwt2(x)
    y = ilwt2(c)
    print('reconstruct err', (x - y).abs().max().item())
    b = wpt_bands(x.detach(), levels=2)
    bs = None
    for v in b.values():
        bs = v if bs is None else bs + v
    print('band sum mean', bs.mean().item(), 'n_bands', len(b))
    g = wpt_grid_loss(x.mean(dim=1))  # 按约定先 mean 掉 C 维 -> [B,H,W]
    print('grid loss', tuple(g.shape), g.detach().mean().item())
    g.sum().backward()
    print('grad finite', bool(torch.isfinite(x.grad).all().item()))
    e = wpt_band_energy_loss(x.detach().unsqueeze(2), x.detach().unsqueeze(2))
    print('band energy loss', e.item())
    yd = idct2(dct2(x.detach()))
    print('dct reconstruct err', (x.detach() - yd).abs().max().item())
    ml, mm, mh = dct_band_masks(28, 48)
    print('dct masks cover', float((ml + mm + mh).min().item()),
          float((ml + mm + mh).max().item()))
    s1 = dct1_seq(torch.randn(2, 16, 8))
    print('dct1 seq', tuple(s1.shape), bool(torch.isfinite(s1).all().item()))
    xi = x.detach().unsqueeze(2)  # [2,3,1,28,48]
    wi = x0_wavelet_band_loss(xi, xi)
    wd = x0_wavelet_band_loss(xi, torch.randn_like(xi))
    print('x0 wpt loss identical', round(wi.item(), 8), 'diff', round(wd.item(), 6))
    xg = xi.clone().requires_grad_(True)
    x0_wavelet_band_loss(xg, torch.randn_like(xg)).backward()
    print('x0 wpt grad finite', bool(torch.isfinite(xg.grad).all().item()))
    c3 = wpt_coeffs(torch.randn(2, 28, 48), levels=3)
    print('wpt3 coeffs', len(c3), 'LLL', tuple(c3['LLL'].shape),
          'hi', sum(1 for k in c3 if any(ch != 'L' for ch in k)))
    z3 = torch.randn(2, 28, 48, requires_grad=True)
    r3 = wpt_coeffs(z3, levels=3)
    assert len(r3) == 64 and tuple(r3['LLL'].shape) == (2, 4, 6)
    x0_wavelet_band_loss(z3.unsqueeze(1).unsqueeze(2),
                         torch.randn(2, 1, 1, 28, 48)).backward()
    print('wpt3 loss grad finite', bool(torch.isfinite(z3.grad).all().item()),
          'gradmax', float(z3.grad.abs().max()))
    tt = torch.randn(2, 28, 48)
    pg = tt.clone().unsqueeze(1)
    pb = tt.clone(); pb[:, :14, :24] = 0.0   # 局部 patch 塌成常数
    pb = pb.unsqueeze(1)
    lg = x0_wavelet_band_loss(pg, tt.unsqueeze(1))
    lb = x0_wavelet_band_loss(pb, tt.unsqueeze(1))
    print('collapse sensitivity good/bad', round(lg.item(), 6),
          round(lb.item(), 6), 'bad>good', bool(lb > lg))
