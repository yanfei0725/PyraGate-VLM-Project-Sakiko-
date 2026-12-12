"""P6 AMFR 完整重建链：SharedDecomposition → Selector → FrequencyProcessing
→ ReversibleSynthesis + ResidualCorrection → VAE/Latent 接口。

文档要求（`pyragate_final_architecture.txt` §三 P6 / `gpt_audit_think41s.txt`）：
1 Shared Reversible Decomposition（DCT/LWT/WPT/DTCWT 共用可逆基底）
2 Adaptive Representation Selector（片段级自适应，不是逐帧选树）
3 Frequency-Specific Processing（低频结构/中频形状/高频细节/方向相位）
4 Reversible Synthesis + Residual Correction（有界、初始化恒等）
5 Reconstruction Output（接 VAE / Latent 接口）

硬约束：
- 不做完整 3D DTCWPT（直接 raise）；
- 空间 2D 分解 + 时间 1D LWT；
- DTCWT 相位必须低幅值可靠性门控；
- 高频能量 != 画质，所以增益有界且输出门控初始化为 0（默认不破坏生成）；
- AMFR 必须真正接入 forward，不得是孤儿。
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from ...contracts.ir import Representation, SpectralBundle
from .dct import dct_2d, idct_2d
from .dtcwt import directional_decompose, directional_reconstruct
from .lwt import lwt2, ilwt2
from .wpt import wpt2_forward, wpt2_inverse
from .selector import (
    AdaptiveRepresentationSelector, FrequencySpecificProcessor,
    band_stats,
)
from .synthesis import (
    ReversibleSynthesizer, ResidualCorrection,
    ilwt1_temporal, lwt1_temporal,
)
from .vae import VAEInterface
from .node_wpt import NodeBatchedWPT, frequency_residual as phi_f_residual


class AMFR(nn.Module):
    """自适应多表示频率重建。默认开启，输出门控为 0 保证不破坏主干。"""

    def __init__(self, cfg):
        super().__init__()
        d = getattr(cfg, "hidden_dim", 2304)
        self.cfg = cfg
        self.on = getattr(cfg, "amfr_on", True)
        self.dct_on = getattr(cfg, "dct_on", True)
        self.lwt_on = getattr(cfg, "lwt_on", True)
        self.wpt_on = getattr(cfg, "wpt_on", True)
        self.dtcwt_on = getattr(cfg, "dtcwt_on", True)
        self.lifting_on = getattr(cfg, "lifting_on", True)
        self.dtcwt6_on = getattr(cfg, "dtcwt6_on", True)
        # CDF lifting 后端（有界可学习残差，严格可逆）与六方向复值方向后端
        from .lifting import LearnableLifting
        from .dtcwt6 import CDDWT6
        self.lifting = LearnableLifting(getattr(cfg, "lifting_base", "cdf97")) \
            if self.lifting_on else None
        self.dir6 = CDDWT6(cfg) if self.dtcwt6_on else None
        self.levels = int(getattr(cfg, "wpt_levels", 2))
        self.node_wpt = NodeBatchedWPT(cfg) if self.wpt_on else None
        self.phi_f_on = bool(getattr(cfg, "phi_f_on", True))
        if getattr(cfg, "full_3d_dtcwpt", False):
            raise ValueError("full_3d_dtcwpt 已被否决，AMFR 不接受开启")

        self.selector = AdaptiveRepresentationSelector(levels=self.levels)
        self.processor = FrequencySpecificProcessor(bands=4)
        # 可学习但**有界**的频带增益；初始化为恒等 1（通过 +tanh(gain) 的 gain=0）
        self.band_gain = nn.Parameter(torch.zeros(4))
        self.temporal_gain = nn.Parameter(torch.zeros(1))
        self.out_gate = nn.Parameter(torch.zeros(1))   # 初始化 0 → 输出 = 输入
        self.residual = ResidualCorrection(getattr(cfg, "in_channels", 16))
        self.synth = ReversibleSynthesizer()
        self.vae = VAEInterface()
        self.last_info: Dict[str, Any] = {}

    # ---------------------------------------------------------- 分解
    def _decompose(self, x: torch.Tensor, rep: Representation,
                   use_temporal: bool = False,
                   with_topology: bool = False) -> Tuple[SpectralBundle, Dict[str, torch.Tensor]]:
        """x: [B,C,F,H,W] → bundle + 原始频带（供处理/诊断）。

        with_topology 只给 analyze() 诊断用；训练 forward 不在这里同步选树。
        """
        if rep == Representation.IDENTITY:
            # 必须带 meta.shape，否则 _synthesize 读 bundle.meta["shape"] 会 KeyError
            b, c, f, h, w = x.shape
            return (SpectralBundle(representation=rep, coeffs={"x": x},
                                   meta=dict(shape=(b, c, f, h, w), orig_hw=(h, w),
                                             orig_f=f)),
                    {"x": x})
        # 时间维：先把 F 拆成低频/高频（1D Haar），空间用 2D 基底
        if use_temporal:
            approx, detail = lwt1_temporal(x)
            work = approx
        else:
            detail = None
            work = x
        b, c, f, h, w = work.shape
        flat = work.reshape(b * c * f, h, w)
        orig_hw = (h, w)
        if rep == Representation.DCT and self.dct_on:
            coeff = dct_2d(flat)
            bands = {"dct": coeff}
        elif rep == Representation.WPT and self.wpt_on:
            if self.node_wpt is not None and self.node_wpt.on:
                # 节点批处理 + DP 最佳基；父节点即时释放，单次 CPU 同步
                bands = {"wpt_packet": self.node_wpt(flat)}
            else:
                bands = {"wpt": wpt2_forward(flat, levels=self.levels)}
        elif rep == Representation.DTCWT and self.dtcwt_on:
            # directional_decompose 返回 5 元组（第 5 项是 meta），此前 4 解包会崩。
            ll, lh, hl, hh, dir_meta = directional_decompose(flat)
            bands = dict(ll=ll, lh=lh, hl=hl, hh=hh)
            orig_hw = tuple(dir_meta)
        else:                                    # LWT（默认可逆）
            ll, lh, hl, hh = lwt2(flat)
            bands = dict(ll=ll, lh=lh, hl=hl, hh=hh)
            rep = Representation.LWT
            orig_hw = (h, w)
        bundle = SpectralBundle(
            representation=rep, coeffs=bands,
            meta=dict(orig_hw=orig_hw, temporal_detail=detail,
                      orig_f=x.shape[2], shape=(b, c, f, h, w)),
            topology=self.selector.select_tree(
                {k: v for k, v in bands.items() if k in ("ll", "lh", "hl", "hh")}
            ) if with_topology and rep in (Representation.LWT, Representation.DTCWT) else [],
        )
        return bundle, bands

    # ---------------------------------------------------------- 频带处理
    def _process(self, bundle: SpectralBundle,
                 bands: Dict[str, torch.Tensor]) -> SpectralBundle:
        """频带有界增益。禁止 .item()：热路径 GPU→CPU 同步会让 F=81 步速崩坏。"""
        rep = bundle.representation
        g = torch.tanh(self.band_gain)            # 有界 (-1,1)，保持 0-d tensor
        # 方向/相位低幅值可靠性门控（DTCWT/LWT 用对角带），dtype 跟随系数。
        reliability = None
        if rep in (Representation.DTCWT, Representation.LWT) and "hh" in bands:
            amp = bands["hh"].abs()
            reliability = torch.sigmoid(amp.to(self.band_gain.dtype) * 8.0)
        out: Dict[str, Any] = {}
        band_to_idx = {"ll": 0, "l": 0, "lh": 1, "v": 1,
                       "hl": 2, "h": 2, "hh": 3, "d": 3}

        def scale_tree(node):
            # WPT 叶子是张量，内部是 WPTNode；按频带路径元数据取有界增益，严禁 .item()
            if getattr(node, "children", None):
                for child in node.children.values():
                    scale_tree(child)
                return node
            coeff = node.coeff
            path = (getattr(node, "band", "") or "").lower()
            idx = band_to_idx.get(path[-1:] if path else "l", 0)
            gain = 1.0 + g[idx]
            if idx == 3:
                # 初始化 g=0 必须恒等；正增益只在可靠方向细节上生效。
                rel = torch.sigmoid(coeff.abs().to(g.dtype) * 8.0)
                gain = 1.0 + g[idx] * (rel - 1.0)
            node.coeff = coeff * gain.to(coeff.dtype)
            return node

        for i, (k, v) in enumerate(bands.items()):
            if k == "wpt_packet":
                # DP 选中的叶节点逐个施加有界增益；gain=0 时严格恒等
                for lp, (lc, lm) in v.leaves.items():
                    path = lp.lower()
                    idx = band_to_idx.get(path[-1:] if path else "l", 0)
                    gain = 1.0 + g[idx]
                    if idx == 3:   # 方向/相位带：低幅值可靠性门控，初始化恒等
                        rel = torch.sigmoid(lc.abs().to(g.dtype) * 8.0)
                        gain = 1.0 + g[idx] * (rel - 1.0)
                    v.leaves[lp] = (lc * gain.to(lc.dtype), lm)
                out[k] = v
                continue
            if hasattr(v, "children") or hasattr(v, "coeff"):
                out[k] = scale_tree(v)
                continue
            gain = 1.0 + (g[i] if i < 4 else torch.zeros((), device=v.device, dtype=v.dtype))
            if k == "hh" and reliability is not None:
                gain = 1.0 + g[3] * reliability.to(v.dtype)
            out[k] = v * gain
        bundle.coeffs = out
        return bundle

    # ---------------------------------------------------------- 重建
    def _synthesize(self, bundle: SpectralBundle) -> torch.Tensor:
        rep = bundle.representation
        if rep == Representation.IDENTITY:
            return bundle.coeffs["x"]
        b, c, f, h, w = bundle.meta["shape"]
        if rep == Representation.DCT:
            flat = idct_2d(bundle.coeffs["dct"])
        elif rep == Representation.WPT:
            if "wpt_packet" in bundle.coeffs and self.node_wpt is not None:
                flat = self.node_wpt.synthesize(bundle.coeffs["wpt_packet"])
            else:
                flat = wpt2_inverse(bundle.coeffs["wpt"])
        else:
            ll, lh, hl, hh = (bundle.coeffs[k] for k in ("ll", "lh", "hl", "hh"))
            oh, ow = bundle.meta["orig_hw"]
            flat = ilwt2(ll, lh, hl, hh, orig_h=oh, orig_w=ow)
        work = flat.reshape(b, c, f, h, w)
        detail = bundle.meta.get("temporal_detail")
        if detail is not None:
            work = ilwt1_temporal(work, detail, orig_f=bundle.meta["orig_f"])
        return work

    # ---------------------------------------------------------- 主入口
    def forward(self, x: torch.Tensor,
                return_info: bool = False,
                anomaly: torch.Tensor | None = None):
        """x: [B,C,F,H,W] latent。返回重建 latent（同 shape）。

        anomaly 是主干最终输出处的非有限元素比例（0-d tensor），与选择器统计、
        输出门控一起在同一次 CPU 传输里取回：整步只同步一次，避免逐项 .item()。
        """
        if not self.on:
            return (x, dict(enabled=False, anomaly_ratio=0.0)) if return_info else x
        dvec = self.selector.decision_vector(x).float()
        anom_t = (anomaly.reshape(1).to(device=x.device, dtype=torch.float32)
                  if anomaly is not None else dvec.new_zeros(1))
        gate_det = torch.sigmoid(self.out_gate).detach().reshape(1).to(
            device=x.device, dtype=torch.float32)
        vals = torch.cat([dvec, anom_t, gate_det], dim=0)
        tstab, hf_ratio, dir_ratio, tdiff, anomaly_f, gate_f = vals.cpu().tolist()
        rep = self.selector.decision_to_representation(tstab, hf_ratio, dir_ratio)
        self.selector.last_decision = dict(
            representation=rep.value, tstab=tstab, hf_ratio=hf_ratio,
            dir_ratio=dir_ratio, temporal_diff=tdiff)
        use_temporal = rep != Representation.IDENTITY and tdiff > 0.01

        bundle, bands = self._decompose(x, rep, use_temporal=use_temporal)
        bundle = self._process(bundle, bands)
        recon = self._synthesize(bundle)
        recon = self.residual(recon)
        gate = torch.sigmoid(self.out_gate)
        y = x + gate * (recon - x)
        info = dict(enabled=True, representation=rep.value,
                    gate=gate_f, anomaly_ratio=anomaly_f,
                    topology=[n.orientation for n in bundle.topology],
                    node_wpt_topology=(list(self.node_wpt.last_topology)
                                       if self.node_wpt is not None else []),
                    phi_f_ready=self.phi_f_on,
                    selector=self.selector.last_decision,
                    vae=self.vae.status())
        self.last_info = info
        return (y, info) if return_info else y

    # ---------------------------------------------------------- 新后端诊断接口
    def directional_analysis(self, x: torch.Tensor) -> Dict[str, object]:
        """六方向复值方向/相位诊断（T41-16/17/18）。不进主输出，避免改已验证前向。"""
        if self.dir6 is None:
            return dict(enabled=False)
        details, stats = self.dir6(x)
        return dict(stats, bands=len(details),
                    mean_reliability=float(torch.stack(
                        [d["reliability"].mean() for d in details]).mean()
                        if details else torch.zeros(())))

    def frequency_residual(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Φ_F=[B_L,B_H,R_LH]；供 NSPH-V-CR 的 F 残差消费（#305）。
        默认关时返回空 dict，调用方按 phi_f_ready 判定。"""
        if not self.phi_f_on:
            return {}
        return phi_f_residual(x)

    def lifting_roundtrip(self, x: torch.Tensor) -> float:
        """CDF lifting 正逆误差诊断（T33-13）。x: [B,C,H,W]。"""
        if self.lifting is None:
            return 0.0
        bands = self.lifting(x, inverse=False)
        rec = self.lifting(bands, inverse=True)
        h, w = x.shape[-2:]
        return float((rec[..., :h, :w] - x).abs().max())

    # ---------------------------------------------------------- 兼容旧调用
    def analyze(self, x: torch.Tensor) -> Dict[str, object]:
        rep = self.selector.select_representation(x)
        bundle, bands = self._decompose(
            x, rep, use_temporal=self.selector.select_temporal(x), with_topology=True)
        return dict(representation=rep, bundle=bundle, bands=bands)

    def synthesize(self, coeffs: Dict[str, object]) -> torch.Tensor:
        if isinstance(coeffs.get("bundle"), SpectralBundle):
            return self._synthesize(coeffs["bundle"])
        # 旧接口：{'lwt': (ll,lh,hl,hh), 'lwt_meta': (h,w)} 等
        if "lwt" in coeffs:
            oh, ow = coeffs.get("lwt_meta", (None, None))
            return ilwt2(*coeffs["lwt"], orig_h=oh, orig_w=ow)
        if "wpt" in coeffs:
            return wpt2_inverse(coeffs["wpt"])
        if "dct" in coeffs:
            return idct_2d(coeffs["dct"])
        raise RuntimeError("[amfr] 无可重建系数")

    def band_energies(self, x: torch.Tensor) -> Dict[str, float]:
        _rep, bands = self._decompose(x, Representation.WPT)
        out: Dict[str, float] = {}
        for k, v in bands.items():
            if k == "wpt_packet":
                for p, (coeff, _meta) in v.leaves.items():
                    out[f"wpt:{p or 'root'}"] = band_stats(coeff).energy
            else:
                out[k] = band_stats(v).energy
        return out

    def attach_vae(self, vae) -> None:
        self.vae = VAEInterface(vae)
