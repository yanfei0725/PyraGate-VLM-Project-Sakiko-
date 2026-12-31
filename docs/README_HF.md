---
license: other
license_name: mitnc-1.1
license_link: LICENSE
language:
- en
- zh
tags:
- video-generation
- diffusion
- flow-matching
- text-to-video
- image-to-video
- structured-propagation
- attention-compression
- cross-attention
- 8-bit-attention
- sageattention
- rope
- lighting-conditioning
pipeline_tag: text-to-video
---

# PyraGate-Sakiko V1.0 Flash — Release v1.1.1-flash

> **Current weights — ready to use (当前权重，可直接使用)** · **Revision `v1.1.1-flash`**
>
> `PyraGate-Sakiko-V1.0-Flash` (BF16, **4,219,023,246** backbone params / **4,217,517,936** active)
> are published in
> [`weights/`](https://huggingface.co/yanfei0725/PyraGate-VLM-Project-Sakiko/tree/v1.1.1-flash/weights)
> of this revision and can be downloaded and assembled directly — no training required:
>
> ```bash
> pip install -q huggingface_hub
> huggingface-cli download yanfei0725/PyraGate-VLM-Project-Sakiko \
>     --repo-type model --revision v1.1.1-flash --local-dir ./pyragate-flash
> python code/assemble_flash.py --weights ./pyragate-flash/weights
> ```
>
> **v1.1.1-flash**: zero weight changes; default forward bitwise-compatible with v1.1.0.
> Adds SNAO V1.0.5 runtime caches, C++/HIP AdaLN modulation path (`PYRAGATE_ADALN_HIP=1`,
> −1.06% time / +0MiB with non-zero UAM Δ), C++/HIP SXPL ChebRational
> (`PYRAGATE_SXPL_HIP=1`, bitwise-equal, +10% kernel), and UAM/FusedAdaLN clean accounting
> + E1 training fixes. Details: [`docs/RELEASE_NOTES_V1_1_1_FLASH.md`](docs/RELEASE_NOTES_V1_1_1_FLASH.md).
>
> **v1.1.0 additions**: opt-in A/B dual physical layers (`PYRAGATE_AB=1`, `weights/ab_physical.pt`,
> 59.3M params), opt-in FusedAdaLN Triton takeover (`PYRAGATE_UAM_FUSED=1`) / UAM-AdaLN 2.0
> (`PYRAGATE_UAM=1`), default-on **Modulation Guidance** text-pooling injection
> (`weights/modguid_P.pt`, `PYRAGATE_MODGUID=1`), plus V1.1 P1–P3, dead-weight strip and
> 84 MiB skeleton-probe min. Details: [`docs/RELEASE_NOTES_V1_1.md`](docs/RELEASE_NOTES_V1_1.md).
>
> `assemble_flash.py` verifies the skeleton (teacher cross-attention removed), stamps the
> authoritative Flash identity, and loads all self-developed modules: 27×ASP-X²,
> 30×BDLR-SXPL FFN, **30×FAGCC CrossX1 + shared CrossX1Cond**, DTCWT6Guide, rational
> params, and **LiveLight E1b**. Exact sizes and SHA-256 checksums: `weights_manifest.json`.

**4.2190B** single-stream structured-extensible propagation video diffusion model,
released in **BF16** under **MITNC-1.1 (MIT + No Capture License, Source-Available,
not OSI Open Source)**. This Flash variant completes the cross-attention replacement
that V1.0 Preview mini (4.5581B) left on the teacher backbone, and adds a
FAGCC-calibrated lighting-control adapter.

Key components:
- **FAGCC cross-attention (30L, new)**: all 30 teacher cross-attention layers (1.133B)
  replaced by tuned low-rank `CrossX1` (r=922, 793.50M) + shared `CrossX1Cond`
  (rank=64, gate=0.1) condition-aware projection
- **ASP-X²** self-attention (27 layers, r-ratio 0.30/0.45/0.60)
- **SXPL** structured propagation FFN (SpatialRipple + FunctionalRipple + active
  CrossDomainCoupling + StateUpdate), BDLR-compressed, 30 layers, core width **12800**
- **DTCWT6Guide** six-orientation high-frequency guidance (L13–15)
- **LiveLight E1b** lighting adapter (98,304 params): 8D analytic-lighting-coefficient
  bounded basis, calibrated on the FAGCC backbone under the exact CFG dual-branch
  sampling path. Neutral light `(0,0,0.5,1,1,1,1)` -> coefficients identically zero ->
  bitwise pass-through, zero overhead. Set `light` / `strength` in `assemble()` to enable.
- **8-bit attention**: SageAttention ROCm (INT8 QK + FP16 PV)
- **Optimized RoPE** + cross-attn K/V step caching
- **Solvers / three-layer sampling**: **RPU-Solver-X2 (E4_fast, default)** + Euler /
  UniPC 2M / Flow-WLS / Self-Refining / FlowMo / SADrift; first-frame-anchored I2V,
  RefGAP online

> **Model identity**: `PyraGate-Sakiko-V1.0-Flash`. ComfyUI reports `WAN22_T2V` with
> `ffn_dim=14336` from the probe key `blocks.0.ffn.0.weight` — a skeleton detection
> constant only, **not** our FFN width (real BDLR-SXPL width = 12800).
> `assemble_flash.verify()` hard-asserts the skeleton and identity before loading.

## Efficiency vs V1.0 Preview mini

Measured on RX 7900 XT / ROCm (12-step euler/simple, CFG 6.0, seed 1234,
`[1,48,9,30,44]`, sampling and decoding in separate processes, peak allocated VRAM):

| Metric | Preview mini (4.5581B) | V1.0 Flash (4.2190B) | Delta |
|---|---:|---:|---:|
| Sampling peak VRAM | 13.017 GB | **11.879 GB** | **−1.138 GB (−8.7%)** |
| Sampling time | 22.75 s | **17.43 s** | **−23.4%** |
| Decode peak VRAM | 12.569 GB | 12.569 GB | 0 (independent VAE) |
| Backbone params | 4,558,147,469 | 4,219,023,246 | −339,124,223 (−7.4%) |

## Parameter breakdown

| Component | Parameters |
|---|---:|
| BDLR-compressed SXPL FFN (30L) | 2,607,589,880 |
| Backbone body (non-FFN/non-self-attn, teacher cross removed) | 90,823,872 |
| ASP-X² self-attention (27L) | 612,080,640 |
| Retained self-attention (L22–24) | 113,301,504 |
| FAGCC CrossX1 (30L) | 793,497,600 |
| FAGCC shared CrossX1Cond (incl. gate) | 393,217 |
| DTCWT6Guide (L13–15) | 1,336,533 |
| **Total (backbone)** | **4,219,023,246** |

*Plus LiveLight E1b (98,304 params), a pass-through lighting adapter not counted in
the backbone parameter account (same convention as V1.0 Preview mini's LiveLight).*

See [GitHub](https://github.com/yanfei0725/PyraGate-VLM-Project-Sakiko-) for code
and full documentation.

## License

MITNC-1.1 (Source-Available, not OSI Open Source). See `LICENSE`.
