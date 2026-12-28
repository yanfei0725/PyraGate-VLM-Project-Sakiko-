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

# PyraGate-Sakiko

> **Latest — V1.0.1 (4.2190B, Flash weights)**: Sakiko Native Fusion, a training-free,
> zero-new-parameter inference optimization of V1.0 Flash. Same 4,219,023,246 backbone
> params; code/docs only. Use `revision=v1.0.1`. Highlights: fixes the SXPL eval-time
> activation-cache leak (720P 5s: 19.44 GB OOM → 12.21 GB), removes GPU `.item()` syncs,
> in-place token-chunked rational projection (FFN peak −48.4%), and fast SDPA cross-attn
> backend (31× faster cross stage). Decoded quality unchanged (SSIM 0.462 vs 0.464).
>
> **V1.0 Flash (4.2190B)**: `revision=v1.0-Flash`. **V1.0 Preview mini (4.5581B)**: `main`.

## V1.0.1 — Sakiko Native Fusion (training-free)

| Optimization | Effect |
|---|---|
| SXPL activation-cache fix (`last_p_s/last_p_f`) | 720P 5s 24-step: 19.44 GB OOM → 12.767 GB |
| `.item()` telemetry gated to training | ~240 GPU→CPU syncs/step removed |
| Identity coupling + Clenshaw/Horner + in-place token chunking | FunctionalRipple peak 5.482 → 2.830 GB (−48.4%), rel ≤ 2e-4 |
| Fast SDPA cross-attn backend | cross-attn 417.9 → 13.36 ms (31×) |

Reversible via `PYRAGATE_NATIVE_FUSION=0` etc. Weights are byte-identical to
`v1.0-Flash` (4,219,023,246 params). Teacher comparison (Wan2.2 5B =
`Wan5B_fastwan_m85.safetensors`, 4,999,787,712 params = 5.000B, native euler):
24-step 283.83 s / 12.21 GB vs teacher 282.83 s / 12.634 GB; 40-step 489.90 s /
12.21 GB vs teacher 469.41 s / 12.634 GB. Full table in `README.md`.


A structured-extensible propagation video diffusion model — **latest release
V1.0 Flash (4.2190B)** with full self+cross attention replacement and a calibrated
lighting-control adapter.

> **Current weights — ready to use (当前权重，可直接使用)** · **Revision `v1.0-Flash`**
>
> `PyraGate-Sakiko-V1.0-Flash` (BF16, **4,219,023,246** backbone params) are published in
> [`weights/`](https://huggingface.co/yanfei0725/PyraGate-VLM-Project-Sakiko/tree/v1.0-Flash/weights)
> of the `v1.0-Flash` revision and can be downloaded and assembled directly — no training:
>
> ```bash
> pip install -q huggingface_hub
> huggingface-cli download yanfei0725/PyraGate-VLM-Project-Sakiko \
>     --repo-type model --revision v1.0-Flash --local-dir ./pyragate-flash
> python code/assemble_flash.py --weights ./pyragate-flash/weights
> ```
>
> `assemble_flash.py` verifies the skeleton (teacher cross-attn removed), stamps the
> authoritative Flash identity, and loads all self-developed modules: 27×ASP-X²,
> 30×BDLR-SXPL FFN, **30×FAGCC CrossX1 + shared CrossX1Cond**, DTCWT6Guide, rational
> params, and **LiveLight E1b**. Exact sizes and SHA-256: `weights_manifest.json`.
>
> **Previous release**: V1.0 Preview mini (4.5581B, teacher cross-attention) remains on
> `main` for reproducibility; use `--revision main` + `code/assemble_pyragate.py`.

**4.2190B** single-stream structured-extensible propagation video diffusion model,
released in **BF16** under **MITNC-1.1 (MIT + No Capture License, Source-Available,
not OSI Open Source)**.

Key components:
- **FAGCC cross-attention (30L)**: all 30 teacher cross-attention layers (1.133B)
  replaced by tuned low-rank `CrossX1` (r=922, 793.50M) + shared `CrossX1Cond`
  (rank=64, gate=0.1)
- **ASP-X²** self-attention (27L, r-ratio 0.30/0.45/0.60) + 3 retained backbone layers
- **SXPL** structured propagation FFN (BDLR-compressed, 30L, core width **12800**)
- **DTCWT6Guide** six-orientation high-frequency guidance (L13–15)
- **LiveLight E1b** (98,304 params): 8D analytic-lighting-coefficient bounded basis,
  calibrated on FAGCC under CFG=6.0; neutral light `(0,0,0.5,1,1,1,1)` = bitwise
  pass-through, strength 0.10 (brightness ±0.018, R/B sep 0.104, direction 0.047)
- **8-bit attention**: SageAttention ROCm + optimized bf16 RoPE + K/V caching
- **RPU-Solver-X2 (E4_fast, default)** + first-frame-anchored I2V + RefGAP online

> **Model identity**: `PyraGate-Sakiko-V1.0-Flash` (`total_params = 4,219,023,246`).
> ComfyUI reports `WAN22_T2V` with `ffn_dim=14336` from the probe key
> `blocks.0.ffn.0.weight` — a skeleton detection constant only, **not** our FFN width
> (real BDLR-SXPL width = 12800). `assemble_flash.verify()` hard-asserts identity.

## Efficiency vs V1.0 Preview mini

RX 7900 XT / ROCm, 12-step euler/simple, CFG 6.0, seed 1234, `[1,48,9,30,44]`,
sampling and decoding in separate processes, peak allocated VRAM:

| Metric | Preview mini (4.5581B) | V1.0 Flash (4.2190B) | Delta |
|---|---:|---:|---:|
| Sampling peak VRAM | 13.017 GB | **11.879 GB** | **−1.138 GB (−8.7%)** |
| Sampling time | 22.75 s | **17.43 s** | **−23.4%** |
| Decode peak VRAM | 12.569 GB | 12.569 GB | 0 (independent VAE) |
| Backbone params | 4,558,147,469 | 4,219,023,246 | −339,124,223 (−7.4%) |

## Parameter breakdown (V1.0 Flash)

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
the backbone parameter account (same convention as Preview mini's LiveLight).*

See [GitHub](https://github.com/yanfei0725/PyraGate-VLM-Project-Sakiko-) for code
and full documentation.

## License

MITNC-1.1 (Source-Available, not OSI Open Source). See `LICENSE`.

### Where each optimization is wired (public `assemble_flash.py`)

All optimizations are enabled by the **official public assembly path** `assemble_flash.assemble()`,
not only by internal research scripts:

| Optimization | Code location | Switch |
|---|---|---|
| SXPL activation-cache fix + `.item()` telemetry gate | `code/sxpl_core.py` (`capture_projections` / `collect_telemetry` under `self.training`) | always on |
| Native Fusion (identity coupling, Clenshaw/Horner, in-place token chunking, coupling+update chunking) | `code/sxpl_native_fusion.py`, called by `assemble_flash.assemble()` after `SR.install_rational(rat)` | `PYRAGATE_NATIVE_FUSION=0` to disable |
| `CrossX1Cond` gate `.item()` sync removal | `code/cross_x1_cond.py` (`_gate_is_zero` cached once at assembly via `set_gate`; tensor gate in forward) | always on |
| `CrossX1Cond` chunked-q + default SDPA backend | `code/cross_x1_cond.py` | `PYRAGATE_CROSS_MATH=1` restores MATH, `PYRAGATE_CROSS_CHUNK=N` |
| Cross-attn K/V cache for FAGCC | `code/cross_x1_cond.py` (`_kv_cache` keyed by `context` object identity, no copy) | `PYRAGATE_CROSS_KV=0` |

Note: `_infer_accel.patch_cross_attn_kv_cache()` targets the native `WanT2VCrossAttention.forward`;
because FAGCC replaces `cross_attn` with `CrossX1Cond`, that particular patch does **not** apply
after FAGCC assembly. FAGCC K/V caching is instead handled inside `CrossX1Cond` itself.
