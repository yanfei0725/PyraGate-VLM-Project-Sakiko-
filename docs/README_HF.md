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

> **Latest — V1.0.5 (4.2190B on-disk / 4.2175B active, Flash weights)**: two
> bitwise-equivalent safety cleanups on V1.0.4 — assembly-time dead-weight stripping
> (−1,505,310 unused params; PYRAGATE_STRIP_DEAD=0 to roll back) and 84 MiB → 28 KiB
> skeleton detection probe (in-memory zero-pad at assembly). Backbone safetensors
> 496,345,088 → 408,293,136 B (−84 MiB). 12-step latent bitwise-identical to V1.0.4
> (maxdiff=0.0). CrossX1 compression audited and REJECTED, not included. Use
> .
>
> **Previous — V1.0.4 (4.2190B, Flash weights)**: NURA-SDS V1 contract audit &
> decision consolidation, bitwise-equivalent to V1.0.3 (identical weights/code).
> Records stages N0–N6 and the formal relaxation of the ≤4.0B target in favor
> of quality. Use `revision=v1.0.4`.
>
> **V1.0.3 (4.2190B)**: Sakiko Native Fusion v3, a training-free,
> zero-new-parameter audit hardening of V1.0 Flash. Same 4,219,023,246 backbone params;
> code/docs only. Use `revision=v1.0.3`. Fixes both source-audit rounds: Flash/Preview
> path dispatch, 27L SageAttention in public assembly, SXPL tile streaming, RoPE fast kernel,
> cached cross-attention modulation, and elimination of GPU→CPU syncs, full intermediate
> tensors and redundant Q/K/V projections (CLU 3.5×/−97.4% VRAM, LiveLight 24.3×, E1b 1.44×,
> RSDDA 1.12×). TeDiO temporal-consistency is repaired and explicit opt-in (`--tedio`).
> 720P 5s 24-step: **215.40 s / 9.527 GB** peak (from 283.83 s / 12.21 GB on V1.0.1);
> quality preserved (PSNR 29.75 dB / SSIM 0.9344).
>
> **V1.0.2**: `revision=v1.0.2` (Native Fusion v2). **V1.0.1**: `revision=v1.0.1`.
> **V1.0 Flash (4.2190B)**: `revision=v1.0-Flash`. **V1.0 Preview mini (4.5581B)**: `main`.

## V1.0.2 — Sakiko Native Fusion v2 (training-free)

| Optimization | Effect |
|---|---|
| SpatialRipple fused depthwise 3×3×3 Triton kernel | 108.55 → 3.22 ms (33.7×); full spatial stage 1929.6 → 243.2 ms; 100% bitwise-equal to FP32 truth (BF16 quantized) |
| FWHT headwise butterfly kernel | 17.88 → 1.59 ms (11.3×); 100% bitwise-equal to FP32 truth |
| SageAttention stride no-copy | removes 3× `.contiguous()` copies; bitwise identical (maxdiff 0.0) |
| Sampling-time VAE offload | frees 1.313 GiB GPU; single-step peak 12.321 → 11.227 GB, lat_std unchanged |

Reversible via `PYRAGATE_SPATIAL_FUSION=0`, `PYRAGATE_FWHT_FUSION=0`,
`PYRAGATE_SAGE_STRIDED=0`, `PYRAGATE_VAE_OFFLOAD=0`. Weights are byte-identical to
`v1.0-Flash` (4,219,023,246 params). 720P 5s 24-step: 231.23 s (from 283.83 s,
−18.5%); peak 11.254 GB with VAE offload (from 12.21 GB).

Why 800M fewer parameters did not show up as much lower VRAM: 781M BF16 params =
1.455 GiB weights (teacher 9.314 GiB vs Flash 7.515 GiB model), but Flash's sampling
process kept the VAE (1.313 GiB) resident on GPU although sampling never uses it
(decode runs in a separate process), eating almost all the saving; Flash activation
peak is ~0.17 GiB higher (ASP-X²/SXPL intermediates + SageAttention quant buffers).
Offloading VAE during sampling recovers ~1.1 GiB (peak 12.321 → 11.227 GB, lat_std
unchanged), making Flash's peak ~1.4 GiB below teacher.

## V1.0.1 — Sakiko Native Fusion v1 (training-free)

| Optimization | Effect |
|---|---|
| SXPL activation-cache fix (`last_p_s/last_p_f`) | 720P 5s 24-step: 19.44 GB OOM → 12.767 GB |
| `.item()` telemetry gated to training | ~240 GPU→CPU syncs/step removed |
| Identity coupling + Clenshaw/Horner + in-place token chunking | FunctionalRipple peak 5.482 → 2.830 GB (−48.4%), rel ≤ 2e-4 |
| Fast SDPA cross-attn backend | cross-attn 417.9 → 13.36 ms (31×) |

Teacher comparison (Wan2.2 5B = `Wan5B_fastwan_m85.safetensors`, 4,999,787,712 params
= 5.000B, native euler): 24-step 283.83 s / 12.21 GB vs teacher 282.83 s / 12.634 GB;
40-step 489.90 s / 12.21 GB vs teacher 469.41 s / 12.634 GB. Full table in `README.md`.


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
| SpatialRipple depthwise 3×3×3 Triton kernel | `code/sxpl_spatial_fusion.py`, called by `assemble_flash.assemble()` | `PYRAGATE_SPATIAL_FUSION=0` |
| FWHT headwise butterfly Triton kernel | `code/fwht_fusion.py`, called by `assemble_flash.assemble()` | `PYRAGATE_FWHT_FUSION=0` |
| SageAttention stride no-copy | `code/unified_engine.py` `apply_sage_attn()` | `PYRAGATE_SAGE_STRIDED=0` |
| Sampling-time VAE offload | `code/unified_sample.py` (after ref encode, before sampling) | `PYRAGATE_VAE_OFFLOAD=0` |

Note: `_infer_accel.patch_cross_attn_kv_cache()` targets the native `WanT2VCrossAttention.forward`;
because FAGCC replaces `cross_attn` with `CrossX1Cond`, that particular patch does **not** apply
after FAGCC assembly. FAGCC K/V caching is instead handled inside `CrossX1Cond` itself.

## V1.0.3 — Sakiko Native Fusion v3 (audit hardening, training-free)

Same 4,219,023,246 backbone params, no new parameters, no training. V1.0.3 fixes two rounds
of source-code audit targeting GPU→CPU syncs, full intermediate tensors, and redundant
projections.

| Fix | Effect (RX 7900 XT) |
|---|---|
| Public Flash/Preview path dispatch, 27L SageAttention in public assembly, SXPL tile streaming, RoPE fast kernel, cached cross-attention modulation, online RefGAP, FWHT fallback | Flash weights correctly use the optimized public assembly; 24-step 230.95 → 215.40 s, 11.21 → 9.527 GB |
| `clu_upscaler.py` | per-frame SDPA replaces `[B,nh,2970,2970]` matrix: 2.89 → 0.83 ms (3.50×), 429.6 → 11.0 MB (−97.4%); cached gate removes `.item()` sync |
| `livelight_adapter.py` | CPU version key replaces `adapter.light.tolist()` GPU→CPU sync + shared tokens: 0.17 → 0.01 ms (24.3×) |
| `livelight_e1b_adapter.py` | per-layer cached static lighting K/V, dynamic Q: 0.30 → 0.21 ms (1.44×), bitwise |
| `rsdda_vhead.py` | read-only attention-kernel probe shares one Q/K/V with `delta`: 2.08 → 1.86 ms (1.12×), bitwise |
| `flowmo_p0.py` / `nfp_pilot.py` | `import os`/return signature/non-divisible patch; odd-dimension replicate padding |
| TeDiO | repaired (dynamic `frames`, differentiable gradient backend) and changed to explicit opt-in `--tedio` |

720P 5s 24-step (default): **215.40 s / 9.527 GB** peak (−24.1% time / −22.0% VRAM vs V1.0.1's
283.83 s / 12.21 GB); quality PSNR 29.75 dB / SSIM 0.9344 (no loss). TeDiO opt-in: 219.72 s /
13.785 GB, finite. All switches reversible. See `docs/NATIVE_FUSION_V103_FULL_VERDICT.md`.

## V1.0.4 — NURA-SDS V1 契约验收与决策固化 (training-free, bitwise-equivalent)

V1.0.4 is a **bitwise-equivalent consolidation** of V1.0.3: identical weights
(4,219,023,246 backbone params), identical code (51 files unchanged), zero new
parameters. It records the full NURA-SDS V1 frozen-blueprint audit (stages N0–N6)
and the formal decision to relax the ≤4.0B parameter target in favor of quality.

| Stage | Scope | Verdict | Evidence |
|---|---|---|---|
| N0 | Weight inventory & reconciliation | PASS | 4,219,023,246 reconciled to 0 diff across 92 sections + 4 addon files |
| N1 | SDS-M0 dual-strand exact regroup (World 1536 + Appearance 1536) | PASS | param diff 0, reassembly maxdiff 0, output rel ≤1.5e-6 |
| N2 | Activation-aware channel pruning + output ridge recovery | **REJECTED** | saved 220.2M (3.9988B ≤ 4.0B) but 30-layer chain rel=0.72096 / −1.24 dB; underdetermined ridge overfitting + nonlinear ChebRational conflict — not tunable |
| N3 | ReferencePack opt-in entry + ASP-X²/CrossX1 contract audit | PASS | zero new params, 512 fixed budget, A/B identity cosine 0.0066 |
| N4 | Unified shared state container (WorldState/MGS/AST/STN/GSP/AGO) | PASS | CrossX1Cond 30L truly share 1×393,217 params; a_base 8×8 bitwise-identical across 30L |
| N5 | AMFR / low-level operator fusion | PASS | fused ON 11.38 s / 8.345 GiB vs OFF 30.42 s / 10.451 GiB (2.67×, −20.2% VRAM); `fused_rational` ON/OFF latent rel=0 / maxdiff=0 |
| N6 | Full regression, 3 calib sets + 4 gates + real decode | PASS | 3 seeds latent rel=0.0 / 120 dB / 30-layer chain rel=0; params diff 0; peak 8.345 GiB unchanged; VAE full decode `[33,480,704,3]` real image verified |

**Decision (user-approved 2026-12-29):** relax the ≤4.0B / strictly-fewer-params
target; keep V1.0.3 frozen baseline forward bitwise-equivalent. Three rounds of N2
experiments plus prior R4 low-rank SVD truncation show that FFN/SXPL-width
compression and quality are mathematically in conflict (deleting nonlinear
channel contributions cannot be recovered by linear ridge regression when
N ≪ ~34M degrees of freedom). No quality-degrading compression is released.

**Performance accounting (RX 7900 XT / ROCm, 12-step euler, CFG 6.0,
latent `[1,48,9,30,44]`, sampling and decoding in separate processes):**
- V1.0.4 vs V1.0.3: **no change** — 12-step latent median ≈11.5 s, peak
  8.345 GiB, both bitwise-identical (N6 three seeds: baseline
  12.12/11.50/11.49 s vs M0 11.51/11.51/11.54 s; peak 8.345 GiB on both).
- AMFR fusion ON vs OFF (the source of the 2.67× speedup, **already enabled by
  default since V1.0.3**, not a V1.0.4 increment): 11.38 s / 8.345 GiB vs
  30.42 s / 10.451 GiB = **−19.04 s (−62.6%) / −2.107 GiB (−20.2%)**.
- Historical V1.0.1 → V1.0.3 (720P 5s 24-step): 283.83 s / 12.21 GB →
  215.40 s / 9.527 GB = **−68.43 s (−24.1%) / −2.683 GB (−22.0%)**.

See `docs/NURA_SDS_V1_VERDICT.md` and `docs/NATIVE_FUSION_V103_FULL_VERDICT.md`.
