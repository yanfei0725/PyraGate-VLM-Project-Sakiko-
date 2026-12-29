# PyraGate-Sakiko

> **Latest release — V1.0.5 (4.2190B on-disk / 4.2175B active)**: two bitwise-equivalent
> safety cleanups on top of V1.0.4 — deterministic dead-weight stripping at assembly
> (−1,505,310 unused params: SXPL cond_down/cond_up/log_alpha, rollback via
> PYRAGATE_STRIP_DEAD=0) and 84 MiB → 28 KiB skeleton detection probe
> (blocks.0.ffn.0.weight [14336,3072] → [14336,1], in-memory zero-pad at assembly).
> Backbone safetensors shrinks 496,345,088 → 408,293,136 B (−88,051,712 B ≈ 84 MiB).
> End-to-end 12-step latent bitwise-identical to V1.0.4 (maxdiff=0.0, rel=0.0) across
> all three seeds; no quality change, zero new parameters, no training. CrossX1 rank
> 922→832 / shared-subspace compression was audited and REJECTED (30-layer chain
> real-image regression) and is NOT included. See the [`v1.0.5` release](https://github.com/yanfei0725/PyraGate-VLM-Project-Sakiko-/releases/tag/v1.0.5)
> and [Hugging Face (`revision=v1.0.5`)](https://huggingface.co/yanfei0725/PyraGate-VLM-Project-Sakiko/tree/v1.0.5).
>
A structured-extensible propagation video diffusion model built on a 5B flow-matching
backbone, with self-developed attention compression (self + cross), structured FFN
propagation, frequency-guided detail synthesis, a calibrated lighting-control adapter,
and training-free sampling enhancements.

> **Previous release — V1.0.4 (4.2190B)**: NURA-SDS V1 contract audit & decision
> consolidation — bitwise-equivalent to V1.0.3 (identical weights/code), records
> stages N0–N6 and the formal relaxation of the ≤4.0B target in favor of quality.
> See the [`v1.0.4` branch / release](https://github.com/yanfei0725/PyraGate-VLM-Project-Sakiko-/releases/tag/v1.0.4)
> and [Hugging Face (`revision=v1.0.4`)](https://huggingface.co/yanfei0725/PyraGate-VLM-Project-Sakiko/tree/v1.0.4).
>
> **V1.0.3 (4.2190B)**: V1.0 Flash + **Sakiko Native Fusion v3** (training-free, zero-new-parameter). Fixes both source-code audit rounds on top of v1.0.2: Flash/Preview path dispatch, 27L SageAttention in the public assembly, tile-streamed SXPL, RoPE fast kernel, cached cross-attention modulation, online RefGAP, plus a full cleanup of GPU→CPU syncs, redundant Q/K/V projections and large intermediate tensors (CLU, LiveLight/E1b, RSDDA-VHead, FlowMo, NFP). Identical weights (4,219,023,246 backbone params); code/docs only. 720P 5s 24-step: **215.40 s / 9.527 GB** peak (from 283.83 s / 12.21 GB on V1.0.1 = **−24.1% / −22.0%**); quality preserved (PSNR 29.75 dB / SSIM 0.9344 vs unoptimized). TeDiO timing-consistency is now explicit opt-in (`--tedio`) and repaired to run on the full optimized chain. See the
> [`v1.0.3` branch / release](https://github.com/yanfei0725/PyraGate-VLM-Project-Sakiko-/releases/tag/v1.0.3) and
> [Hugging Face (`revision=v1.0.3`)](https://huggingface.co/yanfei0725/PyraGate-VLM-Project-Sakiko/tree/v1.0.3).
>
> **V1.0.2**: `v1.0.2` (Native Fusion v2: SpatialRipple/FWHT Triton kernels, Sage stride, VAE offload).
>
> **V1.0 Flash (4.2190B)**: the recommended weight build, with the full
> cross-attention replacement (FAGCC) and the FAGCC-calibrated LiveLight E1b adapter.
> Weights are published on the
> [`v1.0-Flash` branch / release](https://github.com/yanfei0725/PyraGate-VLM-Project-Sakiko-/releases/tag/v1.0Flash)
> and on [Hugging Face (`revision=v1.0-Flash`)](https://huggingface.co/yanfei0725/PyraGate-VLM-Project-Sakiko/tree/v1.0-Flash).
>
> **Previous release — V1.0 Preview mini (4.5581B)**: retained on `main` for
> reproducibility; see [`V1.0-Preview-mini`](https://github.com/yanfei0725/PyraGate-VLM-Project-Sakiko-/releases/tag/V1.0-Preview-mini).

## Releases at a glance

| Release | Backbone params | Cross-attention | Lighting | Branch / tag |
|---|---:|---|---|---|
| **V1.0 Flash** (recommended) | **4,219,023,246 (4.2190B)** | FAGCC: 30L `CrossX1`(r=922) + shared `CrossX1Cond`(rank=64) | LiveLight E1b (98,304, FAGCC-calibrated) | `v1.0-Flash` / `v1.0Flash` |
| **V1.0.4** (latest, bitwise = V1.0.3) | **4,219,023,246 (4.2190B)** | FAGCC + NURA-SDS V1 contract audit (N0–N6), ≤4.0B target relaxed, identical weights/code | LiveLight E1b | `v1.0.4` / `v1.0.4` |
| **V1.0.3** (Flash weights) | **4,219,023,246 (4.2190B)** | FAGCC + Native Fusion v3 (v2 + audit fixes, tile stream, RoPE fast, Sage public, sync/redundancy cleanup) | LiveLight E1b | `v1.0.3` / `v1.0.3` |
| V1.0.2 | 4,219,023,246 (4.2190B) | FAGCC + Native Fusion v2 (SpatialRipple/FWHT kernels, Sage stride, VAE offload) | LiveLight E1b | `v1.0.2` / `v1.0.2` |
| V1.0.1 (Flash weights) | 4,219,023,246 (4.2190B) | FAGCC + Native Fusion v1 | LiveLight E1b | `v1.0.1` / `v1.0.1` |
| V1.0 Preview mini | 4,558,147,469 (4.5581B) | Teacher cross-attention (30L) | LiveLight (~1M) | `main` / `V1.0-Preview-mini` |

## V1.0 Flash — model at a glance

| Item | Value |
|---|---|
| Total parameters | **4,219,023,246 (4.2190B)** |
| Weight precision | **BF16** |
| Backbone | Wan2.2-compatible 30L flow-matching DiT shell (dim 3072, 24 heads) |
| Self-developed FFN width | **12800** (BDLR-SXPL core, `m=width=12800`) — not 14336 |
| Self-attention | **ASP-X²** (27L, r-ratio 0.30/0.45/0.60) + 3 retained backbone layers (L22–24) |
| Cross-attention | **FAGCC**: 30L `CrossX1` (r=922, 793.50M) + shared `CrossX1Cond` (rank=64, gate=0.1) |
| Lighting control | **LiveLight E1b** (98,304 params), 8D analytic-coeff bounded basis, FAGCC-calibrated; neutral light = bitwise pass-through, strength 0.10 |
| Frequency guidance | **DTCWT6Guide** on L13/14/15 |
| Default solver | **RPU-Solver-X2 (E4_fast)** + first-frame-anchored I2V + RefGAP online + SageAttention ROCm 8-bit + bf16 RoPE |
| Peak sampling VRAM | **11.879 GB** (vs 13.017 GB Preview mini; **−1.138 GB / −8.7%**), 12-step in **17.43 s** (RX 7900 XT / ROCm) |

## Efficiency: V1.0 Flash vs V1.0 Preview mini

Identical settings (RX 7900 XT / ROCm, 12-step euler/simple, CFG 6.0, seed 1234,
`[1,48,9,30,44]`, sampling and decoding in separate processes, peak allocated VRAM):

| Metric | Preview mini (4.5581B) | V1.0 Flash (4.2190B) | Delta |
|---|---:|---:|---:|
| Sampling peak VRAM | 13.017 GB | **11.879 GB** | **−1.138 GB (−8.7%)** |
| Sampling time | 22.75 s | **17.43 s** | **−23.4%** |
| Decode peak VRAM | 12.569 GB | 12.569 GB | 0 (independent VAE) |
| Backbone params | 4,558,147,469 | 4,219,023,246 | −339,124,223 (−7.4%) |

Replacing the 1.133B full-rank teacher cross-attention with 793.50M low-rank `CrossX1`
+ shared `CrossX1Cond` saves ~0.68 GB of BF16 weights and shrinks the attention
projection from `3072×3072` to `3072→922→3072`, yielding both lower VRAM and faster
sampling.

## V1.0 Flash parameter breakdown

| Component | Layers | Parameters |
|---|---:|---:|
| BDLR-compressed SXPL FFN | 30 | 2,607,589,880 |
| Backbone body (non-FFN/non-self-attn, teacher cross removed) | 30 | 90,823,872 |
| ASP-X² self-attention replacement | 27 | 612,080,640 |
| Retained backbone self-attention | 3 (L22–24) | 113,301,504 |
| FAGCC CrossX1 | 30 | 793,497,600 |
| FAGCC shared CrossX1Cond (incl. gate) | shared | 393,217 |
| DTCWT6Guide | 3 (L13–15) | 1,336,533 |
| **Total (backbone)** | | **4,219,023,246** |

*Plus LiveLight E1b (98,304 params), a pass-through lighting adapter not counted in
the backbone parameter account (same convention as Preview mini's LiveLight).*

## Model identity & ComfyUI detection

The authoritative identity for V1.0 Flash is **`PyraGate-Sakiko-V1.0-Flash`**
(`total_params = 4,219,023,246`), declared in `code/assemble_flash.py` and stamped
in the backbone metadata. Because the DiT outer shell is protocol-compatible with
Wan2.2-T2V-5B, ComfyUI's `model_detection` reports `WAN22_T2V` and infers
`ffn_dim = 14336` from the retained probe key `blocks.0.ffn.0.weight`. **That 14336
is a skeleton detection constant only** — the real BDLR-SXPL FFN width is **12800**.
`assemble_flash.verify()` hard-asserts the skeleton, the absence of teacher
cross-attention keys, and the Flash identity before loading.

## Core modules

- **FAGCC** (`cross_x1.py`, `cross_x1_cond.py`): 30 tuned `CrossX1` low-rank
  cross-attention modules (r=922) + shared `CrossX1Cond` condition-aware projection
  (rank=64, gate=0.1); replaces all 30 teacher cross-attention layers.
- **ASP-X²** (`asp_x2.py`): Jacobian-basis-initialized low-rank structured attention
  (r-ratio 0.30/0.45/0.60) on 27 self-attention layers.
- **SXPL** (`sxpl_core.py`, `true_sxpl_core_native.py`): structured propagation FFN
  (SpatialRipple + FunctionalRipple + active CrossDomainCoupling + StateUpdate),
  BDLR-compressed, 30 layers, core width 12800.
- **DTCWT6Guide** (`dtcwt6_guide.py`): six-orientation high-frequency guidance (L13–15).
- **LiveLight E1b** (`livelight_e1b_adapter.py`): 8D analytic-lighting-coefficient
  bounded basis (98,304 params), calibrated on FAGCC under CFG=6.0 dual-branch
  sampling; neutral light = bitwise pass-through; positive gain at strength 0.10
  (brightness ±0.018, R/B separation 0.104, direction 0.047, no extra overexposure).
- **8-bit attention** / **optimized RoPE**: SageAttention ROCm (INT8 QK + FP16 PV),
  bf16 `comfy_kitchen.apply_rope1` + cross-attn K/V step caching.
- **Solvers**: RPU-Solver-X2 (E4_fast, default) / Euler / UniPC 2M / Flow-WLS /
  Self-Refining / FlowMo / SADrift; first-frame-anchored I2V, RefGAP online.

## Assembly & usage (V1.0 Flash)

```bash
pip install -q huggingface_hub torch safetensors
huggingface-cli download yanfei0725/PyraGate-VLM-Project-Sakiko \
    --repo-type model --revision v1.0-Flash --local-dir ./pyragate-flash
python code/assemble_flash.py --weights ./pyragate-flash/weights --json
```

```python
from assemble_flash import assemble, DEFAULT_LIGHT
mp, ident = assemble("./pyragate-flash/weights", device="cuda",
                     light=DEFAULT_LIGHT, strength=0.10)
# Neutral light (default) = bitwise pass-through; to enable lighting control:
# mp, ident = assemble(..., light=(0.0, 0.0, 0.5, 1.5, 1.0, 1.0, 1.0))
```

For the earlier 4.5581B build, see `docs/ARCHITECTURE.md` (V1.0 Preview mini section)
and the `V1.0-Preview-mini` release. **License**: MITNC-1.1 (MIT + No Capture License,
Source-Available, not OSI Open Source) — see `LICENSE`.


## V1.0.1 — Sakiko Native Fusion (training-free, zero new parameters)

V1.0.1 keeps the **exact V1.0 Flash weights** (4,219,023,246 backbone params; no new
parameters, no training, no change to the model function) and hardens the inference path:

| Optimization | Mechanism | Effect |
|---|---|---|
| Activation-cache fix | Stop caching `SXPLCore.last_p_s/last_p_f` on the module instance during eval | **720P 5s 24-step: 19.44 GB OOM → 12.767 GB** (decisive) |
| `.item()` sync removal | Gate `CrossDomainCoupling` telemetry behind `self.training` | Removes ~240 GPU→CPU syncs/step |
| Identity coupling | `a_base=eye(8)`, `cond=None` → skip 8×8 coupling, write `r` directly | Bitwise identical |
| Clenshaw + Horner | Clenshaw recurrence for Cheb numerator, Horner for denominator | FP32 diff 1e-6, BF16 ≤1 ULP |
| In-place token-chunked projection | Bias + ChebRational written in-place into the `group_map` buffer | FunctionalRipple peak **5.482 → 2.830 GB (−48.4%)** |
| Fast SDPA cross-attn backend | Chunked-q `CrossX1Cond` with default SDPA backend (was forced MATH) | cross-attn stage **417.9 → 13.36 ms (31×)**; bitwise-safe per decoded quality |

All switches are reversible (`PYRAGATE_NATIVE_FUSION=0`, `PYRAGATE_NATIVE_CLENSHAW=0`,
`PYRAGATE_NATIVE_CHUNK=N`, `PYRAGATE_NATIVE_COUPLE=0`, `PYRAGATE_GEMM_FUSION=0`).
Equivalence vs the original path: output rel ≤ 2e-4, bitwise ≥ 99.85%, decoded video
metrics unchanged (SSIM 0.462 vs 0.464).

### 720P 5s (81 frames) — teacher Wan2.2 5B vs V1.0.1 Flash (RX 7900 XT / ROCm)

Teacher = `Wan5B_fastwan_m85.safetensors` (4,999,787,712 params = 5.000B), native
ComfyUI euler, no self-developed solver, no module replacement.

| Build | Steps | Sample time | Peak VRAM | PSNR (vs teacher s24) | SSIM5 |
|---|---:|---:|---:|---:|---:|
| Teacher Wan2.2 5B | 24 | 282.83 s | 12.634 GB | — | 1.000 |
| Teacher Wan2.2 5B | 40 | 469.41 s | 12.634 GB | 11.98 | 0.432 |
| V1.0.1 Flash (4.2190B) | 24 | **283.83 s** | **12.21 GB** | 13.01 | 0.462 |
| V1.0.1 Flash (4.2190B) | 40 | **489.90 s** | **12.21 GB** | 12.55 | 0.425 |

Why fewer params + 8-bit attention is not strictly faster: per-layer profiling shows
8-bit SageAttention makes self-attn **20.5% faster** (1.68 s saved), but the SXPL FFN
has **2.06× the FLOPs** of the teacher MLP (27 spatial 3×3×3 shifts + 12800-wide
dual GEMM + rational + dual-domain coupling), adding 2.70 s. Net result after V1.0.1
optimizations: near-parity speed (24-step equal, 40-step +4.4%) and **0.42 GB lower
VRAM**, with all frames clear (no snow/overexposure/dead-black).



## V1.0.2 — Sakiko Native Fusion v2 (training-free, zero new parameters)

V1.0.2 keeps the **exact V1.0 Flash weights** (4,219,023,246 backbone params; no new
parameters, no training, no change to the model function) and extends the inference path:

| Optimization | Mechanism | Effect |
|---|---|---|
| SpatialRipple fused depthwise 3×3×3 | 27-loop shift-conv → one Triton kernel, 27-neighbour FP32 accumulation in registers | 108.55 → 3.22 ms (33.7×); full spatial stage 1929.6 → 243.2 ms (7.94×); 100% bitwise-equal to FP32 truth quantized to BF16 |
| FWHT headwise kernel | 7 rounds reshape/stack → register butterfly kernel, one load/store | 17.88 → 1.59 ms (11.3×); 100% bitwise-equal to FP32 truth quantized to BF16 |
| SageAttention stride no-copy | view+transpose real strides instead of 3× `.contiguous()` | bitwise identical (maxdiff 0.0), removes 3 full activation copies |
| Sampling-time VAE offload | move VAE to CPU before sampling (decode is a separate process) | frees 1.313 GiB GPU; single-step peak 12.321 → 11.227 GB, lat_std unchanged |

Reversible: `PYRAGATE_SPATIAL_FUSION=0`, `PYRAGATE_FWHT_FUSION=0`,
`PYRAGATE_SAGE_STRIDED=0`, `PYRAGATE_VAE_OFFLOAD=0`.

### 720P 5s 24-step (RX 7900 XT / ROCm)

| Build | Sample time | Peak VRAM | lat_std |
|---|---:|---:|---:|
| V1.0.1 Flash | 283.83 s | 12.21 GB | 0.70153 |
| **V1.0.2 Flash (SF+FWHT+strided, VAE on GPU)** | **233.94 s** | 12.567 GB | 0.70242 |
| **V1.0.2 Flash (SF+FWHT+strided, VAE offload)** | **231.23 s** | **11.254 GB** | 0.70242 |

### Why 800M fewer parameters did not show up as much lower VRAM

Measured account (RX 7900 XT / ROCm):

| Item | Teacher Wan2.2 5B | V1.0 Flash 4.2190B |
|---|---:|---:|
| Parameters | 4,999,787,712 (5.000B) | 4,219,023,246 (4.2190B) |
| Weight bytes (BF16) | 9.314 GiB | 7.515 GiB (model only) |
| VAE resident on GPU during sampling | 0 (not loaded in benchmark) | **1.313 GiB** (704.7M params) |
| Total resident before sampling | 9.314 GiB | **8.828 GiB** |
| Activation peak delta | 3.320 GiB | 3.493 GiB |
| **Peak VRAM** | **12.634 GiB** | **12.321 GiB** (11.227 GiB with VAE offload) |

The 781M-parameter difference is **1.455 GiB** of BF16 weights (9.314 → 7.515 GiB model).
But V1.0 Flash's sampling process also kept the **VAE (1.313 GiB)** resident on GPU even
though sampling never uses it (decoding runs in a separate process), which ate almost the
entire weight saving; Flash activation peak is also ~0.17 GiB higher (ASP-X²/SXPL
intermediates + SageAttention quant buffers). Net: only 0.31 GiB lower peak before the
VAE fix. Offloading VAE during sampling recovers ~1.1 GiB and makes Flash's peak
**1.4 GiB lower than teacher**, consistent with the parameter savings.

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
| SpatialRipple depthwise 3×3×3 Triton kernel | `code/sxpl_spatial_fusion.py`, called by `assemble_flash.assemble()` after `SR.install_rational(rat)` | `PYRAGATE_SPATIAL_FUSION=0` |
| FWHT headwise butterfly Triton kernel | `code/fwht_fusion.py`, called by `assemble_flash.assemble()` | `PYRAGATE_FWHT_FUSION=0` |
| SageAttention stride no-copy | `code/unified_engine.py` `apply_sage_attn()` (env `PYRAGATE_SAGE_STRIDED`) | `PYRAGATE_SAGE_STRIDED=0` |
| Sampling-time VAE offload | `code/unified_sample.py` (after ref-image encode, before sampling) | `PYRAGATE_VAE_OFFLOAD=0` |

Note: `_infer_accel.patch_cross_attn_kv_cache()` targets the native `WanT2VCrossAttention.forward`;
because FAGCC replaces `cross_attn` with `CrossX1Cond`, that particular patch does **not** apply
after FAGCC assembly. FAGCC K/V caching is instead handled inside `CrossX1Cond` itself.

## V1.0.3 — Sakiko Native Fusion v3 (audit hardening, training-free)

V1.0.3 keeps the **exact V1.0 Flash weights** (4,219,023,246 params, no new parameters, no training)
and hardens the inference path across two rounds of source-code audit. Fixes target three classes
of hidden cost — **GPU→CPU synchronization**, **full intermediate tensors**, and **redundant
projections** — plus correctness/config issues.

### Round 1 — public Flash path & core runtime

| Fix | Mechanism | Equivalence |
|---|---|---|
| Flash/Preview dispatch | `public_runtime.detect_flavor()` + `build_engine()` route Flash weights to `assemble_flash` (previously misrouted to `assemble_pyragate`) | path fix |
| 27L SageAttention in public assembly | `sage_attn_fusion.py` installed by `assemble_flash.assemble()` | bitwise (strided no-copy) |
| SXPL tile streaming | `sxpl_tile_stream.py`: per-frame tile with exact halo depthwise 3×3×3 | BF16 round-off (PSNR 29.75 dB) |
| RoPE fast kernel on ASP-X² | `rope_fast.py` wires `comfy_kitchen.apply_rope1` to `asp_x2`/`sakiko_m85_attention` | bitwise |
| CrossX1Cond modulation cache | cached on shared `w1`, keyed by `context` identity | bitwise (`mod_hit=1392`) |
| Warm identity flags | `warm_identity_flags()` checks `a_base=eye(G)` once at assembly | bitwise |
| Online RefGAP / RPU-X2 | chunked GPU scalars, no sync logs; high-order predictions computed only when selected | bitwise |
| FWHT fallback | `else: _fwht128 = None` fixes NameError without Triton | correctness |

### Round 2 — sync / intermediate / redundant-projection cleanup

| Fix | Before → After (RX 7900 XT) | Equivalence |
|---|---|---|
| `clu_upscaler.py` causal attention | full `[B,nh,2970,2970]` masked softmax → per-frame K/V slice + SDPA; **2.89 → 0.83 ms (3.50×), peak 429.6 → 11.0 MB (−97.4%)**; cached gate removes `.item()` sync | rel 2.15e-3 |
| `livelight_adapter.py` | `adapter.light.tolist()` GPU→CPU sync → CPU version key + shared tokens; **0.17 → 0.01 ms (24.3×)** | bitwise |
| `livelight_e1b_adapter.py` | per-layer cached static lighting K/V, Q dynamic; **0.30 → 0.21 ms (1.44×)** | bitwise (maxdiff 0) |
| `rsdda_vhead.py` | read-only attention-kernel probe captures Q/K/V once for `delta` (no duplicate projection); **2.08 → 1.86 ms (1.12×)** | bitwise |
| `flowmo_p0.py` | add `import os/math`, fix `(x, 0.0)` return signature, replicate-pad non-divisible patch | selftest PASS |
| `nfp_pilot.py` | `_restrict()` odd-dimension replicate padding (no dropped boundary) | grid (9,22,15)→(5,11,8) |
| `run_pipeline.py` / `unified_sample.py` | `--tedio` default True → **explicit opt-in** (default off) | config |

### TeDiO (explicit opt-in, repaired)

TeDiO (Temporal Diagonal Optimization, CVPRW 2026) is a training-free temporal-consistency
pass (anti-flicker), **not** a speed optimization. Previously enabled by default on Euler, it
could not complete on the V1.0.3 optimized chain (hardcoded `frames=9`, `rope_fast` /
`comfy_kitchen.adaln` no-autograd kernels, cross-step KV-cache contamination). V1.0.3 repairs
all four (`unified_engine.apply_tedio` infers `frames` from latent T; `p0_samplers.tedio_grad_at`
uses a `_differentiable_backend` gradient context) and makes it explicit opt-in `--tedio`:

| 720P 5s 24-step (full V1.0.3 optimized chain) | Time | Peak VRAM | lat_std | finite |
|---|---:|---:|---:|---|
| Default (`--tedio` off) | **215.40 s** | **9.527 GB** | 0.70071 | true |
| `--tedio` on (repaired slow tier) | 219.72 s | 13.785 GB | 0.70135 | true (9 grad calls) |

### 720P 5s 24-step progression & quality

| Build | Sample time | Peak VRAM |
|---|---:|---:|
| V1.0.1 Flash | 283.83 s | 12.21 GB |
| V1.0.2 Flash | 231.23 s | 11.254 GB |
| **V1.0.3 Flash (default)** | **215.40 s** (−24.1% vs V1.0.1) | **9.527 GB** (−22.0% vs V1.0.1) |

Quality (all24 vs unoptimized base24, tile_t=21 decode): PSNR **29.75 dB**, SSIM **0.9344**,
MAD 3.664/255, grad/lap/hf/lf ratio ≈ 1.0 — **no quality loss**. Full details in
`docs/NATIVE_FUSION_V103_FULL_VERDICT.md`. All switches remain reversible.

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
