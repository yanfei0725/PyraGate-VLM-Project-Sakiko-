# Architecture — PyraGate-Sakiko V1.0 Preview mini

## Overview

Single-stream 30-layer flow-matching DiT over a 48-channel causal video VAE latent.
This preview does **not** implement a dual-chain (double-strand) topology.

**Model identity**: `PyraGate-Sakiko V1.0 Preview mini` (`4,558,147,469` params).
The DiT outer shell (cross-attn, embedding, norm, head, modulation, patchify, RoPE,
and retained L22–24 self-attn) is protocol-compatible with Wan2.2-T2V-5B, so
ComfyUI's `model_detection` reports `WAN22_T2V` and infers `ffn_dim=14336` from
the single retained probe key `blocks.0.ffn.0.weight`. That `14336` is a skeleton
detection constant; the probe does not run in the forward pass and is **not** our
FFN width. The self-developed BDLR-SXPL FFN has core width **12800**
(`m = width = 12800`); `code/assemble_pyragate.py` enforces this on load.

## SXPL structured propagation core

Each FFN layer hosts a `SXPLCore` with four parts:
1. **SpatialRipple** — structured spatial local propagation (3x3x3 depthwise + BDLR out).
2. **FunctionalRipple** — Chebyshev-rational functional response on grouped channels.
3. **CrossDomainCoupling** — bounded bidirectional modulation between spatial and
   functional projections: `P̃_s = P_s ⊙ (1 + γ_s tanh(Proj(P_f)))`, symmetric for `P̃_f`.
   Active in this build, with bounded coupling amplitude for stability.
4. **StateUpdate** — one-step normalized state update `Q' = Q + α Norm(P̃_s + P̃_f)`.

All 30 FFN layers use Block-Diagonal Low-Rank (BDLR) linear projections
(24 blocks x 128 + rank-64 U/V), keeping parameters compact while preserving fidelity.

## ASP-X² attention

27 layers (all except L22–24) replace backbone self-attention with ASP-X²:
a low-rank joint QKV basis initialized from a Jacobian/input-Gram covariance estimate,
with r-ratio 0.30 / 0.45 / 0.60 selected per layer. Public API is a drop-in
self-attention module.

## DTCWT6Guide

Layers 13/14/15 carry a six-orientation Gabor (15/45/75/105/135/165 deg) high-frequency
guide with a dynamic soft mask and a learned 1x1 synthesis convolution, attached as a
gated residual旁路 on the FFN output.

## Default inference stack

- **Solver**: RPU-Solver-X2 (E4_fast) — UniPC-2M base + Newton divided-difference
  high-order correction + single rational damping (κ=μ=10) + adaptive virtual order
  2–6 (τ=3.5/2.2/1.9/1.75), shared-base fast path, **0 extra DiT NFE**
- First-frame-anchored I2V via denoise mask
- RefGAP online logit bias (Eq.5, γ_edit=0.6 / γ_keep=0.8, all-edit region)
- TeDiO temporal-diagonal-band smoothing — custom Euler-path sampler, enabled with
  `--solver euler` (mutually exclusive with non-Euler L1 solvers)
- **8-bit attention**: SageAttention ROCm **INT8 QK + FP16 PV** backend
  (bundled with upstream CUDA/Triton implementation)
- **~1M lighting module**: LiveLight **999,809 params**, 3D lighting tokens injected
  into shallow cross-attention (L0–L5) via gated residual branch
- **Optimized RoPE**: bf16 `comfy_kitchen.apply_rope1` native kernel + cross-attn
  K/V step caching (`_infer_accel.py`), numerically equivalent to the fp32 baseline

## Three-layer sampling architecture

- **L1** (mutually exclusive): **RPU-Solver-X2 (E4_fast, default)** / Euler / UniPC 2M /
  Flow-WLS (linear). RPU-Solver-X2 keeps the official UniPC-2M step as the base
  integrator and adds a 0-NFE high-order history correction (Newton divided
  differences on non-uniform λ nodes) gated by one rational damping factor with
  adaptive virtual order 2–6. On 12 steps it improves PSNR against a 50-step
  UniPC-2M reference by **+0.696 dB** over UniPC-2M with no extra DiT NFE.
- **L2** (orthogonal): Self-Refining P&P intra-step loop (off by default)
- **L3** (coordinated): FlowMo training-free variance shrink / SADrift

`sampler_arch.validate_stack` enforces single-value L1 exclusivity and L3 coordination.

---

## V1.0 Flash addendum (4.2190B)

This Flash release differs from V1.0 Preview mini (4.5581B) in two ways:

1. **FAGCC cross-attention** (`cross_x1.py`, `cross_x1_cond.py`): all 30 teacher
   cross-attention layers (1,133,015,040 params) are replaced by tuned `CrossX1`
   low-rank cross-attention (r=922, 793,497,600 params) plus a shared
   `CrossX1Cond` condition-aware projection (rank=64, gate=0.1, 393,217 params
   including gate). The teacher cross-attention keys are removed from the backbone
   safetensors. `assemble_flash.verify()` hard-asserts their absence.
2. **LiveLight E1b** (`livelight_e1b_adapter.py`, 98,304 params): an 8-dimensional
   analytic-lighting-coefficient bounded basis (`s_max·tanh`) calibrated on the FAGCC
   backbone under the exact CFG=6 dual-branch sampling path. Polarity is baked into
   the `Tb` basis in `livelight_e1b_facco.pt`. At neutral light `(0,0,0.5,1,1,1,1)`
   the coefficients are identically zero, so the adapter is a bitwise pass-through.
   Verified positive gain at strength=0.10 (brightness ±0.018, R/B separation 0.104,
   direction 0.047, neutral maxdiff=0.0, no extra overexposure/dead-black).
   Like Preview mini LiveLight, it is a pass-through module not counted in the
   backbone parameter account.

Authoritative identity: `PyraGate-Sakiko-V1.0-Flash`, `4,219,023,246` backbone params.
