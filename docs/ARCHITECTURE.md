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

- First-frame-anchored I2V via denoise mask
- RefGAP online logit bias (Eq.5, γ_edit=0.6 / γ_keep=0.8, all-edit region)
- TeDiO temporal-diagonal-band smoothing (time-shared with RefGAP)
- **8-bit attention**: SageAttention ROCm **INT8 QK + FP16 PV** backend
  (bundled with upstream CUDA/Triton implementation)
- **~1M lighting module**: LiveLight **999,809 params**, 3D lighting tokens injected
  into shallow cross-attention (L0–L5) via gated residual branch
- **Optimized RoPE**: bf16 `comfy_kitchen.apply_rope1` native kernel + cross-attn
  K/V step caching (`_infer_accel.py`), numerically equivalent to the fp32 baseline

## Three-layer sampling architecture

- **L1** (mutually exclusive): Euler (default) / UniPC 2M / Flow-WLS (linear)
- **L2** (orthogonal): Self-Refining P&P intra-step loop
- **L3** (coordinated): FlowMo training-free variance shrink / SADrift

`sampler_arch.validate_stack` enforces single-value L1 exclusivity and L3 coordination.
