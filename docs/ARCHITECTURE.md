# Architecture — PyraGate-Sakiko V1.0 Preview mini

## Overview

Single-stream 30-layer flow-matching DiT over a 48-channel causal video VAE latent.
This preview does **not** implement a dual-chain (double-strand) topology.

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
- SageAttention ROCm INT8 QK + FP16 PV attention backend
- LiveLight 3D lighting tokens injected into shallow cross-attention (L0–L5)

## Three-layer sampling architecture

- **L1** (mutually exclusive): Euler (default) / UniPC 2M / Flow-WLS (linear)
- **L2** (orthogonal): Self-Refining P&P intra-step loop
- **L3** (coordinated): FlowMo training-free variance shrink / SADrift

`sampler_arch.validate_stack` enforces single-value L1 exclusivity and L3 coordination.
