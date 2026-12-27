# PyraGate-Sakiko V1.0 Preview mini

A structured-extensible propagation video diffusion model built on a 5B flow-matching
backbone, with self-developed attention compression, structured FFN propagation,
frequency-guided detail synthesis, and training-free sampling enhancements.

> **Preview mini** — research preview. This is a single-stream (non-dual-chain)
> architecture; a dual-chain variant is not implemented in this release.

## Model at a glance

| Item | Value |
|---|---|
| Total parameters | **4,558,147,469 (4.5581B)** |
| Weight precision | **BF16** |
| Backbone | Wan-style 5B flow-matching DiT (30 layers, dim 3072, 24 heads) |
| Latent space | 48-channel video VAE latent, shape `[1, 48, 9, 30, 44]` |
| Attention | **ASP-X²** low-rank structured attention on 27 of 30 layers |
| FFN | **SXPL** structured propagation core (SpatialRipple + FunctionalRipple + CrossDomainCoupling + StateUpdate), BDLR block-diagonal low-rank compressed, 30 layers |
| Frequency guidance | **DTCWT6Guide** (six-orientation Gabor high-frequency guide) on layers 13/14/15 |
| Default solver | Euler + first-frame-anchored I2V + RefGAP online + TeDiO + SageAttention (ROCm) + LiveLight |

## Parameter breakdown

| Component | Layers | Parameters |
|---|---:|---:|
| BDLR-compressed SXPL FFN | 30 | 2,607,589,880 |
| Non-FFN / non-self-attention (backbone body) | 30 | 1,223,838,912 |
| ASP-X² attention replacement | 27 | 612,080,640 |
| Retained backbone self-attention | 3 (L22–24) | 113,301,504 |
| DTCWT6Guide | 3 (L13–15) | 1,336,533 |
| **Total** | | **4,558,147,469** |

## Core modules

- **ASP-X²** (`asp_x2.py`): Jacobian-basis-initialized low-rank structured attention,
  capturing the code's dominant input-Gram energy with r-ratio 0.30/0.45/0.60 per layer.
  Replaces self-attention on 27 layers; layers 22–24 retain the backbone attention.
- **SXPL structured propagation** (`sxpl_core.py`, `sxplcore_rational.py`): a four-part
  propagation core — SpatialRipple (structured local propagation), FunctionalRipple
  (Chebyshev-rational functional response), **CrossDomainCoupling** (bounded bidirectional
  dual-domain modulation, active in this build), and StateUpdate (single-step state update).
  Compressed with Block-Diagonal Low-Rank (BDLR) linear layers across all 30 FFN layers.
- **DTCWT6Guide** (`s1_exdf_dtcwt6_all.py`): six-orientation Gabor high-frequency
  detail guidance attached as a residual旁路 on layers 13/14/15.
- **SageAttention** (`sageattention/`): ships both the upstream CUDA/Triton
  implementation (`thu-ml/SageAttention`) and the community ROCm AMD backend
  (`TwelveNights/SageAttention-rocm`) with an unchanged public API. Enabled by default
  on ROCm; INT8 QK + FP16 PV.
- **LiveLight** (`livelight_adapter.py`): ~1M-parameter 3D lighting adapter encoding
  `(x, y, z, intensity, r, g, b)` into lighting tokens injected into shallow
  cross-attention layers (L0–L5) with an independent residual gate. Enabled by default.
- **Three-layer sampling architecture** (`sampler_arch.py`): L1 mutually-exclusive
  update rules (Euler / UniPC 2M / Flow-WLS), L2 intra-step self-refinement
  (Self-Refining), L3 trajectory guidance (FlowMo / SADrift), with orthogonal/exclusive
  hard validation. Flow-WLS (linear), FlowMo (training-free variance shrink),
  Self-Refining, UniPC 2M are provided as optional switches.

## Weights

BF16 weights are hosted on Hugging Face under `yanfei0725/PyraGate-Sakiko-V1.0-Preview-mini`.
The release is assembled as a backbone checkpoint plus self-developed replacement modules:

```
weights/
  Wan5B_fastwan_m85.safetensors     # BF16 backbone (base + retained L22-24 attn)
  asp_x2/                            # 27 x ASP-X² fa1_dag_all (BF16)
  ffn_bdlr/                          # 30 x BDLR SXPL FFN (BF16)
  dtcwt6_guide.pt                    # DTCWT6Guide L13-15
  rational.pt                        # Chebyshev-rational parameters
  livelight_analytic.pt              # LiveLight ~1M adapter
```

See `docs/ARCHITECTURE.md` and `docs/WEIGHTS.md` for assembly and loading details.

## Requirements

- Python 3.13, PyTorch 2.16+ with ROCm 10.2 (AMD) or CUDA (NVIDIA, upstream SageAttention)
- ComfyUI model/base modules (`comfy`)
- On ROCm: `sageattention-rocm` 2.2.0+ (bundled); on NVIDIA: upstream `sageattention`

## License

**MITNC-1.1 (MIT + No Capture License)** — see `LICENSE`.
Third-party upstream components (e.g. SageAttention) retain their original licenses.
