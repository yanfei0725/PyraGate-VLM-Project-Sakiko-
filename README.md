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
| Backbone | Wan2.2-compatible 30L flow-matching DiT shell (dim 3072, 24 heads); self-developed FFN + attention replacements |
| Self-developed FFN width | **12800** (BDLR-SXPL core, `m=width=12800`) — not 14336 |
| Latent space | 48-channel video VAE latent, shape `[1, 48, 9, 30, 44]` |
| Attention | **ASP-X²** low-rank structured attention on 27 of 30 layers |
| FFN | **SXPL** structured propagation core (SpatialRipple + FunctionalRipple + CrossDomainCoupling + StateUpdate), BDLR block-diagonal low-rank compressed, 30 layers |
| Frequency guidance | **DTCWT6Guide** (six-orientation Gabor high-frequency guide) on layers 13/14/15 |
| Default solver | **RPU-Solver-X2 (E4_fast)**: UniPC-2M base + history divided-difference high-order correction + rational damping + adaptive order 2–6 (0 extra NFE) + first-frame-anchored I2V + RefGAP online + SageAttention ROCm 8-bit + LiveLight + bf16 RoPE kernel (TeDiO available on the Euler path) |

## Model identity & ComfyUI detection

The external model identity is **`PyraGate-Sakiko V1.0 Preview mini`**
(`model_id = PyraGate-Sakiko-V1.0-Preview-mini`, `total_params = 4,558,147,469`),
declared authoritatively in `code/assemble_pyragate.py` and recorded in the backbone
checkpoint metadata.

Because the DiT outer shell (cross-attention, embeddings, norms, head, modulation,
patchify, RoPE, and retained L22–24 self-attention) is protocol-compatible with
Wan2.2-T2V-5B, ComfyUI's `model_detection` reports `WAN22_T2V` and infers
`ffn_dim = 14336` from the single retained probe key `blocks.0.ffn.0.weight`.
**That `14336` is a skeleton detection constant only** — the probe tensor does not
participate in the forward pass and is **not** the width of our FFN. Our
self-developed BDLR-SXPL FFN has core width **12800** (`m = width = 12800`).
`assemble_pyragate.verify()` hard-asserts the skeleton (30L / dim 3072 /
24 heads / probe 14336) and the PyraGate metadata before loading, so a wrong
skeleton or misidentified checkpoint fails loudly instead of silently running.

## Parameter breakdown

| Component | Layers | Parameters |
|---|---:|---:|
| BDLR-compressed SXPL FFN | 30 | 2,607,589,880 |
| Non-FFN / non-self-attention (backbone body) | 30 | 1,223,838,912 |
| ASP-X² attention replacement | 27 | 612,080,640 |
| Retained backbone self-attention | 3 (L22–24) | 113,301,504 |
| DTCWT6Guide | 3 (L13–15) | 1,336,533 |
| **Total** | | **4,558,147,469** |

Attention total: 27 ASP-X² layers (612.08M) + 3 retained backbone attention layers
(113.30M) = **~725.38M**, i.e. **−68.0%** vs the 2.266B full-attention baseline.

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
- **SageAttention (8-bit attention)** (`sageattention/`): ships both the upstream
  CUDA/Triton implementation (`thu-ml/SageAttention`) and the community ROCm AMD
  backend (`TwelveNights/SageAttention-rocm`) with an unchanged public API. Enabled by
  default on ROCm; **INT8 QK + FP16 PV** 8-bit quantized attention.
- **LiveLight (~1M lighting module)** (`livelight_adapter.py`): **999,809-parameter**
  3D lighting adapter encoding `(x, y, z, intensity, r, g, b)` through a fixed Fourier
  feature map (24 freqs) + MLP into 4 lighting tokens injected into shallow
  cross-attention layers (L0–L5) via an independent residual gate; deep layers and the
  4.5581B frozen weights are untouched. Enabled by default (`livelight_analytic.pt`).
- **Optimized RoPE & inference accelerators** (`_infer_accel.py`): numerically-equivalent
  inference patches — replaces the pure-PyTorch fp32-frequency `apply_rope1` with the
  **bf16 `comfy_kitchen.apply_rope1` native RoPE kernel**, plus cross-attention K/V
  caching across sampling steps (context is time-invariant). Default on; no parameter or
  architecture change.
- **Three-layer sampling architecture / solvers** (`sampler_arch.py`): L1 mutually-exclusive
  multi-step integration update rules (**RPU-Solver-X2 E4_fast default** / Euler / UniPC 2M /
  Flow-WLS linear), L2 orthogonal intra-step self-refinement (Self-Refining), L3 trajectory
  guidance (FlowMo training-free variance shrink / SADrift), with orthogonal/exclusive hard
  validation. **RPU-Solver-X2** keeps the official UniPC-2M step as the base integrator and
  adds a 0-NFE high-order history correction (Newton divided differences at non-uniform λ
  nodes) gated by a single rational damping factor α=1/(1+κη²+μξ²) and adaptive virtual
  order 2–6; on a 12-step run it improves PSNR against a 50-step UniPC-2M reference by
  +0.696 dB over UniPC-2M with no extra DiT NFE. Euler, UniPC 2M, Flow-WLS (linear),
  FlowMo, and Self-Refining remain optional switches; Self-Refining is off by default.
  TeDiO is a custom Euler-path sampler and applies when `--solver euler` is selected.

## Efficiency vs. Wan2.2

See [docs/COMPARISON_VS_WAN22.md](docs/COMPARISON_VS_WAN22.md): 4.5581B (−8.8% vs 5B), 13.42 GB peak sampling VRAM (vs ≥24 GB official), 12-step sampling in 33.3 s, with scope notes for a fair comparison.

## Weights — current release, ready to use

> **Current weights (`PyraGate-Sakiko-V1.0-Preview-mini`, BF16, 4,558,147,469 params) are
> published on Hugging Face and ready to use directly:**
> [`yanfei0725/PyraGate-VLM-Project-Sakiko` → `weights/`](https://huggingface.co/yanfei0725/PyraGate-VLM-Project-Sakiko/tree/main/weights)
> (mirror: [`hf-mirror.com`](https://hf-mirror.com/yanfei0725/PyraGate-VLM-Project-Sakiko/tree/main/weights)).
> One-line download + assembly:
>
> ```bash
> pip install -q huggingface_hub
> huggingface-cli download yanfei0725/PyraGate-VLM-Project-Sakiko --repo-type model --local-dir ./pyragate-hf
> python code/assemble_pyragate.py --weights ./pyragate-hf/weights
> ```
>
> Exact byte sizes and SHA-256 checksums are in `weights_manifest.json`.

BF16 weights are hosted on Hugging Face under `yanfei0725/PyraGate-VLM-Project-Sakiko`.
The backbone is pruned: teacher FFN (30 layers) and replaced self-attn (27 layers)
dead weights are removed, leaving 436 live tensors (2.762 GB) plus the single
`blocks.0.ffn.0.weight` skeleton probe. The release is assembled via
`code/assemble_pyragate.py`:

```
weights/
  PyraGate-Sakiko-V1.0-Preview-mini.safetensors   # pruned BF16 skeleton + retained L22-24 attn (2.762 GB, 436 keys)
  asp_x2/                            # 27 x ASP-X² fa1_dag_all (BF16)
  ffn_bdlr/                          # 30 x BDLR SXPL FFN (BF16, width=12800)
  dtcwt6_guide.pt                    # DTCWT6Guide L13-15
  rational.pt                        # Chebyshev-rational parameters
  livelight_analytic.pt              # LiveLight ~1M adapter
```

`python code/assemble_pyragate.py --weights weights` verifies the skeleton and
prints the authoritative model identity. See `docs/ARCHITECTURE.md` and
`docs/WEIGHTS.md` for assembly and loading details.

## Requirements

- Python 3.13, PyTorch 2.16+ with ROCm 10.2 (AMD) or CUDA (NVIDIA, upstream SageAttention)
- ComfyUI model/base modules (`comfy`)
- On ROCm: `sageattention-rocm` 2.2.0+ (bundled); on NVIDIA: upstream `sageattention`

## License

**MITNC-1.1 Source-Available License (not OSI Open Source)** — see `LICENSE`.
MITNC-1.1 is *not* a standard MIT License: it excludes certain parties/uses and adds
conditions on training data, derivative weights and benchmarks. Third-party upstream
components (e.g. SageAttention) retain their original licenses.
