# Efficiency Comparison vs. Wan2.2

PyraGate-Sakiko V1.0 Preview mini is built on a 5B-class flow-matching video
backbone, with self-developed attention compression (ASP-X²), structured FFN
propagation (SXPL/BDLR), and six-orientation high-frequency guidance (DTCWT6Guide).
This document compares resource footprint and inference efficiency against the
official **Wan2.2-TI2V-5B** dense model, the closest same-class reference.

## Headline result

At **8.8% fewer parameters**, **~44% lower peak sampling VRAM**, and **12-step
sampling in under 40 seconds**, the model keeps the Wan2.2-compatible outer DiT
structure and selected backbone components, with self-developed replacements for
27 of 30 attention layers and all 30 FFN layers. Visual quality remains under
controlled comparative evaluation (see scope notes below).

## Parameter & memory footprint

| Metric | PyraGate-Sakiko V1.0 Preview mini | Wan2.2-TI2V-5B (official) |
|---|---:|---:|
| Parameter count | **4,558,147,469 (4.5581B)** | 5,000,000,000 (5B dense) |
| Delta vs. 5B | **−441.6M (−8.8%)** | — |
| Weight size (BF16) | **~9.12 GB** | ~10 GB |
| Attention | ASP-X² low-rank structured (27/30 layers) | Full self-attention |
| FFN | SXPL structured propagation + BDLR (30 layers) | Standard dense FFN |
| Peak sampling VRAM (measured) | **13.42 GB** (default stack: RPU-Solver-X2 E4_fast + SageAttention + LiveLight) | **≥24 GB** (official minimum, RTX 4090) |
| VAE peak decode VRAM (FULL) | 12.58 GB (separate process) | — |

Measured on a single AMD Radeon RX 7900 XT (20.5 GB, ROCm 10.2) with
`HIP_VISIBLE_DEVICES=0`, BF16 weights, `unset PYTORCH_ALLOC_CONF`.

## Inference speed (measured, 12 steps)

| Stage | Time |
|---|---:|
| Sampling (12 steps, default stack: RPU-Solver-X2 E4_fast + SageAttention + LiveLight) | **33.3 s** |
| FULL VAE decode (separate process) | 5.78 s |
| End-to-end (load + sample + decode) | ~86 s |

Official Wan2.2-TI2V-5B reports **< 9 minutes** to generate a 5-second 720P@24fps
video on a single consumer GPU (RTX 4090, unoptimized, with `--offload_model True
--t5_cpu`).

## Important scope notes (fair comparison)

- **Resolution / length differ**: our pipeline benchmark produces 33 frames at
  704×480 in 12 denoising steps; Wan2.2's official figure is 5 s (120 frames @ 24 fps)
  at 720P (1280×704 / 704×1280). Total wall-clock times are therefore **not directly
  comparable**; the numbers above are quoted from each system's own reference setting
  and are intended to show relative resource footprint and per-step efficiency.
- **Same backbone family**: our model starts from the same 5B-class Wan teacher and
  replaces 27 attention layers + 30 FFN layers with self-developed structured modules,
  so visual quality is anchored to the teacher and further supported by training-free
  inference-time refinements (RPU-Solver-X2 E4_fast solver, first-frame-anchored I2V,
  RefGAP online, SageAttention, LiveLight; TeDiO on the Euler path).
- **Not a like-for-like VRAM benchmark**: Wan2.2's 24 GB minimum is the official
  recommended requirement (including T5 text encoder and offload settings); our
  13.42 GB is the measured *sampling-process* peak with cached text conditioning and
  a separate decode process (default stack: RPU-Solver-X2 E4_fast + SageAttention + LiveLight). Both are reported as published/measured, without
  extrapolating one onto the other's exact configuration.
- **Quality claim is qualitative**: this document does not claim a controlled win
  rate on a shared benchmark. The model replaces 27/30 attention layers and 30/30
  FFN layers with self-developed structured modules while keeping the outer DiT shell
  and retained L22-24 attention; a blinded side-by-side evaluation on identical
  prompts/settings is left for future work.
- **Video output format**: latent shape `[1, 48, 9, 30, 44]` decodes to 33 frames at
  704x480; `run_pipeline.py --make-video` exports at **8 FPS** (~4.1 s clip).

## Why smaller and faster

1. **ASP-X² attention (27 layers)**: Jacobian-basis low-rank structured attention
   (r-ratio 0.30/0.45/0.60) replaces full self-attention on 27 of 30 layers:
   the 27 ASP-X² modules total **612.08M** parameters; including the 3 retained
   backbone self-attention layers (113.30M) the whole attention stack is **~725.38M**
   vs the 2.266B full-attention baseline, a **~68.0%** reduction while preserving the
   dominant input-Gram energy.
2. **BDLR SXPL FFN (30 layers)**: structured four-part propagation with
   block-diagonal low-rank projections keeps the FFN compact at 2.608B.
3. **Training-free stack**: 12-step RPU-Solver-X2 (E4_fast: UniPC-2M base + divided-
   difference high-order correction + rational damping + adaptive 2–6 order, 0 extra
   NFE) + first-frame-anchored I2V + RefGAP online + SageAttention (INT8 QK / FP16 PV)
   + LiveLight reduces both step count and per-step cost without extra parameters.
   TeDiO remains available on the Euler path (`--solver euler`).

## Reproducing the measurement

Default inference (from `code/`):

```bash
python run_pipeline.py --prompt-idx 0 --out-dir <OUT> --decode-mode full
```

Rollback to the bare backbone path: `--pure-t2v --no-sage-attn --no-light`.
