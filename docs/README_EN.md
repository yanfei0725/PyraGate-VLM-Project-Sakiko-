# PyraGate-VLM · Sakiko 3D DiT Backbone — English Overview

> 中文详见 [README.md](../README.md)。Condensed English overview of the project.

Pure-PyTorch video flow-matching DiT backbone. No diffusers / flash-attn hard dependencies; instantiates and self-tests on CPU; GPU forward and staged training run on AMD Radeon RX 7900 XT (ROCm 7.2.1 / 10.2, Windows).

> **Version scope**: v3.0 = architecture snapshot (3.653B); v3.1 = wiring + diagnostics; v3.2 = semantic-conditioning repair; v3.3 = L2 token conditioning / field slots / dead-module removal; **v3.4 (2026-12-11) = SXPL low-rank FFN slot + four additive backfills, HELIOS-X/PAE/projection wiring, frequency-scope clarification and frontier objectives**. Real-checkpoint parameter count is **2,615,125,364 (2.615B)**. **Visual quality has NOT reached target; no weights published.**

## Model at a glance (v3.0)

- **Scale**: current real checkpoint **2.615B (2,615,125,364)**; v3.0 snapshot was 3.653B. **SDS single-dual-single** topology: shared stem 8 layers (dim 3072) → asymmetric dual-chain core 12 layers → shared tail 8 layers.
- **Dual-chain core**: S strand (Structure, dim 1536, JointAttention) + R strand (Rendering, dim 2304, SpatialAttention); low-rank cross-strand communication rank=256, coupled every 2 layers (6 bidirectional groups over 12 layers).
- **FFN (v3.4)**: the 4× SwiGLU FFN in all 16 blocks (75.553M/block) is replaced by same-dimensional SXPL/DPLCore (6.425M/block); capacity is restored by four additive backfills (SwiGLU low-rank, ParallelMultiCore, R2 joint, PL-X). Legacy HG-ConvGLU-S remains via `ffn_type=hg/swiglu`.
- **Conditioning**: teacher-style AdaLN — a shared two-layer embedder plus per-block (1, 6, dim) zero-init tables (replaces per-block `Linear(dim, 6*dim)`; saves ~1.45B parameters).
- **Attention**: 2+1D spatial/temporal decomposition; 3D RoPE with t/h/w frequency split using a real-valued fp32 shared table (batched, no per-sample loop).
- **Output head**: `FullGatedTokenHead` (77.27M total, 22.39M trainable) + velocity main head + temporal aux head + DDT-style high-frequency detail head (all zero-gated, exactly identity at init).
- **Condition extension**: VLM north bridge (4096→3072) + low-rank per-token CrossAttn injection chain; hierarchical style encoder and reference-frame resample-alignment encoder; optional global conditional-space MoE (bit-exact fallback at α=0).

## Unified world state & plan conditioning (v3.1)

Single state, multiple views: geometry is **not** duplicated — it is derived read-only from the HWM `WorldStateEncoding` (54-dim).

| Module | Role | Production entry | Switch (default off) |
|---|---|---|---|
| `n3d_view.py` | Parameter-free, immutable geometry view; missing geometry marked unknown | Consumed by `plan_cond_proj` | with `plan_cond_enabled` |
| `plan_cond_proj.py` | Plan nodes/edges → zero-init S/R dual outlets into the backbone | `sakiko.py` SDS branch | `plan_cond_enabled` |
| `semantic_world_plan.py` | Semantic world plan compilation (nodes/edges/constraints) | `plan_cond_proj` / `asp_compiler` | `plan_cond_enabled` |
| `dual_prior_tasks.py` | Dual-prior task dispatch + per-task loss/σ stats | `train_staged.py` TaskSampler | `--dual-prior` |
| `partial_sidecar.py` | Pointer sidecar for text/latent path mapping | `train_staged.py` | `--partial-sidecar` |
| `asp_compiler.py` | Real prompt → `ASPPlan` compilation and injection | `tools/sample_video.py` | `--asp-plan` |

`arch_boundaries.py` validates the boundary contract: production-consumer count (`n_unwired`), switch defaults, null contract, sidecar contract.

## FFN slot, frequency scope and frontier objectives (v3.4)

- **Four additive backfills** on top of SXPL: SwiGLU low-rank (+18.87M/block, all 16), ParallelMultiCore (every 4), R2 joint J15/18/19/23 (every 4), PL-X four components (every 8, default-on). PL-X uses `out_gate=zeros(1)` and measured step-0 `|PLX(x)|max = 0.0`; `PYRAGATE_PLX_ZEROSTART=0` rolls back. Honest cost: ~21% slower step time on the parent stack, no end-to-end 20-step A/B yet.
- **No FFT in the generation backbone**: DCT / WPT / LWT are used; J19 was switched from rFFT to 1-D DCT-II (`PYRAGATE_J19_SIGNAL=fft` rolls back). The only FFT is a per-frame 2-D FFT inside the optional training loss `f_loss`. DCT was not measured faster or more memory-efficient.
- **Frontier objectives**: NSPH-V + focal log-frequency loss, strict 20-step single-variable A/B: gnorm 8.556 vs 10.196 (-16.1%); cos 0.7112 vs 0.7131, step time 11.06 vs 11.15 s, peak 16.5 GB unchanged. Loss values are not cross-group comparable; no quality claim. Figures: [gnorm steps](../assets/chart_loss_ab_gnorm_steps.svg) · [steady state](../assets/chart_loss_ab_steady.svg) · [noise adaptation](../assets/chart_loss_noise_adapt.svg).
- **Still not proven**: step54 produces video but remains colorful mosaic; HELIOS-X link correctness is not learned capability. HX7 projection and PAE are frozen/identity. Default b=2/a=1 still OOMs; step50 used micro-batch=1/accum=2.

## v3.1 measured status (2026-12-03)

Measured training/diagnostic findings — meant to separate "wired" from "actually effective". **Visual quality has NOT met the target; do not read this section as convergence or readiness.**

| Item | Measured finding |
|---|---|
| Mosaic root cause | The VAE decode path is healthy (real latents decode cleanly); step1600 blocky samples come from **unconverged model latents**, not the VAE and not the σ schedule |
| σ schedule A/B | Three schedules (teacher shift8 / shift3 / uniform), same seed, 20 steps: flicker A=0.126 < B=0.147 < C=0.158 (counter-intuitive), all visually blocky — **schedule mismatch is not the high-σ cause** |
| Five modules | In the step1600 checkpoint, plan_cond / world / n3d / asp / sidecar / dual_prior have **zero weights** — v3.1 capability reserve, absent from that ckpt, cannot explain or fix current quality |
| Staged training | step1601→2100 completed; 20-step sampling is less blocky than step1600 but lacks clear semantics. Second stage hit NaN twice (step2500 / step2350); first non-finite at step2136, σ≈0.1484, whole forward output NaN |
| NaN cause | gnorm threshold 15→30 did not help; 125-step runs point to **overheated learning rate** (lr-scale 20→10 is stable); latest clean ckpt is step2250 |
| Sampling comparison | Same-seed 20-step check: step2250 has heavier high-frequency noise and looser structure than step2100 — **no visible gain, slight regression**; route paused per the "continue only on improvement" rule |
| Bottleneck | Profiler: pure fwd/bwd 0.939 s/it vs 2.74 s/step training; bottleneck is **host sync** (`aten::_local_scalar_dense` 46%); swapping FA2 / WSL does not fix it; 62 stat accumulations moved to GPU tensors, read back on log steps only |
| Optimizer state | `opt_gate` measured 109.285M params; fp32 state ≈874 MB → 8-bit ≈219 MB (≈655 MB saved). Added `--adamw8bit-gate` (opt_gate only, backbone Adafactor untouched, requires `--reset-optim`) |
| bf16 small scale | `pre_proj_scale` updates are swallowed by bf16 quantization at 1.0; promoting to fp32 breaks forward dtype (reverted); correct fix is SR master with `--sr-modules` regex, keeping parameter itself bf16 |

## Repository layout

| Path | Content |
|---|---|
| `model/sakiko.py` | Full backbone (AdaLN / 2+1D / GSA / SwiGLU / GatedSkip / pyramid / output heads / RoPE / SDS dual chain / HELIOS full dual helix) |
| `model/uvit3d.py` | Backward-compatibility shim (24 lines; `sys.modules` bound to `sakiko`, same module instance) |
| `model/helios_sds.py` | SDS core: `LowRankCrossComm` / `SDSCoreBlock` / `SDSMerge` / `SDSUnify` |
| `model/helios_full.py` | HELIOS full dual helix: `CrossStrandInterface` / `UnifiedX0Head` |
| `model/hg_convglu.py` | HG-ConvGLU FFN (default for SDS / HELIOS) |
| `model/full_gated_head.py` | Full gated output head (channel-freq / head-scale / group-mask / time-mod / Sobel / pyramid) |
| `model/text_cross_attn.py` | Text cross-attn, low-rank linear, tier context tokens, σ sliding adapter |
| `model/vlm_bridge.py` | VLM north bridge (4096→3072) + multi-scale layered injector |
| `model/cond_encoders.py` | Style-condition encoder + reference-alignment encoder |
| `model/attn_backend.py` | Attention backend chain: flash_attn (Triton) → SDPA FLASH → SDPA → math |
| `model/wavelet_loss.py` | LWT / WPT / DTCWPT / DCT transforms and band losses |
| `model/srf/` | Semantic representation feedback + semantic planner |
| `sakiko_op/` | Optional gated-residual custom operator package (graceful fallback if absent) |
| `model_causal/` / `model_hwm/` | Causal graph compilation / world state & modules |
| `model/train_staged.py` | Staged training loop (dual-prior tasks, sidecar, checkpoint policy) |
| `model/train_backbone.py` | Base training loop (Adafactor, bf16, checkpointing) |
| `model/distill_loss.py` | Four-term distillation loss (differentiable) |
| `model/quant_plan.py` | Mixed-precision quantization layer plan (plan only, not executed) |
| `model/arch_boundaries.py` | Architecture boundary contract validator |
| `tests/` | 11 CPU test files (92 checks: structure / contracts / numeric parity / parameter assertion) |
| `docs/TECHNICAL_WHITEPAPER.md` | Full technical whitepaper (CN) |

Runtime paths for data / checkpoints / teacher weights come from CLI arguments or environment variables (e.g. `COMFYUI_DIR`, `PYTHON`); no machine-specific absolute paths are stored.

## Quick start (CPU selftest)

```bash
cd model
pytest tests/ -q                # core suite (92 checks)
python arch_boundaries.py       # boundary contract validation
python distill_loss.py
python quant_plan.py
```

Path-like arguments (VAE / teacher / text encoder / ComfyUI root) are read from environment variables:

```bash
export PYRAGATE_VAE_PATH=/path/to/Hummingbird-Wan2.2-VAE_bf16.safetensors
export PYRAGATE_TEACHER=/path/to/Wan5B_fastwan_m85.safetensors
export PYRAGATE_TEXT_ENCODER=/path/to/umt5_xxl_int8.safetensors
export PYRAGATE_COMFY_ROOT=/path/to/ComfyUI
```

CI runs the same suite on every push (see `.github/workflows/selftest.yml`).

## Platform notes (ROCm / Windows, measured)

- **Attention backend**: default `flash2`. With community Triton-backend wheels (`flash_attn 2.8.4 win-rocm` + `amd_aiter`) it resolves to the Triton FA2 implementation — on RDNA3 mid/long sequences it measured 1.8–2.3× faster than SDPA; without the package it falls back to torch SDPA FLASH (3.45× vs math); CPU/fp32 degrades to math explicitly.
- **torch.compile**: measured harmful on this platform (first compile 89–210s, then 2.4–5.6× slower — inductor lacks complex-op support); not recommended.
- **Training memory**: bf16 full-parameter + activation checkpointing + Adafactor; `mem_frac` fuse default 0.93, hard-capped 0.95; periodic clean restart clears HIP fragmentation; checkpoint saving is serialized to avoid multi-threaded state_dict RAM spikes.
- **Building a large model (3–4B class)**: avoid `with torch.device('cuda')` (segfaults on this ROCm setup); use `build_model(...).to(device).to(dtype)`.

## Verification status

- **CPU tests: 11 test files / 92 checks passing** — gate=0 bitwise identity regressions (`torch.equal`), real-vs-complex RoPE equivalence (≤1 ULP), checkpoint forward/backward equivalence, zero-gate identities, five-module wiring contracts, meta-device parameter hard assertion.
- **Boundary contract**: `arch_boundaries.py` reports `n_unwired=0`, no WARN/BREAK, `ARCH_BOUNDARY_OK`; sidecar smoke 16/16 read-back.
- **GPU measurements**: on the v2.0 4.0B model — bf16 forward with finite outputs, Triton forward/backward parity, FA2 parity across 5 configs. The v3.0/3.1 3.653B topology has since had real GPU staged training and 20-step sampling (see "v3.1 measured status"), but **quality is below target and not converged**; a healthy pipeline is not evidence of capability.

## Honest boundaries

1. **Structural verification ≠ quality target met**: the 92 CPU tests do **not** include GPU real-checkpoint forward, sampling-quality evaluation, or end-to-end convergence.
2. **Plan conditioning and dual-prior are opt-in**: `plan_cond_enabled`, `--dual-prior`, `--partial-sidecar`, `--asp-plan` default off; verify compatibility with your own pipeline when enabling.
3. **Training not converged, quality below target**: staged training reached step2250, but step2250 sampling regressed vs step2100 and the second stage hit NaN twice; the training route is paused. `distill_loss.py` still only defines losses and self-tests.
4. **GSA is a skeleton**: gate source currently uses the pooled condition vector (per-token features are a drop-in future change); GSA-vs-2+1D needs a real ablation.
5. **VAE is path configuration only**; decode/tiled-decode belongs to the deployment chain, not this backbone.
6. Deployment-side mechanisms (scheduling / caching / verification chains / output post-processing) are described in the whitepaper, not part of this repository.

## License

[**BUSL-1.1**](../LICENSE) (Business Source License 1.1): source-available, copy/modify/redistribute allowed, non-production use permitted; converts to GPL-3.0-or-later on 2030-01-01. The SPDX identifier is `BUSL-1.1` — not `BSL-1.1`, which does not exist in SPDX (`BSL-1.0` is the unrelated Boost Software License).

## Citation

If you use this work in research, cite it via [`CITATION.cff`](../CITATION.cff); GitHub's **"Cite this repository"** button exports BibTeX or APA directly.
