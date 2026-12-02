# PyraGate-VLM · Sakiko 3D DiT Backbone — English Overview

> 中文详见 [README.md](../README.md)。Condensed English overview of the project.

Pure-PyTorch video flow-matching DiT backbone. No diffusers / flash-attn hard dependencies; instantiates and self-tests on CPU; GPU forward and staged training validated on AMD Radeon RX 7900 XT (ROCm 7.2.1, Windows).

## Model at a glance (v3.0)

- **Scale**: 3.653B parameters (meta-device verified: 3,652,972,704). **SDS single-dual-single** topology: shared stem 8 layers (dim 3072) → asymmetric dual-chain core 12 layers → shared tail 8 layers.
- **Dual-chain core**: S strand (Structure, dim 1536, JointAttention) + R strand (Rendering, dim 2304, SpatialAttention); low-rank cross-strand communication rank=256, coupled every 2 layers (6 bidirectional groups over 12 layers).
- **FFN**: HG-ConvGLU-S (spatial depthwise conv + GLU gate; R strand additionally carries a temporal operator with zero-init `gate_temporal` → strict identity at start).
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
- **GPU verified (RX 7900 XT), on the v2.0 4.0B model**: bf16 forward with finite outputs; Triton kernel forward/backward parity; Triton-backend FA2 parity across 5 configurations. **The v3.0 3.653B topology has not been re-run on GPU** — see the honest boundaries below.

## Honest boundaries

1. **Structural verification ≠ quality target met**: the 92 CPU tests do **not** include GPU real-checkpoint forward, sampling-quality evaluation, or end-to-end convergence.
2. **Plan conditioning and dual-prior are opt-in**: `plan_cond_enabled`, `--dual-prior`, `--partial-sidecar`, `--asp-plan` default off; verify compatibility with your own pipeline when enabling.
3. **No completed distillation training yet**: losses and pipeline are defined and self-tested; the training line depends on data and the pre-encoded teacher-target flow.
4. **GSA is a skeleton**: gate source currently uses the pooled condition vector (per-token features are a drop-in future change); GSA-vs-2+1D needs a real ablation.
5. **VAE is path configuration only**; decode/tiled-decode belongs to the deployment chain, not this backbone.
6. Deployment-side mechanisms (scheduling / caching / verification chains / output post-processing) are described in the whitepaper, not part of this repository.

## License

[**BUSL-1.1**](../LICENSE) (Business Source License 1.1): source-available, copy/modify/redistribute allowed, non-production use permitted; converts to GPL-3.0-or-later on 2030-01-01. The SPDX identifier is `BUSL-1.1` — not `BSL-1.1`, which does not exist in SPDX (`BSL-1.0` is the unrelated Boost Software License).

## Citation

If you use this work in research, cite it via [`CITATION.cff`](../CITATION.cff); GitHub's **"Cite this repository"** button exports BibTeX or APA directly.
