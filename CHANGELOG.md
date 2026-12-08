# Changelog

All notable changes to PyraGate-VLM are documented here.

## [3.3] - 2026-12-08

Layer-2 token conditioning, structured-field slots, dead-module removal, and NaN-write guards. **No weights published; visual quality still below target.**

### Added
- **Layer-2 text conditioning**: UMT5 token sequence feeds block-level cross-attention inside the encoder stem (8 layers, rank-256 Q/O projections, 3072-dim text tokens). Pooled embedding still drives AdaLN unchanged. Default on; `--no-text-cross-attn` rolls back.
- **Structured field slots**: parsed prompt fields (ENTITY / APPEARANCE / SPATIAL / ACTION / ORIGINAL) become five independent KV slots prepended to the text cross-attention sequence, each with a learned type embedding. Default on; `--no-structured-field-cond` rolls back.
- **Wan text-token cache pipeline**: `precompute_text_tokens_wan.py` stores only valid tokens (median length 217; old fixed 128 truncated the prompt body), with `--use-prompt-condition` keeping pooled and token conditions text-identical.
- **Finite-value guards**: checkpoint-write scan and Adafactor second-moment repair, both default on (`SAKIKO_CKPT_FINITE_GUARD` / `SAKIKO_ADAFACTOR_FINITE_GUARD` roll back).

### Changed
- **Gate floors**: `gate = clamp(base_gate * sigma, floor, 0.2)` for text cross-attention (floor 0.03); `tanh(gate)` floors on the semantic injector (0.05) — prevents scalar gates from starving their branches to zero.
- **Zero-init guard corrected**: the previous ancestor-prefix match falsely paired a zero gate in one submodule with a zero projection in a sibling; matching is now restricted to the gate's own module path.

### Removed
- **Four classes of permanently dead modules (~112M params, default off)**: legacy OutputHead triplet (detail head / head mod / auxiliary head, 84.8M), `ref_proj` (9.4M, superseded by reference-align encoder), `sds_unify` s/r projections (11.8M, superseded by dual-stream readout), and `vlm_injector.cross_injectors` (6.3M, superseded by in-layer cross-KV). `--restore-dead-modules` restores construction for old-checkpoint parity.
- `repa_proj` (1.18M) removed by default in the same line; `--legacy-repa-proj` restores it.

### Verified
- Four-way build check: default path and `--restore-dead-modules` both construct, forward/backprop, and resume with optimizer momentum preserved; parameter counts 3.608B vs 3.721B.
- Steady-state training step time ~13.4s on the target ROCm device with fast attention backend (`bsa` + `sdpa_flash`); the ~23s figure seen in one-step probes is cold-start only.

## [3.2] - 2026-12-08

Semantic-conditioning chain repair and training-stability engineering on top of the v3.0 architecture. **No weights published; visual quality still below target.** See `docs/V3_2_RELEASE_NOTES.md` for the full account.

### Fixed
- **Semantic-token injector zero-init deadlock**: `gate` and `out_proj/pool_proj` were both zero-initialized, so `gate.grad ∝ dz = 0` and `out_proj.grad ∝ tanh(gate) = 0` locked each other; all five key tensors were still exactly 0 after 2202 steps. Now wakes up with small random projections and gate=0.1; runtime sentinel verifies gate≈0.096 / out_proj≈0.099 in checkpoints.
- **UMT5-XXL Enhanced semantic token mask**: padding positions previously entered softmax/mean; token mask is now backfilled from the tokenizer attention mask (64 tokens, ~30 valid on average); refiner respects `key_padding_mask` and mask-aware pooling.
- **X3D hot-path reuse was a no-op**: logged `hits>0` but `reused=0` in all 16 evaluation samples. Root cause: fixed 8 sigma buckets misaligned with TeaCache stride=2 phase; error budget also invalidated bucket-edge samples. Sigma buckets now adapt to step count (`clamp(steps//2,4,8)`); strict A/B on 10-step sampling: denoise wall time 13.20s → 11.98s (**1.22s saved, 9.3%**).
- **Hardcoded machine paths removed**: 11 absolute paths in 7 source files replaced with `PYRAGATE_*` environment variables; `py_compile` passes.

### Changed
- EMA off by default: Adafactor + LR decay + raw weights; no 6.2GB CPU EMA shadow; checkpoint 14.4GB → 7.4GB.
- iSARA semantic alignment weight (CLI flag `--repa-weight`, not community REPA) 0.05 → 0.18 (12-07) → **0.20 (12-08)**.
- VAE tiled decode spatial tile 16→32, overlap 4→8: 4519ms → 2712ms (1.67×, PSNR 50.3dB); non-tiled decode verified OOM.
- `--opt-foreach` stays off with explicit logging (21GB OOM / slower chunks); Adafactor `.item()` removal rejected (1.92× slower).

### Added
- USM (Unified Semantic Map) sidecar: Entity/Event/Relation/State, four-state separation, generated-not-authoritative hard check; AST/Grammar/World/Causal consume one shared parse.
- Zero-init deadlock guard: CLI interception + pre-training audit + runtime sentinel.
- `docs/V3_2_RELEASE_NOTES.md` authoritative v3.2 notes.

### Still open (honest)
- Four-band evaluation at step2234 FAILED: two distinct prompts produced near-identical, semantically empty frames; auto-chain halted by rule. Quality target not met.
- `torch.compile` and CUDA/HIP Graph Replay remain unusable on this Windows+ROCm host (Dynamo graph breaks / host sync points during capture); eager is default.
- No weight files in this repository.

## [3.1] - 2026-12-03

Diagnostic/training stage on top of the v3.0 architecture snapshot. **Visual quality has not met the target; the training route is paused.** Documentation-only release: architecture and parameter count are unchanged from v3.0.

### Training & diagnosis (measured)
- Mosaic root cause: VAE decode path verified healthy (real latents decode cleanly); step1600 blocky output traced to **unconverged model latents**, not VAE and not σ-schedule mismatch. Three-schedule A/B (teacher shift8 / shift3 / uniform, same seed, 20 steps) gave flicker 0.126 / 0.147 / 0.158 — all visually blocky.
- Five v3.1 modules (plan_cond / world / n3d / asp / sidecar / dual_prior) have **zero weights in the step1600 checkpoint** — capability reserve, never enabled in that run.
- Staged training: step1601→2100 completed; second stage hit NaN twice (step2500, step2350). First non-finite at step2136, σ≈0.1484, with the whole forward output NaN. gnorm threshold 15→30 did not help; 125-step runs point to overheated learning rate (lr-scale 20→10 stable). Latest clean ckpt: step2250.
- Same-seed 20-step sampling comparison: step2250 shows heavier high-frequency noise and looser structure than step2100 — no visible gain, slight regression; training paused accordingly.

### Engineering
- `train_staged.py` / `train_backbone.py`: full module CLI entry points (`--plan-cond / --nasr / --spb / --sds-hwm-direct / --sr-shared-proj / --sr-cond-mode`), S/R condition off flags, `--adamw8bit-gate`.
- `tools/sample_video.py`: checkpoint config restored from `train_config` (56 new weights previously unexpected); `--asp-plan` path fixes; checkpoint loaded directly to the discrete GPU; `HIP_VISIBLE_DEVICES` set before `import torch`.
- `model/gpu_env_fix.py`: hidden-iGPU handling; flash/efficient disabled, math fallback on this ROCm build.
- 62 statistic accumulations moved from per-micro `float(tensor)` host sync to GPU tensors with log-step read-back; profiler showed host sync (`aten::_local_scalar_dense`, 46%) as the real bottleneck (0.939 s/it pure fwd/bwd vs 2.74 s/step training).
- bf16 small-scale fix: `pre_proj_scale` fp32 promotion reverted (breaks forward dtype); SR master with `--sr-modules` regex is the correct path, parameter stays bf16.
- Optimizer state: `opt_gate` 109.285M params, fp32 ≈874 MB → 8-bit ≈219 MB (≈655 MB saved); requires `--reset-optim`.

### Documentation
- README / README_EN / MODEL_CARD updated with a v3.1 measured-status section and corrected honest boundaries; GPU-forward claims no longer imply v3.0 convergence.

## [3.0] - 2026-12-02

### Backbone (sakiko.py, renamed from uvit3d.py)
- **SDS single-dual-single topology**: shared stem 8 layers (dim 3072) → asymmetric dual-chain core 12 layers → shared tail 8 layers. 3.653B parameters (meta-device verified 3,652,972,704).
- **Asymmetric dual chain**: S (Structure, dim 1536, JointAttention) + R (Rendering, dim 2304, SpatialAttention); low-rank cross-strand communication rank=256, coupled every 2 layers (6 bidirectional groups over 12 layers).
- **HG-ConvGLU-S FFN** as default for SDS/HELIOS paths (spatial depthwise conv + GLU gate; R-chain additionally carries a temporal operator with zero-init `gate_temporal` for strict identity at start).
- `uvit3d.py` reduced to a 24-line compatibility shim that binds `sys.modules[__name__]` to the `sakiko` module object (same instance, shared global state).
- HELIOS full dual-helix path retained as an alternative branch (`helios_full=True`), with cross-strand interface and unified x0 head.

### Architecture extensions (full_gated_head.py / text_cross_attn.py / syntax_compiler.py / freq_router.py)
- Full-gated token head: frequency-band residual heads (low/mid/high, band-limited in latent space), embedded dual-act gate, 2D relative position embedding, anti-aliasing, pyramid shortcut, per-frame high-pass path with sigma attenuation.
- `text_cross`: low-rank UMT5 token cross-attention attached to selected bottleneck/encoder/decoder blocks, sigma-gated via a single shared `sigma_gate` entry; text K/V optional freeze; initialization from official cross-attention weights supported.
- `AdaLNZeroText`: low-rank text-pooled AdaLN parallel residual, zero-initialized.
- `SigmaSlidingAdapter`: shared low-rank residual active at high sigma.
- `TierContextTokens`: 4-tier register tokens (scene/actor/part/pixel) injected via AdaLN without altering the token-count grid.
- `SyntaxCompiler`: PAU-style scheduling compiler (skip / ffn-mod / cross-budget / tier-mod); auxiliary loss keeps a differentiable path while control signals are detached before backbone injection.
- `FreqRouter`: FFT-descriptor per-head frequency-band routing bias; feeds only self-attention tokens (cross-attention segments padded with zero bias); identity fallback on degenerate grids.
- Structural low-rank (`band_lr`) for attention Q/K/V/O and FFN, per-section ranks; grouped block-diagonal attention option.
- Spectral reinitialization and spectral-norm power-iteration freeze helpers, with strict preservation of zero-init identity parameters.

### Training (train_staged.py)
- Staged self-supervised / distillation loop with teacher target swap and low-sigma backfill.
- Multiple auxiliary losses (frame / token-boundary / velocity-magnitude / spectrum / boundary / patch-boundary / REPA / syntax) with immediate snapshot of main-forward aux tensors to avoid overwrite by no-grad secondary forwards; one-shot missing-aux warning when a weighted aux is not produced.
- Optimizer groups: main Adafactor plus independent AdamW groups for gates / head final / band cond / band heads / freq router / dual-sem head / new modules, keeping zero-init small tables trainable.
- Resume guards: shape mismatch rejection, architecture-change allowlist, safe-lost classification for mirrored legacy keys, optimizer param-name migration warnings.
- Selective fp32 master (stochastic-rounding write-back) option for bf16 stability.

### Data (data_gate.py / preencode_latent.py / preencode_teacher.py)
- Quality/scene/sigma grouping gate with configurable thresholds; sigma transform from cached fields.
- Offline latent pre-encoding and CFG-A teacher target pre-encoding (in-process teacher inference, no service dependency).

### Unified world state / plan conditioning (new)
- `n3d_view.py`: parameter-free, immutable geometry view derived read-only from HWM `WorldStateEncoding` (54-dim); missing geometry explicitly marked unknown.
- `plan_cond_proj.py`: plan nodes/edges → zero-init S/R dual outlets injected into the SDS backbone (`plan_cond_enabled`).
- `semantic_world_plan.py`: semantic world plan compilation (nodes/edges/constraints).
- `dual_prior_tasks.py`: dual-prior task dispatch with per-task loss/σ statistics (`--dual-prior`).
- `partial_sidecar.py`: pointer sidecar for text/latent path mapping, avoiding full duplication (`--partial-sidecar`).
- `asp_compiler.py`: real prompt → `ASPPlan` compilation and injection (`--asp-plan`).
- `arch_boundaries.py`: boundary contract validator (production-consumer count `n_unwired`, switch defaults, null contract, sidecar contract).

### Fixes
- `PartialSidecar(path)` previously constructed an empty object without loading; now uses `.load()` (smoke test reproduced `KeyError`).
- NASR step counter was never written, leaving warmup permanently at 0; training side now writes `_train_step` with an `internal_counter` fallback.
- `NASR_GROUPS` lacked a plan entry, keeping projection gates at 0.

### Verification
- All active Python modules compile cleanly; CPU self tests for syntax zero-init identity, detach/aux gradient path, and head gradient unlock.
- No machine-specific absolute paths, no internal notes, no absolute checkpoints or logs included; runtime paths come from CLI arguments or environment variables.

- 11 test files / 92 CPU tests passing; `arch_boundaries.py` reports `n_unwired=0`, no WARN/BREAK, `ARCH_BOUNDARY_OK`; sidecar smoke 16/16 read-back.
- **Not covered**: GPU forward, real-checkpoint forward, or sampling-quality evaluation. Structural/numerical verification does not substitute for these.

### Path handling
- All local absolute paths (VAE / teacher / text encoder / ComfyUI root / venv python) replaced with `PYRAGATE_*` environment variables and relative defaults.

### License & citation
- `LICENSE` restored to the canonical BUSL-1.1 parameter block (adds the `Parameters` header; `Licensed Work` re-scoped from the v2.0 "3D U-ViT" wording to the v3.0 SDS 3.653B backbone).
- SPDX identifier corrected from the non-existent `BSL-1.1` to `BUSL-1.1`. Note that `BSL-1.0` is the unrelated Boost Software License, so the old shorthand was actively misleading.
- `CITATION.cff` rewritten for v3.0: SDS title and abstract, `version: "3.0"`, `date-released: "2026-12-02"`, `license: BUSL-1.1`, keywords, release URL. Validated against the official CFF 1.2.0 schema with 0 errors.
- `README.md` and `docs/README_EN.md` gained an explicit Citation section with a BibTeX block; GPU-forward claims re-attributed to the v2.0 4.0B model instead of reading as v3.0 results.

## [2.0] - 2026-11-22

### Backbone (uvit3d.py)
- Symmetric U-shaped 3D U-ViT, 4.0B parameters (meta-device verified 3,999,944,893): encoder 12 / bottleneck 6 / decoder 12, dim 3072, 24 heads.
- Teacher-style AdaLN: shared two-layer embedder + per-block (1,6,dim) zero-init tables (replaces per-block Linear(dim, 6*dim); saves ~1.45B parameters).
- 2+1D spatial/temporal attention (alternating) with full-3D joint bottleneck; optional GSA gated-mixing strategy; real-form fp32 3D RoPE (t/h/w split, model-level shared table, batched).
- Dual-Act SwiGLU FFN (piecewise SiLU / compressed-slope, learnable threshold; w1/w2 fused; q/k/v fused GEMM).
- Output head: velocity main head + temporal aux head + DDT-style high-frequency detail head (zero-gated).
- Global conditional-space MoE (V2-27 form): 3 experts (~330M each, 0.991B total), Top1 hard routing with straight-through gradients, alpha-gated additive injection into blocks 7-12, strict alpha=0 identity fallback.
- Attention backend: flash_attn (Triton backend) > SDPA FLASH > SDPA > math, honest degradation chain.

### Training
- Adafactor + bf16 + gradient checkpointing, OOM exit-code contract with daemon degrade ladder, periodic clean restart to clear fragmentation.
- Serialized checkpoint saving, CFG-A teacher-target mode, teacher warm-start with shape-exact tensor copy.

### License
- BSL 1.1 (Change License: GPL-3.0, Change Date 2030-01-01).
