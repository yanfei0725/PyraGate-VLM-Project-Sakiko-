# Changelog

All notable changes to PyraGate-VLM are documented here.

## [3.7.1] - 2026-12-13

WPT odd-size reconstruction fix, plus the first publication of the AMFR basis package and the residual teacher distillation stack. No weights.

### Fixed
- **WPT could not reconstruct any odd token size — a real bug, not a config issue.** `node_wpt.synthesize_leaves` called `ilwt2(*planes)` without `orig_h/orig_w`; it was the only one of seven `ilwt2` call sites missing them (`amfr.py`, `synthesis.py`, `dtcwt.py`, `wpt.py` all passed them). `lwt2` replicate-pads an odd dimension up to even before halving, so 30 → 15 → pad 16 → 8; on the way back `ilwt2` restores 16 while the parent `ll` from the previous level is 15, raising `The size of tensor a (16) must match the size of tensor b (15)`. It hid because the B2 pool is 28×48 (all even, both levels 14/7 and 24/12), so the branch was unreachable; the B3 pool is 30×44 → token 15×22 with an odd height and hits it on the first decomposition. New `_dim_at(orig, lv)` (ceil iteration matching `lwt2`'s pad-then-halve convention); every synthesis level now passes the parent's true size.
  - Verified by `nextgen/tests/test_wpt_odd_20261213.py`: round-trip on 14×24 / 28×48 / 8×8 / **15×22** / **30×44** / 7×9 / 13×17 all ~1e-7, synthesized shape returns exactly to the input H×W, `levels=1` and a partial-leaf subset (`['L','V','LL']`) also pass, even sizes show no regression.
  - **Honest boundary**: on odd sizes the padded row is dropped at crop time. Haar is orthogonal so the error spreads across the four subbands, making this *approximately* invertible (~1e-7, fp32 rounding level), **not bit-exact**. That is the intrinsic cost of pad-and-crop and is stated in the test header.

### Added
- `nextgen/p6/amfr/` (12 files), first publication: Haar LWT (odd-size safe, arbitrary dtype, non-contiguous), DCT, DT-CWT, lifting, node-batched WPT with a single host sync per call, DP basis selection, synthesis, VAE-facing helper. `p5/model.py` calls into this package; it had never been published.
- `nextgen/training/{teacher,teacher_full,teacher_targets,mctlp}.py`: residual-branch teacher distillation. Curriculum windows are **relative to the resume step** (`start_step` + `window`), not absolute global steps — resuming at step 5000 previously made the teacher leave on the first batch. Targets are aligned by file stem, λ anneals as `λ_max·0.5·(1+cos(πu))`, and the teacher is never resident in GPU memory (loaded per call, freed immediately): measured overhead **+0.01 GB** and no step-time change.
- `nextgen/train_production.py`: `--data-dir` / `--text-dir` / `--repa-cache` so a second latent pool can be trained without editing source; `--teacher-targets`, `--teacher-window` (default 1000), `--teacher-lam`, `--teacher-video-w`, `--teacher-sem-w`.

### Measured
- B2 2600→5000, b=4, accum=1, `ckpt_every=1`, iSARA full: **2.068 s/step**, peak **14.43 GB**, 85.4 min.
- B3 5000→ (15×22 tokens, only possible after the fix): **2.23 s/step**, peak **14.42 GB**.

中文要点：WPT 合成漏传 `orig_h/orig_w`（7 个调用点里唯一漏的），奇数尺寸必然崩，B2 全偶数所以藏了很久；新增 `_dim_at` 逐层裁回真实尺寸，7 种尺寸实测 ~1e-7；奇数尺寸是**近似可逆**不是逐位可逆，已在测试头注释写明。同批首次公开 AMFR 基包（12 文件）与教师蒸馏栈（4 文件，窗口改为相对续训步）；训练入口加 `--data-dir/--text-dir/--repa-cache`。B2 阶段 2.068 s/step、14.43 GB；B3 修复后 2.23 s/step、14.42 GB。

## [3.7] - 2026-12-13

Fusion pass, six-phase production profile, and one **correction of a wrong conclusion** published the day before. No weights. **Visual quality still below target.**

### Added
- `nextgen/tests/test_fusion_20261213.py` — asserts the fusion pass is **bit-exactly** equal to the legacy path (`fused == legacy`, all diffs 0). The ~1e-7 gap to a serial reference is Hillis-Steele float reassociation and exists in legacy too; using it as the criterion was the earlier mistake.
- Six-phase production profile (3.49B, mb=2, accum=1, `ckpt_every=1`, `perf_counter` + `synchronize`, no `torch.profiler`): forward 496 ms, backward **1628 ms (70.5%)**, optimizer 193 ms, isara 7 ms, pipeline 8 ms = **2332 ms/step**, peak 14.53 GB.

### Changed
- **Fusion pass, all default-on with explicit rollback flags**: parallel-affine scan now uses `addcmul` and drops the dead last-round `a` update (`PYRAGATE_NG_SCAN_FUSED=0`); the 4-direction stencil went from 8 kernels to 1 pad + 4 views (`PYRAGATE_NG_STENCIL_FUSED=0`); `addcmul` replaces `a*x+b` in block / ops / multirate (`PYRAGATE_NG_FMA=0`). Measured all-fused vs all-legacy **2.279 → 2.260 s (-0.83%)**, cumulative **2.333 → 2.260 s (-3.1%)**. Kept because the direction is consistently positive and the code is strictly simpler — not because it changes the picture.

### Fixed
- **Gradient accumulation never re-sampled for `accum>1`**: every micro-step reused the same batch, so accum=2 trained on half the intended data. Now each sub-step re-samples `_lats/_txts/_files/_x0/_text/_sigma/_xt/_target`. Verified both paths: accum=1 2.391 s, accum=2 8.738 s.
- 3-D positional encoding had no `sin/cos` (linear ramp); fixed in 3.6, effect measured here on the same checkpoint: first-step amp 0.288 → 0.476.
- `nextgen/resource_guard.py` false positives: judged on `percent` (96.3% used while 14.1 GB was actually available). Now judges on `available < 2 GB`, with `trim_host_memory()` (EmptyWorkingSet, `PYRAGATE_NG_TRIM`) after checkpointing: available 1.97 → 8.44 GB.

### Corrected
- **The 8.7x slowdown was NOT launch latency.** The previous entry blamed a launch-latency collapse (76.8 µs/launch x 272k launches ≈ 20.9 s, matching to the decimal). Three-state control plus a sustained 12 s bf16 matmul holding 74–76 TFLOPS **disproved** it: the cause is **host memory exhaustion** — `available` 1.3–6.5 GB gives 20.9–21.3 s/step, and after freeing host memory the same run is 2.343 s. Launch latency is a symptom, not the cause.
- **`ckpt_every=2` is a silent spill, not an OOM**: peak 25.86 GB on a 19.98 GiB card, 18.7 s/step. The earlier "physically infeasible / OOM" wording was wrong — it runs, it just spills.

中文要点：融合 pass 全开 −0.83%、累计 −3.1%（判据为逐位相等）；六阶段 2332 ms/step、峰值 14.53 GB；**纠正** 8.7 倍变慢真因是宿主内存枯竭而非 launch 延迟；`ckpt_every=2` 是静默 spill 不是 OOM；梯度累积未重采样是真 bug。

## [3.6] - 2026-12-12

Gradient-algebra audit, 3-D positional-encoding fix, CUDA backend correctness rewrite. No weights.

### Added
- `docs/AUDIT_ROUND_20261212_GRAD_SNOR_SAKIKO.md` — the round's authoritative record, including the self-correction in §7.
- `nextgen/tests/gradient_algebra_graph.py` — per-node FLOPs / bytes / layout / kernel, plus the five BEMA-X problem classes A–E (262 nodes).
- `nextgen/tests/attrib_cat_sanitize.py` — Python-level call-site attribution for `torch.cat` / `nan_to_num` / `zeros_like` (uses `sys._getframe`, not `traceback.extract_stack`, which was two orders of magnitude slower).

### Falsified
- **`torch.cat` is not a bottleneck**: 580 calls, 75.4 M elements, ~0.15 GB copied per step. The profiler's 636 ms for it is an artefact — view-only ops (detach/t/transpose/as_strided) each report a ~31 µs per-event floor on this ROCm build, inflating the whole `device_us` table ~4x. Absolute attribution must not use it.
- **Real finding instead**: `sanitize()` runs 1,685 times per step over 5.52 G elements, and its backward is `eq+abs+2*mul` (4x the traffic). `PYRAGATE_NG_SANITIZE=minimal` measured **-11.9%** (b4, 20 steps, same checkpoint) but makes `sanitize()` the identity, leaving only the `_check_nan` exits as a safety net — kept `full` as default on purpose.

### Fixed
- **3-D positional encoding had no `sin/cos`**: `_build_3d_sincos` computed `e = pos * div`, a monotone linear ramp whose high-frequency terms are ~0, so the model could not distinguish spatiotemporal positions. Now standard sin/cos, rollback `PYRAGATE_NG_POS_ENC=legacy`. Same checkpoint, step 2000: amp 0.288 → 0.476; loss 0.7465 → 0.8866, i.e. direction fixed, scale not yet recalibrated.
- **SNOR CUDA backend rewritten** (companion repo, source-level only): six independent correctness bugs — grid launched `workers` CTAs per block so every block was written 256/512x per step; element offset used the global block id so every parameter after the first was out of bounds; state pointers came from `self.state[p].get(...)` which is `None` on step 1; recalibration overwrote itself via an all-zero partial buffer; `float*` was assumed for bf16 params; weight decay was absent from the signature entirely. This machine has no `nvcc`, so this is a source-level fix cross-checked against `SHARED_NUMERICAL_CONTRACT.md`, **not a compiled-and-tested binary**.

## [3.5] - 2026-12-12

NextGen full-width dual-strand backbone + execution-paradigm optimization. No weights.

### Added
- `nextgen/` — full-width dual-strand backbone: depth 36, hidden 2304, 18 heads, 48 latent channels, **3,490,451,583 params (3.4905B)**, within the 3.5B budget.
- `docs/EXECUTION_PARADIGM_20261212.md` + three measured SVG charts under `assets/`.

### Fixed
- **`operator_basis` batch-alignment bug**: `einsum("...kd,bk->...d")` produced no batch dim, so PyTorch contracted `α` across samples — every sample shared one global operator mix and per-sample state conditioning **never took effect in ~2000 trained steps**. Fixed to a per-batch contraction (`w_eff=einsum("bk,krd->brd")`), verified `diff=0` against an explicit per-sample reference, rollback `PYRAGATE_NG_OPBASIS_LEGACY=1`.

### Changed
- End-to-end single-variable A/B, same checkpoint, real b2 data (`b=4 / accum=1`): `5.628` (legacy opbasis) → `3.197` (per-batch opbasis, **-43.2%**) → `2.721` (SCOB joint three-way `cat` → sliced projections, -14.9%) → `2.731` (STR merge four-way `cat` → sliced adds, equivalent but **zero speed gain**, kept only for the 2 GB saving) → `2.705` (redundant inter-layer `sanitize` removed, -1%). Final measured **2.705 s/step, peak 14.61 GB**.

## [3.4] - 2026-12-11

Code and documentation sync from the production tree. **No weights published; visual quality still below target.** Parameter count is now **2,615,125,364 (2.615B)** measured from a real checkpoint (the v3.0 snapshot was 3.653B).

### Added / wired
- **SXPL low-rank FFN replacement** in all 16 encoder/decoder blocks: 75.553M → 6.425M params per FFN slot, with four additive backfills: SwiGLU low-rank (+18.87M/block), ParallelMultiCore (every 4 blocks), R2 joint J15/18/19/23 (every 4 blocks), and PL-X four components (every 8 blocks, default-on).
- **PL-X zero-init gate**: `out_gate=zeros(1)`, forward `delta=tanh(out_gate)·damping·z`. Measured step-0 `|PLX(x)|max = 0.0`; `PYRAGATE_PLX_ZEROSTART=0` restores the old non-identity behavior. The original non-gated PL-X perturbed the backbone by `||PLX(x)-x||/||x|| = 1.0` and would have broken the step-50 checkpoint.
- **HELIOS-X packages**: core residual bypasses C1/C2/C4 (C2 rank 512 with G/M conditioning), GCF2, PAE (B timeline + C video_cond), functional projection, UEIR, world state. PAE and projection are **wired but frozen** (zero delta, identity; HX7 calibration produced plan/pins only, no stage switch or A/B).
- **ComfyUI compatibility stub** for missing `comfy_aimdo` / `comfy_kitchen` compiled extensions; rollback `PYRAGATE_COMFY_STUB=0`.
- **Frontier objectives**: NSPH-V (σ-bucket target-only EMA scale + Pseudo-Huber + bounded SNR weight) and focal log-frequency loss, plus three measured comparison figures under `assets/`.
- `reference/`-style production snapshots are documented in the SXPL companion repo; this repo now carries the active production sources under `model/` including `helios_x/`, `isara/`, `sdsx/`, `plx.py`, `multi_core.py`.

### Changed
- **Frequency claim corrected**: the generation backbone uses **DCT / WPT / LWT, no FFT**. J19 was switched from `torch.fft.rfft` to 1-D DCT-II (`PYRAGATE_J19_SIGNAL=fft` rolls back). The only FFT is a per-frame 2-D FFT inside the optional **training** loss `f_loss`. DCT was not measured faster or more memory-efficient; the benefit is semantic consistency and no complex backward.
- README / MODEL_CARD / English overview / CITATION updated for the v3.4 FFN slot, frequency scope and frontier objectives; citation version 3.4, parameter count 2.615B.
- Machine-specific VAE / teacher / text-encoder / ComfyUI / trace-log paths replaced with `PYRAGATE_*` environment variables; desensitization scan reports zero hits.

### Measured / honest boundary
- Strict 20-step single-variable A/B for NSPH-V + f-loss: gnorm 8.556 vs 10.196 (**-16.1%**); cos 0.7112 vs 0.7131, step time 11.06 vs 11.15 s, peak memory 16.5 GB unchanged. Loss values are **not comparable across groups**; no quality claim.
- PL-X adds ~21% step time on the parent stack (optimizer/group scanning, not the 1.64 ms/block operator); no end-to-end 20-step A/B yet.
- Three activation-memory rewrites (J19 gate/detail FUSE, J19 local checkpoint, SDF coupling `addcmul_`) gave zero peak-memory benefit in measured probes.
- Latest HELIOS-X ckpt is step54: video can be produced but is still colorful mosaic. Link correctness ≠ learned capability. Default b=2/a=1 still OOMs; step50 used micro-batch=1 / accum=2.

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
