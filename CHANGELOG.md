# Changelog

All notable changes to PyraGate-VLM are documented here. Dates are 2026.

## [3.0] - 2026-12-02

### Backbone (sakiko.py, renamed from uvit3d.py)
- **SDS single-dual-single topology**: shared stem 8 layers (dim 3072) → asymmetric dual-chain core 12 layers → shared tail 8 layers. 3.653B parameters (meta-device verified 3,652,972,704).
- **Asymmetric dual chain**: S (Structure, dim 1536, JointAttention) + R (Rendering, dim 2304, SpatialAttention); low-rank cross-strand communication rank=256, coupled every 2 layers (6 bidirectional groups over 12 layers).
- **HG-ConvGLU-S FFN** as default for SDS/HELIOS paths (spatial depthwise conv + GLU gate; R-chain additionally carries a temporal operator with zero-init `gate_temporal` for strict identity at start).
- `uvit3d.py` reduced to a 24-line compatibility shim that binds `sys.modules[__name__]` to the `sakiko` module object (same instance, shared global state).
- HELIOS full dual-helix path retained as an alternative branch (`helios_full=True`), with cross-strand interface and unified x0 head.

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
- 11 test files / 92 CPU tests passing; `arch_boundaries.py` reports `n_unwired=0`, no WARN/BREAK, `ARCH_BOUNDARY_OK`; sidecar smoke 16/16 read-back.
- **Not covered**: GPU forward, real-checkpoint forward, or sampling-quality evaluation. Structural/numerical verification does not substitute for these.

### Path handling
- All local absolute paths (VAE / teacher / text encoder / ComfyUI root / venv python) replaced with `PYRAGATE_*` environment variables and relative defaults.

## [2.0] - 2026-11-22

### Backbone (uvit3d.py)
- Symmetric U-shaped 3D U-ViT, 4.0B parameters (meta-device verified 3,999,944,893): encoder 12 / bottleneck 6 / decoder 12, dim 3072, 24 heads.
- Teacher-style AdaLN: shared two-layer embedder + per-block (1,6,dim) zero-init tables (replaces per-block Linear(dim, 6*dim); saves ~1.45B parameters).
- 2+1D spatial/temporal attention (alternating) with full-3D joint bottleneck; optional GSA gated-mixing strategy; real-form fp32 3D RoPE (t/h/w split, model-level shared table, batched — complex-buffer `to(bf16)` corruption root-fixed).
- Dual-Act SwiGLU FFN (piecewise SiLU / compressed-slope, learnable threshold; w1/w2 fused into a single GEMM; q/k/v fused GEMM).
- Output head: velocity main head + temporal aux head + DDT-style high-frequency detail head (zero-gated).
- Global conditional-space MoE (V2-27 form): one set of 3 experts (~330M each, 0.991B total), Top1 hard routing with straight-through gradients, alpha-gated additive injection into blocks 7-12, strict alpha=0 identity fallback.
- Lightweight condition encoders: hierarchical style encoder (72M) + reference-frame resample-alignment encoder (68.5M); specialized temporal/spatial blocks (113M each); all zero-gated identity-at-init.
- Attention backend: flash_attn (Triton backend) > SDPA FLASH > SDPA > math, honest degradation chain.

### Training (train_backbone.py / run_training_daemon.py)
- Adafactor + bf16 + gradient checkpointing (block scope), OOM exit-code contract (42) with daemon degrade ladder, periodic clean restart (43) to clear HIP fragmentation.
- Serialized checkpoint saving (RAM-spike safety), CFG-A teacher-target mode (pre-encoded velocity targets).
- Teacher warm-start: shape-exact embed/head-level tensor copy from the teacher checkpoint (10-item map, shape-verified, never partial).

### Data
- Offline VAE latent pre-encoding from local videos (preencode_latent.py).
- Prompt pairing for the OpenVidHD-derived latent set: 1932/1936 (99.8%) matched against the on-disk OpenVidHD metadata (prompts.json).
- CFG-A teacher pre-encoding scaffold (preencode_teacher.py) with dry-run math validation.

### Verification
- Pure-CPU selftest: 139 checks passing (gate=0 bitwise regressions, RoPE real-vs-complex equivalence <= 1 ULP, checkpoint forward/backward equivalence, 4.0B parameter hard assertion, zero-gate identities, MoE alpha=0 fallback).
- GPU-verified on Radeon RX 7900 XT (ROCm 7.2.1): 4.0B bf16 forward (peak 11.91GB at T=16/64x64), Triton kernel parity, Triton-backend FA2 parity.

### License
- BSL 1.1 (Change License: GPL-3.0, Change Date 2030-01-01).
