# V1.0.5 — Bitwise-Equivalent Safety Cleanups

V1.0.5 is built on the frozen V1.0.4 baseline with **two deterministic, bitwise-equivalent
cleanups only**. No quality change, zero new parameters, no training, no backbone structure change.

## 1. Deterministic dead-weight stripping (assembly-time, in-memory only)

The public inference path calls `SXPLCore(x, grid=...)` without `cond`, so
`FunctionalRipple.cond_down` (49,152) + `cond_up` (1,024) are never evaluated
(`fr_forward_rational` `if cond is not None` is always False). `sxpl_teacher_init.install()`
replaces `StateUpdate.forward` with `su_forward` using `self.scale`, so `log_alpha` (1) is unused.
Per layer 50,177 params × 30 = **1,505,310 params ≈ 2.87 MiB BF16** removed at assembly time.
On-disk weights untouched. Rollback: `PYRAGATE_STRIP_DEAD=0`.

Active parameter accounting: 4,219,023,246 (on-disk / verify metadata) →
4,217,517,936 (active in-memory) − 1,505,310.

## 2. 84 MiB → 28 KiB skeleton detection probe

`comfy/model_detection.py:743` reads only `blocks.0.ffn.0.weight.shape[0]` (=14336) to detect
the WAN22_T2V skeleton; the tensor is pure random noise (std=0.0173) and never enters forward.
Stored as `[14336, 1]` BF16 = 28,672 B (was `[14336, 3072]` = 88,080,384 B = 84 MiB).
`assemble_flash.py::assemble()` zero-pads to `[14336, 3072]` in memory before model loading;
the 30 FFN layers are then fully replaced by BDLR-SXPL, so probe values never affect generation.
Backbone safetensors: 496,345,088 → 408,293,136 B (**−88,051,712 B ≈ 84 MiB**).

## 3. Verification

| Check | Result |
|---|---|
| STRIP_DEAD=0 vs 1, 12-step euler seed 1234 | bitwise_equal=true, maxdiff=0.0, rel=0.0 |
| 28 KiB probe vs 84 MiB probe | bitwise_equal=true, maxdiff=0.0, rel=0.0 |
| Final V1.0.5 latent vs V1.0.4 baseline | bitwise_equal=true, maxdiff=0.0, rel=0.0 |
| Multi-seed lat_std (1234/5678/9012) | identical to baseline |
| On-disk weights | 91/92 byte-identical; only backbone probe shrunk |
| Params (active / on-disk) | 4,217,517,936 / 4,219,023,246 |
| Real VAE decode | clear blue-car night scene, unchanged |

## 4. Rejected (not included)

- **CrossX1 rank 922→832 / cross-layer shared projection subspace**: audited with real
  activation Gram + 30-layer chain real-image verification. Cross-layer subspaces do not
  overlap (principal-angle cos²≈0.32–0.38 ≈ random baseline 922/3072=0.300), so shared
  basis is abandoned. Rank 922→832 saves 49,766,400 params (~94.9 MiB) but 3-seed
  real-image regression appears (seed 9012 clear car front → blurred blue blob); conservative
  922→900 still shows rel 0.24–0.36. Rejected per the "no unverified 30-layer-chain
  compression" rule. See `docs/CROSSX1_COMPRESS_VERDICT.md`.

## 5. Included V1.1 opt-in scaffolding (default bitwise-equivalent, zero new params)

The code tree also carries the previously landed V1.1 opt-in hooks (P0 DTCWT6 dynamic grid,
P1 multi_ref structures, P2 PoCo identity rotation, P3 Vera layer-wise coeff). All are
default-off / bitwise-pass-through on the standard path, add zero parameters, and do not
change V1.0.4-equivalent generation.
