# NURA-SDS V1 — Frozen Blueprint Audit & Final Verdict (V1.0.4)

> Environment: native Windows 11 / AMD RX 7900 XT / torch 2.15.0+rocm10.2 (HIP 7.17).
> Frozen baseline: V1.0.3, `total_params = 4,219,023,246`, forward bitwise-equivalent.
> Evidence directory: `_doc_in/nura_audit/` (reports R1–R6, JSONs, regression artifacts).

## 1. Frozen contract compliance (V1.0.3 → NURA-SDS V1)

| Contract item | Spec | Verified |
|---|---|---|
| Backbone params | 4,219,023,246 | exact, diff 0 (N0 92 sections + 4 addon files reconciled) |
| Depth / hidden dim | 30L / 3072 | 30L / 3072 |
| Self-attention | ASP-X² 27L + 3 native [22,23,24] | exact |
| Cross-attention | CrossX1 30L r=922 + shared CrossX1Cond rank64 | exact, 393,217 shared params |
| FFN | BDLR-SXPL 30L, width 12800, ChebRational | exact |
| Frequency guidance | DTCWT6Guide L13–15 | exact, 1,336,533 params |
| Shared state | a_base 8×8 identical across 30L | maxdiff 0 |
| Fusion | AMFR / fused_rational default ON | ON/OFF latent rel=0 |

## 2. Stage verdicts (N0–N6)

| Stage | Verdict | Key number |
|---|---|---|
| N0 Weight inventory & reconciliation | PASS | 4,219,023,246, diff 0 |
| N1 SDS-M0 dual-strand regroup (World 1536 + Appearance 1536) | PASS | param diff 0, reassembly maxdiff 0 |
| N2 Activation-aware pruning + output ridge recovery | **REJECTED** | saved 220,200,960 (3.9988B ≤ 4.0B) but 30L chain rel=0.72096 / −1.24 dB, monotonic to 0.88 |
| N3 ReferencePack + contract audit | PASS | zero new params, 512 budget, A/B identity cosine 0.0066 |
| N4 Unified shared state container | PASS | 1×393,217 shared, 0 new params |
| N5 AMFR fusion ROCm benchmark | PASS | 2.67× speedup, −20.2% VRAM, bitwise-equal |
| N6 Full regression (3 seeds + 4 gates + real decode) | PASS | latent rel=0.0 / 120 dB / chain rel=0, real image verified |

## 3. Why N2 was rejected (the decisive finding)

Three rounds of channel-pruning + output-side ridge recovery all failed the
30-layer no-drift gate:
- v1-GELU chain rel=0.66032 / 5.53 dB; v1-ChebRational (real `rational.pt`)
  chain rel=0.61991 / 6.08 dB; v2 full-coverage calibration `X_v2`
  (3 seeds × 12 steps × 2 CFG = 6912/layer) held-out single-layer mean 0.1917 /
  max 0.3544, Windows native ROCm 30-layer chain rel=**0.72096 / −1.24 dB**.
- Troubleshooting excluded implementation causes: `PYRAGATE_FUSED_RATIONAL=0`,
  30-layer `cond_up.weight` zeroed → chain bitwise-unchanged (0.61991); offline
  fp32 reproduction of the real engine baseline differs only 0.0029.
- Root cause is a **mathematical structural conflict**: ChebRational is
  elementwise nonlinear, so the contribution of a deleted channel cannot be
  linearly replaced by retained channels; output-side ridge regression must fit
  ~34M degrees of freedom from N ≪ K samples and necessarily overfits. The same
  `Wo_new` gives rel=0.0109 on the calibration set but 0.5197 on real first-step
  input. Not fixable by tuning.

Consistent with the earlier "3.5B structural conflict": changing only FFN/SXPL
width cannot deliver real compression without quality loss. Prior R4 low-rank
SVD truncation (r=2048, error 0.27–0.32) also fails.

## 4. Decision (user-approved 2026-12-29)

Relax the ≤4.0B / strictly-fewer-params target; keep V1.0.3 frozen baseline
forward bitwise-equivalent; pursue N3–N6 with quality preserved. No
quality-degrading compression is released.

## 5. Performance accounting (RX 7900 XT / ROCm)

12-step euler/simple, CFG 6.0, seed 1234, latent `[1,48,9,30,44]`, sampling and
decoding in separate processes, `torch.cuda.max_memory_allocated()` peak:

| Comparison | Time | Peak VRAM | Delta |
|---|---:|---:|---|
| V1.0.3 baseline (3 seeds) | 12.12 / 11.50 / 11.49 s | 8.345 GiB | — |
| V1.0.4 / NURA-SDS (3 seeds) | 11.51 / 11.51 / 11.54 s | 8.345 GiB | **0 (bitwise-equivalent)** |
| AMFR fusion OFF | 30.42 s | 10.451 GiB | reference (fusion disabled) |
| AMFR fusion ON (= default since V1.0.3) | **11.38 s** | **8.345 GiB** | **−19.04 s (−62.6%) / −2.107 GiB (−20.2%)** |

Historical (720P 5s 24-step): V1.0.1 283.83 s / 12.21 GB → V1.0.3 215.40 s /
9.527 GB = **−68.43 s (−24.1%) / −2.683 GB (−22.0%)**, quality preserved
(PSNR 29.75 dB / SSIM 0.9344).

**Bottom line:** V1.0.4 introduces no new latency or VRAM saving relative to
V1.0.3 — it is bitwise-equivalent. The 2.67× / −20.2% fusion gain is already
present in V1.0.3 by default (measured against the all-fusion-OFF reference).

## 6. Release status

V1.0.4 publishes documentation only (README + this verdict); `code/` and
`weights/` are byte-identical to V1.0.3 / V1.0-Flash.
