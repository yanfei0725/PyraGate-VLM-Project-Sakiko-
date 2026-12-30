# Weights — PyraGate-Sakiko V1.0 Flash (BF16)

All released tensors are **BF16**. Authoritative identity:
`PyraGate-Sakiko-V1.0-Flash`, `4,219,023,246` backbone params, `LicenseRef-MITNC-1.1`.
See `weights_manifest.json` for exact byte sizes and SHA-256 checksums.

| File | Description | Approx size |
|---|---|---:|
| `PyraGate-Sakiko-V1.0-Flash.safetensors` | pruned BF16 DiT skeleton: non-FFN/non-self-attn body + retained L22–24 self-attn + minimal `blocks.0.ffn.0.weight` detection probe (84 MiB N7 min, expanded in memory at assembly); **teacher cross-attn removed** (136 live keys) | 0.408 GB |
| `cross_x1/L{xx}.pt` | 30 FAGCC `CrossX1` low-rank cross-attention modules (r=922, BF16) | 1.587 GB |
| `cross_x1_cond_shared.pt` | shared `CrossX1Cond` condition-aware projection (rank=64, gate=0.1) | 1.5 MB |
| `livelight_e1b_facco.pt` | LiveLight E1b lighting adapter (98,304 params, FAGCC-calibrated) | 0.2 MB |
| `asp_x2/asp_x2_L{xx}_fa1_dag_all.pt` | 27 ASP-X² self-attention modules (BF16) | 1.15 GB |
| `ffn_bdlr/L{xx}.pt` | 30 BDLR-compressed SXPL FFN modules (BF16, width=12800) | 4.9 GB |
| `dtcwt6_guide.pt` | DTCWT6Guide for L13/14/15 | 5.1 MB |
| `rational.pt` | Chebyshev-rational parameters | 6 KB |
| `modguid_P.pt` | Modulation Guidance `TextModProj` (2,883,584 params, default on, injected into AdaLN via pooled text) | 11.5 MB |
| `ab_physical.pt` | A(STGM)+B(LMR) physical residual layers (59,335,152 params, opt-in `PYRAGATE_AB=1`) | 118.7 MB |

**Difference vs V1.0 Preview mini**: the 1,133,015,040 teacher cross-attention weights
are removed from the backbone and replaced by `cross_x1/` (793,497,600 params) + a
shared `cross_x1_cond_shared.pt`. The old ~1M `livelight_analytic.pt` is replaced by
the FAGCC-calibrated `livelight_e1b_facco.pt`.

## Assembly & identity verification

```bash
python code/assemble_flash.py --weights weights
```

`assemble_flash.verify()` reads only the safetensors header and hard-asserts:
30L / dim 3072 / 24 heads / in_dim 48 / probe 14336, **absence of teacher
cross-attention keys**, and the Flash metadata (`model_id`,
`total_params=4219023246`, `license`). `assemble_flash.assemble()` loads the pruned
backbone, 27 ASP-X², 30 BDLR-SXPL FFN, 30 CrossX1 + shared CrossX1Cond, DTCWT6Guide,
rational params, and LiveLight E1b, applies inference acceleration, verifies the
assembled parameter count equals `TOTAL_PARAMS`, and stamps the authoritative identity
onto the ComfyUI `ModelPatcher`.
