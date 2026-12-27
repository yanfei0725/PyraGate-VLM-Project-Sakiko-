# Weights — PyraGate-Sakiko V1.0 Preview mini (BF16)

All released tensors are **BF16**.

| File | Description | Approx size |
|---|---|---:|
| `Wan5B_fastwan_m85.safetensors` | BF16 backbone (non-FFN/non-self-attn body + retained L22–24 self-attn + VAE) | 9.4 GB |
| `asp_x2/asp_x2_L{xx}_fa1_dag_all.pt` | 27 ASP-X² attention modules (converted to BF16) | 1.15 GB |
| `ffn_bdlr/L{xx}.pt` | 30 BDLR-compressed SXPL FFN modules (BF16) | 4.9 GB |
| `dtcwt6_guide.pt` | DTCWT6Guide for L13/14/15 | 16 MB |
| `rational.pt` | Chebyshev-rational parameters | 8 KB |
| `livelight_analytic.pt` | LiveLight ~1M lighting adapter | 3.9 MB |

ASP-X² checkpoints are stored in FP32 in the training workspace and converted to BF16
for release (identical to runtime, which casts to BF16 on load).

## Assembly

`unified_engine.build_engine()` loads the backbone plus the 27 ASP-X² modules,
30 BDLR FFN modules, DTCWT6Guide, rational parameters, and LiveLight adapter,
then applies the inference acceleration patches and default叠加.
