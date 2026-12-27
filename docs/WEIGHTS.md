# Weights — PyraGate-Sakiko V1.0 Preview mini (BF16)

All released tensors are **BF16**. Model identity: `PyraGate-Sakiko-V1.0-Preview-mini`,
`4,558,147,469` params, `LicenseRef-MITNC-1.1`. See `weights_manifest.json` for exact
byte sizes and SHA-256 checksums.

| File | Description | Approx size |
|---|---|---:|
| `PyraGate-Sakiko-V1.0-Preview-mini.safetensors` | pruned BF16 DiT skeleton: non-FFN/non-self-attn body + retained L22–24 self-attn + `blocks.0.ffn.0.weight` detection probe; 436 live keys | 2.762 GB |
| `asp_x2/asp_x2_L{xx}_fa1_dag_all.pt` | 27 ASP-X² attention modules (converted to BF16) | 1.15 GB |
| `ffn_bdlr/L{xx}.pt` | 30 BDLR-compressed SXPL FFN modules (BF16, width=12800) | 4.9 GB |
| `dtcwt6_guide.pt` | DTCWT6Guide for L13/14/15 | 5.1 MB |
| `rational.pt` | Chebyshev-rational parameters | 6 KB |
| `livelight_analytic.pt` | LiveLight ~1M lighting adapter | 3.8 MB |

**Pruning**: teacher FFN (30 layers) and 27 replaced self-attn layers (7.325 GB of
dead weights) are removed from the backbone; keeping only the single probe
`blocks.0.ffn.0.weight` preserves ComfyUI's Wan2.2 skeleton detection. A 3-step
sampling comparison of full vs. pruned backbone is bitwise identical
(`MAX_DIFF 0.0 / MEAN_DIFF 0.0`).

**`ffn_dim=14336`**: this is the shape of the retained detection probe
(`blocks.0.ffn.0.weight [14336, 3072]`), used by ComfyUI to identify the Wan2.2
skeleton. It is **not** the width of our FFN. The self-developed BDLR-SXPL FFN
core width is **12800** (`m = width = 12800`).

ASP-X² checkpoints are stored in FP32 in the training workspace and converted to BF16
for release (identical to runtime, which casts to BF16 on load).

## Assembly & identity verification

```bash
python code/assemble_pyragate.py --weights weights
```

`assemble_pyragate.verify()` reads only the safetensors header and hard-asserts the
skeleton (`num_layers=30`, `dim=3072`, `num_heads=24`, `in_dim=48`,
`skeleton_probe_ffn_dim=14336`) plus the PyraGate metadata (`model_id`,
`pyragate_ffn_width=12800`, `total_params=4558147469`, `license`), then checks that
all self-developed modules are present. `assemble_pyragate.assemble()` loads the
pruned backbone plus the 27 ASP-X² modules, 30 BDLR FFN modules, DTCWT6Guide,
rational parameters, and LiveLight adapter, applies the inference acceleration
patches and default叠加, and stamps the authoritative model identity onto the
ComfyUI `ModelPatcher` (`stamp_comfy_model`) so it is never mistaken for a stock
Wan2.2 / M85 checkpoint.
