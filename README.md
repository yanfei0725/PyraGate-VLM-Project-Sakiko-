# PyraGate-Sakiko V1.0 Flash (Release v1.1.1-flash)

A **4.2191B** structured-extensible propagation video diffusion model — the Flash
variant of PyraGate-Sakiko that completes the cross-attention replacement (FAGCC)
and adds a FAGCC-calibrated lighting-control adapter (LiveLight E1b).

> **v1.1.1-flash** adds zero-weight-change runtime/operator patches: **SNAO V1.0.5**
> RoPE/text/KV caches, **C++/HIP AdaLN modulation path** (`PYRAGATE_ADALN_HIP=1`,
> −1.06% time / +0MiB with non-zero UAM Δ), **C++/HIP SXPL ChebRational**
> (`PYRAGATE_SXPL_HIP=1`, bitwise-equal, +10% kernel), FusedAdaLN/UAM clean
> accounting and E1 training fixes. Default forward remains bitwise-compatible
> with v1.1.0. See [`docs/RELEASE_NOTES_V1_1_1_FLASH.md`](docs/RELEASE_NOTES_V1_1_1_FLASH.md).

> **v1.1.0** adds opt-in **A/B dual physical layers** (59,335,152 params,
> `weights/ab_physical.pt`), **FusedAdaLN / UAM-AdaLN 2.0** (Triton-fused AdaLN takeover),
> default-on **Modulation Guidance** text-pooling injection (`weights/modguid_P.pt`),
> and V1.1 P1–P3 / dead-weight-strip / probe-min fixes. See
> [`docs/RELEASE_NOTES_V1_1.md`](docs/RELEASE_NOTES_V1_1.md).

> **V1.0 Flash** — research preview, single-stream architecture. Built on the
> V1.0 Preview mini (4.5581B) by replacing all 30 teacher cross-attention layers
> with self-developed low-rank FAGCC modules and installing the lighting adapter.

## Model at a glance

| Item | Value |
|---|---|
| Total parameters | **4,219,023,246 (4.2190B)** |
| Weight precision | **BF16** |
| Backbone | Wan2.2-compatible 30L flow-matching DiT shell (dim 3072, 24 heads) |
| Self-developed FFN width | **12800** (BDLR-SXPL core, `m=width=12800`) — not 14336 |
| Self-attention | **ASP-X²** (27L, r-ratio 0.30/0.45/0.60) + 3 retained backbone layers (L22–24) |
| Cross-attention | **FAGCC**: 30L `CrossX1` (r=922) + shared `CrossX1Cond` (rank=64, gate=0.1) |
| Lighting control | **LiveLight E1b** (98,304 params), 8D analytic-coeff bounded basis, FAGCC-calibrated |
| Frequency guidance | **DTCWT6Guide** on L13/14/15 |
| Default solver | **RPU-Solver-X2 (E4_fast)** + first-frame-anchored I2V + RefGAP online + SageAttention ROCm 8-bit + bf16 RoPE |

## What's new vs V1.0 Preview mini (4.5581B)

1. **Full cross-attention replacement — FAGCC (4,219,023,245 params)**
   The 30 teacher cross-attention layers (1,133,015,040 params) are replaced by
   30 tuned `CrossX1` modules (r=922, 793,497,600 params) plus a shared
   `CrossX1Cond` condition-aware projection (rank=64, gate=0.1). This completes
   the structured propagation design across both self- and cross-attention while
   reducing total parameters to ~4.22B.
2. **FAGCC-calibrated LiveLight E1b lighting adapter (98,304 params)**
   An 8-dimensional analytic-lighting-coefficient basis with bounded token output
   (`s_max·tanh`), calibrated under the exact CFG dual-branch sampling path on the
   FAGCC backbone. At neutral light `(0,0,0.5,1,1,1,1)` the coefficients are
   identically zero, so the adapter is a bitwise pass-through with zero overhead;
   set `light` / `strength` to enable directional brightness, color temperature,
   and lighting-direction control.

## Efficiency: V1.0 Flash vs V1.0 Preview mini

Measured on RX 7900 XT / ROCm, identical settings (12-step euler/simple, CFG 6.0,
seed 1234, latent `[1,48,9,30,44]`, sampling and decoding in separate processes,
`torch.cuda.max_memory_allocated()` peak):

| Metric | Preview mini (4.5581B) | V1.0 Flash (4.2190B) | Delta |
|---|---:|---:|---:|
| Sampling peak VRAM | 13.017 GB | **11.879 GB** | **−1.138 GB (−8.7%)** |
| Sampling time | 22.75 s | **17.43 s** | **−23.4%** |
| Decode peak VRAM | 12.569 GB | 12.569 GB | 0 (independent VAE) |
| Backbone params | 4,558,147,469 | 4,219,023,246 | −339,124,223 (−7.4%) |

The 1.138 GB sampling-VRAM reduction comes from replacing the 1.133B full-rank
teacher cross-attention with 793.50M low-rank `CrossX1` + shared `CrossX1Cond`
(BF16 weights alone save ~0.68 GB). Sampling is also ~23% faster because the
low-rank cross-attention projects `3072→922→3072` instead of full `3072×3072`.

## Model identity & ComfyUI detection

The authoritative identity is **`PyraGate-Sakiko-V1.0-Flash`**
(`total_params = 4,219,023,246`), declared in `code/assemble_flash.py` and stamped
into the backbone checkpoint metadata. ComfyUI's `model_detection` still reports
`WAN22_T2V` with `ffn_dim = 14336` from the retained probe key
`blocks.0.ffn.0.weight` — this is a skeleton detection constant only, **not** our
FFN width (real BDLR-SXPL width = 12800). `assemble_flash.verify()` hard-asserts
the skeleton, the absence of teacher cross-attention keys, and the Flash metadata
before loading.

## Parameter breakdown

| Component | Layers | Parameters |
|---|---:|---:|
| BDLR-compressed SXPL FFN | 30 | 2,607,589,880 |
| Backbone body (non-FFN/non-self-attn, teacher cross removed) | 30 | 90,823,872 |
| ASP-X² self-attention replacement | 27 | 612,080,640 |
| Retained backbone self-attention | 3 (L22–24) | 113,301,504 |
| FAGCC CrossX1 | 30 | 793,497,600 |
| FAGCC shared CrossX1Cond (incl. gate) | shared | 393,217 |
| DTCWT6Guide | 3 (L13–15) | 1,336,533 |
| **Total (backbone)** | | **4,219,023,246** |
| *LiveLight E1b lighting adapter (pass-through module, not counted in backbone)* | *6 (L0–L5)* | *98,304* |

> Note: exact assembled parameter count is verified at load time by
> `assemble_flash.count_params()` against `TOTAL_PARAMS`; `weights_manifest.json`
> lists exact byte sizes and SHA-256 checksums of every released tensor.

## Assembly & usage

```bash
pip install -q huggingface_hub torch safetensors
huggingface-cli download yanfei0725/PyraGate-VLM-Project-Sakiko \
    --repo-type model --revision v1.1.1-flash --local-dir ./pyragate-flash
python code/assemble_flash.py --weights ./pyragate-flash/weights --json
```

```python
from assemble_flash import assemble, DEFAULT_LIGHT
mp, ident = assemble("./pyragate-flash/weights", device="cuda",
                     light=DEFAULT_LIGHT, strength=0.10)
# Neutral light (default) = bitwise pass-through; set a non-neutral light to enable:
# mp, ident = assemble(..., light=(0.0, 0.0, 0.5, 1.5, 1.0, 1.0, 1.0))
```

See `docs/WEIGHTS.md`, `docs/ARCHITECTURE.md`, and `docs/COMPARISON_VS_WAN22.md`
for details. **License**: MITNC-1.1 (MIT + No Capture License, Source-Available,
not OSI Open Source) — see `LICENSE`.
