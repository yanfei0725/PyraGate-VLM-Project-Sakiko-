# Execution Paradigm Optimization — 2026-12-12

Real-hardware report for the Sαkiko / NextGen dual-strand backbone.
All numbers measured on **AMD RX 7900 XT (20 GB, ROCm 7.0 / torch 2.9.0a0)**,
real b2 latent data, `b=4 / accum=1`, SNOR-BLAPO optimizer, iSARA lite,
`checkpoint-every=1`, 20-step median with cold-start and save points dropped.

---

## 1. Headline

| version | step time | Δ vs baseline | peak alloc |
|---|---|---|---|
| baseline (buggy opbasis) | 5.628 s | — | 14.83 GB |
| + opbasis fused | 3.197 s | **−43.2%** | 14.68 GB |
| + SCOB joint split | 2.721 s | −14.9% | 14.61 GB |
| + STR merge split | 2.731 s | ~0 (noise) | 14.60 GB |
| + layer sanitize removed | **2.705 s** | −1% | 14.61 GB |

**Total: 5.628 → 2.705 s (−51.9%).** 43.2% of the entire gain comes from one
change: fixing the operator-basis batch-alignment bug and fusing its two einsums.

![speedup](assets/chart_exec_paradigm_speedup.svg)

---

## 2. The bug that was hiding in plain sight

`nextgen/p5/operator_basis.py` computed the state-conditioned operator basis as:

```python
ops   = torch.einsum("...r,krd->...kd", u, self.op_up)   # [B,F,N,K,d]
alpha = softmax(to_alpha(cat([s_sum, r_sum])))            # [B,K]
y     = torch.einsum("...kd,bk->...d", ops, alpha)        # ← output has no `b`
```

The output subscript `...d` contains **no `b`**, so PyTorch treats α's batch
dimension as a **contraction** dimension and sums it away. Every sample ends up
sharing one global gate. A one-hot probe nails it:

```
α = [[1,0],[0,1]],  ops[b,n,k] = 100b + 10n + k
expected per-batch:  b=0 → [0,10,20]      b=1 → [101,111,121]
legacy actual:       b=0 → [1,21,41]      b=1 → [201,221,241]
```

`legacy[b,n] = ops[b,n,k=0] + ops[b,n,k=1]` — the per-sample state condition
never took effect. The 2000-step production run trained this path with a broken
gate.

![opbasis fix](assets/chart_opbasis_fix.svg)

### The fix (and the fusion)

Because α depends only on the per-batch summary `[B,K]`, it can be contracted
into the operator basis first:

```python
w_eff = torch.einsum("bk,krd->brd", alpha, self.op_up)   # [B,r,d]  ≈ 1.3 MB
y     = torch.einsum("b...r,brd->b...d", u, w_eff)        # one einsum
```

This is **numerically identical to explicit per-batch math** (`max_abs_diff = 0.0`)
and eliminates the `[B,F,N,K,d]` intermediate (~893 MB/layer at full width).
Rollback: `PYRAGATE_NG_OPBASIS_LEGACY=1`.

---

## 3. Two more layout fixes (forward side)

### SCOB joint three-way split

`nextgen/p5/ops.py` built `torch.cat([x_proj(u), s_b, r_b])` → `[B,F,N,3d]`
(~669 MB/layer). Rewritten as three sliced projections summed
(`joint.weight.chunk(3, dim=1)`), strictly equivalent (`diff = 0.0078` bf16),
no new parameters, state_dict compatible. Rollback: `PYRAGATE_NG_SCOB_JOINT_CAT=1`.

### STR merge four-way split

`nextgen/p5/flc/spatiotemporal.py:59` built `torch.cat([h_struct, va, h_motion,
h_inter])` → `[B,F,N,4r]` (~55.7 MB/layer, ≈2 GB total). Rewritten as four sliced
projections (`merge.weight.chunk(4, dim=1)`), equivalent (`diff = 0.0015`).
**Honest note: no end-to-end speed gain** (2.731 vs 2.721, within noise) — it
saves memory but the cat was not a time bottleneck. Kept because it is
equivalent and slightly lowers peak. Rollback: `PYRAGATE_NG_STR_CAT=1`.

### Redundant layer sanitize

`block.forward` and `flc_block.forward` already `sanitize(z)` before returning;
`model.py` sanitized the same tensor again each layer (36×, and again on every
checkpoint recompute). `nan_to_num` is idempotent, so this was pure waste.
Removed by default. Rollback: `PYRAGATE_NG_LAYER_SANITIZE=1`.

---

## 4. Per-step phase breakdown

![phase breakdown](assets/chart_exec_phase_breakdown.svg)

Measured with a pure `perf_counter + synchronize` harness
(`nextgen/tests/profile_step_full.py --no-profiler`) — **not** with
`torch.profiler`, which serialises ~875k kernel records and corrupts wall-time
accounting (it reported `optimizer = 25 s`, a false number).

| phase | before | after | share (after) |
|---|---|---|---|
| forward | 724 ms | 575 ms | 21.3% |
| **backward** | 2245 ms | **1900 ms** | **70.5%** |
| optimizer | 193 ms | 192 ms | 7.1% |
| iSARA lite | 13 ms | 11.5 ms | 0.4% |
| pipeline | 18 ms | 17 ms | 0.6% |
| gradient | 0 (fused in SNOR) | 0 | — |
| **total** | 3193 ms | **2696 ms** | |

**Forward is exhausted.** The remaining lever is backward (70.5%), of which
~575 ms is checkpoint recompute and ~1325 ms is pure gradient.

---

## 5. Kernel census (structural facts, not timing)

From the profiler run (counts are valid; times are not):

| metric | value |
|---|---|
| distinct kernel types | 329 |
| kernel launches | ~292,000 / step |
| `aten::mul` | 54,151 / 3 steps |
| `aten::mm` | 24,055 / 3 steps |
| `aten::detach` | 63,293 / 3 steps |
| `aten::nan_to_num` | 10,297 / 3 steps |
| `aten::copy_` | 10,649 / 3 steps |

`aten::copy_` dominates the layout/sync traffic. The launch count (~292k/step)
is the structural fragmentation cost: 36 layers × many modules × many
elementwise ops.

---

## 6. Interleaved checkpoint: measured infeasible

Answering "can we switch to every-other-layer checkpoint after these fixes?" —
**no, and not by tuning.**

| config | result |
|---|---|
| `checkpoint-every=1` | 14.61 GB peak, stable |
| `checkpoint-every=2` @ gpu-frac 0.86 | OOM (17.11 / 17.19 GB) |
| `checkpoint-every=2` @ gpu-frac 0.90 | OOM (17.94 / 17.99 GB) |
| `checkpoint-every=2` @ gpu-frac 0.95 | OOM (18.91 / 18.99 GB) |

Interleaving keeps the non-checkpointed odd layers' activations fully resident,
so peak *rises* above every-layer. The activation demand exceeds the 20 GB
physical capacity regardless of the fraction cap. Enabling it requires true
**Selective Internal Checkpoint** (store small summaries inside each layer,
recompute only the large activations) — the next work item.

---

## 7. What was deliberately not done

* No reduction of the 48 latent channels (the hummingbird VAE decoder requires 48).
* No reduction of token count or supervision quality.
* No switching to attention (the backbone uses `use_attention=False`; FA2 does not apply).
* No mixing multiple changes into one A/B — each of the four optimizations above
  was validated as its own single-variable end-to-end A/B.

---

## 8. Reproduce

```bash
# numerical equivalence
HIP_VISIBLE_DEVICES=1 python nextgen/tests/test_opbasis_fusion_20261212.py
HIP_VISIBLE_DEVICES=1 python nextgen/tests/test_scob_joint_20261212.py
HIP_VISIBLE_DEVICES=1 python nextgen/tests/test_str_merge_20261212.py

# end-to-end A/B (single variable)
HIP_VISIBLE_DEVICES=1 python nextgen/train_production.py --resume <ckpt> \
  --until-step 2020 --checkpoint-every 1 --isara-level lite \
  --micro-batch 4 --accum 1 --gpu-frac 0.86
# toggle legacy for comparison:
PYRAGATE_NG_OPBASIS_LEGACY=1   # old buggy double-einsum
PYRAGATE_NG_SCOB_JOINT_CAT=1   # old three-way cat
PYRAGATE_NG_STR_CAT=1          # old four-way cat
PYRAGATE_NG_LAYER_SANITIZE=1   # old per-layer sanitize

# phase profile (pure counter, no profiler)
HIP_VISIBLE_DEVICES=1 python nextgen/tests/profile_step_full.py --no-profiler
```
