#include "hip_prelude.h"

// BDLR fused output: y[m, b*bs + h] = sum_g xb[m,b,g]*B[b,g,h] + sum_k z[m,k]*U[b*bs+h,k]
// where z = x @ V is computed outside (single GEMM). Eliminates yb and ylr full-size buffers.
// Grid: (nb * M, 1, 1), workgroup 256, each workitem computes 1 output element (h in 0..bs-1 = 128,
// two workitems per h? no: bs=128 <= 256, so lane 0..127 active; use 128 workgroup).

#define BDLR_BS 128
#define BDLR_R  64
#define BDLR_WG 128

struct BdlrArgs {
  const u16* __restrict__ X;   // [M, D]
  const u16* __restrict__ B;   // [nb, bs, bs]
  const u16* __restrict__ Z;   // [M, r] (float32 or bf16 chosen by host; here bf16)
  const u16* __restrict__ U;   // [D, r]
  u16* __restrict__ Out;       // [M, D]
  int M;
  int nb;
  int D;
  int r;
};

EXTC __global__ void bdlr_fused_out_kernel(BdlrArgs a) {
  __shared__ float s_red[BDLR_WG];
  const int mb = bid_x();
  const int m = mb / a.nb;
  const int b = mb % a.nb;
  const int h = tid_x();           // 0..127
  if (h >= BDLR_BS) return;

  const int d = b * BDLR_BS + h;   // output channel
  const int xbase = m * a.D + b * BDLR_BS;

  // Term 1: block diagonal yb = sum_g xb[g] * B[b,g,h]
  float acc_b = 0.0f;
  for (int g = 0; g < BDLR_BS; ++g) {
    float x = bf16_to_f32(a.X[xbase + g]);
    float w = bf16_to_f32(a.B[(b * BDLR_BS + g) * BDLR_BS + h]);
    acc_b += x * w;
  }
  // Round yb to bf16 to match torch.einsum output dtype
  float yb = bf16_to_f32(f32_to_bf16(acc_b));

  // Term 2: low-rank ylr = sum_k z[m,k] * U[d,k]
  const int zbase = m * a.r;
  const int ubase = d * a.r;
  float acc_l = 0.0f;
  for (int k = 0; k < BDLR_R; ++k) {
    float z = bf16_to_f32(a.Z[zbase + k]);
    float u = bf16_to_f32(a.U[ubase + k]);
    acc_l += z * u;
  }
  float ylr = bf16_to_f32(f32_to_bf16(acc_l));
  a.Out[m * a.D + d] = f32_to_bf16(yb + ylr);
}
