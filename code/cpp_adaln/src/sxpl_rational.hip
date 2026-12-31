// Native HIP port of sxpl_native_fusion._fused_bias_rat_id (identity coupling).
// Bitwise-equivalent to the Triton kernel: preserves both bf16 rounding points:
//   x = (zraw + bias).to(bf16).to(fp32)
//   r = (P / Q).to(bf16).to(fp32)
#include "hip_prelude.h"

struct RatArgs {
  const u16* Z;
  const u16* Bias;   // nullptr => no bias
  u16* Out;          // may alias Z (inplace)
  int total;         // B*N*G*DG
  int DG;
  int G;
  int has_bias;
  float A0, A1, A2, A3, A4, A5;
  float D1, D2, D3;
  float MU, INV_S, U_CLAMP;
};

static __device__ __forceinline__ u16 rat_one(u16 zraw_bf, u16 bias_bf, RatArgs a) {
  float zraw = bf16_to_f32(zraw_bf);
  float x = a.has_bias ? bf16_to_f32(f32_to_bf16(zraw + bf16_to_f32(bias_bf)))
                       : bf16_to_f32(f32_to_bf16(zraw));
  float u = (x - a.MU) * a.INV_S;
  u = u < -a.U_CLAMP ? -a.U_CLAMP : (u > a.U_CLAMP ? a.U_CLAMP : u);
  float c5 = a.A5;
  float c4 = 2.0f * u * c5 + a.A4;
  float c3 = 2.0f * u * c4 - c5 + a.A3;
  float c2 = 2.0f * u * c3 - c4 + a.A2;
  float c1 = 2.0f * u * c2 - c3 + a.A1;
  float P = u * c1 - c2 + a.A0;
  float v = u * u;
  float Q = 1.0f + v * (a.D1 + v * (a.D2 + v * a.D3));
  return f32_to_bf16(bf16_to_f32(f32_to_bf16(P / Q)));
}

EXTC __global__ void sxpl_bias_rat_hip(RatArgs a) {
  // 每 workitem 处理 4 个连续 dg；DG>=1600 且为 16 倍数，同一 (b,n,g) 内不跨界
  int base = (bid_x() * 256 + tid_x()) * 4;
  if (base >= a.total) return;
  int dg = base % a.DG;
  int g = (base / a.DG) % a.G;
  int bidx = g * a.DG + dg;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    int idx = base + k;
    if (idx >= a.total) break;
    u16 zb = a.Z[idx];
    u16 bb = a.has_bias ? a.Bias[bidx + k] : (u16)0;
    a.Out[idx] = rat_one(zb, bb, a);
  }
}
