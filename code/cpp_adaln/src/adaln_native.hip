// Native HIP kernels for the full Wan AdaLN modulation path.
// Runtime-compiled with hipRTC via hip_prelude.h (no MSVC host toolchain).
// Single-by-value Args struct per kernel (matches GPTQ-Pro-HIP calling ABI).
#include "hip_prelude.h"

#define ADALN_C 3072
#define ADALN_PAIRS (ADALN_C / 2)   // 1536
#define ADALN_WG 256
#define ADALN_ITEMS (ADALN_PAIRS / ADALN_WG)  // 6 pairs per workitem

struct NormArgs {
  const u16* X;
  const u16* Weight;   // [C] bf16 LayerNorm weight
  const u16* Shift;
  const u16* Scale;
  const float* DG;
  const float* DB;
  const float* Cos;
  const float* Sin;
  u16* Out;
  int L;
  float eps;
  int has_uam;
  int has_rot;
};

struct GateArgs {
  const u16* X;
  const u16* Y;
  const u16* Gate;
  u16* Out;
  int total;
  int C;
  int L;
};

struct MergeArgs {
  const u16* Mod;
  const u16* E0;
  const float* Delta;
  u16* E;
  int B;
  int total;
  int C;
};

// ---- LayerNorm + (1+scale+dg)*norm + (shift+db) + optional Givens ----
// One workgroup per token (row=b*L+l). Each workitem owns 6 adjacent channel pairs.
EXTC __global__ void adaln_norm_mod_kernel(NormArgs a) {
  __shared__ float s_sum[ADALN_WG];
  __shared__ float s_var[ADALN_WG];

  const int row = bid_x();
  const int b = row / a.L;
  const int lane = tid_x();
  const int base = row * ADALN_C;

  float xe[ADALN_ITEMS], xo[ADALN_ITEMS];
  float sum = 0.0f;
  #pragma unroll
  for (int i = 0; i < ADALN_ITEMS; ++i) {
    int c = 2 * (lane + i * ADALN_WG);
    xe[i] = bf16_to_f32(a.X[base + c]);
    xo[i] = bf16_to_f32(a.X[base + c + 1]);
    sum += xe[i] + xo[i];
  }
  s_sum[lane] = sum;
  syncthreads();
  if (lane == 0) {
    float t = 0.0f;
    for (int j = 0; j < ADALN_WG; ++j) t += s_sum[j];
    s_sum[0] = t / (float)ADALN_C;
  }
  syncthreads();
  const float mean = s_sum[0];

  float var = 0.0f;
  #pragma unroll
  for (int i = 0; i < ADALN_ITEMS; ++i) {
    float de = xe[i] - mean, do_ = xo[i] - mean;
    var += de * de + do_ * do_;
  }
  s_var[lane] = var;
  syncthreads();
  if (lane == 0) {
    float t = 0.0f;
    for (int j = 0; j < ADALN_WG; ++j) t += s_var[j];
    s_var[0] = t / (float)ADALN_C;
  }
  syncthreads();
  const float rstd = __ocml_rsqrt_f32(s_var[0] + a.eps);

  const int sb = b * ADALN_C;
  const int sp = b * ADALN_PAIRS;
  #pragma unroll
  for (int i = 0; i < ADALN_ITEMS; ++i) {
    int c = 2 * (lane + i * ADALN_WG);
    int pair = c >> 1;
    float we = a.Weight ? bf16_to_f32(a.Weight[2 * (lane + i * ADALN_WG)]) : 1.0f;
    float wo = a.Weight ? bf16_to_f32(a.Weight[2 * (lane + i * ADALN_WG) + 1]) : 1.0f;
    float ne = bf16_to_f32(f32_to_bf16((xe[i] - mean) * rstd * we));
    float no = bf16_to_f32(f32_to_bf16((xo[i] - mean) * rstd * wo));
    float sce = bf16_to_f32(a.Shift[sb + c]);
    float sco = bf16_to_f32(a.Shift[sb + c + 1]);
    float sse = bf16_to_f32(a.Scale[sb + c]);
    float sso = bf16_to_f32(a.Scale[sb + c + 1]);
    float dge = a.has_uam ? a.DG[sb + c] : 0.0f;
    float dgo = a.has_uam ? a.DG[sb + c + 1] : 0.0f;
    float dbe = a.has_uam ? a.DB[sb + c] : 0.0f;
    float dbo = a.has_uam ? a.DB[sb + c + 1] : 0.0f;
    float me = bf16_to_f32(f32_to_bf16(1.0f + sse + dge));
    float mo = bf16_to_f32(f32_to_bf16(1.0f + sso + dgo));
    float ze = bf16_to_f32(f32_to_bf16(fmaf(me, ne, sce + dbe)));
    float zo = bf16_to_f32(f32_to_bf16(fmaf(mo, no, sco + dbo)));
    if (a.has_rot) {
      float cs = bf16_to_f32(f32_to_bf16(a.Cos[sp + pair]));
      float sn = bf16_to_f32(f32_to_bf16(a.Sin[sp + pair]));
      float re = bf16_to_f32(f32_to_bf16(cs * ze)) - bf16_to_f32(f32_to_bf16(sn * zo));
      float ro = bf16_to_f32(f32_to_bf16(sn * ze)) + bf16_to_f32(f32_to_bf16(cs * zo));
      ze = bf16_to_f32(f32_to_bf16(re));
      zo = bf16_to_f32(f32_to_bf16(ro));
    }
    a.Out[base + c] = f32_to_bf16(ze);
    a.Out[base + c + 1] = f32_to_bf16(zo);
  }
}

// ---- residual gate: out = addcmul(x, y, 1 + gate[b,c]) ----
EXTC __global__ void adaln_res_gate_kernel(GateArgs a) {
  int idx = bid_x() * 256 + tid_x();
  if (idx >= a.total) return;
  int c = idx % a.C;
  int b = idx / (a.L * a.C);
  float x = bf16_to_f32(a.X[idx]);
  float y = bf16_to_f32(a.Y[idx]);
  float g = bf16_to_f32(a.Gate[b * a.C + c]);
  // Native torch.addcmul(x, y, e_gate): e_gate is already the full multiplier
  float o = __builtin_fmaf(y, g, x);
  a.Out[idx] = f32_to_bf16(o);
}

// ---- per-step e merge: E[b,k,c] = mod[k,c] + e0[b,k,c] + delta[b,k,c] ----
EXTC __global__ void adaln_e_merge_kernel(MergeArgs a) {
  int idx = bid_x() * 256 + tid_x();
  if (idx >= a.total) return;
  int c = idx % a.C;
  int bk = idx / a.C;
  int k = bk % 6;
  int b = bk / 6;
  float m = bf16_to_f32(a.Mod[k * a.C + c]);
  float e = bf16_to_f32(a.E0[(b * 6 + k) * a.C + c]);
  float d = a.Delta ? a.Delta[bk * a.C + c] : 0.0f;
  a.E[idx] = f32_to_bf16(m + e + d);
}
