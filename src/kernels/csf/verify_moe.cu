// Warp-coalesced native Marlin/CSF W4A16. Zero repack or additional persistent
// storage.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
// The vector load, E2M1 pair widening and BF16 MMA inline PTX are
// adapted from TensorFold 1.3.7, Copyright 2026 TensorFold contributors
// (Apache-2.0).
namespace tf_common {
__device__ __forceinline__ uint4 ld_nc(const uint4 *p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t e2m1x2(uint32_t b) {
  uint32_t r;
  asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.bf16x2.e2m1x2 %0, a; }"
      : "=r"(r)
      : "r"(b));
  return r;
}
__device__ __forceinline__ void e2m1_pairs(uint32_t w, int q, uint32_t &b0,
                                           uint32_t &b1) {
  const uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
  const uint32_t x = lo | (lo >> 12), y = hi | (hi >> 12);
  b0 = e2m1x2(q ? x >> 8 : x);
  b1 = e2m1x2(q ? y >> 8 : y);
}
} // namespace tf_common
namespace qmm_frag {
__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1,
                                    uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
} // namespace qmm_frag

using u32 = uint32_t;
using bf16 = __nv_bfloat16;

template <int P> struct Stage {
  uint4 weight[P];
  uint2 compressed[P];
  unsigned char base[P];
  uint2 a;
};

template <int P>
__device__ __forceinline__ void load(Stage<P> &s, const bf16 *x, bool valid,
                                     const uint4 *weights, const uint8_t *bases,
                                     const uint2 *nibs, int id, int tile, int n,
                                     int k, int g) {
  int lane = threadIdx.x % 32, q = lane / 4, t = lane % 4;
  size_t ws = (size_t(id) * (k / 16) + g) * (n * P / 64) + tile;
#pragma unroll
  for (int p = 0; p < P; ++p) {
    size_t b = ws + p * (n / 64);
    s.weight[p] = tf_common::ld_nc(weights + b * 32 + lane);
    s.base[p] = __ldg(bases + b * 4 + q / 2);
    s.compressed[p] = __ldg(nibs + b * 4 + q / 2);
  }
  s.a.x = valid ? __ldg(reinterpret_cast<const u32 *>(x + g * 16 + 2 * t)) : 0;
  s.a.y =
      valid ? __ldg(reinterpret_cast<const u32 *>(x + g * 16 + 2 * t + 8)) : 0;
}

__device__ __forceinline__ u32 times(u32 w, u32 scale) {
  u32 r;
  asm("mul.rn.bf16x2 %0,%1,%2;" : "=r"(r) : "r"(w), "r"(scale));
  return r;
}

__device__ __forceinline__ u32 expand_scale(unsigned byte) {
  // Producer stores a 0, or (scale * 128) >= 2 encoded in unsigned E5M3.
  unsigned bf = byte ? ((105u << 7) + (byte << 4)) : 0u;
  return bf * 0x10001u;
}

template <int P>
__device__ __forceinline__ void compute(float (&sum)[P][4][4],
                                        const Stage<P> &st, const uint4 *raw) {
  int q = (threadIdx.x % 32) / 4;
#pragma unroll
  for (int p = 0; p < P; ++p) {
    u32 base = st.base[p];
    auto nibs = st.compressed[p];
    bool literal = base == 255u;
    uint2 scales =
        literal ? __ldg(reinterpret_cast<const uint2 *>(raw + nibs.x) + q % 2)
                : nibs;
    u32 nib = q % 2 ? nibs.y : nibs.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // Physical permutations swap the middle bits of each group of four.
      constexpr int lane0[4] = {0, 1, 4, 5};
      const int low = lane0[j];
      u32 v = j < 2 ? scales.x : scales.y;
      u32 c0 = literal ? (v >> (8 * (j % 2))) & 255u
                       : base + ((nib >> (4 * low)) & 15u);
      u32 c1 = literal ? (v >> (8 * (2 + j % 2))) & 255u
                       : base + ((nib >> (4 * (low + 2))) & 15u);
      u32 s0 = expand_scale(c0), s1 = expand_scale(c1);
      u32 w = reinterpret_cast<const u32 *>(&st.weight[p])[j];
      u32 a0, a1, a2, a3;
      tf_common::e2m1_pairs(w, 0, a0, a2);
      tf_common::e2m1_pairs(w, 1, a1, a3);
      // W[16,K] is the MMA A operand, X[8,K] the B operand. Every tensor
      // core output is available to actual routes up through eight rows.
      qmm_frag::mma(sum[p][j], times(a0, s0), times(a1, s1), times(a2, s0),
                    times(a3, s1), st.a.x, st.a.y);
    }
  }
}

template <int P, int SPLIT>
__device__ __forceinline__ void
expert(const bf16 *x, const uint4 *weight, const uint8_t *base,
       const uint2 *nib, const uint4 *raw, const float *globals,
       const int *members, const int *experts, const int *padded,
       const float *mix, bf16 *out, int n, int k, int slots, int routes) {
  int group = blockIdx.y, tile = blockIdx.x;
  if (group * 8 >= *padded)
    return;
  int id = experts[group];
  if (id < 0)
    return;
  int lane = threadIdx.x % 32, q = lane / 4, t = lane % 4,
      worker = threadIdx.x / 32;
  int row = members[group * 8 + q];
  bool valid = row >= 0 && row < routes;
  const bf16 *input = x + size_t(valid ? row / slots : 0) * k;
  int groups = k / 16;
  float acc[P][4][4] = {};
  Stage<P> stages[2];
#pragma unroll
  for (int s = 0; s < 2; ++s)
    if (worker + s * SPLIT < groups)
      load(stages[s], input, valid, weight, base, nib, id, tile, n, k,
           worker + s * SPLIT);
  for (int g = worker; g < groups; g += SPLIT * 2) {
#pragma unroll
    for (int i = 0; i < 2; ++i)
      if (g + i * SPLIT < groups) {
        compute(acc, stages[i], raw);
        if (g + (i + 2) * SPLIT < groups)
          load(stages[i], input, valid, weight, base, nib, id, tile, n, k,
               g + (i + 2) * SPLIT);
      }
  }
  if constexpr (SPLIT > 1) {
    __shared__ float4 partial[SPLIT - 1][P][4][32];
    if (worker > 0) {
#pragma unroll
      for (int p = 0; p < P; ++p) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          partial[worker - 1][p][j][lane] = make_float4(
              acc[p][j][0], acc[p][j][1], acc[p][j][2], acc[p][j][3]);
      }
    }
    __syncthreads();
    if (worker > 0)
      return;
#pragma unroll
    for (int p = 0; p < P; ++p) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int s = 0; s < SPLIT - 1; ++s) {
          auto values = partial[s][p][j][lane];
          acc[p][j][0] += values.x;
          acc[p][j][1] += values.y;
          acc[p][j][2] += values.z;
          acc[p][j][3] += values.w;
        }
      }
    }
  }
  float global = globals[id] * 0x1p-119f;
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    int dest = members[group * 8 + 2 * t + rr];
    if (dest >= routes || dest < 0)
      continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float y = acc[0][j][2 * h + rr] * global;
        if constexpr (P == 2) {
          float gate = __bfloat162float(__float2bfloat16_rn(y));
          float up = __bfloat162float(
              __float2bfloat16_rn(acc[1][j][2 * h + rr] * global));
          y = __bfloat162float(
                  __float2bfloat16_rn(gate / (1.f + expf(-gate)))) *
              up;
        } else {
          // Marlin rounds its unweighted output and combined router/global
          // scale separately before the BF16 multiply in its store epilogue.
          auto partial = __float2bfloat16_rn(acc[0][j][2 * h + rr] * 0x1p-119f);
          auto routed = __float2bfloat16_rn(globals[id] * mix[dest]);
          y = __bfloat162float(__hmul(partial, routed));
        }
        out[size_t(dest) * n + tile * 64 + 16 * j + 8 * h + q] =
            __float2bfloat16_rn(y);
      }
    }
  }
}

#define ENTRY(P, S)                                                            \
  extern "C" __global__ __launch_bounds__(S * 32) void x##P##_##S(             \
      const bf16 *x, const uint4 *w, const uint8_t *b, const uint2 *nib,       \
      const uint4 *raw, const float *g, const int *mem, const int *ids,        \
      const int *padded, const float *mix, bf16 *out, int n, int k, int slots, \
      int routes) {                                                            \
    expert<P, S>(x, w, b, nib, raw, g, mem, ids, padded, mix, out, n, k,       \
                 slots, routes);                                               \
  }
ENTRY(1, 4)
ENTRY(2, 8)
