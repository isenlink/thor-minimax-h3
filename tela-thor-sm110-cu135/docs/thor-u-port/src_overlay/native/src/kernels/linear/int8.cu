#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/linear/blas.h"
#include "kernels/linear/convrot.cuh"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"
#include "kernels/norm/find_mod.cuh"

#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/gemm/threadblock/default_mma.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

#include <cublasLt.h>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace h3::linear {

namespace {

constexpr int group = 256;
constexpr int warps = 7;
constexpr int half_warps = warps * 2;
constexpr int max_passes = 8;
constexpr int norm_warps = 7;
constexpr int norm_half_warps = norm_warps * 2;
constexpr int max_norm_passes = 4;
constexpr int smem_group_stride = k_convrot_group16_smem_stride;
constexpr unsigned all_lanes = 0xffffffffu;

struct Activations {
  Input input;
  const __nv_bfloat16* x;
  template <bool Hint = true>
  __device__ void load_impl(int row, int col, int cols, float (&v)[16]) const {
    float a[8], b[8];
    if constexpr (Hint) {
      const std::uint64_t pol = l2::policy<l2::Evict::first>();
      if (input == Input::plain) {
        const __nv_bfloat16* base = x + std::size_t(row) * cols + col;
        unpack_bf16(l2::ld_cached<l2::Evict::first>(base, pol), a);
        unpack_bf16(l2::ld_cached<l2::Evict::first>(base + 8, pol), b);
      } else {
        const __nv_bfloat16* r = x + std::size_t(row) * 2 * cols;
        float up_a[8], up_b[8];
        unpack_bf16(l2::ld_cached<l2::Evict::first>(r + col, pol), a);
        unpack_bf16(l2::ld_cached<l2::Evict::first>(r + cols + col, pol), up_a);
        unpack_bf16(l2::ld_cached<l2::Evict::first>(r + col + 8, pol), b);
        unpack_bf16(l2::ld_cached<l2::Evict::first>(r + cols + col + 8, pol), up_b);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          a[k] = swiglu(a[k], up_a[k]);
          b[k] = swiglu(b[k], up_b[k]);
        }
      }
    } else {
      read_input8(input, x, row, col, cols, a);
      read_input8(input, x, row, col + 8, cols, b);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = a[i], v[i + 8] = b[i];
  }
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const { load_impl<true>(row, col, cols, v); }
};
struct Weights {
  const float* w;
  __device__ void operator()(int row, int col, int cols, float (&v)[16]) const {
    const float4* p = reinterpret_cast<const float4*>(w + std::size_t(row) * cols + col);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 f = p[i];
      v[4 * i] = f.x, v[4 * i + 1] = f.y, v[4 * i + 2] = f.z, v[4 * i + 3] = f.w;
    }
  }
};

__device__ float noise(std::uint64_t i, std::uint64_t seed) {
  const std::uint64_t key = i + seed;
  const std::uint32_t state = (std::uint32_t(key) ^ std::uint32_t(key >> 32)) * 747796405u + 2891336453u;
  const std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return float(((word >> 22u) ^ word) >> 8) * 0x1.0p-24f;
}

template <int Passes, int Warps = warps, class Load>
__global__ void __launch_bounds__(Warps * 32)
    quantize_rows(Load load, std::int8_t* codes, float* scale, int cols, bool is_stochastic, std::uint64_t seed) {
  constexpr int k_hw = Warps * 2;
  __shared__ float warp_peak[Warps];
  __shared__ float scratch[k_hw * smem_group_stride];
  const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  float v[Passes][16];
  float peak = 0.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g >= n_groups) continue;
    if constexpr (std::is_same_v<Load, Activations> && Passes > 4) load.template load_impl<false>(row, g * group + 16 * t, cols, v[p]);
    else load(row, g * group + 16 * t, cols, v[p]);
    rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
    for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
  for (int w = 0; w < Warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inverse = 127.f / top;
  if (threadIdx.x == 0) scale[row] = top / 127.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g >= n_groups) continue;
    const std::size_t at = std::size_t(row) * cols + g * group + 16 * t;
    std::int8_t out[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float scaled = v[p][j] * inverse;
      const float rounded = is_stochastic ? floorf(scaled + noise(at + j, seed)) : rintf(scaled);
      out[j] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rounded)));
    }
    l2::st16<l2::Evict::first>(codes + at, *reinterpret_cast<const uint4*>(out), l2::policy<l2::Evict::first>());
  }
}

template <int Passes = 1, class Load>
void launch_quantize_rows(int passes, Load load, std::int8_t* codes, float* scale, int rows, int cols, bool is_stochastic,
                          std::uint64_t seed, cudaStream_t stream) {
  if (passes <= Passes) {
    quantize_rows<Passes, warps><<<rows, warps * 32, 0, stream>>>(load, codes, scale, cols, is_stochastic, seed);
    CUDA_CHECK(cudaGetLastError());
  } else if constexpr (Passes < max_passes) {
    launch_quantize_rows<Passes + 1>(passes, load, codes, scale, rows, cols, is_stochastic, seed, stream);
  } else {
    throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns exceed the quantizer's " + std::to_string(group * half_warps * max_passes));
  }
}

template <class Load>
void quantize_to(Load load, std::int8_t* codes, float* scale, int rows, int cols, bool is_stochastic, std::uint64_t seed, cudaStream_t stream) {
  if (cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns are not a multiple of " + std::to_string(group));
  if (rows == 0) return;
  const int n_groups = cols / group;
  if (n_groups == 8) {
    quantize_rows<1, 4><<<rows, 4 * 32, 0, stream>>>(load, codes, scale, cols, is_stochastic, seed);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (n_groups == 16) {
    quantize_rows<1, 8><<<rows, 8 * 32, 0, stream>>>(load, codes, scale, cols, is_stochastic, seed);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (n_groups == 32) {
    quantize_rows<2, 8><<<rows, 8 * 32, 0, stream>>>(load, codes, scale, cols, is_stochastic, seed);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  launch_quantize_rows(div_up(n_groups, half_warps), load, codes, scale, rows, cols, is_stochastic, seed, stream);
}

__global__ void __launch_bounds__(warps * 32) dequantize_rows(const std::int8_t* codes, const float* scale, float* out, int cols) {
  __shared__ float scratch[half_warps * smem_group_stride];
  const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  const float row_scale = scale[row];
  for (int g = hw; g < n_groups; g += half_warps) {
    const std::size_t at = std::size_t(row) * cols + g * group + 16 * t;
    const uint4 raw = *reinterpret_cast<const uint4*>(codes + at);
    const std::int8_t* c = reinterpret_cast<const std::int8_t*>(&raw);
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = float(c[j]) * row_scale;
    rotate_group16(v, sm, t, half_mask);
    float4* o = reinterpret_cast<float4*>(out + at);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = {v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]};
  }
}

struct NormArgs {
  const __nv_bfloat16* weight;
  float eps;
  const float *shift, *scale, *gate;
  const __nv_bfloat16* y;
  int stride, count;
  const norm::Range* ranges;
  const std::int32_t* row_mod;
};

__device__ __forceinline__ std::uint32_t pack_s8x4_clamped(float a, float b, float c, float d) {
  const std::uint32_t qa = static_cast<std::uint32_t>(__float2int_rn(fminf(127.f, fmaxf(-127.f, a))));
  const std::uint32_t qb = static_cast<std::uint32_t>(__float2int_rn(fminf(127.f, fmaxf(-127.f, b))));
  const std::uint32_t qc = static_cast<std::uint32_t>(__float2int_rn(fminf(127.f, fmaxf(-127.f, c))));
  const std::uint32_t qd = static_cast<std::uint32_t>(__float2int_rn(fminf(127.f, fmaxf(-127.f, d))));
  const std::uint32_t lo = __byte_perm(qa, qb, 0x0040);
  const std::uint32_t hi = __byte_perm(qc, qd, 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ void norm_pair4(const __nv_bfloat162* hp, const __nv_bfloat162* wp, float4 sh,
                                           float4 sc, float inverse, float* dst) {
  const float2 h0 = __bfloat1622float2(hp[0]), w0 = __bfloat1622float2(wp[0]);
  const __nv_bfloat162 r0 = __floats2bfloat162_rn(fmaf(h0.x * inverse * w0.x, 1.f + sc.x, sh.x),
                                                  fmaf(h0.y * inverse * w0.y, 1.f + sc.y, sh.y));
  const float2 f0 = __bfloat1622float2(r0);
  dst[0] = f0.x; dst[1] = f0.y;
  const float2 h1 = __bfloat1622float2(hp[1]), w1 = __bfloat1622float2(wp[1]);
  const __nv_bfloat162 r1 = __floats2bfloat162_rn(fmaf(h1.x * inverse * w1.x, 1.f + sc.z, sh.z),
                                                  fmaf(h1.y * inverse * w1.y, 1.f + sc.w, sh.w));
  const float2 f1 = __bfloat1622float2(r1);
  dst[2] = f1.x; dst[3] = f1.y;
}

__device__ __forceinline__ float4 ld_f4_last(const float* p, std::uint64_t pol_last) {
  const uint4 u = l2::ld_cached<l2::Evict::last>(p, pol_last);
  return *reinterpret_cast<const float4*>(&u);
}

__device__ __forceinline__ uint4 mod_bf16x8_loaded(uint4 hraw, uint4 wraw, float4 sh0, float4 sc0p1, float4 sh1,
                                                   float4 sc1p1, float inverse) {
  const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&hraw);
  const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
  uint4 out;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&out);
  {
    const float2 h0 = __bfloat1622float2(hp[0]), w0 = __bfloat1622float2(wp[0]);
    op[0] = __floats2bfloat162_rn(fmaf(h0.x * inverse * w0.x, sc0p1.x, sh0.x),
                                  fmaf(h0.y * inverse * w0.y, sc0p1.y, sh0.y));
    const float2 h1 = __bfloat1622float2(hp[1]), w1 = __bfloat1622float2(wp[1]);
    op[1] = __floats2bfloat162_rn(fmaf(h1.x * inverse * w1.x, sc0p1.z, sh0.z),
                                  fmaf(h1.y * inverse * w1.y, sc0p1.w, sh0.w));
  }
  {
    const float2 h0 = __bfloat1622float2(hp[2]), w0 = __bfloat1622float2(wp[2]);
    op[2] = __floats2bfloat162_rn(fmaf(h0.x * inverse * w0.x, sc1p1.x, sh1.x),
                                  fmaf(h0.y * inverse * w0.y, sc1p1.y, sh1.y));
    const float2 h1 = __bfloat1622float2(hp[3]), w1 = __bfloat1622float2(wp[3]);
    op[3] = __floats2bfloat162_rn(fmaf(h1.x * inverse * w1.x, sc1p1.z, sh1.z),
                                  fmaf(h1.y * inverse * w1.y, sc1p1.w, sh1.w));
  }
  return out;
}

__device__ __forceinline__ float4 add1_f4(float4 v) {
  return make_float4(1.f + v.x, 1.f + v.y, 1.f + v.z, 1.f + v.w);
}

__device__ __forceinline__ void unpack_u4_to_f16(uint4 r0, uint4 r1, float (&dst)[16]) {
  const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f0 = __bfloat1622float2(p0[k]);
    const float2 f1 = __bfloat1622float2(p1[k]);
    dst[2 * k] = f0.x; dst[2 * k + 1] = f0.y;
    dst[8 + 2 * k] = f1.x; dst[8 + 2 * k + 1] = f1.y;
  }
}

__device__ __forceinline__ std::uint32_t pack_s8x4_fast(float a, float b, float c, float d) {
  const std::uint32_t lo = __byte_perm(static_cast<std::uint32_t>(__float2int_rn(a)),
                                       static_cast<std::uint32_t>(__float2int_rn(b)), 0x0040);
  const std::uint32_t hi = __byte_perm(static_cast<std::uint32_t>(__float2int_rn(c)),
                                       static_cast<std::uint32_t>(__float2int_rn(d)), 0x0040);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ void store_q16(const float (&v)[16], float inv_scale, std::int8_t* dst, std::uint64_t pol) {
  const uint4 packed = make_uint4(
      pack_s8x4_fast(v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale),
      pack_s8x4_fast(v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale),
      pack_s8x4_fast(v[8] * inv_scale, v[9] * inv_scale, v[10] * inv_scale, v[11] * inv_scale),
      pack_s8x4_fast(v[12] * inv_scale, v[13] * inv_scale, v[14] * inv_scale, v[15] * inv_scale));
  l2::st16<l2::Evict::first>(dst, packed, pol);
}

// Joint 2-row kernel for 15..21 groups (e.g. cols=5376): packs 21+7=28 groups into 15232 B SMEM for 3 full 14-half-warp ConvRot passes (0 idle half-warps, 0 spills).
__global__ void __launch_bounds__(norm_warps * 32, 4)
    quantize_norm_rows_pair_g21(NormArgs a, const __nv_bfloat16* x, int begin, int rows, std::int8_t* codes,
                                float* scale, int cols) {
  __shared__ union {
    float scratch[norm_half_warps * smem_group_stride];
    uint4 staged[28 * 32];
  } smem;
  __shared__ float warp_sum[2][norm_warps], warp_peak[norm_warps];

  const int idx0 = int(blockIdx.x) * 2;
  const int idx1 = idx0 + 1;
  const bool has1 = idx1 < rows;
  const int row0 = begin + idx0;
  const int row1 = begin + (has1 ? idx1 : idx0);
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = smem.scratch + hw * smem_group_stride;
  const int mod0 = norm::find_mod(a.ranges, a.count, a.row_mod, row0);
  const int mod1 = norm::find_mod(a.ranges, a.count, a.row_mod, row1);
  const std::size_t base0 = std::size_t(row0) * cols;
  const std::size_t base1 = std::size_t(row1) * cols;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  uint4 held0[3], held1[3];
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
  for (int g0 = 0; g0 < 3; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    held0[g0] = l2::ld_stream<l2::Evict::first>(x + base0 + c, pol);
    const auto* hp0 = reinterpret_cast<const __nv_bfloat162*>(&held0[g0]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 hv = __bfloat1622float2(hp0[k]);
      sum0 = fmaf(hv.x, hv.x, sum0);
      sum0 = fmaf(hv.y, hv.y, sum0);
    }
    if (has1) {
      held1[g0] = l2::ld_stream<l2::Evict::first>(x + base1 + c, pol);
      const auto* hp1 = reinterpret_cast<const __nv_bfloat162*>(&held1[g0]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 hv = __bfloat1622float2(hp1[k]);
        sum1 = fmaf(hv.x, hv.x, sum1);
        sum1 = fmaf(hv.y, hv.y, sum1);
      }
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum0 += __shfl_xor_sync(all_lanes, sum0, offset);
    sum1 += __shfl_xor_sync(all_lanes, sum1, offset);
  }
  if (lane == 0) {
    warp_sum[0][warp] = sum0;
    warp_sum[1][warp] = sum1;
  }
  __syncthreads();
  float ts0 = 0.f, ts1 = 0.f;
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) {
    ts0 += warp_sum[0][w];
    ts1 += warp_sum[1][w];
  }
  const float inv0 = rsqrtf(ts0 / float(cols) + a.eps);
  const float inv1 = rsqrtf(ts1 / float(cols) + a.eps);

  const float* sh_ptr0 = a.shift + std::size_t(mod0) * a.stride;
  const float* sc_ptr0 = a.scale + std::size_t(mod0) * a.stride;
  const float* sh_ptr1 = a.shift + std::size_t(mod1) * a.stride;
  const float* sc_ptr1 = a.scale + std::size_t(mod1) * a.stride;
  const bool same_mod = (mod0 == mod1);
  const std::uint64_t pol_last = l2::policy<l2::Evict::last>();
  uint4 rem1[2];
#pragma unroll
  for (int g0 = 0; g0 < 3; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    const uint4 wraw = l2::ld_cached<l2::Evict::last>(a.weight + c, pol_last);
    const float4 sh0 = ld_f4_last(sh_ptr0 + c, pol_last);
    const float4 sh1 = ld_f4_last(sh_ptr0 + c + 4, pol_last);
    const float4 sc0 = add1_f4(ld_f4_last(sc_ptr0 + c, pol_last));
    const float4 sc1 = add1_f4(ld_f4_last(sc_ptr0 + c + 4, pol_last));
    smem.staged[g * 32 + lane] = mod_bf16x8_loaded(held0[g0], wraw, sh0, sc0, sh1, sc1, inv0);
    if (has1) {
      const uint4 m1 = same_mod
                           ? mod_bf16x8_loaded(held1[g0], wraw, sh0, sc0, sh1, sc1, inv1)
                           : mod_bf16x8_loaded(held1[g0], wraw, ld_f4_last(sh_ptr1 + c, pol_last),
                                               add1_f4(ld_f4_last(sc_ptr1 + c, pol_last)),
                                               ld_f4_last(sh_ptr1 + c + 4, pol_last),
                                               add1_f4(ld_f4_last(sc_ptr1 + c + 4, pol_last)), inv1);
      if (g0 == 0) smem.staged[(21 + warp) * 32 + lane] = m1;
      else rem1[g0 - 1] = m1;
    }
  }
  __syncthreads();

  float va[16], vb[16];
  unpack_u4_to_f16(smem.staged[hw * 32 + 2 * t], smem.staged[hw * 32 + 2 * t + 1], va);
  const bool b_is_row0 = (hw < 7);
  const bool b_valid = b_is_row0 ? (14 + hw < n_groups) : has1;
  if (b_valid) {
    const int sslot = 14 + hw;
    unpack_u4_to_f16(smem.staged[sslot * 32 + 2 * t], smem.staged[sslot * 32 + 2 * t + 1], vb);
  }
  __syncthreads();

  rotate_group16(va, sm, t, half_mask);
  if (b_valid) rotate_group16(vb, sm, t, half_mask);

  float peak0 = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) peak0 = fmaxf(peak0, fabsf(va[j]));
  if (b_is_row0 && b_valid) {
#pragma unroll
    for (int j = 0; j < 16; ++j) peak0 = fmaxf(peak0, fabsf(vb[j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak0 = fmaxf(peak0, __shfl_xor_sync(all_lanes, peak0, offset));
  if (lane == 0) warp_peak[warp] = peak0;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) peak0 = fmaxf(peak0, warp_peak[w]);
  const float top0 = fmaxf(peak0, 1e-30f), inv_s0 = 127.f / top0;
  if (tid == 0) scale[idx0] = top0 / 127.f;
  if (has1) {
    smem.staged[warp * 32 + lane] = rem1[0];
    if (14 + warp < n_groups) smem.staged[(7 + warp) * 32 + lane] = rem1[1];
  }
  store_q16(va, inv_s0, codes + std::size_t(idx0) * cols + hw * group + 16 * t, pol);
  if (b_is_row0 && b_valid) {
    store_q16(vb, inv_s0, codes + std::size_t(idx0) * cols + (14 + hw) * group + 16 * t, pol);
  }

  if (has1) {
    __syncthreads();
    const int g1 = 7 + hw;
    const bool c_valid = (g1 < n_groups);
    if (c_valid) unpack_u4_to_f16(smem.staged[hw * 32 + 2 * t], smem.staged[hw * 32 + 2 * t + 1], va);
    __syncthreads();
    if (c_valid) rotate_group16(va, sm, t, half_mask);

    float peak1 = 0.f;
    if (c_valid) {
#pragma unroll
      for (int j = 0; j < 16; ++j) peak1 = fmaxf(peak1, fabsf(va[j]));
    }
    if (!b_is_row0) {
#pragma unroll
      for (int j = 0; j < 16; ++j) peak1 = fmaxf(peak1, fabsf(vb[j]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) peak1 = fmaxf(peak1, __shfl_xor_sync(all_lanes, peak1, offset));
    if (lane == 0) warp_peak[warp] = peak1;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < norm_warps; ++w) peak1 = fmaxf(peak1, warp_peak[w]);
    const float top1 = fmaxf(peak1, 1e-30f), inv_s1 = 127.f / top1;
    if (tid == 0) scale[idx1] = top1 / 127.f;
    if (c_valid) store_q16(va, inv_s1, codes + std::size_t(idx1) * cols + g1 * group + 16 * t, pol);
    if (!b_is_row0) store_q16(vb, inv_s1, codes + std::size_t(idx1) * cols + (hw - 7) * group + 16 * t, pol);
  }
}

template <int Passes, int StridedPasses>
__global__ void __launch_bounds__(norm_warps * 32, 4)
    quantize_norm_rows_pair(NormArgs a, const __nv_bfloat16* x, int begin, int rows, std::int8_t* codes, float* scale,
                            int cols) {
  __shared__ union {
    float scratch[norm_half_warps * smem_group_stride];
    uint4 staged[norm_warps * StridedPasses * 32];
  } smem;
  __shared__ float warp_sum[2][norm_warps], warp_peak[norm_warps];

  const int idx0 = int(blockIdx.x) * 2;
  const int idx1 = idx0 + 1;
  const bool has1 = idx1 < rows;
  const int row0 = begin + idx0;
  const int row1 = begin + (has1 ? idx1 : idx0);
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = smem.scratch + hw * smem_group_stride;
  const int mod0 = norm::find_mod(a.ranges, a.count, a.row_mod, row0);
  const int mod1 = norm::find_mod(a.ranges, a.count, a.row_mod, row1);
  const std::size_t base0 = std::size_t(row0) * cols;
  const std::size_t base1 = std::size_t(row1) * cols;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  uint4 held0[StridedPasses], held1[StridedPasses];
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
  for (int g0 = 0; g0 < StridedPasses; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    held0[g0] = l2::ld_stream<l2::Evict::first>(x + base0 + c, pol);
    const auto* hp0 = reinterpret_cast<const __nv_bfloat162*>(&held0[g0]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 hv = __bfloat1622float2(hp0[k]);
      sum0 = fmaf(hv.x, hv.x, sum0);
      sum0 = fmaf(hv.y, hv.y, sum0);
    }
    if (has1) {
      held1[g0] = l2::ld_stream<l2::Evict::first>(x + base1 + c, pol);
      const auto* hp1 = reinterpret_cast<const __nv_bfloat162*>(&held1[g0]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 hv = __bfloat1622float2(hp1[k]);
        sum1 = fmaf(hv.x, hv.x, sum1);
        sum1 = fmaf(hv.y, hv.y, sum1);
      }
    }
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum0 += __shfl_xor_sync(all_lanes, sum0, offset);
    sum1 += __shfl_xor_sync(all_lanes, sum1, offset);
  }
  if (lane == 0) {
    warp_sum[0][warp] = sum0;
    warp_sum[1][warp] = sum1;
  }
  __syncthreads();
  float ts0 = 0.f, ts1 = 0.f;
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) {
    ts0 += warp_sum[0][w];
    ts1 += warp_sum[1][w];
  }
  const float inv0 = rsqrtf(ts0 / float(cols) + a.eps);
  const float inv1 = rsqrtf(ts1 / float(cols) + a.eps);

  const float* sh_ptr0 = a.shift + std::size_t(mod0) * a.stride;
  const float* sc_ptr0 = a.scale + std::size_t(mod0) * a.stride;
  const float* sh_ptr1 = a.shift + std::size_t(mod1) * a.stride;
  const float* sc_ptr1 = a.scale + std::size_t(mod1) * a.stride;
  const bool same_mod = (mod0 == mod1);
  const std::uint64_t pol_last = l2::policy<l2::Evict::last>();

#pragma unroll
  for (int g0 = 0; g0 < StridedPasses; ++g0) {
    const int g = warp + g0 * norm_warps;
    if (g >= n_groups) continue;
    const int c = g * group + 8 * lane;
    const uint4 wraw = l2::ld_cached<l2::Evict::last>(a.weight + c, pol_last);
    const float4 sh0 = ld_f4_last(sh_ptr0 + c, pol_last);
    const float4 sh1 = ld_f4_last(sh_ptr0 + c + 4, pol_last);
    const float4 sc0 = add1_f4(ld_f4_last(sc_ptr0 + c, pol_last));
    const float4 sc1 = add1_f4(ld_f4_last(sc_ptr0 + c + 4, pol_last));
    smem.staged[g * 32 + lane] = mod_bf16x8_loaded(held0[g0], wraw, sh0, sc0, sh1, sc1, inv0);
    if (has1) {
      if (same_mod) {
        held1[g0] = mod_bf16x8_loaded(held1[g0], wraw, sh0, sc0, sh1, sc1, inv1);
      } else {
        held1[g0] = mod_bf16x8_loaded(held1[g0], wraw, ld_f4_last(sh_ptr1 + c, pol_last),
                                      add1_f4(ld_f4_last(sc_ptr1 + c, pol_last)), ld_f4_last(sh_ptr1 + c + 4, pol_last),
                                      add1_f4(ld_f4_last(sc_ptr1 + c + 4, pol_last)), inv1);
      }
    }
  }
  __syncthreads();

  auto finish_staged_row = [&](int out_idx) {
    float v[Passes][16];
    float peak = 0.f;
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g < n_groups) unpack_u4_to_f16(smem.staged[g * 32 + 2 * t], smem.staged[g * 32 + 2 * t + 1], v[p]);
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g >= n_groups) continue;
      rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
      for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
    if (lane == 0) warp_peak[warp] = peak;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < norm_warps; ++w) peak = fmaxf(peak, warp_peak[w]);
    const float top = fmaxf(peak, 1e-30f), inv_scale = 127.f / top;
    if (tid == 0) scale[out_idx] = top / 127.f;
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g >= n_groups) continue;
      store_q16(v[p], inv_scale, codes + std::size_t(out_idx) * cols + g * group + 16 * t, pol);
    }
  };

  finish_staged_row(idx0);
  if (has1) {
    __syncthreads();
#pragma unroll
    for (int g0 = 0; g0 < StridedPasses; ++g0) {
      const int g = warp + g0 * norm_warps;
      if (g < n_groups) smem.staged[g * 32 + lane] = held1[g0];
    }
    __syncthreads();
    finish_staged_row(idx1);
  }
}

template <int Passes, int StridedPasses, bool HasResidual>
__global__ void __launch_bounds__(norm_warps * 32, Passes <= 2 ? 4 : 2)
    quantize_norm_rows(NormArgs a, __nv_bfloat16* x, int begin, int rows, std::int8_t* codes, float* scale, int cols) {
  __shared__ union {
    float scratch[norm_half_warps * smem_group_stride];
    uint4 staged[Passes <= 2 ? (norm_warps * StridedPasses * 32) : 1];
  } smem;
  __shared__ float warp_sum[norm_warps], warp_peak[norm_warps];
  const int index = int(blockIdx.x), row = begin + index;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31, n_groups = cols / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = smem.scratch + hw * smem_group_stride;
  const int mod = norm::find_mod(a.ranges, a.count, a.row_mod, row);
  const std::size_t base = std::size_t(row) * cols;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const float *row_shift = a.shift + std::size_t(mod) * a.stride, *row_scale = a.scale + std::size_t(mod) * a.stride;

  uint4 held[Passes][2];
  float sum = 0.f;
  if constexpr (Passes <= 2) {
#pragma unroll
    for (int g0 = 0; g0 < StridedPasses; ++g0) {
      const int g = warp + g0 * norm_warps;
      if (g >= n_groups) continue;
      const int c = g * group + 8 * lane;
      uint4 raw = HasResidual ? l2::ld_rw<l2::Evict::first>(x + base + c, pol)
                              : l2::ld_stream<l2::Evict::first>(x + base + c, pol);
      if constexpr (HasResidual) {
        const uint4 yraw = l2::ld_stream<l2::Evict::first>(a.y + base + c, pol);
        const float4* gp = reinterpret_cast<const float4*>(a.gate + std::size_t(mod) * a.stride + c);
        auto* hp = reinterpret_cast<__nv_bfloat162*>(&raw);
        const auto* yp = reinterpret_cast<const __nv_bfloat162*>(&yraw);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const float4 gv = gp[q];
          const float2 h0 = __bfloat1622float2(hp[2 * q]), y0 = __bfloat1622float2(yp[2 * q]);
          const __nv_bfloat162 n0 = __floats2bfloat162_rn(fmaf(y0.x, gv.x, h0.x), fmaf(y0.y, gv.y, h0.y));
          hp[2 * q] = n0;
          const float2 f0 = __bfloat1622float2(n0);
          sum = fmaf(f0.x, f0.x, sum);
          sum = fmaf(f0.y, f0.y, sum);
          const float2 h1 = __bfloat1622float2(hp[2 * q + 1]), y1 = __bfloat1622float2(yp[2 * q + 1]);
          const __nv_bfloat162 n1 = __floats2bfloat162_rn(fmaf(y1.x, gv.z, h1.x), fmaf(y1.y, gv.w, h1.y));
          hp[2 * q + 1] = n1;
          const float2 f1 = __bfloat1622float2(n1);
          sum = fmaf(f1.x, f1.x, sum);
          sum = fmaf(f1.y, f1.y, sum);
        }
        l2::st16<l2::Evict::first>(x + base + c, raw, pol);
      } else {
        const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 hv = __bfloat1622float2(hp[k]);
          sum = fmaf(hv.x, hv.x, sum);
          sum = fmaf(hv.y, hv.y, sum);
        }
      }
      smem.staged[g * 32 + lane] = raw;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(all_lanes, sum, offset);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g < n_groups) {
        held[p][0] = smem.staged[g * 32 + 2 * t];
        held[p][1] = smem.staged[g * 32 + 2 * t + 1];
      }
    }
    __syncthreads();
  } else {
#pragma unroll
    for (int p = 0; p < Passes; ++p) {
      const int g = hw + p * norm_half_warps;
      if (g >= n_groups) continue;
      const int col = g * group + 16 * t;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int c = col + 8 * s;
        uint4 raw = HasResidual ? l2::ld_cached_rw<l2::Evict::first>(x + base + c, pol)
                                : l2::ld_cached<l2::Evict::first>(x + base + c, pol);
        if constexpr (HasResidual) {
          const uint4 yraw = l2::ld_cached<l2::Evict::first>(a.y + base + c, pol);
          const float4* gp = reinterpret_cast<const float4*>(a.gate + std::size_t(mod) * a.stride + c);
          auto* hp = reinterpret_cast<__nv_bfloat162*>(&raw);
          const auto* yp = reinterpret_cast<const __nv_bfloat162*>(&yraw);
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const float4 gv = gp[q];
            const float2 h0 = __bfloat1622float2(hp[2 * q]), y0 = __bfloat1622float2(yp[2 * q]);
            const __nv_bfloat162 n0 = __floats2bfloat162_rn(fmaf(y0.x, gv.x, h0.x), fmaf(y0.y, gv.y, h0.y));
            hp[2 * q] = n0;
            const float2 f0 = __bfloat1622float2(n0);
            sum = fmaf(f0.x, f0.x, sum);
            sum = fmaf(f0.y, f0.y, sum);
            const float2 h1 = __bfloat1622float2(hp[2 * q + 1]), y1 = __bfloat1622float2(yp[2 * q + 1]);
            const __nv_bfloat162 n1 = __floats2bfloat162_rn(fmaf(y1.x, gv.z, h1.x), fmaf(y1.y, gv.w, h1.y));
            hp[2 * q + 1] = n1;
            const float2 f1 = __bfloat1622float2(n1);
            sum = fmaf(f1.x, f1.x, sum);
            sum = fmaf(f1.y, f1.y, sum);
          }
          l2::st16<l2::Evict::first>(x + base + c, raw, pol);
        } else {
          const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 hv = __bfloat1622float2(hp[k]);
            sum = fmaf(hv.x, hv.x, sum);
            sum = fmaf(hv.y, hv.y, sum);
          }
        }
        held[p][s] = raw;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_xor_sync(all_lanes, sum, offset);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
  }
  float total_ss = 0.f;
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) total_ss += warp_sum[w];
  const float inverse = rsqrtf(total_ss / float(cols) + a.eps);

  float v[Passes][16];
  float peak = 0.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * norm_half_warps;
    if (g < n_groups) {
      const int col = g * group + 16 * t;
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int c = col + 8 * s;
        const uint4 wraw = *reinterpret_cast<const uint4*>(a.weight + c);
        const auto* hp = reinterpret_cast<const __nv_bfloat162*>(&held[p][s]);
        const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const float4* shp = reinterpret_cast<const float4*>(row_shift + c);
        const float4* scp = reinterpret_cast<const float4*>(row_scale + c);
        norm_pair4(hp, wp, shp[0], scp[0], inverse, &v[p][8 * s]);
        norm_pair4(hp + 2, wp + 2, shp[1], scp[1], inverse, &v[p][8 * s + 4]);
      }
      rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
      for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
    }
    // Stops ptxas hoisting pass p+1 parameter loads ahead of pass p rotate_group16 (0 spills).
    asm volatile("" : "+f"(peak));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < norm_warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inv_scale = 127.f / top;
  if (tid == 0) scale[index] = top / 127.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * norm_half_warps;
    if (g >= n_groups) continue;
    const std::size_t at = std::size_t(index) * cols + g * group + 16 * t;
    const uint4 packed = make_uint4(
        pack_s8x4_clamped(v[p][0] * inv_scale, v[p][1] * inv_scale, v[p][2] * inv_scale, v[p][3] * inv_scale),
        pack_s8x4_clamped(v[p][4] * inv_scale, v[p][5] * inv_scale, v[p][6] * inv_scale, v[p][7] * inv_scale),
        pack_s8x4_clamped(v[p][8] * inv_scale, v[p][9] * inv_scale, v[p][10] * inv_scale, v[p][11] * inv_scale),
        pack_s8x4_clamped(v[p][12] * inv_scale, v[p][13] * inv_scale, v[p][14] * inv_scale, v[p][15] * inv_scale));
    l2::st16<l2::Evict::first>(codes + at, packed, pol);
  }
}

template <int Passes, int StridedPasses>
void launch_quantize_norm_exact(const NormArgs& a, bool has_residual, __nv_bfloat16* x, int begin, int rows,
                                std::int8_t* codes, float* scale, int cols, cudaStream_t stream) {
  if (has_residual) {
    quantize_norm_rows<Passes, StridedPasses, true><<<rows, norm_warps * 32, 0, stream>>>(a, x, begin, rows, codes, scale, cols);
  } else if constexpr (Passes <= 2) {
    quantize_norm_rows_pair<Passes, StridedPasses><<<div_up(rows, 2), norm_warps * 32, 0, stream>>>(a, x, begin, rows, codes, scale, cols);
  } else {
    quantize_norm_rows<Passes, StridedPasses, false><<<rows, norm_warps * 32, 0, stream>>>(a, x, begin, rows, codes, scale, cols);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_quantize_norm(int n_groups, const NormArgs& a, bool has_residual, __nv_bfloat16* x, int begin, int rows,
                          std::int8_t* codes, float* scale, int cols, cudaStream_t stream) {
  if (n_groups <= norm_warps) {
    launch_quantize_norm_exact<1, 1>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else if (n_groups <= norm_half_warps) {
    launch_quantize_norm_exact<1, 2>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else if (n_groups <= norm_warps * 3) {
    if (!has_residual) {
      quantize_norm_rows_pair_g21<<<div_up(rows, 2), norm_warps * 32, 0, stream>>>(a, x, begin, rows, codes, scale, cols);
      CUDA_CHECK(cudaGetLastError());
    } else {
      launch_quantize_norm_exact<2, 3>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
    }
  } else if (n_groups <= norm_half_warps * 2) {
    launch_quantize_norm_exact<2, 4>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else if (n_groups <= norm_half_warps * 3) {
    launch_quantize_norm_exact<3, 1>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else if (n_groups <= norm_half_warps * 4) {
    launch_quantize_norm_exact<4, 1>(a, has_residual, x, begin, rows, codes, scale, cols, stream);
  } else {
    throw std::runtime_error("int8 quantize_norm: " + std::to_string(cols) + " columns exceed its " + std::to_string(group * norm_half_warps * max_norm_passes));
  }
}

template <class ThreadMap>
struct VisitorGateGather {
  struct Arguments {
    const float* table = nullptr;
    int stride = 0;
    const norm::Range* ranges = nullptr;
    int count = 0, begin = 0;
    const std::int32_t* row_mod = nullptr;
  };
  using Params = Arguments;
  struct SharedStorage {};

  static constexpr int Stages = ThreadMap::Stages;
  static constexpr int vec_bits = ThreadMap::kElementsPerAccess * cutlass::sizeof_bits<float>::value;
  using VecType = cutlass::uint_bit_t<cute::min(128, vec_bits)>;
  static constexpr int VecLength = sizeof(VecType) / sizeof(float);

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) {
    return args;
  }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) {
    return 0;
  }

  CUTLASS_HOST_DEVICE VisitorGateGather() {}
  CUTLASS_HOST_DEVICE VisitorGateGather(Params const& params, SharedStorage const&) : params_ptr(&params) {}

  Params const* params_ptr = nullptr;

  template <class RTensor, class CTensor, class ProblemShape>
  struct Callbacks : cutlass::epilogue::threadblock::EmptyCallbacks {
    CUTLASS_DEVICE Callbacks(RTensor&& r_gate, CTensor&& c_gate, ProblemShape problem_shape, Params const* params_ptr)
        : r_gate(cute::forward<RTensor>(r_gate)), c_gate(cute::forward<CTensor>(c_gate)),
          problem_shape(problem_shape), params_ptr(params_ptr) {}

    RTensor r_gate;
    CTensor c_gate;
    ProblemShape problem_shape;
    Params const* params_ptr;

    CUTLASS_DEVICE void begin_step(int step_idx) {
      using namespace cute;
      clear(r_gate(_, _, _, step_idx % Stages));
      auto coord_v = filter(c_gate(_, _, _, step_idx));
      auto dst_v = filter(r_gate(_, _, _, step_idx % Stages));
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(dst_v); ++i) {
        const auto c = coord_v(i);
        const bool guard = elem_less(c, problem_shape);
        int mod = 0;
        if (guard) {
          const int row = params_ptr->begin + int(get<0>(c));
          mod = norm::find_mod(params_ptr->ranges, params_ptr->count, params_ptr->row_mod, row);
        }
        const void* src = params_ptr->table + std::size_t(mod) * params_ptr->stride + int(get<1>(c));
        cutlass::arch::global_load<VecType, sizeof(VecType)>(dst_v(i), src, guard);
      }
    }

    template <class ElementAccumulator, int FragmentSize>
    CUTLASS_DEVICE auto visit(int iter_idx, int, int, int frg_idx, cutlass::Array<ElementAccumulator, FragmentSize> const&) {
      using namespace cute;
      auto r_frg = recast<cutlass::Array<float, FragmentSize>>(coalesce(r_gate(_, _, _, iter_idx % Stages)));
      return r_frg(frg_idx);
    }
  };

  template <class ProblemShape>
  CUTLASS_DEVICE auto get_callbacks(cutlass::gemm::GemmCoord threadblock_tile_offset, int thread_idx, ProblemShape problem_shape) {
    using namespace cute;
    auto m_dummy = make_tensor(make_gmem_ptr(static_cast<float const*>(nullptr)), problem_shape,
                               make_stride(int64_t(get<1>(problem_shape)), _1{}, int64_t(0)));
    auto t_g_dummy = recast<VecType>(group_modes<3, 6>(ThreadMap::partition(m_dummy, thread_idx, threadblock_tile_offset)));
    auto r_gate = make_tensor<VecType>(make_layout(flatten(make_shape(take<0, 3>(t_g_dummy.shape()), Int<Stages>{}))));
    auto c_id = make_identity_tensor(problem_shape);
    auto c_gate = outer_partition(group_modes<3, 6>(ThreadMap::partition(c_id, thread_idx, threadblock_tile_offset)),
                                  Shape<Int<VecLength>>{}, (_0{}));
    return Callbacks<decltype(r_gate), decltype(c_gate), ProblemShape>(cute::move(r_gate), cute::move(c_gate), problem_shape, params_ptr);
  }
};

struct GemmBase {
  using Output = cutlass::bfloat16_t;
  using Layout = cutlass::layout::RowMajor;
  static constexpr int align = 16;
  static constexpr int align_out = 128 / cutlass::sizeof_bits<Output>::value;
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<Tile, WarpTile, Output, align_out, 1>;
  using Accumulator = cutlass::epilogue::threadblock::VisitorAccFetch;
  using RowScale = cutlass::epilogue::threadblock::VisitorColBroadcast<ThreadMap, float, cute::Stride<cute::_1, cute::_0, int32_t>>;
  using ColumnScale = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, float, cute::Stride<cute::_0, cute::_1, int32_t>>;
  using Bias = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, Output, cute::Stride<cute::_0, cute::_1, int32_t>>;
  using Times = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Plus = cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus, Output, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<ThreadMap, Output, cutlass::FloatRoundStyle::round_to_nearest,
                                                                cute::Stride<int64_t, cute::_1, int64_t>>;
  using ByRow = cutlass::epilogue::threadblock::Sm80EVT<Times, Accumulator, RowScale>;
  using ByColumn = cutlass::epilogue::threadblock::Sm80EVT<Times, ByRow, ColumnScale>;
  using WithBias = cutlass::epilogue::threadblock::Sm80EVT<Plus, ByColumn, Bias>;

  template <class Epilogue, int SwizzleN = 8>
  using AdapterFor = cutlass::gemm::device::GemmUniversalAdapter<typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      std::int8_t, Layout, cutlass::ComplexTransform::kNone, align,
      std::int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, align,
      Output, Layout, align_out, std::int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Tile, WarpTile,
      Instruction, Epilogue, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SwizzleN>, 3,
      cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel>;
};

template <int SwizzleN>
struct Gemm : GemmBase {
  using Epilogue = cutlass::epilogue::threadblock::Sm80EVT<Store, WithBias>;
  using Adapter = AdapterFor<Epilogue, SwizzleN>;
};

struct GemmGate : GemmBase {
  using AuxLoadH = cutlass::epilogue::threadblock::VisitorAuxLoad<ThreadMap, Output, cute::Stride<int64_t, cute::_1, int64_t>>;
  using GateGather = VisitorGateGather<ThreadMap>;
  using MulAdd = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiply_add, Output, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using Fused = cutlass::epilogue::threadblock::Sm80EVT<MulAdd, WithBias, GateGather, AuxLoadH>;
  using Epilogue = cutlass::epilogue::threadblock::Sm80EVT<Store, Fused>;
  using Adapter = AdapterFor<Epilogue, 8>;
};

struct DualSwiGLU {
  using Tile = cutlass::gemm::GemmShape<128, 256, 64>;
  using WarpTile = cutlass::gemm::GemmShape<64, 64, 64>;
  using Instruction = cutlass::gemm::GemmShape<16, 8, 32>;
  using DefaultMma = cutlass::gemm::threadblock::DefaultMma<
      std::int8_t, cutlass::layout::RowMajor, 16,
      std::int8_t, cutlass::layout::ColumnMajor, 16,
      std::int32_t, cutlass::layout::RowMajor,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, WarpTile, Instruction, 3, cutlass::arch::OpMultiplyAddSaturate>;
  using IteratorA = typename DefaultMma::IteratorA;
  using IteratorB = typename DefaultMma::IteratorB;
  using Mma = typename DefaultMma::ThreadblockMma;
  using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;

  static_assert(IteratorB::ThreadMap::Iterations::kContiguous == 1, "expected contiguous-1 B thread map");
  static_assert(IteratorB::ThreadMap::Delta::kStrided * IteratorB::ThreadMap::Iterations::kStrided == 32,
                "expected 32-col warp-raked B map so no thread straddles the 128-col gate/up split");

  static constexpr int epi_stride = 132;  // 128 + 4 float padding eliminates shared-memory bank conflicts
  struct EpiStorage {
    float gate[32][epi_stride];
    float up[32][epi_stride];
  };
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    EpiStorage epi;
  };
  static_assert(sizeof(EpiStorage) <= sizeof(typename Mma::SharedStorage), "epilogue must reuse mainloop smem");
};

__global__ void __launch_bounds__(256, 1)
dual_swiglu_kernel(int m, int h, int k,
                   const std::int8_t* __restrict__ a, const float* __restrict__ x_scale,
                   const std::int8_t* __restrict__ w, const float* __restrict__ w_scale,
                   const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ y,
                   int swizzle_log_tile) {
  extern __shared__ std::byte smem_raw[];
  auto& smem = *reinterpret_cast<DualSwiGLU::SharedStorage*>(smem_raw);

  DualSwiGLU::Swizzle swizzle;
  const cutlass::gemm::GemmCoord tile = swizzle.get_tile_offset(swizzle_log_tile);
  const int bm = tile.m(), bn = tile.n();
  if (bm * 128 >= m || bn * 128 >= h) return;

  const int tid = threadIdx.x;
  const int warp = __shfl_sync(all_lanes, tid / 32, 0);
  const int lane = tid & 31;

  DualSwiGLU::IteratorA::Params params_a{cutlass::layout::RowMajor(k)};
  DualSwiGLU::IteratorB::Params params_b{cutlass::layout::ColumnMajor(k)};
  DualSwiGLU::IteratorA iter_a(params_a, const_cast<std::int8_t*>(a), cutlass::MatrixCoord(m, k), tid,
                               cutlass::MatrixCoord(bm * 128, 0));
  const int c0_b = DualSwiGLU::IteratorB::ThreadMap::initial_offset(tid).strided();
  const std::int8_t* ptr_b = c0_b >= 128 ? (w + std::int64_t(h - 128) * k) : w;
  DualSwiGLU::IteratorB iter_b(params_b, const_cast<std::int8_t*>(ptr_b), cutlass::MatrixCoord(k, 2 * h), tid,
                               cutlass::MatrixCoord(0, bn * 128));

  DualSwiGLU::Mma mma(smem.main_loop, tid, warp, lane);
  DualSwiGLU::Mma::FragmentC accum;
  accum.clear();
  mma((k + 63) / 64, accum, iter_a, iter_b, accum);
  __syncthreads();

  const int wm = warp & 1, wn = warp >> 1, is_up = wn >> 1;
  const int g = lane >> 2, t = lane & 3;
  const int m_base = bm * 128 + wm * 64;
  const int n_base = is_up * h + bn * 128 + (wn & 1) * 64;
  float (*dst_tile)[DualSwiGLU::epi_stride] = is_up ? smem.epi.up : smem.epi.gate;

  float ws0[8], ws1[8], b0[8], b1[8];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int col = n_base + ni * 8 + 2 * t;
    const float2 ws = *reinterpret_cast<const float2*>(w_scale + col);
    ws0[ni] = ws.x, ws1[ni] = ws.y;
    if (bias) {
      const float2 bp = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col));
      b0[ni] = bp.x, b1[ni] = bp.y;
    } else {
      b0[ni] = 0.f, b1[ni] = 0.f;
    }
  }

  const std::int32_t* acc = reinterpret_cast<const std::int32_t*>(accum.data());
  const int row_in_step = tid >> 4, col_vec = (tid & 15) * 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m_base + mi * 16 + g, r1 = r0 + 8;
    const float xs0 = r0 < m ? x_scale[r0] : 0.f;
    const float xs1 = r1 < m ? x_scale[r1] : 0.f;
    const int r0_loc = wm * 16 + g, r1_loc = r0_loc + 8;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c_loc = (wn & 1) * 64 + ni * 8 + 2 * t;
      const std::int32_t* d = acc + (mi + ni * 4) * 4;
      *reinterpret_cast<float2*>(&dst_tile[r0_loc][c_loc]) = {float(d[0]) * xs0 * ws0[ni] + b0[ni],
                                                              float(d[1]) * xs0 * ws1[ni] + b1[ni]};
      *reinterpret_cast<float2*>(&dst_tile[r1_loc][c_loc]) = {float(d[2]) * xs1 * ws0[ni] + b0[ni],
                                                              float(d[3]) * xs1 * ws1[ni] + b1[ni]};
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const int r_loc = w * 16 + row_in_step;
      const int r_glob = bm * 128 + w * 64 + mi * 16 + row_in_step;
      if (r_glob < m) {
        const float4 g0 = *reinterpret_cast<const float4*>(&smem.epi.gate[r_loc][col_vec]);
        const float4 g1 = *reinterpret_cast<const float4*>(&smem.epi.gate[r_loc][col_vec + 4]);
        const float4 u0 = *reinterpret_cast<const float4*>(&smem.epi.up[r_loc][col_vec]);
        const float4 u1 = *reinterpret_cast<const float4*>(&smem.epi.up[r_loc][col_vec + 4]);
        uint4 vo;
        __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
        po[0] = __floats2bfloat162_rn(__fdividef(g0.x, 1.f + __expf(-g0.x)) * u0.x,
                                      __fdividef(g0.y, 1.f + __expf(-g0.y)) * u0.y);
        po[1] = __floats2bfloat162_rn(__fdividef(g0.z, 1.f + __expf(-g0.z)) * u0.z,
                                      __fdividef(g0.w, 1.f + __expf(-g0.w)) * u0.w);
        po[2] = __floats2bfloat162_rn(__fdividef(g1.x, 1.f + __expf(-g1.x)) * u1.x,
                                      __fdividef(g1.y, 1.f + __expf(-g1.y)) * u1.y);
        po[3] = __floats2bfloat162_rn(__fdividef(g1.z, 1.f + __expf(-g1.z)) * u1.z,
                                      __fdividef(g1.w, 1.f + __expf(-g1.w)) * u1.w);
        l2::st16<l2::Evict::first>(y + std::size_t(r_glob) * h + bn * 128 + col_vec, vo, l2::policy<l2::Evict::first>());
      }
    }
    if (mi < 3) __syncthreads();
  }
}

template <class Adapter>
void run_gemm(const typename Adapter::Arguments& args, cudaStream_t stream, const char* what) {
  Adapter gemm;
  if (const cutlass::Status status = gemm.can_implement(args); status != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string(what) + ": " + cutlassGetStatusString(status));
  if (const cutlass::Status run = gemm(args, nullptr, stream); run != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string(what) + ": " + cutlassGetStatusString(run));
  CUDA_CHECK(cudaGetLastError());
}

// ---- Blackwell sm_110 tcgen05 INT8 GEMM via cuBLASLt + vectorized epilogues ----
constexpr std::size_t k_lt_i32_elems = std::size_t(128) << 20;  // 512 MiB reusable int32 scratch

__global__ void epi_bf16_kernel(const std::int32_t* __restrict__ acc, const float* __restrict__ xs,
                                const float* __restrict__ ws, const __nv_bfloat16* __restrict__ bias,
                                __nv_bfloat16* __restrict__ y, int M, int N) {
  const std::size_t idx = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  const std::size_t total = std::size_t(M) * N;
  if (idx + 3 >= total) return;
  const int r = int(idx / N);
  const int c = int(idx - std::size_t(r) * N);
  const float xsc = xs[r];
  const ::int4 a = *reinterpret_cast<const ::int4*>(acc + idx);
  const float4 wsc = *reinterpret_cast<const float4*>(ws + c);
  float v0 = float(a.x) * xsc * wsc.x;
  float v1 = float(a.y) * xsc * wsc.y;
  float v2 = float(a.z) * xsc * wsc.z;
  float v3 = float(a.w) * xsc * wsc.w;
  if (bias) {
    const uint2 b = *reinterpret_cast<const uint2*>(bias + c);
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
    v0 += b0.x; v1 += b0.y; v2 += b1.x; v3 += b1.y;
  }
  const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
  *reinterpret_cast<uint2*>(y + idx) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

__global__ void epi_gate_kernel(const std::int32_t* __restrict__ acc, const float* __restrict__ xs,
                                const float* __restrict__ ws, const __nv_bfloat16* __restrict__ bias,
                                const float* __restrict__ table, int stride, const norm::Range* ranges, int count,
                                const std::int32_t* row_mod, int begin_row, __nv_bfloat16* __restrict__ h_at,
                                int M, int N) {
  const std::size_t idx = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  const std::size_t total = std::size_t(M) * N;
  if (idx + 3 >= total) return;
  const int r = int(idx / N);
  const int c = int(idx - std::size_t(r) * N);
  const float xsc = xs[r];
  const ::int4 a = *reinterpret_cast<const ::int4*>(acc + idx);
  const float4 wsc = *reinterpret_cast<const float4*>(ws + c);
  float v0 = float(a.x) * xsc * wsc.x;
  float v1 = float(a.y) * xsc * wsc.y;
  float v2 = float(a.z) * xsc * wsc.z;
  float v3 = float(a.w) * xsc * wsc.w;
  if (bias) {
    const uint2 b = *reinterpret_cast<const uint2*>(bias + c);
    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
    v0 += b0.x; v1 += b0.y; v2 += b1.x; v3 += b1.y;
  }
  const int mod = norm::find_mod(ranges, count, row_mod, begin_row + r);
  const float4 gv = *reinterpret_cast<const float4*>(table + std::size_t(mod) * stride + c);
  const uint2 hraw = *reinterpret_cast<const uint2*>(h_at + idx);
  const float2 h0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hraw.x));
  const float2 h1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hraw.y));
  const __nv_bfloat162 o0 = __floats2bfloat162_rn(fmaf(v0, gv.x, h0.x), fmaf(v1, gv.y, h0.y));
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(fmaf(v2, gv.z, h1.x), fmaf(v3, gv.w, h1.y));
  *reinterpret_cast<uint2*>(h_at + idx) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

__global__ void epi_swiglu_kernel(const std::int32_t* __restrict__ acc, const float* __restrict__ xs,
                                  const float* __restrict__ ws, const __nv_bfloat16* __restrict__ bias,
                                  __nv_bfloat16* __restrict__ y, int M, int H) {
  const std::size_t idx = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  const std::size_t total = std::size_t(M) * H;
  if (idx + 3 >= total) return;
  const int r = int(idx / H);
  const int c = int(idx - std::size_t(r) * H);
  const std::size_t row_off = std::size_t(r) * (2 * H);
  const float xsc = xs[r];
  const ::int4 ag = *reinterpret_cast<const ::int4*>(acc + row_off + c);
  const ::int4 au = *reinterpret_cast<const ::int4*>(acc + row_off + H + c);
  const float4 wsg = *reinterpret_cast<const float4*>(ws + c);
  const float4 wsu = *reinterpret_cast<const float4*>(ws + H + c);
  float g0 = float(ag.x) * xsc * wsg.x, g1 = float(ag.y) * xsc * wsg.y;
  float g2 = float(ag.z) * xsc * wsg.z, g3 = float(ag.w) * xsc * wsg.w;
  float u0 = float(au.x) * xsc * wsu.x, u1 = float(au.y) * xsc * wsu.y;
  float u2 = float(au.z) * xsc * wsu.z, u3 = float(au.w) * xsc * wsu.w;
  if (bias) {
    const uint2 bg = *reinterpret_cast<const uint2*>(bias + c);
    const uint2 bu = *reinterpret_cast<const uint2*>(bias + H + c);
    const float2 bg0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bg.x));
    const float2 bg1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bg.y));
    const float2 bu0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
    const float2 bu1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
    g0 += bg0.x; g1 += bg0.y; g2 += bg1.x; g3 += bg1.y;
    u0 += bu0.x; u1 += bu0.y; u2 += bu1.x; u3 += bu1.y;
  }
  const __nv_bfloat162 o0 = __floats2bfloat162_rn(__fdividef(g0, 1.f + __expf(-g0)) * u0,
                                                  __fdividef(g1, 1.f + __expf(-g1)) * u1);
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(__fdividef(g2, 1.f + __expf(-g2)) * u2,
                                                  __fdividef(g3, 1.f + __expf(-g3)) * u3);
  *reinterpret_cast<uint2*>(y + idx) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
}

template <int Passes>
__global__ void __launch_bounds__(warps * 32)
epi_swiglu_convrot_quant_kernel(const std::int32_t* __restrict__ acc, const float* __restrict__ xs,
                                const float* __restrict__ ws, const __nv_bfloat16* __restrict__ bias,
                                std::int8_t* __restrict__ out_codes, float* __restrict__ out_scale, int H) {
  constexpr int k_hw = warps * 2;
  __shared__ float warp_peak[warps];
  __shared__ float scratch[k_hw * smem_group_stride];
  const int row = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, n_groups = H / group;
  const int sub = lane >> 4, t = lane & 15, hw = warp * 2 + sub;
  const unsigned half_mask = sub == 0 ? 0x0000ffffu : 0xffff0000u;
  float* sm = scratch + hw * smem_group_stride;
  const float xsc = xs[row];
  const std::size_t acc_row = std::size_t(row) * (2 * H);

  float v[Passes][16];
  float peak = 0.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g >= n_groups) continue;
    const int col0 = g * group + 16 * t;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int c = col0 + 4 * q;
      const ::int4 ag = *reinterpret_cast<const ::int4*>(acc + acc_row + c);
      const ::int4 au = *reinterpret_cast<const ::int4*>(acc + acc_row + H + c);
      const float4 wsg = *reinterpret_cast<const float4*>(ws + c);
      const float4 wsu = *reinterpret_cast<const float4*>(ws + H + c);
      float g0 = float(ag.x) * xsc * wsg.x, g1 = float(ag.y) * xsc * wsg.y;
      float g2 = float(ag.z) * xsc * wsg.z, g3 = float(ag.w) * xsc * wsg.w;
      float u0 = float(au.x) * xsc * wsu.x, u1 = float(au.y) * xsc * wsu.y;
      float u2 = float(au.z) * xsc * wsu.z, u3 = float(au.w) * xsc * wsu.w;
      if (bias) {
        const uint2 bg = *reinterpret_cast<const uint2*>(bias + c);
        const uint2 bu = *reinterpret_cast<const uint2*>(bias + H + c);
        const float2 bg0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bg.x));
        const float2 bg1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bg.y));
        const float2 bu0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.x));
        const float2 bu1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bu.y));
        g0 += bg0.x; g1 += bg0.y; g2 += bg1.x; g3 += bg1.y;
        u0 += bu0.x; u1 += bu0.y; u2 += bu1.x; u3 += bu1.y;
      }
      v[p][4 * q + 0] = __fdividef(g0, 1.f + __expf(-g0)) * u0;
      v[p][4 * q + 1] = __fdividef(g1, 1.f + __expf(-g1)) * u1;
      v[p][4 * q + 2] = __fdividef(g2, 1.f + __expf(-g2)) * u2;
      v[p][4 * q + 3] = __fdividef(g3, 1.f + __expf(-g3)) * u3;
    }
    rotate_group16(v[p], sm, t, half_mask);
#pragma unroll
    for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[p][j]));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) peak = fmaxf(peak, __shfl_xor_sync(all_lanes, peak, offset));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();
  for (int w = 0; w < warps; ++w) peak = fmaxf(peak, warp_peak[w]);
  const float top = fmaxf(peak, 1e-30f), inverse = 127.f / top;
  if (threadIdx.x == 0) out_scale[row] = top / 127.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = hw + p * k_hw;
    if (g >= n_groups) continue;
    const std::size_t at = std::size_t(row) * H + g * group + 16 * t;
    std::int8_t out[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      out[j] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rintf(v[p][j] * inverse))));
    }
    l2::st16<l2::Evict::first>(out_codes + at, *reinterpret_cast<const uint4*>(out), l2::policy<l2::Evict::first>());
  }
}

template <int Passes = 1>
void launch_epi_swiglu_quant(int passes, const std::int32_t* acc, const float* xs, const float* ws,
                             const __nv_bfloat16* bias, std::int8_t* codes, float* scale, int rows, int H,
                             cudaStream_t stream) {
  if (passes <= Passes) {
    epi_swiglu_convrot_quant_kernel<Passes><<<rows, warps * 32, 0, stream>>>(acc, xs, ws, bias, codes, scale, H);
    CUDA_CHECK(cudaGetLastError());
  } else if constexpr (Passes < max_passes) {
    launch_epi_swiglu_quant<Passes + 1>(passes, acc, xs, ws, bias, codes, scale, rows, H, stream);
  }
}

struct LtInt8Plan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool ok = false;
};

struct LtInt8State {
  std::mutex mu;
  cublasLtHandle_t lt = nullptr;
  std::int32_t* scratch = nullptr;
  bool init_failed = false;
  std::map<std::tuple<int, int, int>, LtInt8Plan> plans;

  bool ensure_ready(bool is_capturing) {
    if (lt && scratch) return true;
    if (init_failed || is_capturing) return false;
    if (!lt && cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) { init_failed = true; return false; }
    if (!scratch && cudaMalloc(&scratch, k_lt_i32_elems * sizeof(std::int32_t)) != cudaSuccess) {
      (void)cudaGetLastError();
      init_failed = true;
      return false;
    }
    return true;
  }

  const LtInt8Plan* get_plan(int m, int n, int k, bool is_capturing) {
    const auto key = std::make_tuple(m, n, k);
    auto it = plans.find(key);
    if (it != plans.end()) return it->second.ok ? &it->second : nullptr;
    if (is_capturing) return nullptr;
    LtInt8Plan p;
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur[8]{};
    int found = 0;
    std::size_t ws = 0;
    bool ok = cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32I, CUDA_R_32I) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.la, CUDA_R_8I, k, n, k) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.lb, CUDA_R_8I, k, m, k) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.lc, CUDA_R_32I, n, m, n) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.la, p.lb, p.lc, p.lc, pref, 8, heur, &found) == CUBLAS_STATUS_SUCCESS &&
              found > 0 && heur[0].state == CUBLAS_STATUS_SUCCESS;
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (ok) { p.algo = heur[0].algo; p.ok = true; }
    auto [ins, _] = plans.emplace(key, p);
    return ins->second.ok ? &ins->second : nullptr;
  }
};

LtInt8State& lt_i8_state() {
  static LtInt8State st;
  return st;
}

template <class RunEpi>
bool try_lt_int8_chunked(const Coded& x, const Weight& w, cudaStream_t stream, RunEpi&& run_epi) {
  const int m = x.rows, n = w.rows, k = w.cols;
  if (m < 1 || (n & 3) != 0 || (k & 15) != 0) return false;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  const bool is_capturing = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
  auto& st = lt_i8_state();
  std::lock_guard<std::mutex> lock(st.mu);
  if (!st.ensure_ready(is_capturing)) return false;
  const int max_rows = std::max(4, int((k_lt_i32_elems / std::size_t(n)) & ~std::size_t(255)));
  const int32_t alpha = 1, beta = 0;
  for (int r0 = 0; r0 < m; r0 += max_rows) {
    const int len = std::min(max_rows, m - r0);
    const LtInt8Plan* p = st.get_plan(len, n, k, is_capturing);
    if (!p) return false;
    const std::int8_t* x_ptr = static_cast<const std::int8_t*>(x.codes) + std::size_t(r0) * k;
    if (cublasLtMatmul(st.lt, p->op, &alpha, w.codes, p->la, x_ptr, p->lb, &beta, st.scratch, p->lc, st.scratch, p->lc,
                       &p->algo, nullptr, 0, stream) != CUBLAS_STATUS_SUCCESS)
      return false;
    run_epi(st.scratch, r0, len);
  }
  return true;
}

}

namespace int8 {

std::size_t coded_bytes(Input, int rows, int cols) {
  return round_up(std::size_t(rows) * cols, 256) + round_up(std::size_t(rows) * sizeof(float), 256);
}

CodedBuf coded_at(void* memory, int rows, int cols) {
  auto* codes = static_cast<std::int8_t*>(memory);
  auto* scale = reinterpret_cast<float*>(codes + round_up(std::size_t(rows) * cols, 256));
  return {.codes = codes, .scale = scale, .rows = rows, .cols = cols};
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream) {
  const CodedBuf out = coded_at(memory, rows, cols);
  quantize_to(Activations{input, x}, out.codes, out.scale, rows, cols, false, 0, stream);
  return out.view();
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory, cudaStream_t stream) {
  if (cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(cols) + " columns are not a multiple of " + std::to_string(group));
  for (const void* p : {static_cast<const void*>(x), static_cast<const void*>(norm.weight), static_cast<const void*>(norm.shift),
                        static_cast<const void*>(norm.scale)})
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 quantize_norm: rows and tables must be 16-byte aligned");
  if (norm.residual) {
    for (const void* p : {static_cast<const void*>(norm.residual->y), static_cast<const void*>(norm.residual->gate)})
      if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 quantize_norm: residual rows and gate must be 16-byte aligned");
  }
  if (norm.stride % 8 != 0) throw std::invalid_argument("int8 quantize_norm: the table stride must be a multiple of 8");
  const CodedBuf out = coded_at(memory, rows, cols);
  if (rows > 0) {
    const NormArgs args{.weight = norm.weight, .eps = norm.eps, .shift = norm.shift, .scale = norm.scale,
                        .gate = norm.residual ? norm.residual->gate : nullptr, .y = norm.residual ? norm.residual->y : nullptr,
                        .stride = norm.stride, .count = norm.count, .ranges = norm.ranges, .row_mod = norm.row_mod};
    const int n_groups = cols / group;
    launch_quantize_norm(n_groups, args, norm.residual.has_value(), x, begin, rows, out.codes, out.scale, cols, stream);
  }
  return out.view();
}

template <int SwizzleN>
void launch_multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  using G = Gemm<SwizzleN>;
  using Epilogue = typename G::Epilogue;
  const int m = x.rows, n = w.rows, k = w.cols;
  typename Epilogue::Arguments epilogue{
      {{{{}, {const_cast<float*>(x.scale), 0.f, {cute::_1{}, cute::_0{}, m}}, {}}, {w.scale, 0.f, {cute::_0{}, cute::_1{}, n}}, {}},
       {const_cast<typename G::Output*>(reinterpret_cast<const typename G::Output*>(w.bias)), typename G::Output(0), {cute::_0{}, cute::_1{}, n}},
       {}},
      {reinterpret_cast<typename G::Output*>(y), {int64_t(n), cute::_1{}, int64_t(m) * n}}};
  const typename G::Adapter::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, epilogue, x.codes, w.codes,
                                            nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
  run_gemm<typename G::Adapter>(args, stream, "int8 multiply");
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (x.rows == 0) return;
  if (try_lt_int8_chunked(x, w, stream, [&](const std::int32_t* acc, int r0, int len) {
        const std::size_t n4 = (std::size_t(len) * w.rows) / 4;
        epi_bf16_kernel<<<unsigned((n4 + 255) / 256), 256, 0, stream>>>(
            acc, x.scale + r0, w.scale, w.bias, y + std::size_t(r0) * w.rows, len, w.rows);
        CUDA_CHECK(cudaGetLastError());
      }))
    return;
  // GPUs with < 32 MiB L2 use Swizzle<4> for tall M >= 8192 to avoid L2 thrash; bit-identical to Swizzle<8>.
  if (device_l2_bytes() < (32ull << 20) && x.rows >= 8192) launch_multiply<4>(x, w, y, stream);
  else launch_multiply<8>(x, w, y, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_gate: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 8 != 0 || gate.stride % 8 != 0) throw std::invalid_argument("int8 multiply_gate: width and table stride must be multiples of 8");
  for (const void* p : {static_cast<const void*>(gate.h), static_cast<const void*>(gate.table)})
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) throw std::invalid_argument("int8 multiply_gate: h and table must be 16-byte aligned");
  if (x.rows == 0) return;
  if (try_lt_int8_chunked(x, w, stream, [&](const std::int32_t* acc, int r0, int len) {
        const std::size_t n4 = (std::size_t(len) * w.rows) / 4;
        epi_gate_kernel<<<unsigned((n4 + 255) / 256), 256, 0, stream>>>(
            acc, x.scale + r0, w.scale, w.bias, gate.table, gate.stride, gate.ranges, gate.count, gate.row_mod,
            gate.begin + r0, gate.h + std::size_t(gate.begin + r0) * w.rows, len, w.rows);
        CUDA_CHECK(cudaGetLastError());
      }))
    return;
  using Epilogue = GemmGate::Epilogue;
  const int m = x.rows, n = w.rows, k = w.cols;
  auto* h_at = reinterpret_cast<GemmGate::Output*>(gate.h + std::size_t(gate.begin) * n);
  const cute::Stride<int64_t, cute::_1, int64_t> h_stride{int64_t(n), cute::_1{}, int64_t(m) * n};
  Epilogue::Arguments epilogue{
      {{{{{}, {const_cast<float*>(x.scale), 0.f, {cute::_1{}, cute::_0{}, m}}, {}}, {w.scale, 0.f, {cute::_0{}, cute::_1{}, n}}, {}},
        {const_cast<GemmGate::Output*>(reinterpret_cast<const GemmGate::Output*>(w.bias)), GemmGate::Output(0), {cute::_0{}, cute::_1{}, n}},
        {}},
       {gate.table, gate.stride, gate.ranges, gate.count, gate.begin, gate.row_mod},
       {h_at, GemmGate::Output(0), h_stride},
       {}},
      {h_at, h_stride}};
  const GemmGate::Adapter::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, epilogue, x.codes, w.codes,
                                          nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
  run_gemm<GemmGate::Adapter>(args, stream, "int8 multiply_gate");
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  if (x.cols != w.cols) throw std::runtime_error("int8 multiply_swiglu: activations have " + std::to_string(x.cols) + " columns, the weight " + std::to_string(w.cols));
  if (w.rows % 256 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight rows must be a multiple of 256");
  if (w.cols % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: weight cols must be a multiple of 16");
  if (reinterpret_cast<std::uintptr_t>(y) % 16 != 0) throw std::invalid_argument("int8 multiply_swiglu: output must be 16-byte aligned");
  if (x.rows == 0) return;
  const int m = x.rows, h = w.rows / 2, k = w.cols;
  if (try_lt_int8_chunked(x, w, stream, [&](const std::int32_t* acc, int r0, int len) {
        const std::size_t n4 = (std::size_t(len) * h) / 4;
        epi_swiglu_kernel<<<unsigned((n4 + 255) / 256), 256, 0, stream>>>(
            acc, x.scale + r0, w.scale, w.bias, y + std::size_t(r0) * h, len, h);
        CUDA_CHECK(cudaGetLastError());
      }))
    return;
  constexpr std::size_t smem_bytes = sizeof(DualSwiGLU::SharedStorage);
  kernels::configure_smem<dual_swiglu_kernel>(int(smem_bytes));
  DualSwiGLU::Swizzle swizzle;
  const cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape({m, h, k}, {128, 128, 64}, 1);
  const dim3 grid = swizzle.get_grid_shape(grid_shape);
  const int log_tile = swizzle.get_log_tile(grid_shape);
  dual_swiglu_kernel<<<grid, 256, smem_bytes, stream>>>(m, h, k, static_cast<const std::int8_t*>(x.codes), x.scale,
                                                        static_cast<const std::int8_t*>(w.codes), w.scale, w.bias, y, log_tile);
  CUDA_CHECK(cudaGetLastError());
}

bool try_multiply_swiglu_quantize(const Coded& x, const Weight& w, void* fc2_ws_mem, Coded& out, cudaStream_t stream) {
  if (x.cols != w.cols || x.rows == 0 || (w.rows % 512) != 0 || (w.cols % 16) != 0) return false;
  const int h = w.rows / 2;
  const int n_groups = h / group;
  const int passes = (n_groups + half_warps - 1) / half_warps;
  if (passes < 1 || passes > max_passes) return false;
  const CodedBuf buf = coded_at(fc2_ws_mem, x.rows, h);
  if (!try_lt_int8_chunked(x, w, stream, [&](const std::int32_t* acc, int r0, int len) {
        launch_epi_swiglu_quant(passes, acc, x.scale + r0, w.scale, w.bias, buf.codes + std::size_t(r0) * h,
                                buf.scale + r0, len, h, stream);
      }))
    return false;
  out = buf.view();
  return true;
}

void quantize_weight(const float* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream) {
  quantize_to(Weights{w}, static_cast<std::int8_t*>(out.codes), out.scale, out.rows, out.cols, seed.has_value(), seed.value_or(0), stream);
}

void dequantize_weight(const Weight& w, float* out, cudaStream_t stream) {
  if (w.cols % group != 0) throw std::runtime_error("int8 rows: " + std::to_string(w.cols) + " columns are not a multiple of " + std::to_string(group));
  if (w.rows == 0) return;
  dequantize_rows<<<w.rows, warps * 32, 0, stream>>>(static_cast<const std::int8_t*>(w.codes), w.scale, out, w.cols);
  CUDA_CHECK(cudaGetLastError());
}

}

}
