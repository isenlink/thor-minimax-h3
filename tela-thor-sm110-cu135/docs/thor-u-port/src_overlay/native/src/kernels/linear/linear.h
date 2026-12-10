#pragma once

#include "kernels/norm/norm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace h3::linear {

enum class Format : std::uint8_t {
  int8,
  bf16,
  int4,
  nvfp4,
};
inline constexpr std::pair<std::string_view, Format> format_names[] = {
    {"int8", Format::int8}, {"bf16", Format::bf16}, {"int4", Format::int4}, {"nvfp4", Format::nvfp4}};

enum class Path : std::uint8_t { base, w4a8 };
inline constexpr std::pair<std::string_view, Path> path_names[] = {{"base", Path::base}, {"w4a8", Path::w4a8}};

inline constexpr bool is_quantized(Format format) {
  return format == Format::int8 || format == Format::int4 || format == Format::nvfp4;
}

struct Weight {
  void* codes = nullptr;
  float* scale = nullptr;
  const __nv_bfloat16* bias = nullptr;
  int rows = 0, cols = 0;

  const __half* w_scale = nullptr;
  const __nv_bfloat16* lora_up = nullptr;
  const __nv_bfloat16* lora_down = nullptr;
  const __nv_bfloat16* smooth_scale = nullptr;
  int rank = 0;
  int group_size = 0;
  const std::uint8_t* block_scale = nullptr;
  int hadamard = 0;
};

enum class Input : std::uint8_t {
  plain,
  swiglu,
};

struct Coded {
  const void* codes = nullptr;
  const float* scale = nullptr;
  int rows = 0, cols = 0;

  const __half* group_scale = nullptr;
  const __nv_bfloat16* lora_t = nullptr;
  int scale_stride = 0;
  int rank = 0;
  int group_size = 0;
  const std::uint8_t* block_scale = nullptr;
  int hadamard = 0;
};

struct Residual {
  const __nv_bfloat16* y = nullptr;
  const float* gate = nullptr;
};
struct Norm {
  const __nv_bfloat16* weight = nullptr;
  float eps = 0;
  const float *shift = nullptr, *scale = nullptr;
  int stride = 0;
  const norm::Range* ranges = nullptr;
  int count = 0;
  std::optional<Residual> residual;
  const std::int32_t* row_mod = nullptr;
};

struct Gate {
  __nv_bfloat16* h = nullptr;
  const float* table = nullptr;
  int stride = 0;
  const norm::Range* ranges = nullptr;
  int count = 0, begin = 0;
  const std::int32_t* row_mod = nullptr;
};

struct SwiGLUBranch {
  const __nv_bfloat16* mid = nullptr;
  const __nv_bfloat16* up = nullptr;
  int rank = 0;
};

std::size_t weight_bytes(Format format, int rows, int cols);
std::size_t coded_bytes(Format format, Input input, int rows, int cols, Path path = Path::base);
Coded quantize(Format format, Path path, Input input, const __nv_bfloat16* x, int rows, int cols, void* memory,
               cudaStream_t stream, const Weight* w = nullptr);

Coded quantize_norm(Format format, Path path, const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory,
                    cudaStream_t stream, const Weight* w = nullptr, __nv_bfloat16* smooth_out = nullptr);

void multiply(Format format, Path path, const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);

void multiply_gate(Format format, Path path, const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);

void multiply_swiglu(Format format, Path path, const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);

void quantize_weight(Format format, const float* w, std::optional<std::uint64_t> seed, const Weight& out,
                     cudaStream_t stream);
void dequantize_weight(Format format, const Weight& w, float* out, cudaStream_t stream);

namespace int8 {

struct CodedBuf {
  std::int8_t* codes = nullptr;
  float* scale = nullptr;
  int rows = 0, cols = 0;
  Coded view() const { return {codes, scale, rows, cols}; }
};
std::size_t coded_bytes(Input input, int rows, int cols);
CodedBuf coded_at(void* memory, int rows, int cols);
Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream);
Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory, cudaStream_t stream);
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
bool try_multiply_swiglu_quantize(const Coded& x, const Weight& w, void* fc2_ws_mem, Coded& out, cudaStream_t stream);
void quantize_weight(const float* w, std::optional<std::uint64_t> seed, const Weight& out, cudaStream_t stream);
void dequantize_weight(const Weight& w, float* out, cudaStream_t stream);
}

namespace bf16 {
std::size_t coded_bytes(Input input, int rows, int cols);
Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream);
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void quantize_weight(const float* w, const Weight& out, cudaStream_t stream);
void dequantize_weight(const Weight& w, float* out, cudaStream_t stream);
}

namespace int4 {
inline constexpr int max_rank = 64;
inline constexpr int default_rank = 32;
inline constexpr int default_group_size = 256;

std::size_t weight_bytes(int rows, int cols, int rank = default_rank, int group = default_group_size);
Weight place_weight(void* memory, int rows, int cols, int rank = default_rank, int group = default_group_size);

void prepare_weight(const __half* w_scale_nk, const __nv_bfloat16* lora_down_raw, const __nv_bfloat16* smooth_scale,
                    const Weight& out, cudaStream_t stream);

std::size_t coded_bytes(Input input, int rows, int cols, int rank = max_rank, int group = 64);
Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory, cudaStream_t stream);
Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w, void* memory,
                    __nv_bfloat16* smooth_out, cudaStream_t stream);
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);

Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream,
                               const SwiGLUBranch* branches = nullptr, int branch_count = 0,
                               __nv_bfloat16* act_out = nullptr);

void quantize_residual_weight(const float* residual, int rows, int cols, float clip_ratio, std::uint8_t* q_weight,
                              __half* w_scale_nk, cudaStream_t stream, int group = default_group_size);
void add_dequant_residual_weight(float* residual, int rows, int cols, const std::uint8_t* q_weight,
                                 const __half* w_scale_nk, cudaStream_t stream, int group = default_group_size);
}

namespace w4a8 {

std::size_t coded_bytes(Input input, int rows, int cols, int rank = int4::max_rank, int group = 64);
Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory, cudaStream_t stream);
Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w, void* memory,
                    __nv_bfloat16* smooth_out, cudaStream_t stream);
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);
Coded multiply_swiglu_quantize(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                               void* scratch_f32, cudaStream_t stream,
                               const SwiGLUBranch* branches = nullptr, int branch_count = 0,
                               __nv_bfloat16* act_out = nullptr);
}

namespace nvfp4 {
std::size_t weight_bytes(int rows, int cols, bool has_smooth = false);
Weight place_weight(void* memory, int rows, int cols, int hadamard = 0, bool has_smooth = false);
std::size_t coded_bytes(Input input, int rows, int cols, Path path = Path::base);
Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream,
               int hadamard = 0, const __nv_bfloat16* smooth_scale = nullptr, Path path = Path::base);
Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory,
                    cudaStream_t stream, int hadamard = 0, const __nv_bfloat16* smooth_scale = nullptr,
                    Path path = Path::base);
void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, Path path = Path::base);
void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream, Path path = Path::base);
void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream, Path path = Path::base,
                     const SwiGLUBranch* branches = nullptr, int branch_count = 0);
void quantize_weight(const float* w, const Weight& out, cudaStream_t stream, bool search_4over6 = true);
void calibrate_weight(const float* w, const __nv_bfloat16* x_rms, const Weight& out, cudaStream_t stream);
void dequantize_weight(const Weight& w, float* out, cudaStream_t stream);
void pack_weight_scales(const std::uint8_t* linear_nk16, std::uint8_t* packed_k64n4, int rows, int cols,
                        cudaStream_t stream);
void unpack_weight_scales(const std::uint8_t* packed_k64n4, std::uint8_t* linear_nk16, int rows, int cols,
                          cudaStream_t stream);
}

}
