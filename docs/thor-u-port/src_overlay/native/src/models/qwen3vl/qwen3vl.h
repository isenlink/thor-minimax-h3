#pragma once

#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace h3::nn {
struct Ctx;
}

namespace h3::text_encoder {

class Tokenizer;
struct Tokens;

inline constexpr int k_head_dim = 128;
inline constexpr float k_vision_eps = 1e-6f;
inline constexpr float k_vision_rope_theta = 10000.f;
inline constexpr int slots = 3;
inline constexpr int vision_pieces = 3;
inline constexpr int k_vision_pieces_w4 = 5;
inline constexpr int k_w4_group = 32;
inline constexpr int k_mlp_chunk = 4096;

enum class WeightPrecision : std::uint8_t { int8, int4, w4a8, nvfp4, nvfp4a8, bf16 };

inline constexpr bool is_nvfp4_precision(WeightPrecision precision) noexcept {
  return precision == WeightPrecision::nvfp4 || precision == WeightPrecision::nvfp4a8;
}

enum class KeyPrefix : std::uint8_t {
  model,
  model_language_model,
};

struct Config {
  int hidden = 0;
  int layers = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = k_head_dim;
  int ffn = 0;
  int vocab = 0;
  float rms_eps = 1e-6f;
  float rope_theta = 5e6f;
  std::array<int, 3> mrope_section = {24, 20, 20};
  bool mrope_interleaved = true;
  bool has_qkv_bias = false;
  bool has_qk_norm = true;
  bool has_final_norm = false;
  KeyPrefix key_prefix = KeyPrefix::model;
  bool visual_under_model = false;

  int vision_hidden = 0;
  int vision_blocks = 0;
  int vision_heads = 0;
  int vision_head_dim = 0;
  int vision_ffn = 0;
  int patch_size = 16;
  int temporal_patch = 2;
  int spatial_merge = 2;
  int pos_grid = 48;
  std::array<int, 4> deepstack_blocks = {};
  int deepstack_count = 0;

  constexpr int q_dim() const noexcept { return q_heads * head_dim; }
  constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
  constexpr int qkv_rows() const noexcept { return (q_heads + 2 * kv_heads) * head_dim; }
  constexpr bool has_vision() const noexcept { return vision_blocks > 0; }
  constexpr int patch_cols() const noexcept { return 3 * temporal_patch * patch_size * patch_size; }
  constexpr int merged_cols() const noexcept { return vision_hidden * spatial_merge * spatial_merge; }
  constexpr std::string_view lm_root() const noexcept {
    return key_prefix == KeyPrefix::model_language_model ? "model.language_model." : "model.";
  }
  constexpr std::string_view visual_root() const noexcept {
    return visual_under_model ? "model.visual." : "visual.";
  }

  static Config load(const Safetensors& st);
  static constexpr Config qwen3vl_32b() noexcept {
    return {.hidden = 5120, .layers = 50, .q_heads = 64, .kv_heads = 8, .head_dim = 128, .ffn = 25600,
            .vocab = 151936, .rms_eps = 1e-6f, .rope_theta = 5e6f, .mrope_section = {24, 20, 20},
            .mrope_interleaved = true, .has_qkv_bias = false, .has_qk_norm = true, .has_final_norm = false,
            .key_prefix = KeyPrefix::model, .vision_hidden = 1152, .vision_blocks = 27, .vision_heads = 16,
            .vision_head_dim = 72, .vision_ffn = 4304, .patch_size = 16, .temporal_patch = 2, .spatial_merge = 2,
            .pos_grid = 48, .deepstack_blocks = {8, 16, 24, 0}, .deepstack_count = 3};
  }
};
static_assert(std::is_trivially_copyable_v<Config>);

struct OpenOptions {
  WeightPrecision precision = WeightPrecision::int8;
  bool allow_pin = true;
  bool load_vision = true;
  std::size_t vram_budget_bytes = 0;
  std::span<const std::pair<std::string_view, std::int32_t>> added_tokens = {};
  std::array<int, 2> saliency_layers = {24, 40};
};

struct Host {
  std::unique_ptr<Pinned> region;
  Pieces pieces;
  WeightPrecision precision = WeightPrecision::int8;
  int vision_piece_count = vision_pieces;
  int w4a8_group_size = linear::int4::default_group_size;
  int w4a8_rank = linear::int4::default_rank;
  bool w4a8_has_smooth = true;
  bool w4a8_weights_prepared = true;
  int nvfp4_hadamard = 0;
  bool nvfp4_scales_packed = true;
  bool nvfp4_has_pre_scale = false;
  std::vector<__nv_bfloat16> final_norm;

  bool is_pinned() const { return region && region->is_pinned(); }
  std::byte* data() const { return region ? region->data() : nullptr; }
};

struct Layer {
  linear::Weight qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct W4Linear {
  const std::uint8_t* codes = nullptr;
  const std::uint16_t* params = nullptr;
  float* scale = nullptr;
  int rows = 0, cols = 0;
};

struct LayerW4 {
  W4Linear qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct LayerW4A8 {
  linear::Weight qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct LayerNvfp4 {
  linear::Weight qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  bool scales_packed = true;
};

struct VisionBlock {
  linear::Weight qkv, proj, fc1, fc2;
  const __nv_bfloat16 *norm1_w = nullptr, *norm1_b = nullptr, *norm2_w = nullptr, *norm2_b = nullptr;
};

struct Merger {
  linear::Weight fc1, fc2;
  const __nv_bfloat16 *norm_w = nullptr, *norm_b = nullptr;
};

struct Vision {
  linear::Weight patch;
  const __nv_bfloat16* pos = nullptr;
  std::vector<VisionBlock> blocks;
  std::array<Merger, 4> deepstack{};
  Merger merger;
};

struct VisionStage {
  int pre_begin = 0, pre_end = 0;
  int ds_tap = -1;
  int post_begin = 0, post_end = 0;
  bool emit_final = false;
};

struct W4A8ExportOptions {
  int group_size = linear::int4::default_group_size;
  int rank = linear::int4::default_rank;
  float clip_w = 0.0f;
  float smooth_alpha = 0.5f;
  float gamma = 1.0f;
  float damping = 0.01f;
  int iters = 3;
  bool diag_gptq = true;
  bool use_smooth = true;
  std::filesystem::path act_scales;
  std::filesystem::path hessians_dir;
};

bool is_qwen3vl_checkpoint(const Safetensors& checkpoint);
bool is_w4a8_checkpoint(const Safetensors& checkpoint);
bool is_nvfp4_checkpoint(const Safetensors& checkpoint);
bool is_bf16_checkpoint(const Safetensors& checkpoint);
Host load(const Safetensors& checkpoint, const Config& cfg, bool load_vision = true, bool allow_pin = true);
Host load_bf16(const Safetensors& checkpoint, const Config& cfg, bool load_vision = true, bool allow_pin = true);
Host load_w4(const Safetensors& checkpoint, const Config& cfg, const std::filesystem::path& checkpoint_path = {},
             bool load_vision = true);
Host load_w4a8(const Safetensors& checkpoint, const Config& cfg, bool load_vision = true, bool allow_pin = true);
Host load_nvfp4(const Safetensors& checkpoint, const Config& cfg, WeightPrecision precision = WeightPrecision::nvfp4,
                bool load_vision = true, bool allow_pin = true);
void export_w4a8(const std::filesystem::path& checkpoint, const std::filesystem::path& out_path, cudaStream_t stream,
                 const W4A8ExportOptions& opts = {});
void export_nvfp4(const std::filesystem::path& checkpoint, const std::filesystem::path& out_path, cudaStream_t stream,
                  int hadamard = 0, bool search_4over6 = true);
std::size_t layer_slot_bytes(WeightPrecision precision, const Config& cfg = Config::qwen3vl_32b(),
                             int w4a8_group_size = linear::int4::default_group_size,
                             int w4a8_rank = linear::int4::default_rank, bool w4a8_has_smooth = true,
                             bool nvfp4_has_pre_scale = false);
Layer layer_at(const std::byte* slot, const Config& cfg = Config::qwen3vl_32b());
Layer layer_bf16_at(const std::byte* slot, const Config& cfg);
LayerW4 layer_w4_at(const std::byte* slot, const Config& cfg = Config::qwen3vl_32b());
LayerW4A8 layer_w4a8_at(const std::byte* slot, int group_size, int rank, bool has_smooth, bool prepared = true,
                        const Config& cfg = Config::qwen3vl_32b());
LayerNvfp4 layer_nvfp4_at(const std::byte* slot, int hadamard = 0, bool scales_packed = true,
                          bool has_pre_scale = false, const Config& cfg = Config::qwen3vl_32b());
std::vector<VisionStage> vision_schedule(const Config& cfg, int v_pieces);
Vision vision_at(std::span<const std::byte* const> slot_ptrs, const Config& cfg = Config::qwen3vl_32b());
Vision vision_at(const std::byte* v0, const std::byte* v1, const std::byte* v2,
                 const Config& cfg = Config::qwen3vl_32b());

struct Grid {
  int h = 0, w = 0;
};

struct Picture {
  const std::uint8_t* rgb = nullptr;
  int h = 0, w = 0;
  std::vector<std::uint8_t> vision_keep;
};

struct Video {
  std::vector<Picture> frames;
  bool has_soundtrack = false;
  std::vector<std::uint8_t> vision_keep;
};

struct Clip {
  std::string prompt;
  std::vector<Video> videos;
  int standalone_audio_count = 0;
  bool capture_saliency = false;
  std::vector<std::string> prefix_segments;
};

struct Prefix {
  int rows = 0;
  std::vector<std::int32_t> ids;
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> tags;
  std::vector<__nv_bfloat16> kv;
  std::vector<std::uint8_t> vision_keep;
  std::vector<std::pair<int, int>> grids;
  std::uint64_t pixel_digest = 0;
};

struct Prompt {
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> tags;
  std::vector<std::uint8_t> keep;

  std::vector<float> attn_l24;
  std::vector<float> attn_l40;
  std::vector<std::int32_t> vision_rows;
  int sheet_vision_count = 0;
};

struct Batch {
  Prefix prefix;
  std::vector<Prompt> prompts;
};

struct TokenBatch {
  std::span<const std::int32_t> ids;
  std::span<const float> positions = {};
  std::span<const Picture> pictures = {};
  std::span<const Grid> grids = {};
  std::span<const std::pair<int, int>> vision_spans = {};
  bool apply_final_norm = true;
};

struct Encoder;
struct Close {
  void operator()(Encoder* encoder) const;
};

WeightPrecision default_precision();
std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer,
                                     const OpenOptions& opts = {});
const Config& config(const Encoder& encoder) noexcept;
const Tokenizer& tokenizer(const Encoder& encoder) noexcept;

void set_vram_budget(Encoder& encoder, std::size_t bytes);
void release_scratch(Encoder& encoder);
std::size_t evict_gpu_cache_to_free(std::size_t target_free_bytes) noexcept;

std::size_t estimate_vram_bytes(WeightPrecision precision, int rows, int vision_rows, int cached_rows,
                                std::size_t vram_budget = 0, bool save_prefix = true,
                                const Config& cfg = Config::qwen3vl_32b());

std::vector<__nv_bfloat16> encode_tokens(Encoder& encoder, const TokenBatch& batch, cudaStream_t stream);

Batch encode_multimodal(Encoder& encoder, const Tokens& head_tokens, std::span<const Picture> sheets,
                        std::span<const Tokens> clip_tokens, std::span<const Clip> clips,
                        std::optional<Prefix> cached, cudaStream_t stream, bool save_prefix = true);

struct Rows {
  int rows = 0;
  int prefix_rows = 0;
  int cached_rows = 0;
  const std::int32_t* segments = nullptr;
  int clips = 0;
  const float2* rope = nullptr;
};

struct AttnCapture {
  int prompt_begin = 0;
  int clip_rows = 0;
  float* l24 = nullptr;
  float* l40 = nullptr;
  std::array<int, 2> layers = {24, 40};
};

enum class Scatter : std::uint8_t { copy, add };
void scatter(Scatter op, float* h, const __nv_bfloat16* features, const std::int32_t* rows, int count, int hidden,
             cudaStream_t stream);
linear::Coded rms_norm_quantize_int8(const float* h, const __nv_bfloat16* weight, int rows, int hidden, float eps,
                                     void* memory, cudaStream_t stream);
void rms_norm_f32_to_bf16(const float* h, const __nv_bfloat16* weight, int rows, int hidden, float eps,
                          __nv_bfloat16* out, cudaStream_t stream);
void add_residual(float* h, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream);
void to_bf16(const float* h, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);
void unpack_w4_to_i8(const std::uint8_t* codes, const std::uint16_t* params, int rows, int cols, std::int8_t* out,
                     cudaStream_t stream);
void reduce_prompt_attn(const __nv_bfloat16* clip_qkv, const __nv_bfloat16* prefix_k, int cached_rows, int clip_rows,
                        int prompt_begin, int q_heads, int kv_heads, float* out_attn, cudaStream_t stream);
void forward_lm_layer(nn::Ctx& c, int index, const Config& cfg, const Layer& w, const Rows& rows, float* h,
                      __nv_bfloat16* prefix_kv, const AttnCapture* capture = nullptr, int attn_chunk = k_mlp_chunk,
                      int mlp_chunk_rows = k_mlp_chunk, bool is_single_kv_slot = false);
void forward_lm_layer_bf16(nn::Ctx& c, int index, const Config& cfg, const Layer& w, const Rows& rows, float* h,
                           __nv_bfloat16* prefix_kv, const AttnCapture* capture = nullptr,
                           int attn_chunk = k_mlp_chunk, int mlp_chunk_rows = k_mlp_chunk,
                           bool is_single_kv_slot = false);
void forward_lm_layer(nn::Ctx& c, int index, const Config& cfg, const LayerW4A8& w, const Rows& rows, float* h,
                      __nv_bfloat16* prefix_kv, bool weights_prepared = true, const AttnCapture* capture = nullptr,
                      int attn_chunk = k_mlp_chunk, int mlp_chunk_rows = k_mlp_chunk, bool is_single_kv_slot = false);
void forward_lm_layer(nn::Ctx& c, int index, const Config& cfg, const LayerNvfp4& w, const Rows& rows, float* h,
                      __nv_bfloat16* prefix_kv, linear::Path proj_path, linear::Path down_path,
                      const AttnCapture* capture = nullptr, int attn_chunk = k_mlp_chunk,
                      int mlp_chunk_rows = k_mlp_chunk, bool is_single_kv_slot = false);

struct Span {
  Picture first, second;
  Grid grid;
};

struct VisionOut {
  __nv_bfloat16* merged = nullptr;
  std::array<__nv_bfloat16*, 4> deepstack = {};
};

std::size_t vision_bytes(std::span<const Span> spans, const Config& cfg = Config::qwen3vl_32b());
std::size_t vision_bytes_budgeted(std::span<const Span> spans, int max_chunk_patches,
                                  const Config& cfg = Config::qwen3vl_32b());
void patchify(std::span<const Span> spans, const Config& cfg, void* rgb_scratch, float* out, cudaStream_t stream);

void run_vision(Ring& ring, const Config& cfg, std::span<const Span> spans, void* scratch, const VisionOut& out,
                cudaStream_t stream);
void run_vision_pieces(Ring& ring, const Config& cfg, int v_pieces, std::span<const Span> spans, void* scratch,
                       const VisionOut& out, int max_chunk_patches, cudaStream_t stream);

namespace detail {

inline float bf16_to_f32(const __nv_bfloat16& v) noexcept {
  const std::uint16_t bits = static_cast<__nv_bfloat16_raw>(v).x;
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline __nv_bfloat16 f32_to_bf16(float f) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) <= 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
  __nv_bfloat16_raw raw{};
  raw.x = static_cast<std::uint16_t>(u >> 16);
  return __nv_bfloat16(raw);
}

struct EmbedMeta {
  Dtype dtype = Dtype::bf16;
  std::filesystem::path shard_path;
  std::size_t offset_bytes = 0;
  std::size_t vocab_rows = 0;
  int hidden = 0;
  std::vector<float> scales;
};

EmbedMeta read_embed_meta(const Safetensors& checkpoint);
float quant_embed_int8(const __nv_bfloat16* src, std::int8_t* dst, int cols);
void dequant_embed_int8(const std::int8_t* src, float scale, __nv_bfloat16* dst, int cols);
bool is_comfy_nvfp4_checkpoint(const Safetensors& checkpoint);
void swap_fp4_nibbles(const std::uint8_t* src, std::uint8_t* dst, std::size_t bytes);
void repack_swizzled_nvfp4_scales(const std::uint8_t* src_swizzled, std::uint32_t* dst_packed_k64n, int src_rows,
                                  int cols, int dst_row_offset, int dst_total_rows, float scale_ratio = 1.0f);
void invert_pre_quant_scale(const __nv_bfloat16* src_pre_scale, __nv_bfloat16* dst_smooth_scale, int cols);

std::unique_ptr<Encoder, Close> open_nvfp4_emulated(
    const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer, linear::Path proj_path,
    linear::Path down_path, std::span<const std::pair<std::string_view, std::int32_t>> added_tokens = {});
void dequantize_nvfp4_coded_f32(const linear::Coded& x, linear::Path path, float* out, cudaStream_t stream);
void dual_swiglu_f32_to_bf16(const float* gate_up, __nv_bfloat16* out, int rows, int half_cols, cudaStream_t stream);

struct ActObserver {
  void (*observe)(void* ctx, int layer, int proj_idx, const __nv_bfloat16* x, int rows, int cols,
                  cudaStream_t stream) = nullptr;
  void* ctx = nullptr;
};

void accumulate_col_sq_bf16(const __nv_bfloat16* x, int rows, int cols, double* sum_sq, cudaStream_t stream);
void set_act_observer(Encoder& encoder, ActObserver observer);

inline bool source_uses_mmap(const ByteSource& src) noexcept {
  return !src.file || src.file->direct_align_bytes() == 0 || src.file->is_cached(src.offset_bytes, src.bytes);
}

inline void release_mapped_pages(const os::MappedFile& file) noexcept {
  file.advise_dontneed();
  os::trim_working_set(std::size_t(256) << 20);
}

inline void release_checkpoint_pages(const Safetensors& st) noexcept {
  st.advise_dontneed();
  os::trim_working_set(std::size_t(256) << 20);
}

}

}
