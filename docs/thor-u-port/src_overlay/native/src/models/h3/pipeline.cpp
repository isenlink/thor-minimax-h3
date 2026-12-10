#include "models/h3/pipeline.h"

#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "engine/banner.h"
#include "engine/inpaint.h"
#include "engine/media.h"
#include "engine/options.h"
#include "kernels/linear/nvfp4_format.h"
#include "lora/lora.h"
#include "models/common/sampler.h"
#include "models/h3/cache.h"
#include "models/h3/codecopsd.h"
#include "models/h3/dit.h"
#include "models/h3/dit_graph.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/hessian_h3.h"
#include "models/h3/lora_policy.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/prompt_format.h"
#include "models/h3/refmod.h"
#include "models/h3/request.h"
#include "models/h3/stages.h"
#include "models/h3/video_vae.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double since_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void write_text(const std::string& text) {
  const std::string line = text + "\n";
  std::fwrite(line.data(), 1, line.size(), stderr);
}

template <class Fn>
struct ScopeGuard {
  Fn fn;
  ~ScopeGuard() { fn(); }
};

std::string meta_quant_name(const gpu::Precision& p) {
  return p.weights == linear::Format::int8 ? "int8" : parse::ascii_lower(model::quant_label(p));
}

std::string short_gpu_name(int device) {
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  return parse::clean_gpu_name(props.name);
}

bool same_file_path(const fs::path& a, const fs::path& b) {
  if (a == b) return true;
  std::error_code ec;
  return fs::equivalent(a, b, ec) && !ec;
}

std::vector<lora::File> effective_loras(const model::Options& options, bool dwd_has_dit) {
  std::vector<lora::File> files = options.loras;
  if (dwd_has_dit && std::none_of(files.begin(), files.end(),
                                  [&](const lora::File& f) { return same_file_path(f.path, options.dwd_adapter); })) {
    files.push_back({.path = options.dwd_adapter, .strength = 1.f, .apply = lora::Apply::fold});
  }
  return files;
}

std::vector<lora::File> loras_with(std::span<const lora::File> all, lora::Apply apply) {
  std::vector<lora::File> files;
  for (const lora::File& f : all)
    if (f.apply == apply) files.push_back(f);
  return files;
}

bool same_loras(const std::vector<lora::File>& a, const std::vector<lora::File>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].path != b[i].path || a[i].strength != b[i].strength) return false;
  return true;
}

bool same_codecs(const model::Options& a, const model::Options& b) {
  return a.text_encoder == b.text_encoder && a.video_vae == b.video_vae && a.video_vae_decode == b.video_vae_decode &&
         a.image_vae == b.image_vae && a.audio_vae == b.audio_vae && a.tokenizer == b.tokenizer &&
         a.is_vae_encode_int8 == b.is_vae_encode_int8 && a.vae_decode_precision == b.vae_decode_precision &&
         a.text_precision == b.text_precision && a.vram_budget_bytes == b.vram_budget_bytes;
}

plan::Settings effective_attention(const model::Options& options) {
  plan::Settings s = options.attention;
  if (options.codec_opsd.mode == engine::RefTokensMode::pcrg && s.reuse_blocks == 0 && !s.reuse_explicit) {
    s.step_cache = plan::StepCache::reuse;
    s.reuse_blocks = model::block_count;
    s.reuse_anchor = 0;
    s.reuse_adaptive = false;
  }
  return s;
}

std::vector<float> p95_norm(std::span<const float> x) {
  std::vector<float> sorted(x.begin(), x.end());
  std::sort(sorted.begin(), sorted.end());
  const std::size_t n = sorted.size();
  const float lo = sorted[std::min(n - 1, (n * 5) / 100)];
  const float hi = sorted[std::min(n - 1, (n * 95) / 100)];
  const float span = hi - lo;
  std::vector<float> out(n, 0.f);
  if (span > 1e-12f)
    for (std::size_t i = 0; i < n; ++i) out[i] = std::clamp((x[i] - lo) / span, 0.f, 1.f);
  return out;
}

std::string identity_of(const model::Options& o) {
  std::string id = o.checkpoint.string() + "|" + o.models.string() + "|" + o.text_encoder.string() + "|" +
                   o.video_vae.string() + "|" + o.video_vae_decode.string() + "|" + o.image_vae.string() + "|" +
                   o.audio_vae.string() + "|" + o.tokenizer.string();
  if (o.is_vae_encode_int8) id += "|vae_enc_int8=1";
  if (o.vae_decode_precision == vae::DecodePrecision::int4) id += "|vae_dec=int4";
  else if (o.vae_decode_precision == vae::DecodePrecision::int8_bf16) id += "|vae_dec=int8_bf16";
  static constexpr const char* k_text_tags[] = {"", "|text_int4=1", "|text=w4a8", "|text=nvfp4", "|text=nvfp4a8", "|text=bf16"};
  id += k_text_tags[static_cast<std::size_t>(o.text_precision)];
  if (o.window_frames != 0) id += "|wf=" + std::to_string(o.window_frames);
  if (o.window_overlap != 0) id += "|wo=" + std::to_string(o.window_overlap);
  if (!o.codec_opsd.ref_mask.empty()) id += "|ref_mask=" + o.codec_opsd.ref_mask.string();
  if (o.codec_opsd.mode == engine::RefTokensMode::pcrg) id += "|pcrg=1";
  else if (o.codec_opsd.is_enabled) {
    id += "|codec_opsd=" + (o.codec_opsd.video_drop ? std::to_string(*o.codec_opsd.video_drop) : std::string("threshold")) +
          (o.codec_opsd.is_vlm_drop ? "|vlm=1" : "|vlm=0");
  }
  if (o.pack.is_remake) id += "|remake=1";
  return id;
}

bool host_ram_tight_for(std::size_t next_stage_bytes) noexcept {
  const os::HostMemInfo mem = os::host_mem_info();
  const std::size_t avail = mem.effective_available_bytes();
  const std::size_t headroom = os::host_pin_headroom_bytes();
  if (mem.total_bytes > 0 && (next_stage_bytes > avail || headroom > avail - next_stage_bytes)) return true;
  const std::size_t limit = os::host_pin_limit_bytes();
  const std::size_t pinned = Pinned::total_pinned_bytes();
  return limit < std::numeric_limits<std::size_t>::max() &&
         (next_stage_bytes > limit || pinned > limit - next_stage_bytes);
}

void clear_branches(model::Model& m) noexcept {
  m.graph_cache.reset();
  m.weights.branch_factors.clear();
  for (model::Block& blk : m.weights.blocks) blk.branch = {};
  for (model::RefinerBlock& blk : m.weights.refiner) blk.branch = {};
  m.weights.condition_branch = {};
  m.branch_heap.release_va();
}

void check_h3_files(const model::Options& opts, bool check_ref_lora = false) {
  engine::check_file(opts.checkpoint, "checkpoint");
  for (const lora::File& f : opts.loras) engine::check_file(f.path, "LoRA");
  if (!opts.dwd_adapter.empty()) engine::check_file(opts.dwd_adapter, "DWD adapter");
  if (check_ref_lora && !opts.codec_opsd.lora.empty()) engine::check_file(opts.codec_opsd.lora, "Ref LoRA");
}

model::W4A4LoadOptions make_w4a4_opts(const model::Options& o, const fs::path& overlay,
                                      model::CalibrateProgress on_cal = {}) {
  return {.act_scales = o.act_scales,
          .hessians_dir = o.hessians,
          .adapter_overlay = overlay,
          .explicit_models_dir = o.has_explicit_models ? o.models : fs::path{},
          .vram_budget = o.vram_budget_bytes,
          .nvfp4_hadamard = o.is_nvfp4_hadamard,
          .on_calibrate = std::move(on_cal)};
}

void build_default_knots(model::Options& options) {
  const char* source = "explicit --knots";
  if (options.pack.knots.empty()) {
    if (options.pack.sampler == model::Sampler::piflow) {
      source = "--steps + --shift";
      options.pack.knots = engine::piflow_sigmas(options.steps > 0 ? options.steps : 4, options.pack.shift_video);
    } else if (options.steps > 0) {
      source = "--steps + --shift";
      options.pack.knots.reserve(std::size_t(options.steps) + 1);
      const float s = options.pack.shift_video;
      for (int i = 0; i < options.steps; ++i) {
        const float t = 1.f - float(i) / float(options.steps);
        options.pack.knots.push_back((s * t) / (1.f + (s - 1.f) * t));
      }
      options.pack.knots.push_back(0.f);
    } else {
      source = "default";
      options.pack.knots = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
    }
  }
  if (options.pack.knots.size() >= 2) {
    const float sv = options.pack.shift_video, sa = options.pack.shift_audio;
    const float s0 = options.pack.knots[0], s1 = options.pack.knots[1];
    log("schedule", std::format("source={} steps={} shift={:g}/{:g} s0=({:.4f},{:.4f}) s1=({:.4f},{:.4f})",
                                source, options.pack.knots.size() - 1, sv, sa,
                                s0, model::shift_sigma(s0, sv, sa), s1, model::shift_sigma(s1, sv, sa)));
  }
}

model::Options resolve_h3_options(model::Options options) {
  engine::apply_env_defaults(options);
  const auto roots = parse::model_search_roots(options.has_explicit_models ? options.models : fs::path{});
  cudaDeviceProp prop{};
  const bool has_fp4 = cudaGetDeviceProperties(&prop, options.device) == cudaSuccess &&
                       (prop.major * 10 + prop.minor == 120 || prop.major * 10 + prop.minor == 121);
  if (options.checkpoint.empty() && !options.pack.is_remake)
    options.checkpoint = model::find_default_checkpoint(roots, has_fp4);
  if (options.checkpoint.empty())
    throw std::runtime_error(options.pack.is_remake
                                 ? "remake mode requires an explicit --checkpoint (e.g. viggle_remake_swap_*)"
                                 : "the checkpoint is not set (--checkpoint, or a preset that names it)");
  options.checkpoint = parse::resolve_model(options.checkpoint, "diffusion_models", roots, "checkpoint");
  if (!options.has_explicit_text_encoder) {
    if (!options.has_explicit_text_precision) {
      options.text_encoder = model::find_default_text_encoder(roots, has_fp4);
    } else if (text_encoder::is_nvfp4_precision(options.text_precision)) {
      std::error_code ec;
      if (!fs::is_regular_file(parse::resolve_model(options.text_encoder, "text_encoders", roots, "text_encoder", false), ec)) {
        const fs::path awq = parse::resolve_model(model::k_text_nvfp4_awq_file, "text_encoders", roots, "text_encoder", false);
        if (fs::is_regular_file(awq, ec)) options.text_encoder = awq;
      }
    }
  }
  options.text_encoder = parse::resolve_model(options.text_encoder, "text_encoders", roots, "text_encoder", false);
  options.text_precision = model::resolve_text_precision(options, has_fp4);
  model::resolve_vae_paths(options, roots, true);
  if (!options.tokenizer.empty())
    options.tokenizer = parse::resolve_model(options.tokenizer, "text_encoders", roots, "tokenizer");
  if (!options.dwd_adapter.empty()) {
    const fs::path dm = parse::resolve_model(options.dwd_adapter, "diffusion_models", roots, "dwd_adapter",
                                             !parse::is_bare_filename(options.dwd_adapter));
    std::error_code ec;
    options.dwd_adapter = (!parse::is_bare_filename(options.dwd_adapter) || (fs::exists(dm, ec) && !ec))
                              ? dm
                              : parse::resolve_model(options.dwd_adapter, "loras", roots, "dwd_adapter");
  }
  for (lora::File& file : options.loras) file.path = parse::resolve_model(file.path, "loras", roots, "lora");
  for (refmod::Spec& rm : options.refmods) rm.path = refmod::resolve_path(rm.path.string(), roots);
  if (!options.codec_opsd.lora.empty())
    options.codec_opsd.lora = parse::resolve_model(options.codec_opsd.lora, "loras", roots, "ref_lora");
  build_default_knots(options);
  return options;
}

model::CalibrateProgress make_calibrate_cb(h3_progress_fn fn, void* ctx, int cc, std::string gpu_name,
                                           const char* quant, std::size_t vram_budget, cudaStream_t stream,
                                           std::string fallback_label) {
  if (!fn) return {};
  return [fn, ctx, cc, gpu_name = std::move(gpu_name), quant, vram_budget, stream,
          fallback_label = std::move(fallback_label)](int done, int total, double elapsed_ms, std::string_view label) {
    const std::string lbl = label.empty() ? fallback_label : std::string(label);
    h3_progress_event ev{};
    ev.stage = H3_STAGE_CALIBRATE, ev.block = done, ev.blocks = ev.total_blocks = total, ev.cc = cc;
    ev.gpu_name = gpu_name.c_str(), ev.quant = quant, ev.vram_budget = vram_budget, ev.stage_ms = elapsed_ms;
    ev.encode_ms = ev.dit_ms = ev.decode_ms = -1.0, ev.cuda_stream = stream;
    ev.label = lbl.empty() ? nullptr : lbl.c_str();
    fn(ctx, &ev);
  };
}

std::size_t streamed_bytes(const model::Model& m) {
  if (m.resident_blocks >= model::block_count) return 0;
  std::size_t total = 0;
  for (const auto& copies : m.stream_pieces.copies)
    for (const Copy& c : copies) total += c.bytes;
  return total;
}

void check_audio_fields(const float* audio, int samples, int rate, int channels) {
  if (audio && (samples <= 0 || rate <= 0 || channels <= 0))
    throw std::runtime_error("inputs: the audio has no samples, rate or channels");
}

void check_inputs(const h3_inputs& in) {
  if (in.request) return;
  const std::vector<h3_video> guides = engine::input_guides(in);
  for (std::size_t i = 0; i < guides.size(); ++i) {
    const h3_video& g = guides[i];
    if (!g.rgb || g.frames <= 0 || g.width <= 0 || g.height <= 0)
      throw std::runtime_error(guides.size() == 1 ? "inputs: the guide is missing or empty"
                                                  : "inputs: guide " + std::to_string(i + 1) + " is missing or empty");
    check_audio_fields(g.audio, g.audio_samples, g.audio_rate, g.audio_channels);
  }
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must be non-negative");
  if (in.sheet_count > 0 || in.sheet || in.sheet_width > 0 || in.sheet_height > 0) {
    if (in.sheet_count > 0 && !in.sheets) throw std::runtime_error("inputs: sheets pointer is null");
    const std::vector<h3_picture> sheets = engine::input_sheets(in);
    for (std::size_t i = 0; i < sheets.size(); ++i)
      if (!sheets[i].rgb || sheets[i].width <= 0 || sheets[i].height <= 0)
        throw std::runtime_error(sheets.size() == 1 ? "inputs: the sheet is missing or empty"
                                                    : "inputs: sheet " + std::to_string(i + 1) + " is missing or empty");
  }
  if (!in.prompt) throw std::runtime_error("inputs: the prompt is missing");
  check_audio_fields(in.audio, in.audio_samples, in.audio_rate, in.audio_channels);
  if (!std::isfinite(in.cfg_scale) || in.cfg_scale < 0.f)
    throw std::runtime_error("inputs: cfg_scale must be finite and >= 0");
}

struct ProgressRelay {
  h3_progress_fn fn = nullptr;
  void* ctx = nullptr;
  h3_progress_event base{};
  void emit(h3_stage stage, double stage_ms = 0.0) {
    if (!fn) return;
    h3_progress_event ev = base;
    ev.stage = stage, ev.stage_ms = stage_ms;
    fn(ctx, &ev);
  }
};

struct RenderState {
  h3_inputs eff{};
  std::vector<h3_video> eff_guides;
  engine::PackSettings eff_pack;
  plan::Settings eff_attn;
  model::Request request;
  engine::Geometry geometry;
  engine::WindowPlan wplan;
  engine::WindowSchedule window_schedule;
  engine::WindowPackContext wpacked;
  std::vector<model::ContextWindow> ctx_windows;
  ProgressRelay relay;
  engine::Picture first_frame_pic;
  engine::Picture last_frame_pic;
  engine::KeyframeInputs keyframes;
  bool has_canvas = false;
  engine::inpaint::CropPlan crop_plan;
  std::vector<std::uint8_t> canvas_orig_rgb;
  std::vector<float> canvas_orig_mask;
  std::vector<std::uint8_t> canvas_render_rgb;
  std::vector<float> canvas_render_mask;
  engine::Canvas encoded_canvas;
  std::vector<engine::RefModBlock> refmod_blocks;
  int canvas_frames = 0, canvas_w = 0, canvas_h = 0;
  std::string name = "render";
  double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0, keyframe_ms = 0;
  std::size_t dit_peak_bytes = 0;
};

struct ConditioningResult {
  const engine::Encoded* cached_encoded = nullptr;
  std::optional<engine::Encoded> cfg_encoded;
  std::optional<engine::GazeSet> gazes;
  double gaze_ms = 0.0;
  bool has_guide = false;
  bool is_pcrg = false;

  const engine::Encoded& source() const { return cfg_encoded ? *cfg_encoded : *cached_encoded; }
};

void strip_audio(RenderState& s) {
  s.eff.audio = nullptr, s.eff.audio_samples = s.eff.audio_rate = s.eff.audio_channels = 0;
  if (s.eff.guide_count > 0 && s.eff.guides) {
    s.eff_guides.assign(s.eff.guides, s.eff.guides + s.eff.guide_count);
    for (h3_video& v : s.eff_guides)
      v.audio = nullptr, v.audio_samples = v.audio_rate = v.audio_channels = 0;
    s.eff.guides = s.eff_guides.data();
  }
}

std::string format_window_blend(const engine::WindowBlend& b) {
  switch (b.mode) {
    case engine::WindowBlendMode::auto_: return "auto";
    case engine::WindowBlendMode::average: return "average";
    case engine::WindowBlendMode::pin: return b.carry_frames > 0 ? std::format("pin:{}", b.carry_frames) : "pin";
    case engine::WindowBlendMode::warmup:
      if (b.seq_steps > 0 && b.carry_frames > 0) return std::format("warmup:{}:{}", b.seq_steps, b.carry_frames);
      if (b.seq_steps > 0) return std::format("warmup:{}", b.seq_steps);
      if (b.carry_frames > 0) return std::format("warmup:auto:{}", b.carry_frames);
      return "warmup";
  }
  return "auto";
}

void apply_ref_mask_override(engine::Guide& g0, const fs::path& mask_path, int guide_frames, bool fill_cache) {
  if (mask_path.empty()) return;
  const auto rmask = engine::load_ref_mask(mask_path, g0.t, g0.h / 2, g0.w / 2, guide_frames);
  for (std::size_t i = 0; i < std::min(rmask.size(), g0.keep.size()); ++i) {
    if (!rmask[i]) continue;
    if (fill_cache) {
      if (!g0.keep[i]) g0.keep[i] = g0.cache[i] = 1;
    } else {
      g0.keep[i] = 1;
    }
  }
}

model::Request pack_with_pcrg(const engine::Encoded& encoded, const h3_inputs& eff, const engine::Geometry& geometry,
                              const model::Options& options) {
  engine::Encoded pruned = encoded;
  engine::Guide& g0 = pruned.guides.at(0);
  const int ph = g0.h / 2, pw = g0.w / 2, cells = ph * pw;
  const std::vector<float> r_map = engine::pcrg_redundancy_scores(g0.latent, g0.t, g0.h, g0.w);
  std::vector<float> g24(cells, 0.f), g40(cells, 0.f), g_map(cells, 0.f);
  const int blocks = std::max(1, pruned.prompt.guide_blocks), sv = pruned.prompt.sheet_vision_count;
  if (int(pruned.prompt.vision_rows.size()) >= sv + blocks * cells && !pruned.prompt.attn_l24.empty()) {
    for (int b = 0; b < blocks; ++b)
      for (int k = 0; k < cells; ++k) {
        const int row = pruned.prompt.vision_rows[sv + b * cells + k];
        g24[k] += pruned.prompt.attn_l24[row] / float(blocks);
        g40[k] += pruned.prompt.attn_l40[row] / float(blocks);
      }
  }
  const std::vector<float> n24 = p95_norm(g24), n40 = p95_norm(g40);
  for (int k = 0; k < cells; ++k) g_map[k] = 0.5f * (n24[k] + n40[k]);

  const float rho = options.codec_opsd.video_drop.value_or(0.70f), sigma = options.codec_opsd.pcrg_sigma;
  const engine::PcrgAssignment asgn = engine::pcrg_assign(r_map, g_map, ph, pw, rho, sigma);
  g0.keep.resize(std::size_t(g0.t) * cells);
  g0.cache.resize(std::size_t(g0.t) * cells);
  for (int tf = 0; tf < g0.t; ++tf) {
    std::copy(asgn.keep_mask.begin(), asgn.keep_mask.end(), g0.keep.begin() + std::size_t(tf) * cells);
    std::copy(asgn.cache_mask.begin(), asgn.cache_mask.end(), g0.cache.begin() + std::size_t(tf) * cells);
  }
  apply_ref_mask_override(g0, options.codec_opsd.ref_mask, geometry.guides[0].frames, true);
  model::Request req = engine::pack(pruned, eff, options.pack);
  log("pcrg", std::format("grid={}x{} rho={:.2f} sigma={:.2f} keep={} ({:.1f}%) cache={} ({:.1f}%) prune={} ({:.1f}%) rows={} reusable_begin={}",
                          ph, pw, rho, sigma, asgn.keep_count, 100.0 * asgn.keep_count / cells,
                          asgn.cache_count, 100.0 * asgn.cache_count / cells,
                          asgn.prune_count, 100.0 * asgn.prune_count / cells, req.layout.rows, req.layout.reusable_begin));
  return req;
}

model::Request pack_with_codec_gaze(const engine::Encoded& encoded, const engine::GazeSet& gazes, double gaze_ms,
                                    const h3_inputs& eff, const engine::Geometry& geometry,
                                    const model::Options& options) {
  engine::Encoded pruned = encoded;
  if (pruned.sheets.empty()) {
    if (!gazes.sheets.empty()) pruned.sheet.keep = gazes.sheets[0].keep;
  } else {
    for (std::size_t i = 0; i < std::min(pruned.sheets.size(), gazes.sheets.size()); ++i)
      pruned.sheets[i].keep = gazes.sheets[i].keep;
  }
  for (std::size_t i = 0; i < std::min(pruned.guides.size(), gazes.guides.size()); ++i)
    pruned.guides[i].keep = gazes.guides[i].keep;
  if (pruned.guides.size() == 1)
    apply_ref_mask_override(pruned.guides[0], options.codec_opsd.ref_mask, geometry.guides[0].frames, false);
  model::Request req = engine::pack(pruned, eff, options.pack);
  int sh_kept = 0, sh_tot = 0, gd_kept = 0, gd_tot = 0;
  for (const engine::Gaze& gz : gazes.sheets) sh_kept += gz.kept_count(), sh_tot += gz.total_count();
  for (const engine::Gaze& gz : gazes.guides) gd_kept += gz.kept_count(), gd_tot += gz.total_count();
  log("codec_opsd", std::format("gaze_ms={:.1f} sheet={}/{} guide={}/{} text={} total_rows={} ref=[{},{})",
                                gaze_ms, sh_kept, sh_tot, gd_kept, gd_tot,
                                int(pruned.prompt.tags.size()), req.layout.rows, req.layout.ref_video_begin,
                                req.layout.ref_video_end));
  return req;
}

std::vector<engine::RefModBlock> load_refmod_blocks(std::span<const refmod::Spec> specs, bool allow_audio) {
  std::vector<engine::RefModBlock> blocks;
  int total_tokens = 0;
  for (const refmod::Spec& spec : specs) {
    engine::check_file(spec.path, "RefMod");
    const std::vector<refmod::Item> items = refmod::load(spec.path, spec.filter);
    for (const refmod::Item& item : items) {
      if (item.kind == refmod::Kind::audio && !allow_audio) continue;
      const std::optional<std::vector<float>> weakened = refmod::weaken(item, spec.strength);
      if (!weakened) continue;
      for (int c = 0; c < spec.copies; ++c) {
        blocks.push_back(engine::RefModBlock{item.kind, item.t, item.h, item.w, *weakened});
        total_tokens += item.token_count();
      }
    }
  }
  if (!specs.empty())
    log("refmod", std::format("files={} blocks={} tokens={}", specs.size(), blocks.size(), total_tokens));
  return blocks;
}

bool has_any_key(const Safetensors& st, std::initializer_list<std::string_view> keys) {
  return std::any_of(keys.begin(), keys.end(), [&](std::string_view k) { return st.has(k); });
}

class H3Pipeline final : public engine::Pipeline {
 public:
  H3Pipeline() = default;
  ~H3Pipeline() override {
    if (configured_) {
      if (cudaSetDevice(options_.device) != cudaSuccess) (void)cudaGetLastError();
    }
    release_resources(nullptr);
  }

  engine::ModelSpec spec() const override {
    const bool has_audio = model_.weights.has_audio;
    return {"h3", model::block_count, 32, model::latent_channels, has_audio ? 24.f : 0.f, has_audio, has_audio};
  }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "h3";
    if (!options_.checkpoint.empty()) m.model = options_.checkpoint.stem().string();
    m.quant = meta_quant_name(model_.profile.precision);
    return m;
  }

  void configure(const engine::Options& common, const gpu::Profile&, cudaStream_t stream,
                 h3_progress_fn fn, void* ctx) override {
    const auto start = Clock::now();
    model::Options next = model::parse(common);
    if (configured_ && !prev_checkpoint_.empty() && next.checkpoint != prev_checkpoint_ &&
        next.pack.knots == prev_raw_knots_) {
      next.pack.knots.clear();
    }
    const std::vector<float> next_raw_knots = next.pack.knots;
    next = resolve_h3_options(std::move(next));

    const gpu::Profile profile = model::pick_profile(gpu::read(next.device), next);
    const std::vector<lora::File> next_eff = effective_loras(next, model::has_dit_adapter_tensors(next.dwd_adapter));
    const std::vector<lora::File> cur_eff =
        configured_ ? effective_loras(options_, model::has_dit_adapter_tensors(options_.dwd_adapter))
                    : std::vector<lora::File>{};

    const bool first_configure = !configured_;
    const bool device_changed = configured_ && (next.device != options_.device);
    const bool is_reload =
        first_configure ||
        model::needs_weight_reload(is_ready_, options_, next, model_.profile.precision, profile.precision, cur_eff, next_eff);
    const bool is_rebranch = !first_configure &&
                             !same_loras(loras_with(next_eff, lora::Apply::branch), loras_with(cur_eff, lora::Apply::branch));
    const bool is_replan = first_configure || !(effective_attention(next) == effective_attention(options_));
    const bool is_recodecs = !first_configure && !same_codecs(next, options_);
    const bool is_preload_changed = !first_configure && (next.is_preload_codecs != options_.is_preload_codecs);
    const bool is_ref_lora_changed =
        !first_configure && (next.codec_opsd.is_enabled != options_.codec_opsd.is_enabled ||
                             next.codec_opsd.lora != options_.codec_opsd.lora ||
                             next.codec_opsd.lora_strength != options_.codec_opsd.lora_strength);
    const bool is_recache = first_configure || is_recodecs || identity_of(next) != identity_of(options_);

    const model::Options before = options_;
    const gpu::Profile prev_profile = model_.profile;
    const std::string prev_gpu = gpu_name_;
    bool replaced_plan = false, started_rebranch = false;

    try {
      gpu_name_ = short_gpu_name(next.device);
      model_.profile = profile;
      if (device_changed) {
        release_resources(stream);
        model_.plan = plan::open(effective_attention(next));
        replaced_plan = true;
      } else {
        if (is_replan) {
          plan::close(model_.plan);
          model_.plan = plan::open(effective_attention(next));
          replaced_plan = true;
        }
        if (is_recodecs) codecs_.reset();
      }
      options_ = next;
      model_.vram_budget = next.vram_budget_bytes;
      if (is_reload) {
        load_weights(stream, fn, ctx);
      } else {
        if (is_rebranch) {
          const lora::Stack stack = lora::open(next_eff, model::linears(), model::lora_policy());
          started_rebranch = true;
          model::attach_branches(model_, stack, stream);
        }
        if (is_ref_lora_changed) load_ref_lora();
        if (is_recache) cache_ = make_cache(stream);
      }
      if (!is_recodecs && is_preload_changed) {
        if (codecs_) codecs_->configure(options_.vram_budget_bytes, options_.is_preload_codecs);
        else if (options_.is_preload_codecs) ensure_codecs();
      } else if ((first_configure || is_recodecs || (is_reload && !codecs_)) && options_.is_preload_codecs) {
        ensure_codecs();
      }
      configured_ = true;
      prev_checkpoint_ = common.checkpoint;
      prev_raw_knots_ = next_raw_knots;
      if (first_configure && options_.preview != engine::PreviewMode::on && !fn)
        write_banner(since_ms(start) / 1000.0);
    } catch (...) {
      options_ = before;
      model_.vram_budget = before.vram_budget_bytes;
      model_.profile = prev_profile;
      gpu_name_ = prev_gpu;
      if (is_reload || device_changed) {
        release_resources(stream);
      } else if (started_rebranch) {
        clear_branches(model_);
        if (!loras_with(cur_eff, lora::Apply::branch).empty()) is_ready_ = false;
      }
      try {
        if (!first_configure && (is_reload || replaced_plan) && !device_changed) {
          plan::close(model_.plan);
          model_.plan = plan::open(effective_attention(before));
        }
      } catch (...) {
        is_ready_ = false;
      }
      throw;
    }
  }

  engine::RenderResult render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) override {
    if (!is_ready_)
      throw std::runtime_error("the engine has no weights loaded: the last h3_set failed, set valid options again");
    check_inputs(in);
    const auto start = Clock::now();
    engine::RenderResult out;

    RenderState s;
    s.eff = in;
    s.eff_pack = options_.pack;
    s.eff_attn = effective_attention(options_);
    if (s.eff.frames == 0 && (model_.weights.pdd_steps > 1 || !model_.weights.has_audio)) s.eff.frames = 1;
    if (s.eff.cfg_scale <= 0.f && options_.cfg_scale > 0.f) s.eff.cfg_scale = options_.cfg_scale;
    if (!s.eff.prompt_neg && !options_.prompt_neg.empty()) s.eff.prompt_neg = options_.prompt_neg.c_str();
    const std::vector<h3_video> raw_guides = engine::input_guides(s.eff);
    const bool has_single_audio = (raw_guides.size() == 1 && raw_guides[0].audio != nullptr) ||
                                  (raw_guides.empty() && s.eff.audio != nullptr);
    if (s.eff_pack.audio_mode == engine::AudioMode::forced && !options_.has_explicit_audio_mode && !s.eff_pack.is_remake) {
      if (raw_guides.size() >= 2 || !has_single_audio) s.eff_pack.audio_mode = engine::AudioMode::generate;
    }
    if (s.eff_pack.audio_mode == engine::AudioMode::none) strip_audio(s);

    if (fn) {
      s.relay.fn = fn, s.relay.ctx = ctx;
      auto& b = s.relay.base;
      b.steps = options_.pack.knots.size() > 1 ? int(options_.pack.knots.size()) - 1 : 6;
      b.blocks = b.total_blocks = model::block_count, b.resident_blocks = model_.resident_blocks;
      b.is_spark = s.eff_attn.variant == plan::Variant::spark ? 1 : 0, b.spark_topk = s.eff_attn.topk;
      b.cc = model_.profile.facts.cc, b.gpu_name = gpu_name_.c_str(), b.quant = model::quant_label(model_.profile.precision);
      b.vram_budget = options_.vram_budget_bytes, b.encode_ms = b.dit_ms = b.decode_ms = -1.0, b.cuda_stream = stream;
    }

    active_stream_ = stream;
    ScopeGuard clear_stream{[&] { active_stream_ = nullptr; }};

    encode_and_pack(s, stream, out);
    engine::Codecs::PrefetchGuard prep_guard;
    if (!in.request) {
      std::vector<engine::Stage> stages;
      if (s.request.dwd_adapter.empty() && options_.dwd_adapter.empty()) {
        stages.push_back((s.request.video_t == 1 && !options_.image_vae.empty()) ? engine::Stage::image_dec
                                                                                : engine::Stage::video_dec);
      }
      if (s.eff_pack.audio_mode == engine::AudioMode::generate && s.request.audio_t > 0)
        stages.push_back(engine::Stage::audio_dec);
      if (!stages.empty()) {
        const bool dit_streaming = model_.resident_blocks < model::block_count;
        prep_guard = ensure_codecs().prefetch(stages, dit_streaming ? 2 : 4);
      }
    }
    model::Result dit_result = run_dit(s, in, stream, out);
    engine::Decoded decoded;
    if (!in.request) decoded = decode_outputs(s, dit_result, stream, out);

    out.peak_bytes = std::max(s.dit_peak_bytes, model_.heap.mapped() + model_.branch_heap.mapped() + model_.arena.capacity());
    if (model_.profile.residency == gpu::Residency::park) park_heaps(stream);

    out.frames = std::move(decoded.frames), out.frame_count = decoded.frame_count;
    out.width = decoded.width, out.height = decoded.height;
    out.fps = (out.frame_count > 1 || model_.weights.has_audio) ? 24.f : 0.f;
    out.audio = std::move(decoded.audio), out.audio_rate = decoded.audio_rate;
    out.latent = std::move(dit_result.video), out.latent_c = model::latent_channels;
    out.latent_t = s.request.video_t, out.latent_h = s.request.video_h, out.latent_w = s.request.video_w;
    out.step_ms = std::move(dit_result.step_ms);

    const double dit_ms = dit_result.refiner_ms + std::accumulate(out.step_ms.begin(), out.step_ms.end(), 0.0);
    const double total_ms = since_ms(start);
    if (!in.request && !s.relay.fn) {
      log("stages", std::format("prompt_ms={:.1f} sheet_ms={:.1f} keyframe_ms={:.1f} guide_ms={:.1f} sound_ms={:.1f} pack_ms={:.1f} "
                                "restore_ms={:.1f} sample_ms={:.1f} decode_ms={:.1f}",
                                s.prompt_ms, s.sheet_ms, s.keyframe_ms, s.guide_ms, s.sound_ms, out.pack_ms,
                                out.restore_ms, out.sample_ms, out.decode_ms));
    }
    if (s.relay.fn) {
      s.relay.base.dit_ms = dit_ms;
      s.relay.emit(H3_STAGE_DONE, total_ms);
    }

    const int frames = vae::Decoder::output_frames(s.request.video_t);
    engine::RenderLine line{.name = s.name,
                            .output_s = frames <= 1 ? 0.0 : frames / 24.0,
                            .megapixels = double(s.request.video_h) * 16 * s.request.video_w * 16 / (1024.0 * 1024.0),
                            .total_s = total_ms / 1000.0,
                            .dit_s = dit_ms / 1000.0,
                            .frames = frames};
    if (!in.request) line.encode_s = out.encode_ms / 1000.0, line.decode_s = out.decode_ms / 1000.0, line.vae = decoded.vae_label;
    write_text(engine::render_line(line));
    perf::state().emit(model::block_count - model_.resident_blocks, model::block_count,
                       in.request ? 0.0 : out.encode_ms, dit_ms, in.request ? 0.0 : out.decode_ms, total_ms);
    return out;
  }

  void free_vram(cudaStream_t stream) override {
    if (stream) gpu::sync_setup(stream);
    model_.graph_cache.reset();
    park_heaps(stream);
    codecs_.reset();
    if (stream) gpu::sync_setup(stream);
  }

 private:
  void clear_model_state(bool release_va) noexcept {
    model_.graph_cache.reset();
    if (release_va) plan::close(model_.plan);
    else plan::release_caches(model_.plan);
    model_.arena.release();
    if (release_va) model_.branch_heap.release_va();
    else model_.branch_heap.reset();
    model_.ref_lora.reset();
    model_.refiner_pinned.reset();
    if (release_va) model_.heap.release_va();
    else model_.heap.reset();
    model_.stream_pieces = {};
    model_.weights = {};
    model_.buffers = {};
    model_.resident_blocks = 0;
  }

  void release_resources(cudaStream_t stream) noexcept {
    if (stream) gpu::drain_teardown(stream);
    cache_ = engine::Cache{};
    codecs_.reset();
    clear_model_state(true);
    is_ready_ = false;
  }

  std::size_t effective_budget_bytes() const {
    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const std::size_t hw = free_b + model_.arena.capacity() + model_.heap.mapped() + model_.branch_heap.mapped();
    constexpr std::size_t k_ctx_overhead = std::size_t(450) << 20;
    if (options_.vram_budget_bytes == 0) return hw;
    return std::min(hw, options_.vram_budget_bytes > k_ctx_overhead ? options_.vram_budget_bytes - k_ctx_overhead : 0);
  }

  void release_dit_host_pins(cudaStream_t stream) {
    if (stream) gpu::sync_setup(stream);
    plan::release_caches(model_.plan);
    model_.heap.unpin_host();
    model_.branch_heap.unpin_host();
  }

  void park_heaps(cudaStream_t stream, const char* reason = nullptr) {
    if (stream) gpu::sync_setup(stream);
    plan::release_caches(model_.plan);
    model_.arena.release();
    bool parked = false;
    if (model_.heap.used() > 0 && !model_.heap.is_parked()) {
      model_.heap.park(stream, HostPin::unpinned);
      parked = true;
    }
    if (model_.branch_heap.used() > 0 && !model_.branch_heap.is_parked()) {
      model_.branch_heap.park(stream, HostPin::unpinned);
      parked = true;
    }
    model_.heap.unpin_host();
    model_.branch_heap.unpin_host();
    if (parked && reason) perf::state().record_heap_park(reason);
  }

  void ensure_vram(cudaStream_t stream, std::size_t need_bytes, std::size_t headroom_bytes,
                   const char* reason = "ensure_vram") {
    {
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const std::size_t avail = free_b + model_.arena.capacity();
        if (avail < need_bytes + headroom_bytes) {
          text_encoder::evict_gpu_cache_to_free((need_bytes + headroom_bytes) - avail);
        }
      }
    }
    const std::size_t budget = effective_budget_bytes();
    const std::size_t mapped = model_.heap.mapped() + model_.branch_heap.mapped();
    if (mapped + need_bytes + headroom_bytes <= budget) {
      if (model_.arena.capacity() > need_bytes) model_.arena.release();
      return;
    }
    model_.arena.release();
    const std::size_t keep_budget_bytes = budget > need_bytes + headroom_bytes ? budget - need_bytes - headroom_bytes : 0;
    bool evicted = false;
    if (model_.branch_heap.mapped() > 0 && mapped > keep_budget_bytes && !model_.branch_heap.is_parked()) {
      model_.branch_heap.park(stream, HostPin::unpinned);
      evicted = true;
    }
    const std::size_t branch_mapped = model_.branch_heap.mapped();
    const std::size_t heap_budget_bytes = keep_budget_bytes > branch_mapped ? keep_budget_bytes - branch_mapped : 0;
    if (model_.heap.mapped() <= heap_budget_bytes) {
      if (evicted && reason) perf::state().record_heap_park(reason);
      return;
    }
    const auto& w = model_.weights;
    std::size_t keep_bytes = 0;
    if (heap_budget_bytes > 0 && model_.heap.used() > 0) {
      for (int r = model::block_count - 1; r >= 1; --r) {
        if (w.block_offset[r] > 0 && w.block_offset[r] <= heap_budget_bytes) {
          keep_bytes = w.block_offset[r];
          break;
        }
      }
      if (keep_bytes == 0 && w.non_block_bytes > 0 && w.non_block_bytes <= heap_budget_bytes)
        keep_bytes = w.non_block_bytes;
    }
    model_.heap.set_resident(keep_bytes, stream, HostPin::unpinned);
    if (reason) perf::state().record_heap_park(reason);
  }

  std::string_view picture_label() const noexcept {
    return model_.weights.has_audio ? model::prompt_format::k_video_picture_label
                                    : model::prompt_format::k_image_picture_label;
  }

  engine::Codecs& ensure_codecs() {
    if (!codecs_) codecs_ = std::make_unique<engine::Codecs>(model::make_codec_paths(options_));
    return *codecs_;
  }

  engine::Cache make_cache(cudaStream_t fallback_stream) {
    auto cur_st = [this, fallback_stream] { return active_stream_ ? active_stream_ : fallback_stream; };
    engine::Encoders encoders{
        .prepare = [this, cur_st](const h3_inputs& in, const engine::Geometry& g, bool np, bool nsh, bool ng, bool ns,
                                  bool nkf) {
          engine::Codecs& codecs = ensure_codecs();
          int pf = 0;
          for (const engine::GuideGeometry& gg : g.guides)
            pf += (active_prompt_frames_ > 0) ? std::min(gg.frames, active_prompt_frames_) : gg.frames;
          const std::size_t need = codecs.encode_scratch_bytes(g, np, nsh, ng, ns, nkf);
          const std::size_t floor = np ? ((std::size_t(2200) << 20) + std::size_t(pf / 24) * (std::size_t(40) << 20)) : 0;
          ensure_vram(cur_st(), std::max(need, floor), std::size_t(512) << 20);
          codecs.start_prep(in, g, ng, ns);
        },
        .should_overlap = [this] { return codecs_ && codecs_->should_overlap_encode(); },
        .set_overlap = [this](bool active) { if (codecs_) codecs_->set_encode_overlap(active); },
        .prompt = [this, cur_st](const h3_inputs& in, const engine::Geometry& g) {
          const bool cap = (active_prompt_frames_ == 0) && (options_.codec_opsd.mode == engine::RefTokensMode::pcrg);
          engine::Geometry pg = g;
          if (active_prompt_frames_ > 0 && pg.guides.size() == 1 && pg.guides[0].frames > active_prompt_frames_)
            pg.guides[0].frames = active_prompt_frames_;
          return ensure_codecs().encode_prompt(in, pg, model_.arena, cur_st(), options_.is_cache, active_gazes_, cap,
                                               picture_label(), active_keyframes_);
        },
        .sheets = [this, cur_st](const h3_inputs& in, const engine::Geometry& g) { return ensure_codecs().encode_sheets(in, g, model_.arena, cur_st()); },
        .guides = [this, cur_st](const h3_inputs& in, const engine::Geometry& g) { return ensure_codecs().encode_guides(in, g, model_.arena, cur_st()); },
        .sound = [this, cur_st](const h3_inputs& in, const engine::Geometry& g) { return ensure_codecs().encode_sound(in, g, model_.arena, cur_st()); },
        .keyframes = [this, cur_st](const engine::KeyframeInputs& kf, const engine::Geometry& g) { return ensure_codecs().encode_keyframes(kf, g, model_.arena, cur_st()); },
    };
    return engine::Cache(identity_of(options_), std::move(encoders));
  }

  void load_ref_lora() {
    std::unique_ptr<lora::RefBranch> next_ref;
    if (!options_.codec_opsd.lora.empty()) {
      engine::check_file(options_.codec_opsd.lora, "Ref LoRA");
      next_ref = lora::RefBranch::open(
          options_.codec_opsd.lora,
          {model::block_count, model::hidden, model::ffn, model::heads, model::head_dim},
          options_.codec_opsd.lora_strength);
      log("codec_opsd", std::format("ref_lora={} pinned_mib={:.1f}", options_.codec_opsd.lora.filename().string(),
                                    double(next_ref->host_bytes()) / (1024.0 * 1024.0)));
    }
    model_.ref_lora = std::move(next_ref);
  }

  void load_weights(cudaStream_t stream, h3_progress_fn fn, void* ctx) {
    check_h3_files(options_);
    is_ready_ = false;
    const bool dwd_has_dit = model::has_dit_adapter_tensors(options_.dwd_adapter);
    const fs::path overlay = model::resolve_adapter_overlay(options_);
    const std::vector<lora::File> eff = effective_loras(options_, dwd_has_dit);
    const lora::Stack stack = lora::open(eff, model::linears(), model::lora_policy());
    model_.vram_budget = options_.vram_budget_bytes;
    model::W4A4LoadOptions w4a4_opts = make_w4a4_opts(options_, overlay);
    if (dwd_has_dit) {
      log("dwd_adapter",
          std::format("folding DiT adapter overlay + LoRA from {}", options_.dwd_adapter.filename().string()));
    } else if (!overlay.empty()) {
      log("adapter_overlay", std::format("folding DiT adapter overlay + LoRA from {}{}", overlay.filename().string(),
                                         options_.dwd_adapter.empty() ? " (Video VAE mode)" : ""));
    }
    if (fn) {
      w4a4_opts.on_calibrate = make_calibrate_cb(fn, ctx, model_.profile.facts.cc, gpu_name_,
                                                 model::quant_label(model_.profile.precision), options_.vram_budget_bytes, stream, {});
      w4a4_opts.on_calibrate(0, model::block_count, 0.0, "load:" + options_.checkpoint.filename().string());
    }
    if (stream) gpu::sync_setup(stream);
    clear_model_state(false);
    model::load(model_, options_.checkpoint, stack, stream, w4a4_opts);
    model::apply_pdd_defaults(options_, model_.weights.pdd_steps, model_.weights.pdd_sigmas, model_.weights.has_audio);
    if (model_.weights.pdd_steps > 1) {
      log("pdd", std::format("active config: steps={} sampler={} cfg={:.1f} mp={:.2f} audio={} image_vae={}",
                             options_.pack.knots.size() > 1 ? int(options_.pack.knots.size()) - 1 : 0,
                             options_.sampler_name, options_.cfg_scale, options_.pack.megapixels,
                             options_.pack.audio_mode == engine::AudioMode::none ? "none" : "on",
                             options_.image_vae.empty() ? "off" : options_.image_vae.filename().string()));
      if (!model_.weights.has_audio && options_.image_vae.empty() && !options_.has_explicit_image_vae) {
        write_text("tela: hint: no 2D Image VAE found in models/vae/ (falling back to 3D video VAE); "
                   "download minimax_h3_image_vae_fp16.safetensors from Comfy-Org/MiniMax-H3-Image "
                   "(vae/minimax_h3_image_vae_fp16.safetensors)");
      }
    }
    if (!loras_with(eff, lora::Apply::branch).empty()) model::attach_branches(model_, stack, stream);
    else model_.branch_heap.reset();
    load_ref_lora();
    cache_ = make_cache(stream);
    is_ready_ = true;
  }

  void write_banner(double ready_s) const {
    const engine::PackSettings& pack = options_.pack;
    write_text(engine::banner({.model = options_.checkpoint.stem().string(),
                               .ready_s = ready_s,
                               .gpu = gpu_name_,
                               .profile = model_.profile,
                               .power_limit_w = {},
                               .loras = options_.loras,
                               .attention = options_.attention,
                               .dense_steps = pack.knots.empty() ? 0 : plan::warmup_steps(options_.attention, int(pack.knots.size()) - 1),
                               .weights_bytes = model_.heap.used(),
                               .arena_bytes = model_.arena.capacity(),
                               .peak_bytes = model_.heap.mapped() + model_.branch_heap.mapped() + model_.arena.capacity(),
                               .vram_bytes = model_.profile.facts.vram,
                               .is_colour = engine::has_colour(2),
                               .resident_blocks = model_.resident_blocks,
                               .total_blocks = model::block_count}));
  }

  void prepare_canvas_inputs(RenderState& s) const {
    if (options_.canvas.empty()) {
      if (!options_.mask.empty() || s.eff_pack.is_facefix)
        throw std::runtime_error("inpaint: --mask and --facefix require --canvas <image|video>");
      if (s.eff_pack.denoise < 1.f - 1e-6f)
        throw std::runtime_error("inpaint: --denoise < 1.0 requires --canvas <image|video>");
      return;
    }
    const int max_frames = s.eff.frames > 0 ? engine::round_up_frames(s.eff.frames) : 0;
    const engine::inpaint::CanvasMedia cm = engine::inpaint::load_canvas(options_.canvas, max_frames);
    int full_frames = 1;
    if (s.eff.frames > 1) full_frames = engine::round_up_frames(s.eff.frames);
    else if (s.eff.frames == 0 && cm.count >= 5) full_frames = ((cm.count - 5) / 17) * 17 + 5;
    else if (s.eff.frames == 0 && cm.count != 1)
      throw std::runtime_error("inpaint: canvas video needs at least 5 frames (or pass --frames 1)");
    if (cm.count < full_frames)
      throw std::runtime_error("inpaint: canvas has " + std::to_string(cm.count) + " frames, " +
                               std::to_string(full_frames) + " needed");

    const double scale =
        options_.has_explicit_megapixels ? std::sqrt(s.eff_pack.megapixels * 1024.0 * 1024.0 / (double(cm.width) * cm.height)) : 1.0;
    const auto round32 = [](double v) { return std::max(32, int(std::nearbyint(v / 32.0)) * 32); };
    const int full_w = (s.eff.width || s.eff.height) ? s.eff.width : round32(cm.width * scale);
    const int full_h = (s.eff.width || s.eff.height) ? s.eff.height : round32(cm.height * scale);

    s.has_canvas = true;
    s.canvas_frames = full_frames, s.canvas_w = full_w, s.canvas_h = full_h;
    s.canvas_orig_rgb = vae::fit_cover(cm.frames.data(), full_frames, cm.width, cm.height, full_w, full_h);
    if (!options_.mask.empty())
      s.canvas_orig_mask = engine::inpaint::load_mask(options_.mask, full_frames, full_h, full_w);

    if (s.eff_pack.is_facefix) {
      if (s.canvas_orig_mask.empty())
        throw std::runtime_error("inpaint: --facefix requires --mask <mask.png|mask.mp4>");
      const double explicit_mp = options_.has_explicit_megapixels ? s.eff_pack.megapixels : 0.0;
      s.crop_plan = engine::inpaint::plan_facefix_crop(s.canvas_orig_mask, full_frames, full_h, full_w, explicit_mp, 32);
      s.canvas_render_rgb = engine::inpaint::crop_and_resize_rgb(s.canvas_orig_rgb.data(), full_frames, s.crop_plan);
      s.canvas_render_mask = engine::inpaint::crop_and_resize_mask(s.canvas_orig_mask, full_frames, s.crop_plan);
      s.eff.width = s.crop_plan.render_w, s.eff.height = s.crop_plan.render_h, s.eff.frames = full_frames;
      log("inpaint", std::format("mode=facefix full={}x{} crop={},{} {}x{} render={}x{} frames={} denoise={:.2f}",
                                 full_w, full_h, s.crop_plan.x, s.crop_plan.y, s.crop_plan.w, s.crop_plan.h,
                                 s.crop_plan.render_w, s.crop_plan.render_h, full_frames, s.eff_pack.denoise));
    } else {
      s.eff.width = full_w, s.eff.height = full_h, s.eff.frames = full_frames;
      log("inpaint", std::format("mode=canvas size={}x{} frames={} mask={} denoise={:.2f}",
                                 full_w, full_h, full_frames, s.canvas_orig_mask.empty() ? "none" : "yes",
                                 s.eff_pack.denoise));
    }
  }

  engine::Prompt encode_extra_prompt(const RenderState& s, engine::Codecs& codecs, const ConditioningResult& cond,
                                     const char* prompt_text, cudaStream_t stream) {
    h3_inputs in = s.eff;
    in.prompt = prompt_text;
    engine::Geometry g = s.geometry;
    if (s.wplan.is_windowed() && g.guides.size() == 1)
      g.guides[0].frames = std::min(g.guides[0].frames, engine::window_pixel_frames(s.wplan.window_t));
    ensure_vram(stream, codecs.encode_scratch_bytes(g, true, false, false, false, false), std::size_t(512) << 20);
    return codecs.encode_prompt(in, g, model_.arena, stream, options_.is_cache,
                                (cond.gazes && options_.codec_opsd.is_vlm_drop) ? &*cond.gazes : nullptr, false,
                                picture_label(), active_keyframes_);
  }

  ConditioningResult encode_conditioning(RenderState& s, engine::Codecs& codecs, cudaStream_t stream,
                                         engine::RenderResult& out) {
    ConditioningResult cond;
    cond.has_guide = s.geometry.has_guides();
    cond.is_pcrg = cond.has_guide && (options_.codec_opsd.mode == engine::RefTokensMode::pcrg);

    const auto mark = Clock::now();
    if (!s.wplan.is_windowed() && cond.has_guide && options_.codec_opsd.is_enabled && !cond.is_pcrg) {
      const auto g0 = Clock::now();
      cond.gazes = codecs.gaze(s.eff, s.geometry, options_.codec_opsd);
      cond.gaze_ms = since_ms(g0);
    }

    active_gazes_ = (cond.gazes && options_.codec_opsd.is_vlm_drop) ? &*cond.gazes : nullptr;
    active_keyframes_ = s.keyframes.empty() ? nullptr : &s.keyframes;
    active_prompt_frames_ = s.wplan.is_windowed() ? engine::window_pixel_frames(s.wplan.window_t) : 0;
    const engine::Cache::Result encoded = cache_.refresh(s.eff, s.geometry, !options_.is_cache, active_keyframes_);
    out.encode_ms = since_ms(mark), out.is_cache_hit = encoded.is_hit;
    if (s.relay.fn) {
      s.relay.base.encode_ms = out.encode_ms;
      s.relay.emit(H3_STAGE_ENCODE_DONE, out.encode_ms);
    }
    s.prompt_ms = encoded.prompt_ms, s.sheet_ms = encoded.sheet_ms, s.guide_ms = encoded.guide_ms,
    s.sound_ms = encoded.sound_ms, s.keyframe_ms = encoded.keyframe_ms;
    cond.cached_encoded = &encoded.encoded;

    if (s.eff.cfg_scale > 1.0f) {
      const auto neg_t0 = Clock::now();
      cond.cfg_encoded = encoded.encoded;
      cond.cfg_encoded->prompt_neg = encode_extra_prompt(s, codecs, cond, s.eff.prompt_neg ? s.eff.prompt_neg : "", stream);
      const double neg_ms = since_ms(neg_t0);
      s.prompt_ms += neg_ms, out.encode_ms += neg_ms;
    }
    return cond;
  }

  std::vector<engine::Prompt> encode_window_prompts(RenderState& s, engine::Codecs& codecs,
                                                    const ConditioningResult& cond, cudaStream_t stream,
                                                    engine::RenderResult& out) {
    std::vector<engine::Prompt> win_prompts;
    if (cond.has_guide || !s.eff.prompt) return win_prompts;
    const std::string_view prompt_sv(s.eff.prompt);
    const engine::PromptBeats beats = engine::split_prompt_for_windows(prompt_sv, s.wplan, !options_.is_window_rope_global);
    const int n_win = int(s.wplan.windows.size());
    if (!beats.had_separator && prompt_sv.find("||") != std::string_view::npos) {
      std::fprintf(stderr,
                   "tela: warning: prompt contains `||` without surrounding whitespace; using the full prompt for all %d windows (put spaces or newlines around `||` to split beats).\n",
                   n_win);
    } else if (beats.had_separator && beats.beat_count < 2) {
      std::fprintf(stderr,
                   "tela: warning: prompt beat separator produced only %d non-empty beat; using the full prompt for all %d windows.\n",
                   beats.beat_count, n_win);
    } else if (beats.beat_count > 0 && beats.beat_count != n_win) {
      std::fprintf(stderr, "tela: warning: prompt has %d beats for %d context windows (%s).\n", beats.beat_count, n_win,
                   beats.beat_count > n_win ? "trailing beats will be dropped"
                                            : "last beat will repeat for remaining windows");
    }
    if (beats.texts.size() != s.wplan.windows.size()) return win_prompts;

    const auto sp_t0 = Clock::now();
    win_prompts.reserve(beats.texts.size());
    for (const std::string& wp_str : beats.texts)
      win_prompts.push_back(encode_extra_prompt(s, codecs, cond, wp_str.c_str(), stream));
    const double sp_ms = since_ms(sp_t0);
    s.prompt_ms += sp_ms, out.encode_ms += sp_ms;
    log("context_window_prompts", std::format("windows={} ms={:.1f}", win_prompts.size(), sp_ms));
    return win_prompts;
  }

  void encode_canvas_stage(RenderState& s, engine::Codecs& codecs, cudaStream_t stream, engine::RenderResult& out) {
    if (!s.has_canvas) return;
    const auto c0 = Clock::now();
    const std::uint8_t* rgb = s.crop_plan.active ? s.canvas_render_rgb.data() : s.canvas_orig_rgb.data();
    const std::span<const float> mask = s.crop_plan.active ? std::span<const float>(s.canvas_render_mask)
                                                           : std::span<const float>(s.canvas_orig_mask);
    const std::size_t need = codecs.canvas_encode_scratch_bytes(s.geometry.frames, s.geometry.height, s.geometry.width);
    ensure_vram(stream, need, std::size_t(512) << 20);
    s.encoded_canvas.latent =
        codecs.encode_canvas(rgb, s.geometry.frames, s.geometry.height, s.geometry.width, model_.arena, stream);
    s.encoded_canvas.t = s.geometry.video_t;
    s.encoded_canvas.h = s.geometry.height / 16;
    s.encoded_canvas.w = s.geometry.width / 16;
    if (!mask.empty()) {
      std::vector<int> starts;
      const engine::inpaint::MaskGrid grid = engine::h3_mask_grid(s.geometry.frames, starts);
      s.encoded_canvas.mask =
          engine::inpaint::reduce_mask_to_latent(mask, s.geometry.frames, s.geometry.height, s.geometry.width, grid);
    }
    out.encode_ms += since_ms(c0);
  }

  void pack_dit_request(RenderState& s, engine::Codecs& codecs, const ConditioningResult& cond,
                        std::size_t eff_budget_bytes, cudaStream_t stream, engine::RenderResult& out) {
    const auto mark = Clock::now();
    std::optional<engine::Encoded> augmented;
    const engine::Encoded* src_encoded = &cond.source();
    if (s.has_canvas || !s.refmod_blocks.empty()) {
      augmented = cond.source();
      if (s.has_canvas) augmented->canvas = s.encoded_canvas;
      if (!s.refmod_blocks.empty()) augmented->refmods = s.refmod_blocks;
      src_encoded = &*augmented;
    }
    if (!s.wplan.is_windowed()) {
      model::Options pack_opts = options_;
      pack_opts.pack = s.eff_pack;
      s.request = cond.is_pcrg
                      ? pack_with_pcrg(*src_encoded, s.eff, s.geometry, pack_opts)
                      : (cond.gazes ? pack_with_codec_gaze(*src_encoded, *cond.gazes, cond.gaze_ms, s.eff, s.geometry,
                                                           pack_opts)
                                    : engine::pack(*src_encoded, s.eff, s.eff_pack));
      s.request.dwd_adapter = options_.dwd_adapter;
      out.pack_ms = since_ms(mark);
      return;
    }

    const std::vector<engine::Prompt> win_prompts = encode_window_prompts(s, codecs, cond, stream, out);
    s.wpacked = engine::pack_windows(*src_encoded, s.eff, s.eff_pack, s.wplan, options_.is_window_rope_global, win_prompts);
    s.wpacked.base_request.dwd_adapter = options_.dwd_adapter;
    const int steps = std::max(1, int(s.wpacked.base_request.sigmas.size()) - 1);
    s.window_schedule = engine::resolve_window_schedule(options_.window_blend, steps, cond.has_guide);
    const std::string blend_label = format_window_blend(options_.window_blend);
    const int carry_tok = s.window_schedule.seq_steps <= 0
                              ? 0
                              : (s.window_schedule.carry_tokens > 0 ? s.window_schedule.carry_tokens : s.wplan.overlap_t);
    const int carry_f = carry_tok > 0 ? engine::window_pixel_frames(carry_tok) : 0;
    log("context_window",
        std::format("mode={} total_t={} ({}f) W={} ({}f) S={} O={} windows={} rope={} blend={} seq_steps={}/{} carry={}({}f)",
                    s.wplan.auto_windowed ? "auto" : "explicit", s.geometry.video_t, s.geometry.frames,
                    s.wplan.window_t, engine::window_pixel_frames(s.wplan.window_t), s.wplan.stride_t, s.wplan.overlap_t,
                    s.wplan.windows.size(), options_.is_window_rope_global ? "global" : "local", blend_label,
                    s.window_schedule.seq_steps, steps, carry_tok, carry_f));
    if (s.wplan.auto_windowed) {
      const double need_gb = double(s.wplan.est_single_pass_bytes) / double(std::size_t(1) << 30);
      const double bud_gb = double(eff_budget_bytes) / double(std::size_t(1) << 30);
      const bool is_int4 = model_.profile.precision.weights == linear::Format::int4 ||
                           model_.profile.precision.weights == linear::Format::nvfp4;
      std::fprintf(stderr,
                   "tela: context windowing enabled (single-pass needs ~%.1f GiB > %.1f GiB VRAM budget; %zu windows of %df, blend=%s).%s%s\n",
                   need_gb, bud_gb, s.wplan.windows.size(), engine::window_pixel_frames(s.wplan.window_t),
                   blend_label.c_str(),
                   cond.has_guide ? "" : " Tip: separate per-window prompt beats with `||` (or `|`) so each window gets its own prompt.",
                   is_int4 ? " Lower --size/--frames or raise --vram-budget for single-pass."
                           : " Consider --quant dit=w4a8 with an INT4/W4A4 checkpoint (~11.8 GB) or lower --size/--frames for single-pass.");
    }

    const std::vector<engine::WindowPins> pins = engine::plan_window_pins(s.wplan, s.window_schedule);
    s.ctx_windows.reserve(s.wplan.windows.size());
    for (std::size_t wi = 0; wi < s.wplan.windows.size(); ++wi) {
      const auto& w = s.wplan.windows[wi];
      s.ctx_windows.push_back({std::move(s.wpacked.windows[wi].layout), std::move(s.wpacked.windows[wi].cond_video),
                               std::move(s.wpacked.windows[wi].cond_audio), w.video_begin, w.video_len,
                               w.audio_begin, w.audio_len, w.video_weights, w.audio_weights,
                               std::move(s.wpacked.windows[wi].text), pins[wi].video, pins[wi].audio});
    }
    const auto& br = s.wpacked.base_request;
    s.request.video_t = br.video_t, s.request.video_h = br.video_h, s.request.video_w = br.video_w;
    s.request.audio_t = br.audio_t, s.request.audio_scale = br.audio_scale;
    out.pack_ms = since_ms(mark);
  }

  void encode_and_pack(RenderState& s, cudaStream_t stream, engine::RenderResult& out) {
    perf::Range nvtx_encode("encode");
    if (s.eff.request) {
      s.request = engine::request::read(s.eff.request);
      s.name = fs::path(s.eff.request).parent_path().filename().string();
      return;
    }
    if (!options_.first_frame.empty()) {
      engine::check_file(options_.first_frame, "first_frame");
      s.first_frame_pic = engine::read_picture(options_.first_frame);
      s.keyframes.first = {s.first_frame_pic.rgb.data(), s.first_frame_pic.width, s.first_frame_pic.height, 0.0};
    }
    if (!options_.last_frame.empty()) {
      engine::check_file(options_.last_frame, "last_frame");
      if (!options_.first_frame.empty() && same_file_path(options_.first_frame, options_.last_frame)) {
        s.keyframes.last = s.keyframes.first;
      } else {
        s.last_frame_pic = engine::read_picture(options_.last_frame);
        s.keyframes.last = {s.last_frame_pic.rgb.data(), s.last_frame_pic.width, s.last_frame_pic.height, 0.0};
      }
    }
    prepare_canvas_inputs(s);
    if (!options_.refmods.empty()) {
      const bool allow_audio =
          model_.weights.has_audio && s.eff_pack.audio_mode != engine::AudioMode::none && s.eff.frames != 1;
      s.refmod_blocks = load_refmod_blocks(options_.refmods, allow_audio);
      s.eff_pack.visual_refmod_count = int(std::count_if(
          s.refmod_blocks.begin(), s.refmod_blocks.end(),
          [](const engine::RefModBlock& b) { return b.kind != refmod::Kind::audio; }));
    }
    if (!s.eff_pack.pins.empty()) s.keyframes.pinned = engine::input_sheets(s.eff);
    s.geometry = engine::geometry(s.eff, s.eff_pack, s.keyframes.empty() ? nullptr : &s.keyframes);
    if (s.geometry.frames == 1) {
      s.eff_pack.audio_mode = engine::AudioMode::none;
      strip_audio(s);
    }
    if (s.geometry.guides.size() > 1) {
      if (options_.window_frames > 0)
        throw std::runtime_error("multi-video rendering does not support --window-frames");
      if (options_.codec_opsd.mode == engine::RefTokensMode::pcrg)
        throw std::runtime_error("multi-video rendering does not support --ref-tokens pcrg; use --ref-tokens full or --ref-tokens codec");
      if (!options_.codec_opsd.ref_mask.empty())
        throw std::runtime_error("multi-video rendering does not support --ref-mask");
      if (s.eff_pack.audio_mode == engine::AudioMode::forced && s.geometry.standalone_audio.reference_t <= 0)
        throw std::runtime_error("forced audio with multiple guide videos requires an explicit standalone audio file (--audio <path> or --ref <audio>)");
    }
    if (s.relay.fn) {
      s.relay.base.frames = s.geometry.frames, s.relay.base.width = s.geometry.width, s.relay.base.height = s.geometry.height;
      s.relay.base.video_t = s.geometry.video_t, s.relay.base.video_h = s.geometry.height / 16, s.relay.base.video_w = s.geometry.width / 16;
      s.relay.emit(H3_STAGE_ENCODE_START);
    }

    engine::Codecs& codecs = ensure_codecs();
    const bool need_video_enc = !s.geometry.sheets.empty() || s.geometry.has_guides() || s.geometry.has_keyframes() || s.has_canvas;
    const bool use_dwd = !options_.dwd_adapter.empty();
    const bool need_image_dec = !use_dwd && s.geometry.video_t == 1 && !options_.image_vae.empty();
    const bool need_audio = s.geometry.has_any_audio() ||
                            (s.eff_pack.audio_mode == engine::AudioMode::generate && s.geometry.audio_t > 0) ||
                            (s.geometry.is_remake && s.geometry.audio_t > 0 && s.geometry.target_audio_samples > 0);
    codecs.check_required(need_video_enc, !use_dwd && !need_image_dec, need_image_dec, need_audio);
    const std::size_t eff_budget_bytes = effective_budget_bytes();
    std::size_t ref_video_tokens = 0;
    for (const engine::GuideGeometry& gg : s.geometry.guides)
      ref_video_tokens += std::size_t(engine::latent_frames(gg.frames)) * std::size_t(gg.height / 32) * std::size_t(gg.width / 32);
    const std::size_t win_budget = s.geometry.guides.size() > 1 ? 0 : eff_budget_bytes;
    s.wplan = engine::plan_windows(s.geometry.video_t, s.geometry.audio_t, s.geometry.total_ref_audio_t(),
                                   options_.window_frames, options_.window_overlap, win_budget, s.geometry.height / 16,
                                   s.geometry.width / 16, ref_video_tokens);
    if (s.wplan.is_windowed() && !options_.dwd_adapter.empty())
      throw std::runtime_error("sampler: render_windowed does not support --dwd-adapter; disable --dwd-adapter or increase --window-frames");

    ScopeGuard finish_codecs{[&] {
      active_gazes_ = nullptr;
      active_keyframes_ = nullptr;
      active_prompt_frames_ = 0;
      codecs.finish_encode();
    }};
    const bool text_is_w4 = options_.text_precision == text_encoder::WeightPrecision::int4 ||
                            options_.text_precision == text_encoder::WeightPrecision::w4a8 ||
                            text_encoder::is_nvfp4_precision(options_.text_precision);
    const std::size_t enc_host_need_bytes = text_is_w4 ? (std::size_t(16) << 30) : (std::size_t(3) << 30);
    if (host_ram_tight_for(enc_host_need_bytes)) release_dit_host_pins(stream);
    const ConditioningResult cond = encode_conditioning(s, codecs, stream, out);
    encode_canvas_stage(s, codecs, stream, out);
    pack_dit_request(s, codecs, cond, eff_budget_bytes, stream, out);
  }

  model::Result run_dit(RenderState& s, const h3_inputs& in, cudaStream_t stream, engine::RenderResult& out) {
    auto mark = Clock::now();
    if (model_.branch_heap.is_parked()) model_.branch_heap.restore(stream);
    model::Progress dit_progress{};
    auto attach_progress = [&](int packed_rows, int steps) {
      if (!s.relay.fn) return;
      auto& b = s.relay.base;
      b.steps = steps, b.frames = vae::Decoder::output_frames(s.request.video_t);
      b.width = s.request.video_w * 16, b.height = s.request.video_h * 16;
      b.video_t = s.request.video_t, b.video_h = s.request.video_h, b.video_w = s.request.video_w;
      b.packed_rows = packed_rows, b.resident_blocks = model_.resident_blocks, b.stream_bytes = streamed_bytes(model_);
      s.relay.emit(H3_STAGE_SAMPLE_START);
      dit_progress.ctx = &s.relay;
      dit_progress.on_block = [](void* ctx, int step, int steps_, int block, int blocks, cudaStream_t st) {
        auto* r = static_cast<ProgressRelay*>(ctx);
        h3_progress_event ev = r->base;
        ev.stage = H3_STAGE_BLOCK, ev.step = step, ev.steps = steps_, ev.block = block, ev.blocks = blocks, ev.cuda_stream = st;
        r->fn(r->ctx, &ev);
      };
      dit_progress.on_step_x0 = [](void* ctx, int step, int steps_, const float* denoised, bool is_device,
                                   int vt, int vh, int vw, double step_ms, cudaStream_t st) {
        auto* r = static_cast<ProgressRelay*>(ctx);
        r->base.dit_ms = (r->base.dit_ms < 0.0 ? 0.0 : r->base.dit_ms) + step_ms;
        h3_progress_event ev = r->base;
        ev.stage = H3_STAGE_STEP_X0, ev.step = step, ev.steps = steps_, ev.video_t = vt, ev.video_h = vh, ev.video_w = vw;
        ev.stage_ms = step_ms, ev.denoised = denoised, ev.is_device = is_device ? 1 : 0, ev.cuda_stream = st;
        r->fn(r->ctx, &ev);
      };
      model_.progress = &dit_progress;
    };
    ScopeGuard detach_progress{[&] { model_.progress = nullptr; }};
    std::unique_ptr<model::hessian::Capture> hessian_cap;
    if (!options_.capture_hessians.empty()) {
      model::hessian::CaptureConfig hcfg{
          .out_dir = options_.capture_hessians,
          .layers = model::default_dit_layers(model::block_count),
          .group_names = model::hessian::av_group_names(),
          .max_dim = model::ffn,
          .scales_filename = "h3-act-scales.safetensors",
      };
      hessian_cap = std::make_unique<model::hessian::Capture>(hcfg);
      model_.hessian_capture = hessian_cap.get();
      log("hessian", std::format("capturing 200 DiT layers -> {} (vram={:.0f} MiB)",
                                 options_.capture_hessians.string(),
                                 double(hessian_cap->vram_bytes()) / (1024.0 * 1024.0)));
    }
    ScopeGuard detach_hessian{[&] { model_.hessian_capture = nullptr; }};

    plan::Settings win_attn = s.eff_attn;
    if (s.wplan.is_windowed()) {
      win_attn.reuse_blocks = 0, win_attn.reuse_adaptive = false;
      if (win_attn.step_cache == plan::StepCache::reuse) win_attn.step_cache = plan::StepCache::off;
    }
    const std::size_t stage_bytes =
        (s.wplan.is_windowed() || in.request || !s.request.dwd_adapter.empty())
            ? 0
            : ensure_codecs().decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w,
                                                   s.request.audio_t, s.eff_pack.audio_mode);
    if (!s.wplan.is_windowed()) {
      model::prepare(model_, s.request, s.eff_attn, stage_bytes, stream);
    } else {
      model::prepare(model_, model::make_window_request(s.wpacked.base_request, s.ctx_windows, s.window_schedule.seq_steps),
                     win_attn, 0, stream);
    }
    gpu::sync_setup(stream);
    out.restore_ms = since_ms(mark);
    const auto& base_sigmas = s.wplan.is_windowed() ? s.wpacked.base_request.sigmas : s.request.sigmas;
    const int base_steps = std::max(1, int(base_sigmas.size()) - 1);
    attach_progress(s.wplan.is_windowed() ? s.ctx_windows[0].layout.rows : s.request.layout.rows,
                    s.wplan.is_windowed() ? int(s.ctx_windows.size()) * base_steps : base_steps);
    mark = Clock::now();
    model::Result dit_res =
        s.wplan.is_windowed()
            ? model::render_windowed(model_, s.wpacked.base_request, s.ctx_windows, win_attn, stream,
                                     s.window_schedule.seq_steps)
            : model::render(model_, s.request, s.eff_attn, stream);
    out.sample_ms = since_ms(mark);
    if (hessian_cap) {
      gpu::sync_download(stream);
      hessian_cap->finalize();
      log("hessian", std::format("finalized Hessians in {}", options_.capture_hessians.string()));
    }
    s.dit_peak_bytes = model_.heap.mapped() + model_.branch_heap.mapped() + model_.arena.capacity();
    return dit_res;
  }

  engine::Decoded decode_outputs(RenderState& s, const model::Result& dit_res, cudaStream_t stream,
                                 engine::RenderResult& out) {
    engine::Codecs& codecs = ensure_codecs();
    ScopeGuard finish_decode{[&] { codecs.finish_decode(); }};
    const std::size_t decode_scratch =
        dit_res.dwd_frames.empty()
            ? codecs.decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w, s.request.audio_t,
                                          s.eff_pack.audio_mode)
            : ((s.eff_pack.audio_mode == engine::AudioMode::generate && s.request.audio_t > 0) ? (std::size_t(512) << 20)
                                                                                               : 0);
    if (decode_scratch > model_.arena.capacity())
      ensure_vram(stream, decode_scratch, std::size_t(256) << 20, "decode_vram");
    release_dit_host_pins(stream);
    if (s.relay.fn) {
      s.relay.base.dit_ms = dit_res.refiner_ms + std::accumulate(dit_res.step_ms.begin(), dit_res.step_ms.end(), 0.0);
      s.relay.emit(H3_STAGE_DECODE_START);
    }
    const auto mark = Clock::now();
    engine::Decoded decoded;
    {
      perf::Range nvtx_vae("vae_decode");
      decoded = codecs.decode(dit_res, s.request, s.eff, s.geometry, model_.arena, stream, s.eff_pack.audio_mode);
    }
    if (s.has_canvas && !s.canvas_orig_mask.empty() && !decoded.frames.empty()) {
      if (s.crop_plan.active) {
        decoded.frames = engine::inpaint::paste_back_crop(s.canvas_orig_rgb.data(), decoded.frames.data(),
                                                          s.canvas_orig_mask, s.canvas_frames, s.crop_plan,
                                                          options_.mask.feather_px);
        decoded.width = s.crop_plan.full_w;
        decoded.height = s.crop_plan.full_h;
      } else {
        decoded.frames = engine::inpaint::composite_full(s.canvas_orig_rgb.data(), decoded.frames.data(),
                                                         s.canvas_orig_mask, s.canvas_frames, s.canvas_h, s.canvas_w,
                                                         options_.mask.feather_px);
      }
    }
    out.decode_ms = since_ms(mark);
    if (s.relay.fn) {
      s.relay.base.decode_ms = out.decode_ms;
      if (!decoded.frames.empty() && decoded.frame_count > 0 && decoded.width > 0 && decoded.height > 0) {
        const int idx = decoded.frame_count / 2;
        const std::size_t fbytes = std::size_t(decoded.width) * std::size_t(decoded.height) * 3;
        if (std::size_t(idx + 1) * fbytes <= decoded.frames.size()) {
          s.relay.base.decoded_rgb = decoded.frames.data() + std::size_t(idx) * fbytes;
          s.relay.base.decoded_w = decoded.width, s.relay.base.decoded_h = decoded.height;
        }
      }
      s.relay.emit(H3_STAGE_DECODE_DONE, out.decode_ms);
    }
    return decoded;
  }

  model::Options options_;
  model::Model model_;
  std::unique_ptr<engine::Codecs> codecs_;
  engine::Cache cache_;
  const engine::GazeSet* active_gazes_ = nullptr;
  const engine::KeyframeInputs* active_keyframes_ = nullptr;
  int active_prompt_frames_ = 0;
  cudaStream_t active_stream_ = nullptr;
  std::string gpu_name_;
  fs::path prev_checkpoint_;
  std::vector<float> prev_raw_knots_;
  bool configured_ = false;
  bool is_ready_ = false;
};

void h3_validate(const engine::Options& common) {
  check_h3_files(resolve_h3_options(model::parse(common)), true);
}

void h3_quantize(const engine::Options& common, const fs::path& out_path, cudaStream_t stream,
                 h3_progress_fn fn, void* ctx) {
  const model::Options opts = resolve_h3_options(model::parse(common));
  check_h3_files(opts);

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opts.device));
  const bool dwd_has_dit = model::has_dit_adapter_tensors(opts.dwd_adapter);
  const fs::path overlay = model::resolve_adapter_overlay(opts);
  const std::vector<lora::File> eff_loras = effective_loras(opts, dwd_has_dit);
  for (const lora::File& lf : eff_loras) {
    if (lf.apply == lora::Apply::branch) {
      throw std::runtime_error("tela quantize folds LoRAs into exported weights; drop ':branch' from --lora " +
                               lf.path.filename().string());
    }
  }
  const lora::Stack stack = lora::open(eff_loras, model::linears(), model::lora_policy());
  const model::W4A4LoadOptions w4a4_opts = make_w4a4_opts(
      opts, overlay,
      make_calibrate_cb(fn, ctx, prop.major * 10 + prop.minor, parse::clean_gpu_name(prop.name),
                        opts.quantize_format == linear::Format::nvfp4 ? "NVFP4" : "W4A4",
                        opts.vram_budget_bytes, stream, out_path.filename().string()));
  if (opts.quantize_format == linear::Format::nvfp4)
    model::export_self_contained_nvfp4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
  else
    model::export_self_contained_w4a4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
}

}

namespace models::h3 {

const engine::Family& family() {
  static const engine::Family k_h3_family{
      .name = "h3",
      .probe = [](const Safetensors& st) -> std::optional<engine::ModelSpec> {
        if (!has_any_key(st, {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
                              "model.diffusion_model.blocks.0.attn.qkv_proj.q_weight",
                              "diffusion_model.blocks.0.attn.qkv_proj.weight",
                              "diffusion_model.blocks.0.attn.qkv_proj.q_weight", "blocks.0.attn.qkv_proj.weight",
                              "blocks.0.attn.qkv_proj.q_weight", "transformer_blocks.0.attn.to_qkv.weight",
                              "transformer.transformer_blocks.0.attn.to_qkv.weight"}))
          return std::nullopt;
        const bool has_audio =
            has_any_key(st, {"model.diffusion_model.audio_patch_proj.weight", "diffusion_model.audio_patch_proj.weight",
                             "audio_patch_proj.weight", "transformer.audio_proj_in.weight", "audio_proj_in.weight",
                             "model.diffusion_model.audio_proj_in.weight"});
        return engine::ModelSpec{"h3", model::block_count, 32, model::latent_channels,
                                 has_audio ? 24.f : 0.f, has_audio, has_audio};
      },
      .validate = &h3_validate,
      .find_default_ckpt = [](std::span<const parse::ModelRoot> roots, bool prefer_nvfp4) {
        return model::find_default_checkpoint(roots, prefer_nvfp4);
      },
      .create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<H3Pipeline>(); },
      .quantize = &h3_quantize,
  };
  return k_h3_family;
}

}

namespace model {

const char* quant_label(const gpu::Precision& p) noexcept {
  switch (p.weights) {
    case linear::Format::int4: return p.linear == linear::Path::w4a8 ? "W4A8" : "W4A4";
    case linear::Format::int8: return "W8A8";
    case linear::Format::bf16: return "BF16";
    case linear::Format::nvfp4: return p.linear == linear::Path::w4a8 ? "NVFP4A8" : "NVFP4";
  }
  return "W4A4";
}

std::filesystem::path resolve_adapter_overlay(const Options& options) {
  fs::path overlay;
  if (has_dit_overlay_tensors(options.dwd_adapter)) overlay = options.dwd_adapter;
  for (const lora::File& f : options.loras) {
    if (!has_dit_overlay_tensors(f.path)) continue;
    if (!overlay.empty() && same_file_path(overlay, f.path)) continue;
    if (f.apply != lora::Apply::fold) {
      throw std::runtime_error(f.path.filename().string() +
                               ": contains DiT adapter weight overrides (such as pi-H3) and requires ':fold' on an INT8/BF16 base checkpoint");
    }
    if (!overlay.empty()) {
      throw std::runtime_error("conflicting DiT adapter overlays: " + overlay.filename().string() + " and " +
                               f.path.filename().string());
    }
    overlay = f.path;
  }
  return overlay;
}

bool needs_weight_reload(bool is_ready, const Options& cur, const Options& next, const gpu::Precision& cur_precision,
                         const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                         const std::vector<lora::File>& next_eff) {
  return !is_ready || next.checkpoint != cur.checkpoint || next.device != cur.device ||
         next.dwd_adapter != cur.dwd_adapter || resolve_adapter_overlay(next) != resolve_adapter_overlay(cur) ||
         next.vram_budget_bytes != cur.vram_budget_bytes || next.act_scales != cur.act_scales ||
         next.hessians != cur.hessians || next.is_nvfp4_hadamard != cur.is_nvfp4_hadamard ||
         next_precision.weights != cur_precision.weights ||
         !same_loras(loras_with(next_eff, lora::Apply::fold), loras_with(cur_eff, lora::Apply::fold));
}

}
}
