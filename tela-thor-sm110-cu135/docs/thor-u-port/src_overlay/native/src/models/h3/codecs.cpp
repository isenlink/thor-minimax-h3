#include "models/h3/stages.h"

#include "core/check.h"
#include "core/duty.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/h3/audio_vae.h"
#include "models/h3/image_vae.h"
#include "models/h3/prompt_format.h"
#include "models/h3/video_vae.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <future>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::engine {
namespace {

namespace fs = std::filesystem;

struct ResidencyPolicy {
  static constexpr std::size_t k_tight_vram = std::size_t(12) << 30;
  static constexpr std::size_t k_overlap_min_vram = std::size_t(18) << 30;
  static constexpr std::size_t k_overlap_min_free = std::size_t(7680) << 20;
  static constexpr std::size_t k_resident_floor = std::size_t(8) << 30;
  static constexpr std::size_t k_overlap_headroom = std::size_t(512) << 20;
};

std::vector<std::string> remake_prefix_segments(int frames, std::size_t sheet_count) {
  std::vector<std::string> segs;
  segs.emplace_back("<Video 1>: ");
  const int n = frames > 0 ? ((frames + 11) / 12) : 0;
  const int padded = (n % 2 == 1) ? n + 1 : n;
  for (int i = 0; i < padded; i += 2)
    segs.push_back(std::format("<{}.{} seconds>", i / 2, (i + 1 < n) ? 2 : 0));
  for (std::size_t s = 0; s < sheet_count; ++s) segs.push_back(std::format("<Picture {}>: ", s + 1));
  return segs;
}

std::vector<std::uint8_t> fit_guide_rgb(const h3_video& v, const GuideGeometry& gg, bool is_remake) {
  if (is_remake) return vae::fit_cover(v.rgb, gg.frames, v.width, v.height, gg.width, gg.height);
  return vae::fit_guide(v.rgb, gg.frames, v.width, v.height, gg.feed_width, gg.feed_height, gg.width, gg.height);
}

bool is_tokenizer_dir(const fs::path& dir) {
  std::error_code ec;
  return !dir.empty() && fs::is_directory(dir, ec) && fs::is_regular_file(dir / "vocab.json", ec);
}

fs::path find_tokenizer(const CodecPaths& paths) {
  if (!paths.tokenizer.empty()) {
    if (!is_tokenizer_dir(paths.tokenizer))
      throw std::runtime_error("tokenizer not found (missing vocab.json): " + paths.tokenizer.string());
    return paths.tokenizer;
  }

  std::vector<fs::path> candidates;
  if (const fs::path dir = os::executable_dir(); !dir.empty()) {
    for (const char* rel : {"assets/qwen2-tokenizer", "../assets/qwen2-tokenizer",
                            "../../assets/qwen2-tokenizer", "../../../assets/qwen2-tokenizer"})
      candidates.push_back(dir / rel);
  }
  const auto roots = parse::model_search_roots(paths.has_explicit_models ? paths.models : fs::path{});
  for (const parse::ModelRoot& rt : roots)
    candidates.push_back(rt.dir / "text_encoders" / "qwen2-tokenizer");
  if (!paths.has_explicit_models && !paths.models.empty())
    candidates.push_back(paths.models / "text_encoders" / "qwen2-tokenizer");
#ifdef H3_ASSETS_DIR
  candidates.push_back(fs::path(H3_ASSETS_DIR) / "qwen2-tokenizer");
#endif
  for (const fs::path& candidate : candidates)
    if (is_tokenizer_dir(candidate)) return candidate;
  throw std::runtime_error("tokenizer not found: pass --tokenizer <dir> pointing to qwen2-tokenizer");
}

std::vector<h3_picture> checked_sheets(const h3_inputs& in, const Geometry& g, const char* stage) {
  std::vector<h3_picture> pics = input_sheets(in);
  if (pics.size() != g.sheets.size())
    throw std::runtime_error(std::string(stage) + ": sheet count does not match geometry");
  return pics;
}

std::vector<h3_video> checked_guides(const h3_inputs& in, const Geometry& g, const char* stage) {
  if (g.guides.empty()) return {};
  std::vector<h3_video> guides = input_guides(in);
  if (guides.size() != g.guides.size())
    throw std::runtime_error(std::string(stage) + ": guide count does not match geometry");
  return guides;
}

void ensure_arena(Arena& arena, std::size_t need) {
  if (arena.capacity() < need) arena.resize(need);
}

template <class T, class Fallback>
T await_or_run(std::optional<std::future<T>>& fut, Fallback&& fallback) {
  if (!fut) return fallback();
  T val = fut->get();
  fut.reset();
  return val;
}

template <class T>
void drain_future(std::optional<std::future<T>>& fut) {
  if (!fut) return;
  if (fut->valid()) fut->wait();
  fut.reset();
}

const char* vae_dec_label(vae::DecodePrecision prec) {
  switch (prec) {
    case vae::DecodePrecision::int8: return "int8";
    case vae::DecodePrecision::int8_bf16: return "int8:bf16";
    case vae::DecodePrecision::int4: return "w4a4";
  }
  return "int8";
}

}

struct Codecs::Impl {
  CodecPaths paths;
  fs::path tokenizer_dir;
  std::size_t vram_budget = 0;
  bool is_preload_codecs = false;
  std::atomic<int> encode_overlap_count{0};
  mutable std::atomic<std::size_t> overlap_need_bytes{0};

  mutable std::mutex state_mu;
  cudaStream_t prompt_stream = nullptr;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> text;
  mutable std::unique_ptr<vae::Encoder> video_enc;
  mutable std::unique_ptr<vae::Decoder> video_dec;
  mutable std::unique_ptr<vae::ImageDecoder> image_dec;
  std::unique_ptr<audio_vae::HostModel> audio;
  mutable std::unique_ptr<audio_vae::DecoderHostModel> audio_dec;

  struct PrefetchResult {
    std::unique_ptr<vae::Decoder> video_dec;
    std::unique_ptr<vae::ImageDecoder> image_dec;
    std::unique_ptr<audio_vae::DecoderHostModel> audio_dec;
  };

  struct PrepWaves {
    std::vector<audio_vae::Wave> guides;
    audio_vae::Wave standalone;
  };

  std::optional<std::future<std::vector<std::vector<std::uint8_t>>>> prep_guides_rgb;
  std::optional<std::future<PrepWaves>> prep_sound_waves;
  mutable std::shared_ptr<std::atomic<bool>> prefetch_cancel;
  mutable std::optional<std::future<PrefetchResult>> prefetch_fut;

  struct PrefixSheet {
    int width = 0, height = 0;
    std::vector<std::uint8_t> rgb;
    bool operator==(const PrefixSheet&) const = default;
  };
  std::vector<PrefixSheet> prefix_sheets;
  std::vector<std::vector<std::uint8_t>> prefix_vkeep;
  std::string prefix_picture_label;
  std::optional<text_encoder::Prefix> prefix;

  explicit Impl(const CodecPaths& p)
      : paths(p),
        tokenizer_dir(find_tokenizer(p)),
        vram_budget(p.vram_budget.value_or(parse::default_vram_budget_bytes())),
        is_preload_codecs(p.is_preload_codecs.value_or(parse::default_preload_codecs())) {
    std::error_code ec;
    if (paths.text_precision != text_encoder::WeightPrecision::w4a8 && !paths.text_encoder.empty() &&
        std::filesystem::is_regular_file(paths.text_encoder, ec) && !ec) {
      try {
        if (text_encoder::is_w4a8_checkpoint(Safetensors(paths.text_encoder)))
          paths.text_precision = text_encoder::WeightPrecision::w4a8;
      } catch (const std::exception&) {
      }
    }
    if (is_preload_codecs && can_keep_resident()) preload_all();
  }

  ~Impl() {
    cancel_and_drain();
    drain_future(prep_guides_rgb);
    drain_future(prep_sound_waves);
    text.reset();
    if (prompt_stream) cudaStreamDestroy(prompt_stream);
  }

  void cancel_and_drain() const noexcept {
    std::shared_ptr<std::atomic<bool>> cancel;
    std::optional<std::future<PrefetchResult>> fut;
    {
      std::lock_guard<std::mutex> lock(state_mu);
      cancel = std::move(prefetch_cancel);
      fut = std::move(prefetch_fut);
      prefetch_fut.reset();
    }
    if (cancel) cancel->store(true, std::memory_order_release);
    drain_future(fut);
  }

  void consume_prefetch() const {
    std::optional<std::future<PrefetchResult>> fut;
    {
      std::lock_guard<std::mutex> lock(state_mu);
      if (!prefetch_fut) return;
      fut = std::move(prefetch_fut);
      prefetch_fut.reset();
      prefetch_cancel.reset();
    }
    PrefetchResult res = fut->get();
    std::lock_guard<std::mutex> lock(state_mu);
    if (res.video_dec && !video_dec) video_dec = init_video_dec(std::move(res.video_dec), paths.vae_decode_precision);
    if (res.image_dec && !image_dec) image_dec = init_image_dec(std::move(res.image_dec));
    if (res.audio_dec && !audio_dec) audio_dec = std::move(res.audio_dec);
  }

  std::unique_ptr<vae::Decoder> init_video_dec(std::unique_ptr<vae::Decoder> dec, vae::DecodePrecision prec) const {
    dec->set_vram_budget(vram_budget);
    log("video_vae", std::format("loaded ViT3DDecoder file={} prec={}",
                                 paths.video_vae_decode.filename().string(), vae_dec_label(prec)));
    return dec;
  }

  std::unique_ptr<vae::ImageDecoder> init_image_dec(std::unique_ptr<vae::ImageDecoder> dec) const {
    dec->set_vram_budget(vram_budget);
    log("image_vae", std::format("loaded MiniMaxH3ImageVAE file={} layers={} dim={} heads=16",
                                 paths.image_vae.filename().string(), dec->num_layers(), dec->dim()));
    return dec;
  }

  bool has_resident_text() const noexcept {
    std::lock_guard<std::mutex> lock(state_mu);
    return text != nullptr;
  }

  cudaStream_t ensure_prompt_stream() {
    std::lock_guard<std::mutex> lock(state_mu);
    if (!prompt_stream) {
      int least = 0, greatest = 0;
      CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
      CUDA_CHECK(cudaStreamCreateWithPriority(&prompt_stream, cudaStreamNonBlocking, greatest));
    }
    return prompt_stream;
  }

  bool can_keep_resident() const {
    if (!is_preload_codecs || (vram_budget > 0 && vram_budget <= ResidencyPolicy::k_tight_vram)) return false;
    const os::HostMemInfo mem = os::host_mem_info();
    const std::size_t avail = mem.effective_available_bytes();
    const std::size_t total = mem.total_bytes;
    if (total == 0) return true;
    bool any_resident = false;
    {
      std::lock_guard<std::mutex> lock(state_mu);
      any_resident = text || video_enc || video_dec || image_dec || audio || audio_dec;
    }
    const bool text_is_w4 = paths.text_precision == text_encoder::WeightPrecision::int4 ||
                            paths.text_precision == text_encoder::WeightPrecision::w4a8 ||
                            text_encoder::is_nvfp4_precision(paths.text_precision);
    const std::size_t min_total = text_is_w4 ? (std::size_t(40) << 30) : (std::size_t(36) << 30);
    const std::size_t min_avail =
        !any_resident ? (std::size_t(28) << 30)
                      : ResidencyPolicy::k_resident_floor;
    return total > min_total && avail >= min_avail;
  }

  template <class Ptr, class Loader>
  auto& ensure_slot(Ptr& slot, Loader&& load) const {
    {
      std::lock_guard<std::mutex> lock(state_mu);
      if (slot) return *slot;
    }
    auto loaded = load();
    std::lock_guard<std::mutex> lock(state_mu);
    if (!slot) slot = std::move(loaded);
    return *slot;
  }

  text_encoder::Encoder& ensure_text() {
    {
      std::lock_guard<std::mutex> lock(state_mu);
      if (text) return *text;
    }
    const text_encoder::OpenOptions opts{
        .precision = paths.text_precision,
        .allow_pin = can_keep_resident(),
        .load_vision = true,
        .vram_budget_bytes = vram_budget,
        .added_tokens = model::prompt_format::added_tokens(),
        .saliency_layers = {24, 40},
    };
    auto loaded = text_encoder::open(paths.text_encoder, tokenizer_dir, opts);
    std::lock_guard<std::mutex> lock(state_mu);
    if (!text) text = std::move(loaded);
    return *text;
  }

  vae::Encoder& ensure_video_enc() const {
    return ensure_slot(video_enc, [&] {
      check_file(paths.video_vae, "video VAE encoder");
      auto loaded = std::make_unique<vae::Encoder>(
          paths.video_vae, paths.is_vae_encode_int8 ? vae::EncodePrecision::int8_levels01 : vae::EncodePrecision::fp16);
      loaded->set_vram_budget(vram_budget);
      return loaded;
    });
  }

  bool use_image_vae(int video_t) const {
    return video_t == 1 && !paths.image_vae.empty();
  }

  vae::Decoder& ensure_video_dec() const {
    consume_prefetch();
    return ensure_slot(video_dec, [&] {
      check_file(paths.video_vae_decode, "video VAE decoder");
      return init_video_dec(std::make_unique<vae::Decoder>(paths.video_vae_decode, paths.vae_decode_precision),
                            paths.vae_decode_precision);
    });
  }

  vae::ImageDecoder& ensure_image_dec() const {
    consume_prefetch();
    return ensure_slot(image_dec, [&] {
      check_file(paths.image_vae, "image VAE");
      return init_image_dec(std::make_unique<vae::ImageDecoder>(paths.image_vae));
    });
  }

  audio_vae::HostModel& ensure_audio() {
    return ensure_slot(audio, [&] {
      check_file(paths.audio_vae, "audio VAE");
      return std::make_unique<audio_vae::HostModel>(paths.audio_vae, audio_vae::Math::tf32);
    });
  }

  audio_vae::DecoderHostModel& ensure_audio_dec() const {
    consume_prefetch();
    return ensure_slot(audio_dec, [&] {
      check_file(paths.audio_vae, "audio VAE");
      return std::make_unique<audio_vae::DecoderHostModel>(paths.audio_vae, audio_vae::Math::tf32);
    });
  }

  void release_transient_video_enc() const {
    if (can_keep_resident()) return;
    std::lock_guard<std::mutex> lock(state_mu);
    video_enc.reset();
  }

  void release_transient_audio() {
    if (can_keep_resident()) return;
    std::lock_guard<std::mutex> lock(state_mu);
    audio.reset();
  }

  void release_text_scratch() const {
    if (encode_overlap_count.load(std::memory_order_acquire) > 0) return;
    std::lock_guard<std::mutex> lock(state_mu);
    if (text) text_encoder::release_scratch(*text);
  }

  void preload_all() {
    ensure_text();
    if (!paths.video_vae.empty() && fs::exists(paths.video_vae)) ensure_video_enc();
    if (!paths.video_vae_decode.empty() && fs::exists(paths.video_vae_decode)) ensure_video_dec();
    if (!paths.audio_vae.empty() && fs::exists(paths.audio_vae)) ensure_audio();
  }

  void apply_budget(std::size_t budget, bool preload) {
    cancel_and_drain();
    vram_budget = budget;
    is_preload_codecs = preload;
    {
      std::lock_guard<std::mutex> lock(state_mu);
      if (text) text_encoder::set_vram_budget(*text, vram_budget);
      if (video_enc) video_enc->set_vram_budget(vram_budget);
      if (video_dec) video_dec->set_vram_budget(vram_budget);
      if (image_dec) image_dec->set_vram_budget(vram_budget);
    }
    if (can_keep_resident()) {
      preload_all();
    } else {
      std::lock_guard<std::mutex> lock(state_mu);
      text.reset();
      video_enc.reset();
      video_dec.reset();
      image_dec.reset();
      audio.reset();
      audio_dec.reset();
    }
  }
};

bool Codecs::should_overlap_encode() const {
  if (gpu::is_paced()) return false;
  if (!impl_->has_resident_text()) return false;
  const std::size_t budget = impl_->vram_budget;
  if (budget > 0 && budget < ResidencyPolicy::k_overlap_min_vram) return false;
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  const std::size_t need =
      std::max(ResidencyPolicy::k_overlap_min_free, impl_->overlap_need_bytes.load(std::memory_order_acquire));
  return total_b >= ResidencyPolicy::k_overlap_min_vram && free_b >= need;
}

void Codecs::set_encode_overlap(bool active) noexcept {
  if (active) impl_->encode_overlap_count.fetch_add(1, std::memory_order_acq_rel);
  else impl_->encode_overlap_count.fetch_sub(1, std::memory_order_acq_rel);
}

Codecs::Codecs(const CodecPaths& paths) {
  if (!paths.text_encoder.empty()) check_file(paths.text_encoder, "text encoder");
  if (!paths.image_vae.empty()) check_file(paths.image_vae, "image VAE");
  impl_ = std::make_unique<Impl>(paths);
}

Codecs::~Codecs() = default;

void Codecs::configure(std::size_t vram_budget, bool is_preload_codecs) {
  impl_->apply_budget(vram_budget, is_preload_codecs);
}

void Codecs::check_required(bool need_video_enc, bool need_video_dec, bool need_image_dec, bool need_audio) const {
  if (need_video_enc) check_file(impl_->paths.video_vae, "video VAE encoder");
  if (need_video_dec) check_file(impl_->paths.video_vae_decode, "video VAE decoder");
  if (need_image_dec) check_file(impl_->paths.image_vae, "image VAE");
  if (need_audio) check_file(impl_->paths.audio_vae, "audio VAE");
}

void Codecs::start_prep(const h3_inputs& in, const Geometry& g, bool need_guide, bool need_sound) {
  clear_prep();
  const std::vector<h3_video> guides = checked_guides(in, g, "start_prep");
  if (need_guide && !guides.empty()) {
    impl_->prep_guides_rgb = std::async(std::launch::async, [guides, g_guides = g.guides, is_remake = g.is_remake] {
      std::vector<std::vector<std::uint8_t>> out;
      out.reserve(guides.size());
      for (std::size_t i = 0; i < guides.size(); ++i)
        out.push_back(fit_guide_rgb(guides[i], g_guides[i], is_remake));
      return out;
    });
  }
  if (need_sound && g.has_any_audio()) {
    impl_->prep_sound_waves = std::async(
        std::launch::async, [guides, g_guides = g.guides, standalone = in.audio,
                             standalone_cut = g.standalone_audio.cut, standalone_ch = in.audio_channels,
                             standalone_rate = in.audio_rate] {
          Impl::PrepWaves waves;
          waves.guides.resize(guides.size());
          for (std::size_t i = 0; i < guides.size(); ++i) {
            if (guides[i].audio && g_guides[i].audio.cut > 0)
              waves.guides[i] = audio_vae::resample(guides[i].audio, g_guides[i].audio.cut,
                                                    guides[i].audio_channels, guides[i].audio_rate);
          }
          if (standalone && standalone_cut > 0)
            waves.standalone = audio_vae::resample(standalone, standalone_cut, standalone_ch, standalone_rate);
          return waves;
        });
  }
}

void Codecs::clear_prep() {
  drain_future(impl_->prep_guides_rgb);
  drain_future(impl_->prep_sound_waves);
}

void Codecs::finish_encode() {
  clear_prep();
  impl_->release_text_scratch();
  if (!impl_->can_keep_resident()) {
    std::lock_guard<std::mutex> lock(impl_->state_mu);
    const bool had_text = impl_->text != nullptr;
    impl_->text.reset();
    impl_->video_enc.reset();
    impl_->audio.reset();
    if (had_text) {
      perf::state().text_evictions.fetch_add(1, std::memory_order_relaxed);
      log("codecs", "evicted text_encoder after encode");
    }
  }
}

void Codecs::finish_decode() {
  impl_->cancel_and_drain();
  const bool keep = impl_->can_keep_resident();
  std::lock_guard<std::mutex> lock(impl_->state_mu);
  if (!keep) {
    impl_->video_dec.reset();
    impl_->image_dec.reset();
    impl_->audio_dec.reset();
  } else {
    if (impl_->video_dec) impl_->video_dec->release_gpu();
    if (impl_->image_dec) impl_->image_dec->release_gpu();
    if (impl_->audio_dec) impl_->audio_dec->uploader.release_gpu();
  }
}

GazeSet Codecs::gaze(const h3_inputs& in, const Geometry& g, const CodecOpsdSettings& settings) const {
  const std::vector<h3_picture> pics = checked_sheets(in, g, "gaze");
  const std::vector<h3_video> guides = checked_guides(in, g, "gaze");
  std::vector<std::future<Gaze>> guide_futs;
  guide_futs.reserve(guides.size());
  for (std::size_t i = 0; i < guides.size(); ++i) {
    const h3_video& v = guides[i];
    const GuideGeometry& gg = g.guides[i];
    guide_futs.push_back(std::async(std::launch::async, [v, gg, settings] {
      const std::vector<std::uint8_t> rgb =
          vae::fit_guide(v.rgb, gg.frames, v.width, v.height, gg.feed_width, gg.feed_height, gg.width, gg.height);
      return codec_gaze(rgb.data(), gg.frames, gg.height, gg.width, settings.video_drop, settings.is_vlm_drop);
    }));
  }
  GazeSet out;
  out.sheets.reserve(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i) {
    const int sw = g.sheets[i].width, sh = g.sheets[i].height;
    const std::vector<std::uint8_t> rgb = vae::fit_sheet(pics[i].rgb, pics[i].width, pics[i].height, sw, sh);
    out.sheets.push_back(codec_gaze(rgb.data(), 1, sh, sw, std::nullopt, settings.is_vlm_drop));
  }
  out.guides.reserve(guide_futs.size());
  for (auto& fut : guide_futs) out.guides.push_back(fut.get());
  return out;
}

Prompt Codecs::encode_prompt(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream,
                             bool use_prefix_cache, const GazeSet* gazes, bool capture_saliency,
                             std::string_view picture_label, const KeyframeInputs* keyframes) {

  const bool overlapped = impl_->encode_overlap_count.load(std::memory_order_acquire) > 0;
  if (!overlapped) arena.release();
  cudaStream_t run_stream = overlapped ? impl_->ensure_prompt_stream() : stream;

  const std::vector<h3_picture> pics = checked_sheets(in, g, "encode_prompt");
  const std::vector<h3_video> guides = checked_guides(in, g, "encode_prompt");
  if (g.is_remake) {
    text_encoder::Clip clip;
    clip.prompt = in.prompt;
    clip.prefix_segments = remake_prefix_segments(g.frames, pics.size() + std::size_t(g.visual_refmod_count));
    log("text_encoder", "mode=remake_text_only");
    text_encoder::Encoder& enc = impl_->ensure_text();
    text_encoder::Batch batch =
        model::prompt_format::encode(enc, std::span<const text_encoder::Picture>{}, std::span(&clip, 1), std::nullopt,
                                     run_stream, false, picture_label);
    return Prompt{std::move(batch.prompts[0].states), std::move(batch.prompts[0].tags)};
  }
  std::vector<Impl::PrefixSheet> fitted;
  fitted.reserve(pics.size() + (g.has_first_frame ? 1 : 0) + (g.has_last_frame ? 1 : 0));
  for (std::size_t i = 0; i < pics.size(); ++i) {
    const int qw = g.sheets[i].vision_width > 0 ? g.sheets[i].vision_width : g.sheets[i].width;
    const int qh = g.sheets[i].vision_height > 0 ? g.sheets[i].vision_height : g.sheets[i].height;
    fitted.push_back({qw, qh, vae::fit_sheet(pics[i].rgb, pics[i].width, pics[i].height, qw, qh)});
  }
  if (g.has_first_frame) {
    if (!keyframes || !keyframes->first.rgb) throw std::runtime_error("encode_prompt: first_frame pixels missing");
    fitted.push_back({g.width, g.height,
                      vae::fit_sheet(keyframes->first.rgb, keyframes->first.width, keyframes->first.height, g.width, g.height)});
  }
  if (g.has_last_frame) {
    if (!keyframes || !keyframes->last.rgb) throw std::runtime_error("encode_prompt: last_frame pixels missing");
    fitted.push_back({g.width, g.height,
                      vae::fit_cover(keyframes->last.rgb, keyframes->last.width, keyframes->last.height, g.width, g.height)});
  }

  std::vector<std::vector<std::uint8_t>> guide_rgbs(guides.size());
  text_encoder::Clip clip;
  clip.prompt = in.prompt;
  clip.standalone_audio_count = (g.standalone_audio.cut > 0 && in.audio != nullptr) ? 1 : 0;
  clip.capture_saliency = capture_saliency;
  clip.videos.reserve(guides.size());

  for (std::size_t gi = 0; gi < guides.size(); ++gi) {
    const h3_video& v = guides[gi];
    const GuideGeometry& gg = g.guides[gi];
    int sampled_count = 0;
    if (gg.frames > 0 && v.rgb) {
      const std::size_t raw_frame_bytes = std::size_t(v.height) * v.width * 3;
      std::vector<std::uint8_t> raw_sampled;
      raw_sampled.reserve(std::size_t((gg.frames + 11) / 12) * raw_frame_bytes);
      for (int f = 0; f < gg.frames; f += 12, ++sampled_count) {
        const std::uint8_t* src = v.rgb + std::size_t(f) * raw_frame_bytes;
        raw_sampled.insert(raw_sampled.end(), src, src + raw_frame_bytes);
      }
      guide_rgbs[gi] = vae::fit_guide(
          raw_sampled.data(), sampled_count, v.width, v.height, gg.feed_width, gg.feed_height, gg.width, gg.height);
    }
    text_encoder::Video video;
    video.has_soundtrack = (v.audio != nullptr && gg.audio.cut > 0);
    if (sampled_count > 0) {
      const std::size_t fit_frame_bytes = std::size_t(gg.height) * gg.width * 3;
      video.frames.reserve(sampled_count);
      for (int i = 0; i < sampled_count; ++i)
        video.frames.push_back({guide_rgbs[gi].data() + std::size_t(i) * fit_frame_bytes, gg.height, gg.width, {}});
      if (gazes && gi < gazes->guides.size()) {
        video.vision_keep = guide_vlm_keep(gazes->guides[gi], gg.frames, gg.height / 32, gg.width / 32,
                                           (sampled_count + 1) / 2, 24.0, 2.0);
      }
    }
    clip.videos.push_back(std::move(video));
  }

  std::vector<std::vector<std::uint8_t>> cur_vkeep;
  if (gazes) {
    cur_vkeep.reserve(fitted.size());
    for (std::size_t i = 0; i < fitted.size(); ++i) {
      if (i < gazes->sheets.size())
        cur_vkeep.push_back(sheet_vlm_keep(gazes->sheets[i], fitted[i].height / 32, fitted[i].width / 32));
      else
        cur_vkeep.emplace_back();
    }
  }

  const bool is_prefix_hit = use_prefix_cache && impl_->prefix && impl_->prefix_sheets == fitted && impl_->prefix_vkeep == cur_vkeep && impl_->prefix_picture_label == picture_label;
  std::optional<text_encoder::Prefix> cached;
  if (is_prefix_hit) {
    cached = std::move(*impl_->prefix);
    impl_->prefix.reset();
  }
  log("text_encoder", std::string("prefix=") + (is_prefix_hit ? "hit" : "miss"));

  std::vector<text_encoder::Picture> sheet_pics;
  sheet_pics.reserve(fitted.size());
  for (std::size_t i = 0; i < fitted.size(); ++i)
    sheet_pics.push_back({fitted[i].rgb.data(), fitted[i].height, fitted[i].width, gazes ? cur_vkeep[i] : std::vector<std::uint8_t>{}});

  text_encoder::Encoder& enc = impl_->ensure_text();
  text_encoder::Batch batch = model::prompt_format::encode(enc, sheet_pics, std::span(&clip, 1), std::move(cached),
                                                           run_stream, use_prefix_cache, picture_label);
  if (use_prefix_cache) {
    impl_->prefix = std::move(batch.prefix);
    impl_->prefix_sheets = std::move(fitted);
    impl_->prefix_vkeep = std::move(cur_vkeep);
    impl_->prefix_picture_label = std::string(picture_label);
  }

  Prompt out;
  out.states = std::move(batch.prompts[0].states);
  out.tags = std::move(batch.prompts[0].tags);
  out.keep = std::move(batch.prompts[0].keep);
  if (capture_saliency) {
    out.attn_l24 = std::move(batch.prompts[0].attn_l24);
    out.attn_l40 = std::move(batch.prompts[0].attn_l40);
    out.vision_rows = std::move(batch.prompts[0].vision_rows);
    out.sheet_vision_count = batch.prompts[0].sheet_vision_count;
    out.guide_blocks = (clip.videos.size() == 1) ? int((clip.videos[0].frames.size() + 1) / 2) : 0;
  }
  return out;
}

std::vector<Sheet> Codecs::encode_sheets(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  const std::vector<h3_picture> pics = checked_sheets(in, g, "encode_sheets");
  if (pics.empty()) return {};
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  std::vector<Sheet> out;
  out.reserve(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i) {
    const int sw = g.sheets[i].width, sh = g.sheets[i].height;
    const std::vector<std::uint8_t> rgb = vae::fit_sheet(pics[i].rgb, pics[i].width, pics[i].height, sw, sh);
    ensure_arena(arena, enc.scratch_bytes(1, sh, sw));
    std::vector<float> latent = enc.encode_sheet(rgb.data(), sh, sw, arena.at(0), arena.capacity(), stream);
    out.push_back(Sheet{std::move(latent), sh / 16, sw / 16, {}});
  }
  return out;
}

std::vector<Keyframe> Codecs::encode_keyframes(const KeyframeInputs& keyframes, const Geometry& g, Arena& arena,
                                               cudaStream_t stream) {
  if (!g.has_keyframes()) return {};
  if (!g.pins.empty() && keyframes.pinned.size() != g.pins.size())
    throw std::runtime_error("encode_keyframes: pin count does not match reference sheet count");
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  ensure_arena(arena, enc.scratch_bytes(1, g.height, g.width));
  std::vector<Keyframe> out;
  if (!g.pins.empty()) {
    out.reserve(g.pins.size());
    for (std::size_t i = 0; i < g.pins.size(); ++i) {
      const h3_picture& pic = keyframes.pinned[i];
      if (!pic.rgb) throw std::runtime_error("encode_keyframes: pinned sheet pixels missing");
      const bool same_size = pic.width == g.width && pic.height == g.height;
      const std::vector<std::uint8_t> rgb =
          same_size ? std::vector<std::uint8_t>{} : vae::fit_cover(pic.rgb, pic.width, pic.height, g.width, g.height);
      std::vector<float> latent =
          enc.encode_sheet(same_size ? pic.rgb : rgb.data(), g.height, g.width, arena.at(0), arena.capacity(), stream);
      out.push_back(Keyframe{g.pins[i], std::move(latent), 1, g.height / 16, g.width / 16});
    }
    return out;
  }
  out.reserve((g.has_first_frame ? 1 : 0) + (g.has_last_frame ? 1 : 0));
  std::vector<std::uint8_t> first_rgb;
  if (g.has_first_frame) {
    if (!keyframes.first.rgb) throw std::runtime_error("encode_keyframes: first_frame pixels missing");
    first_rgb = vae::fit_sheet(keyframes.first.rgb, keyframes.first.width, keyframes.first.height, g.width, g.height);
    std::vector<float> latent = enc.encode_sheet(first_rgb.data(), g.height, g.width, arena.at(0), arena.capacity(), stream);
    out.push_back(Keyframe{0, std::move(latent), 1, g.height / 16, g.width / 16});
  }
  if (g.has_last_frame) {
    if (!keyframes.last.rgb) throw std::runtime_error("encode_keyframes: last_frame pixels missing");
    std::vector<std::uint8_t> last_rgb =
        vae::fit_cover(keyframes.last.rgb, keyframes.last.width, keyframes.last.height, g.width, g.height);
    std::vector<float> latent =
        (!first_rgb.empty() && last_rgb == first_rgb)
            ? out.front().latent
            : enc.encode_sheet(last_rgb.data(), g.height, g.width, arena.at(0), arena.capacity(), stream);
    out.push_back(Keyframe{g.frames - 1, std::move(latent), 1, g.height / 16, g.width / 16});
  }
  return out;
}

std::vector<Guide> Codecs::encode_guides(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  const std::vector<h3_video> guides = checked_guides(in, g, "encode_guides");
  if (guides.empty()) {
    impl_->prep_guides_rgb.reset();
    return {};
  }
  const std::vector<std::vector<std::uint8_t>> rgbs = await_or_run(impl_->prep_guides_rgb, [&] {
    std::vector<std::vector<std::uint8_t>> out;
    out.reserve(guides.size());
    for (std::size_t i = 0; i < guides.size(); ++i)
      out.push_back(fit_guide_rgb(guides[i], g.guides[i], g.is_remake));
    return out;
  });
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  std::vector<Guide> out;
  out.reserve(guides.size());
  for (std::size_t i = 0; i < guides.size(); ++i) {
    const GuideGeometry& gg = g.guides[i];
    ensure_arena(arena, enc.scratch_bytes(gg.frames, gg.height, gg.width));
    std::vector<float> latent = enc.encode_guide(rgbs[i].data(), gg.frames, gg.height, gg.width,
                                                 arena.at(0), arena.capacity(), stream);
    out.push_back(Guide{std::move(latent), vae::Encoder::latent_frames(gg.frames), gg.height / 16, gg.width / 16, {}, {}});
  }
  impl_->release_transient_video_enc();
  return out;
}

std::size_t Codecs::canvas_encode_scratch_bytes(int frames, int height, int width) const {
  return impl_->ensure_video_enc().scratch_bytes(frames, height, width);
}

std::vector<float> Codecs::encode_canvas(const std::uint8_t* rgb, int frames, int height, int width, Arena& arena,
                                         cudaStream_t stream) {
  if (!rgb || frames <= 0 || height <= 0 || width <= 0)
    throw std::invalid_argument("encode_canvas: invalid canvas dimensions");
  impl_->release_text_scratch();
  vae::Encoder& enc = impl_->ensure_video_enc();
  ensure_arena(arena, enc.scratch_bytes(frames, height, width));
  std::vector<float> latent =
      frames == 1 ? enc.encode_sheet(rgb, height, width, arena.at(0), arena.capacity(), stream)
                  : enc.encode_guide(rgb, frames, height, width, arena.at(0), arena.capacity(), stream);
  impl_->release_transient_video_enc();
  return latent;
}

Sound Codecs::encode_sound(const h3_inputs& in, const Geometry& g, Arena& arena, cudaStream_t stream) {
  const std::vector<h3_video> guides = checked_guides(in, g, "encode_sound");
  const bool need_remake_sound = g.is_remake && g.audio_t > 0 && g.target_audio_samples > 0;
  if (!g.has_any_audio() && !need_remake_sound) {
    impl_->prep_sound_waves.reset();
    return Sound{};
  }
  Impl::PrepWaves waves;
  if (g.has_any_audio()) {
    waves = await_or_run(impl_->prep_sound_waves, [&] {
      Impl::PrepWaves w;
      w.guides.resize(guides.size());
      for (std::size_t i = 0; i < guides.size(); ++i) {
        if (guides[i].audio && g.guides[i].audio.cut > 0)
          w.guides[i] = audio_vae::resample(guides[i].audio, g.guides[i].audio.cut,
                                            guides[i].audio_channels, guides[i].audio_rate);
      }
      if (in.audio && g.standalone_audio.cut > 0)
        w.standalone = audio_vae::resample(in.audio, g.standalone_audio.cut, in.audio_channels, in.audio_rate);
      return w;
    });
  } else {
    impl_->prep_sound_waves.reset();
  }
  impl_->release_text_scratch();
  audio_vae::HostModel& aud = impl_->ensure_audio();
  if (g.is_remake) {
    const int total_steps = g.target_audio_samples / audio_vae::k_step_samples;
    ensure_arena(arena, audio_vae::scratch_bytes(aud, total_steps));
    const audio_vae::Wave empty_wave{};
    const audio_vae::Wave& w = (!waves.guides.empty() && waves.guides[0].count > 0) ? waves.guides[0] : empty_wave;
    std::vector<float> full = audio_vae::encode(aud, w, {0, total_steps}, arena.at(0), stream);
    impl_->release_transient_audio();
    if (total_steps != g.audio_t) {
      std::vector<float> sliced(std::size_t(audio_vae::k_channels) * audio_vae::k_streams * g.audio_t, 0.f);
      const int keep_steps = std::min(total_steps, g.audio_t);
      for (int c = 0; c < audio_vae::k_channels * audio_vae::k_streams; ++c)
        std::copy_n(full.data() + std::size_t(c) * total_steps, keep_steps, sliced.data() + std::size_t(c) * g.audio_t);
      full = std::move(sliced);
    }
    return Sound{{}, {}, AudioTrack{std::move(full), g.audio_t}};
  }

  int max_steps = g.standalone_audio.reference_t > 0 ? std::max(g.standalone_audio.reference_t, g.audio_t) : 0;
  for (std::size_t i = 0; i < g.guides.size(); ++i) {
    const int rt = g.guides[i].audio.reference_t;
    if (rt <= 0) continue;
    max_steps = std::max(max_steps, g.guides.size() == 1 ? std::max(rt, g.audio_t) : rt);
  }
  ensure_arena(arena, audio_vae::scratch_bytes(aud, max_steps));
  Sound out;
  out.guide_refs.resize(g.guides.size());
  for (std::size_t i = 0; i < g.guides.size(); ++i) {
    const AudioGeometry& ag = g.guides[i].audio;
    if (ag.reference_t <= 0) continue;
    const audio_vae::Crop ref_crop{ag.reference_offset, ag.reference_t};
    if (g.guides.size() == 1) {
      const audio_vae::Crop tgt_crop{0, g.audio_t};
      std::vector<std::vector<float>> latents =
          audio_vae::encode(aud, waves.guides[0], {ref_crop, tgt_crop}, arena.at(0), stream);
      out.guide_refs[0] = {std::move(latents[0]), ref_crop.steps};
      out.target = {std::move(latents[1]), tgt_crop.steps};
    } else {
      out.guide_refs[i] = {audio_vae::encode(aud, waves.guides[i], ref_crop, arena.at(0), stream), ref_crop.steps};
    }
  }
  if (g.standalone_audio.reference_t > 0) {
    const audio_vae::Crop ref_crop{g.standalone_audio.reference_offset, g.standalone_audio.reference_t};
    const audio_vae::Crop tgt_crop{0, g.audio_t};
    std::vector<std::vector<float>> latents =
        audio_vae::encode(aud, waves.standalone, {ref_crop, tgt_crop}, arena.at(0), stream);
    out.standalone_ref = {std::move(latents[0]), ref_crop.steps};
    out.target = {std::move(latents[1]), tgt_crop.steps};
  }
  impl_->release_transient_audio();
  return out;
}

std::pair<std::vector<float>, int> Codecs::encode_audio_ref(const float* pcm, int samples, int channels, int rate,
                                                            Arena& arena, cudaStream_t stream) {
  if (!pcm || samples <= 0 || channels < 1 || channels > 2 || rate <= 0)
    throw std::runtime_error("encode_audio_ref: invalid PCM audio");
  const audio_vae::Wave wave = audio_vae::resample(pcm, samples, channels, rate);
  const audio_vae::Crop full = audio_vae::reference_crop(wave.count);
  if (full.steps < 1) throw std::runtime_error("encode_audio_ref: audio is shorter than one 25 ms latent frame");
  impl_->release_text_scratch();
  audio_vae::HostModel& aud = impl_->ensure_audio();
  constexpr int k_chunk_steps = 400;
  const int chunk_max = std::min(full.steps, k_chunk_steps);
  ensure_arena(arena, audio_vae::scratch_bytes(aud, chunk_max));
  const std::size_t rows = std::size_t(audio_vae::k_channels) * audio_vae::k_streams;
  std::vector<float> out(rows * std::size_t(full.steps), 0.f);
  for (int pos = 0; pos < full.steps; pos += k_chunk_steps) {
    const int n = std::min(k_chunk_steps, full.steps - pos);
    const audio_vae::Crop crop{full.first_sample + pos * audio_vae::k_step_samples, n};
    const std::vector<float> piece = audio_vae::encode(aud, wave, crop, arena.at(0), stream);
    for (std::size_t r = 0; r < rows; ++r)
      std::copy_n(piece.data() + r * std::size_t(n), std::size_t(n), out.data() + r * std::size_t(full.steps) + pos);
  }
  impl_->release_transient_audio();
  return {std::move(out), full.steps};
}

std::size_t Codecs::encode_scratch_bytes(const Geometry& g, bool need_prompt, bool need_sheet, bool need_guide,
                                         bool need_sound, bool need_keyframes) const {
  std::size_t vae_need = 0;
  if (need_guide && !g.guides.empty()) {
    vae::Encoder& enc = impl_->ensure_video_enc();
    for (const GuideGeometry& gg : g.guides)
      vae_need = std::max(vae_need, enc.scratch_bytes(gg.frames, gg.height, gg.width));
  }
  if (need_sheet && !g.sheets.empty()) {
    vae::Encoder& enc = impl_->ensure_video_enc();
    for (const SheetGeometry& s : g.sheets) vae_need = std::max(vae_need, enc.scratch_bytes(1, s.height, s.width));
  }
  if (need_keyframes && g.has_keyframes()) {
    vae_need = std::max(vae_need, impl_->ensure_video_enc().scratch_bytes(1, g.height, g.width));
  }
  if (need_sound && g.audio_t > 0) vae_need = std::max(vae_need, std::size_t(750) << 20);

  std::size_t text_need = 0;
  if (need_prompt) {
    const auto prec = impl_->paths.text_precision;
    if (g.is_remake) {
      text_need = text_encoder::estimate_vram_bytes(prec, 512, 0, 0, impl_->vram_budget, false);
    } else {
      int sheet_vtokens = 0;
      for (const SheetGeometry& s : g.sheets) {
        const int qw = s.vision_width > 0 ? s.vision_width : s.width;
        const int qh = s.vision_height > 0 ? s.vision_height : s.height;
        sheet_vtokens += (qh / 32) * (qw / 32);
      }
      const int kf_count = (g.has_first_frame ? 1 : 0) + (g.has_last_frame ? 1 : 0);
      sheet_vtokens += kf_count * (g.height / 32) * (g.width / 32);
      int guide_vtokens = 0;
      for (const GuideGeometry& gg : g.guides) {
        const int sampled = gg.frames > 0 ? (gg.frames + 11) / 12 : 0;
        guide_vtokens += ((sampled + 1) / 2) * (gg.height / 32) * (gg.width / 32);
      }
      const int vision_rows = sheet_vtokens + guide_vtokens;
      const int cached_rows = sheet_vtokens > 0 ? sheet_vtokens + 16 : 0;
      const int extra_text = g.guides.size() > 1 ? int(g.guides.size()) * 16 : 0;
      text_need = text_encoder::estimate_vram_bytes(prec, vision_rows + 160 + extra_text, vision_rows, cached_rows,
                                                    impl_->vram_budget, true);
    }
  }

  impl_->overlap_need_bytes.store(
      (need_prompt && vae_need > 0) ? (vae_need + text_need + ResidencyPolicy::k_overlap_headroom) : 0,
      std::memory_order_release);
  return std::max(vae_need, text_need);
}

void Codecs::PrefetchGuard::cancel() noexcept {
  if (codecs_ && codecs_->impl_) codecs_->impl_->cancel_and_drain();
  codecs_ = nullptr;
}

Codecs::PrefetchGuard Codecs::prefetch(std::span<const Stage> stages, int threads) const {
  impl_->cancel_and_drain();
  if (stages.empty()) return {};

  std::vector<Stage> todo;
  todo.reserve(stages.size());
  {
    std::lock_guard<std::mutex> lock(impl_->state_mu);
    for (Stage st : stages) {
      if (std::find(todo.begin(), todo.end(), st) != todo.end()) continue;
      if (st == Stage::video_dec && !impl_->video_dec && impl_->paths.vae_decode_precision != vae::DecodePrecision::int4)
        todo.push_back(st);
      else if (st == Stage::image_dec && !impl_->image_dec && !impl_->paths.image_vae.empty()) todo.push_back(st);
      else if (st == Stage::audio_dec && !impl_->audio_dec) todo.push_back(st);
    }
  }
  if (todo.empty()) return {};

  std::size_t total_bytes = 0;
  for (Stage st : todo) {
    if (st == Stage::video_dec) total_bytes += vae::Decoder::host_bytes(impl_->paths.vae_decode_precision);
    else if (st == Stage::image_dec) total_bytes += vae::ImageDecoder::host_bytes(impl_->paths.image_vae);
    else if (st == Stage::audio_dec) total_bytes += audio_vae::decode_weight_bytes();
  }
  constexpr std::size_t k_prefetch_headroom_bytes = std::size_t(1) << 30;
  const os::HostMemInfo mem = os::host_mem_info();
  const std::size_t avail_bytes = mem.effective_available_bytes();
  if (mem.total_bytes > 0 && avail_bytes < total_bytes + k_prefetch_headroom_bytes) return {};

  auto cancel = std::make_shared<std::atomic<bool>>(false);
  auto fut = std::async(
      std::launch::async,
      [todo = std::move(todo), paths = impl_->paths, threads, cancel]() -> Impl::PrefetchResult {
        Impl::PrefetchResult res;
        for (Stage st : todo) {
          if (cancel->load(std::memory_order_acquire)) break;
          if (st == Stage::video_dec)
            res.video_dec =
                vae::Decoder::load_host(paths.video_vae_decode, paths.vae_decode_precision, threads, cancel.get());
          else if (st == Stage::image_dec)
            res.image_dec = vae::ImageDecoder::load_host(paths.image_vae, threads, cancel.get());
          else if (st == Stage::audio_dec)
            res.audio_dec = audio_vae::DecoderHostModel::load_host(paths.audio_vae, audio_vae::Math::tf32, threads, cancel.get());
        }
        return res;
      });
  {
    std::lock_guard<std::mutex> lock(impl_->state_mu);
    impl_->prefetch_cancel = std::move(cancel);
    impl_->prefetch_fut = std::move(fut);
  }
  return PrefetchGuard(this);
}

std::size_t Codecs::decode_scratch_bytes(int t, int h, int w, int audio_t, AudioMode audio_mode) const {
  impl_->release_text_scratch();
  impl_->release_transient_video_enc();
  std::size_t need = impl_->use_image_vae(t)
                         ? vae::ImageDecoder::scratch_bytes(impl_->paths.image_vae, h, w, impl_->vram_budget)
                         : vae::Decoder::scratch_bytes(t, h, w, impl_->paths.vae_decode_precision, impl_->vram_budget);
  if (audio_mode == AudioMode::generate && audio_t > 0)
    need = std::max(need, audio_vae::decode_scratch_bytes(audio_t));
  return need;
}

Decoded Codecs::decode(const model::Result& result, const model::Request& request, const h3_inputs& in,
                       const Geometry& g, Arena& arena, cudaStream_t stream, AudioMode audio_mode) const {
  impl_->release_text_scratch();
  impl_->release_transient_video_enc();
  Decoded out;
  if (!result.dwd_frames.empty()) {
    out.frame_count = result.dwd_frame_count;
    out.width = result.dwd_width;
    out.height = result.dwd_height;
    out.frames = result.dwd_frames;
    out.vae_label = "SolH3DWDHead";
    log("decode", "dwd_head: SolH3DWDHead");
  } else if (impl_->use_image_vae(request.video_t)) {
    vae::ImageDecoder& dec_img = impl_->ensure_image_dec();
    const std::string fname = impl_->paths.image_vae.filename().string();
    out.vae_label = std::format("{} (MiniMaxH3ImageVAE {}L {}d 2D)", fname, dec_img.num_layers(), dec_img.dim());
    log("decode", "image_vae: " + out.vae_label);
    ensure_arena(arena, dec_img.scratch_bytes(request.video_h, request.video_w));
    out.frame_count = 1;
    out.width = request.video_w * 16;
    out.height = request.video_h * 16;
    out.frames = dec_img.decode(result.video.data(), request.video_h, request.video_w,
                                arena.at(0), arena.capacity(), stream);
  } else {
    vae::Decoder& dec_vid = impl_->ensure_video_dec();
    const std::string fname = impl_->paths.video_vae_decode.filename().string();
    const char* prec = vae_dec_label(impl_->paths.vae_decode_precision);
    out.vae_label = std::format("{} (ViT3DDecoder {})", fname, prec);
    log("decode", "video_vae: " + out.vae_label);
    ensure_arena(arena, dec_vid.scratch_bytes(request.video_t, request.video_h, request.video_w));
    out.frame_count = vae::Decoder::output_frames(request.video_t);
    out.width = request.video_w * 16;
    out.height = request.video_h * 16;
    out.frames = dec_vid.decode(result.video.data(), request.video_t, request.video_h, request.video_w,
                                arena.at(0), arena.capacity(), stream);
  }
  if (audio_mode == AudioMode::none || request.audio_t <= 0) return out;
  if (audio_mode == AudioMode::generate) {
    audio_vae::DecoderHostModel& dec = impl_->ensure_audio_dec();
    std::vector<float> z = result.audio;
    if (request.audio_scale != 1.f && request.audio_scale != 0.f) {
      const float inv = 1.f / request.audio_scale;
      for (float& v : z) v *= inv;
    }
    ensure_arena(arena, audio_vae::decode_scratch_bytes(dec, request.audio_t));
    out.audio = audio_vae::decode(dec, z.data(), request.audio_t, arena.at(0), stream);
    out.audio_rate = audio_vae::k_sample_rate;
    const std::size_t target_samples = std::size_t(std::nearbyint(out.frame_count / 24.0 * audio_vae::k_sample_rate));
    if (out.audio.size() > target_samples * 2) out.audio.resize(target_samples * 2);
    return out;
  }
  const AudioRef src = forced_audio_source(in);
  const int cut = g.forced_audio().cut;
  if (src.pcm && cut > 0) {
    out.audio_rate = src.rate;
    out.audio.resize(std::size_t(cut) * 2);
    if (src.channels == 2) {
      std::memcpy(out.audio.data(), src.pcm, out.audio.size() * sizeof(float));
    } else if (src.channels == 1) {
      for (int i = 0; i < cut; ++i)
        out.audio[2 * std::size_t(i)] = out.audio[2 * std::size_t(i) + 1] = src.pcm[i];
    } else {
      throw std::runtime_error("decode: unsupported audio channel count " + std::to_string(src.channels));
    }
  }
  return out;
}

}
