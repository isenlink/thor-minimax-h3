#include "gpu/profile.h"

#include "core/check.h"
#include "core/parse.h"

#include <stdexcept>
#include <type_traits>

namespace h3::gpu {
namespace {

std::string_view label(linear::Format format) { return parse::name_of(linear::format_names, format); }
std::string_view label(linear::Path path) { return parse::name_of(linear::path_names, path); }
std::string_view label(attn::Path path) { return parse::name_of(attn::path_names, path); }

std::string cc_label(int cc) { return std::to_string(cc / 10) + "." + std::to_string(cc % 10); }

template <class T>
T choose(const char* key, const std::optional<T>& override_, T fallback, const Facts& facts) {
  if (!override_) return fallback;
  if (!supported(*override_, facts)) {
    if constexpr (std::is_same_v<T, linear::Format>) {
      if (*override_ == linear::Format::nvfp4) {
        throw std::runtime_error("dit=nvfp4 requires Blackwell (sm_120 RTX 5090 / RTX PRO 6000 or sm_121 DGX Spark; detected " +
                                 cc_label(facts.cc) + "); use --quant dit=w4a8 for INT4 checkpoints or --quant dit=int8");
      }
    }
    if constexpr (std::is_same_v<T, attn::Path>) {
      if (*override_ == attn::Path::mma_fp4) {
        throw std::runtime_error(std::string(key) + "=fp4 requires Blackwell (sm_120 RTX 5090 / RTX PRO 6000 or sm_121 DGX Spark; detected " +
                                 cc_label(facts.cc) + "); use --quant attn=fp8 or --quant attn=int8");
      }
    }
    throw std::runtime_error(std::string(key) + "=" + std::string(label(*override_)) + " is not supported on compute capability " +
                             cc_label(facts.cc));
  }
  return *override_;
}

}

std::string name(const Precision& p) {
  return std::string(label(p.weights)) + "." + std::string(label(p.linear)) + "." + std::string(label(p.dense)) + "." +
         std::string(label(p.sparse));
}

Facts read(int device) {
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  Facts facts;
  facts.cc = props.major * 10 + props.minor;
  facts.sms = props.multiProcessorCount;
  facts.l2 = props.l2CacheSize > 0 ? std::size_t(props.l2CacheSize) : 0;
  facts.smem_per_sm = props.sharedMemPerMultiprocessor;
  facts.smem = props.sharedMemPerBlockOptin;
  facts.vram = props.totalGlobalMem;
  facts.has_fp8 = facts.cc >= 89;
  facts.has_fp4 = facts.cc == 120 || facts.cc == 121;
  return facts;
}

// Discrete GDDR/HBM reports half data rate; integrated sm_121 (GB10) reports full LPDDR5X rate.
double dram_peak_gbps(int mem_clock_khz, int bus_bits, bool is_integrated) noexcept {
  return (is_integrated ? 1.0 : 2.0) * double(mem_clock_khz) * 1e3 * (double(bus_bits) / 8.0) / 1e9;
}

attn::Device device(const Facts& facts) { return {.sms = facts.sms, .smem_per_sm = facts.smem_per_sm, .l2 = facts.l2}; }

Profile pick(const Facts& facts, const Overrides& overrides) {
  const bool tested = facts.cc == 86 || facts.cc == 89 || facts.cc == 110 || facts.has_fp4;
  Profile profile{.facts = facts, .support = tested ? Support::tested : Support::untested};
  Precision& p = profile.precision;
  p.weights = choose("weights", overrides.weights, linear::Format::int8, facts);
  const linear::Path default_linear = p.weights == linear::Format::int4 ? linear::Path::w4a8 : linear::Path::base;
  p.linear = choose("linear", overrides.linear, default_linear, facts);
  if (!supported(p.weights, p.linear, facts)) {
    if (p.weights == linear::Format::int4 && p.linear == linear::Path::base) {
      throw std::runtime_error("dit=w4a4 is unsupported on compute capability " + cc_label(facts.cc) +
                               " (s4x4 MMA removed on sm_90+); use --quant dit=w4a8 for INT4 checkpoints or --quant dit=int8");
    }
    throw std::runtime_error("dit=" + std::string(label(p.weights)) + " with linear=" + std::string(label(p.linear)) +
                             " is unsupported on compute capability " + cc_label(facts.cc));
  }
  p.dense = choose("attn-dense", overrides.dense, facts.has_fp8 ? attn::Path::mma_fp8 : attn::Path::mma_int8, facts);
  p.sparse = choose("attn-sparse", overrides.sparse, facts.has_fp8 ? attn::Path::mma_fp8 : attn::Path::mma_int8, facts);
  profile.residency = overrides.residency.value_or(Residency::keep);
  return profile;
}

bool supported(linear::Format format, const Facts& facts) {
  return format != linear::Format::nvfp4 || facts.has_fp4;
}
bool supported(linear::Path, const Facts&) { return true; }
bool supported(linear::Format format, linear::Path path, const Facts& facts) {
  if (format == linear::Format::nvfp4)
    return (path == linear::Path::base || path == linear::Path::w4a8) && facts.has_fp4;
  return !(format == linear::Format::int4 && path == linear::Path::base && facts.cc >= 90);
}
bool supported(attn::Path path, const Facts& facts) {
  if (path == attn::Path::mma_fp8) return facts.has_fp8;
  if (path == attn::Path::mma_fp4) return facts.has_fp4;
  return true;
}

}
