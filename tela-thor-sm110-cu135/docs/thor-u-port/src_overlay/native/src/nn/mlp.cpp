#include "nn/mlp.h"

#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "lora/lora.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace h3::nn {
namespace {

int next_chunk_rows(int r0, int end_row, int base_chunk, int fused_step, const MlpHooks& hooks) noexcept {
  const int rem = end_row - r0;
  if (!hooks.post_fc1_pre_act || hooks.post_end <= hooks.post_begin || r0 >= hooks.post_end)
    return std::min(fused_step, rem);
  if (r0 < hooks.post_begin) return std::min({fused_step, hooks.post_begin - r0, rem});
  return std::min({base_chunk, hooks.post_end - r0, rem});
}

void run_activation_inplace(Activation act, Tensor<__nv_bfloat16> buf, cudaStream_t stream) {
  if (act == Activation::gelu_tanh) norm::gelu_tanh(buf.data, buf.numel(), stream);
  else if (act == Activation::gelu_exact) norm::gelu_exact(buf.data, buf.numel(), stream);
  else if (act == Activation::silu) norm::silu(buf.data, buf.numel(), stream);
}

void run_mlp(const Mlp& mlp, Ctx& c, detail::NormMode norm_mode, const RmsNorm<__nv_bfloat16>* rms,
             const AdaNorm* ada, Tensor<const __nv_bfloat16> x_in, Tensor<__nv_bfloat16> h_mut,
             detail::OutMode out_mode, Tensor<__nv_bfloat16> y_out, const Gate* gate_out,
             const MlpHooks& hooks) {
  const Linear& fc1 = mlp.fc1;
  const Linear& fc2 = mlp.fc2;
  const int in_cols = (norm_mode == detail::NormMode::none) ? x_in.cols : h_mut.cols;
  const int r0_base = (out_mode == detail::OutMode::add_gate) ? gate_out->begin : 0;
  const int total_rows = (norm_mode == detail::NormMode::none)
                             ? x_in.rows
                             : (out_mode == detail::OutMode::add_gate ? (h_mut.rows - r0_base) : h_mut.rows);

  if (in_cols != fc1.in_features()) throw std::invalid_argument("Mlp: input cols != fc1.in_features()");
  if (mlp.act == Activation::swiglu ? (fc1.out_features() != 2 * fc2.in_features())
                                    : (fc1.out_features() != fc2.in_features()))
    throw std::invalid_argument("Mlp: fc1/fc2 hidden width mismatch");
  if (out_mode == detail::OutMode::write_y && (y_out.rows != total_rows || y_out.cols != fc2.out_features()))
    throw std::invalid_argument("Mlp::forward: output shape mismatch");
  if (out_mode == detail::OutMode::add_h && h_mut.cols != fc2.out_features())
    throw std::invalid_argument("Mlp::add_to(RmsNorm): hidden cols != fc2.out_features()");
  if (out_mode == detail::OutMode::add_gate &&
      (gate_out->h.cols != fc2.out_features() || gate_out->begin < 0 || gate_out->begin > gate_out->h.rows))
    throw std::invalid_argument("Mlp::add_to(Gate): shape or range mismatch");
  if (total_rows <= 0 || in_cols <= 0) return;

  const bool swiglu_shape_ok =
      mlp.act == Activation::swiglu && linear::is_quantized(fc1.format) && fc1.format == fc2.format &&
      fc1.path == fc2.path && (fc2.in_features() % 128 == 0) &&
      (fc1.format == linear::Format::int8 || fc1.w.bias == nullptr);
  constexpr int k_max_fused_branches = 4;
  auto branch_fusable = [&](std::span<const lora::Factors> br) noexcept {
    if (!lora::can_branch_down(br, fc1.out_features())) return false;
    int n_active = 0;
    for (const lora::Factors& f : br) {
      if (f.rank <= 0 || f.scale == 0.f) continue;
      if (f.rank % 8 != 0 || ++n_active > k_max_fused_branches) return false;
    }
    return true;
  };
  const bool sq_128 = fc1.path != linear::Path::w4a8 && fc2.w.group_size == 128 && fc2.w.rank == 64 &&
                      (fc1.w.rank == 0 || fc1.w.rank == 64);
  const bool sq_256 = fc2.w.group_size == 256 && fc2.w.rank == 32 && (fc1.w.rank == 0 || fc1.w.rank == 32) &&
                      (fc2.w.cols % 256 == 0) && (fc1.w.cols % 256 == 0);
  const bool sq_format_ok = swiglu_shape_ok && fc1.format == linear::Format::int4 &&
                            fc1.w.group_size == fc2.w.group_size && fc2.w.lora_down != nullptr &&
                            fc1.w.bias == nullptr;
  const bool sq_capable = sq_format_ok && ((sq_128 && !fc1.has_branch()) || (sq_256 && branch_fusable(fc1.branch)));
  const bool sq_fusable = sq_capable && !c.tap.active() && (sq_256 || !fc2.has_branch());
  const bool nvfp4_br_swiglu =
      swiglu_shape_ok && fc1.format == linear::Format::nvfp4 && branch_fusable(fc1.branch);

  const int base_chunk = (mlp.chunk_rows > 0 && mlp.chunk_rows < total_rows) ? mlp.chunk_rows : total_rows;
  const int fused_step =
      (swiglu_shape_ok && (!fc1.has_branch() || sq_fusable || nvfp4_br_swiglu) && mlp.fused_chunk_rows > 0)
          ? std::min(mlp.fused_chunk_rows, total_rows)
          : base_chunk;
  const bool fuse_qnorm = norm_mode == detail::NormMode::ada && ada->can_fuse_quant() &&
                          linear::is_quantized(fc1.format) &&
                          (!fc1.has_branch() || detail::can_emit_qnorm(fc1.format, fc1.path, fc1.w)) &&
                          !c.tap.active() && !(hooks.post_fc1_pre_act && hooks.post_fc1_needs_input);
  const bool emit_norm = fuse_qnorm && fc1.has_branch();
  const bool need_norm_tmp =
      (norm_mode == detail::NormMode::rms) ||
      (norm_mode == detail::NormMode::ada &&
       (!fuse_qnorm || emit_norm || detail::needs_qnorm_tmp(fc1.format, fc1.path, fc1.w)));
  const bool fuse_fc2_gate =
      (out_mode == detail::OutMode::add_gate) && linear::is_quantized(fc2.format) && gate_out->is_ranged();
  const bool need_y_tmp =
      (out_mode == detail::OutMode::add_h) || (out_mode == detail::OutMode::add_gate && !fuse_fc2_gate);

  const int end_row = r0_base + total_rows;
  for (int r0 = r0_base; r0 < end_row;) {
    const int n = next_chunk_rows(r0, end_row, base_chunk, fused_step, hooks);
    const int local = r0 - r0_base;
    const int chunk_r0 = r0;
    r0 += n;
    auto tmp = c.scope();

    const bool chunk_post_fc1 =
        hooks.post_fc1_pre_act != nullptr && chunk_r0 < hooks.post_end && (chunk_r0 + n) > hooks.post_begin;
    const bool chunk_post_fc2 =
        hooks.post_fc2 != nullptr && chunk_r0 < hooks.post_end && (chunk_r0 + n) > hooks.post_begin;
    const bool use_fused_sq =
        sq_capable && !chunk_post_fc1 && !chunk_post_fc2 && !c.tap.active() && (sq_256 || !fc2.has_branch());
    const bool use_fused_swiglu =
        use_fused_sq || (swiglu_shape_ok && (!fc1.has_branch() || nvfp4_br_swiglu) && !chunk_post_fc1);
    const bool sq_emit_act = use_fused_sq && fc2.has_branch();
    const bool need_sw_strip =
        mlp.act == Activation::swiglu && !use_fused_swiglu &&
        (c.tap.active() || fc2.format == linear::Format::int4 ||
         (fc2.format == linear::Format::nvfp4 && (fc2.has_branch() || chunk_post_fc2)));
    const linear::Input fc2_in_kind =
        (mlp.act == Activation::swiglu && !use_fused_swiglu && !need_sw_strip) ? linear::Input::swiglu
                                                                               : linear::Input::plain;

    auto norm_tmp = need_norm_tmp ? c.alloc<__nv_bfloat16>(n, in_cols) : Tensor<__nv_bfloat16>{};
    auto fc1_ws = c.alloc_ws(detail::coded_bytes_for(fc1.format, fc1.path, linear::Input::plain, n, in_cols, fc1.w));
    auto fc1_br_ws =
        fc1.has_branch()
            ? c.alloc_ws((use_fused_sq || (use_fused_swiglu && nvfp4_br_swiglu))
                             ? lora::down_scratch_bytes(fc1.branch, n)
                             : lora::branch_scratch_bytes(fc1.branch, n, in_cols, linear::Input::plain, false,
                                                          fc1.out_features()))
            : Workspace{};
    auto fc1_out = (!use_fused_swiglu) ? c.alloc<__nv_bfloat16>(n, fc1.out_features()) : Tensor<__nv_bfloat16>{};
    auto act_buf = ((use_fused_swiglu && !use_fused_sq) || sq_emit_act || need_sw_strip)
                       ? c.alloc<__nv_bfloat16>(n, fc2.in_features())
                       : Tensor<__nv_bfloat16>{};
    Workspace sq_f32_ws{};
    if (use_fused_sq) {
      const std::size_t sq_floats =
          sq_128 ? (std::size_t(n) * fc2.w.rank)
                 : (std::size_t(fc2.in_features() / 256) * n * fc2.w.rank);
      sq_f32_ws = c.alloc_ws(sq_floats * sizeof(float));
    }
    auto fc2_ws = c.alloc_ws(detail::coded_bytes_for(fc2.format, fc2.path, fc2_in_kind, n, fc2.in_features(), fc2.w));
    auto fc2_y_tmp = need_y_tmp ? c.alloc<__nv_bfloat16>(n, fc2.out_features()) : Tensor<__nv_bfloat16>{};
    auto fc2_br_ws =
        fc2.has_branch()
            ? c.alloc_ws(lora::branch_scratch_bytes(fc2.branch, n, fc2.in_features(), fc2_in_kind, fuse_fc2_gate,
                                                    fc2.out_features()))
            : Workspace{};
    if (c.is_measuring()) continue;

    const auto fc1_in = detail::prep_linear_in(fc1, c, norm_mode, rms, ada, x_in, h_mut, local,
                                               chunk_r0, n, fuse_qnorm, norm_tmp, fc1_ws, hooks.tap_fc1_slot);

    linear::Coded fc2_in{};
    Tensor<const __nv_bfloat16> fc2_plain{};
    if (use_fused_sq) {
      if (c.record_perf) perf::state().swiglu_quant.hit(true);
      linear::SwiGLUBranch sq_branches[k_max_fused_branches]{};
      const int n_br = fc1.has_branch()
                           ? lora::branch_down(fc1.branch, fc1_in.plain.data, n, in_cols, fc1_br_ws.data, sq_branches,
                                               k_max_fused_branches, c.stream)
                           : 0;
      __nv_bfloat16* sq_act_out = sq_emit_act ? act_buf.data : nullptr;
      fc2_in = (fc1.path == linear::Path::w4a8)
                   ? linear::w4a8::multiply_swiglu_quantize(fc1_in.coded, fc1.w, fc2.w, fc2_ws.data, sq_f32_ws.data,
                                                            c.stream, sq_branches, n_br, sq_act_out)
                   : linear::int4::multiply_swiglu_quantize(fc1_in.coded, fc1.w, fc2.w, fc2_ws.data, sq_f32_ws.data,
                                                            c.stream, sq_branches, n_br, sq_act_out);
      if (sq_emit_act) fc2_plain = act_buf;
    } else if (use_fused_swiglu) {
      bool did_int8_sq = false;
      if (fc1.format == linear::Format::int8 && fc2.format == linear::Format::int8 && !fc1.has_branch() &&
          !fc2.has_branch() && !c.tap.active() && !chunk_post_fc2) {
        did_int8_sq = linear::int8::try_multiply_swiglu_quantize(fc1_in.coded, fc1.w, fc2_ws.data, fc2_in, c.stream);
      }
      if (did_int8_sq) {
        if (c.record_perf) perf::state().swiglu_quant.hit(true);
      } else {
        if (c.record_perf) {
          const char* sq_reason = c.tap.active()                         ? "hessian_capture"
                                  : fc2.has_branch()                     ? "branch_lora"
                                  : chunk_post_fc2                       ? "ref_lora"
                                  : (fc1.format != linear::Format::int4) ? "mode"
                                                                         : "group_rank";
          perf::state().swiglu_quant.hit(
              false, sq_reason, fc1.format == linear::Format::int4 && !c.tap.active() && (sq_256 || !fc2.has_branch()) && !chunk_post_fc2);
        }
        if (fc1.format == linear::Format::nvfp4 && fc1.has_branch()) {
          linear::SwiGLUBranch br[k_max_fused_branches]{};
          const int n_br = lora::branch_down(fc1.branch, fc1_in.plain.data, n, in_cols, fc1_br_ws.data, br,
                                             k_max_fused_branches, c.stream);
          linear::nvfp4::multiply_swiglu(fc1_in.coded, fc1.w, act_buf.data, c.stream, fc1.path, br, n_br);
        } else {
          linear::multiply_swiglu(fc1.format, fc1.path, fc1_in.coded, fc1.w, act_buf.data, c.stream);
        }
        if (c.tap.active()) c.tap.emit(hooks.tap_fc1_slot + 1, act_buf, chunk_r0, c.stream);
        fc2_in = linear::quantize(fc2.format, fc2.path, linear::Input::plain, act_buf.data, n,
                                  fc2.in_features(), fc2_ws.data, c.stream, &fc2.w);
        fc2_plain = act_buf;
      }
    } else {
      if (mlp.act == Activation::swiglu && c.record_perf) {
        const char* sq_reason = !linear::is_quantized(fc1.format) ? "bf16"
                                : !swiglu_shape_ok                ? "shape"
                                : fc1.has_branch()                ? "branch_lora"
                                                                  : "ref_lora";
        perf::state().swiglu_quant.hit(false, sq_reason, !fc1.has_branch() && !chunk_post_fc1);
      }
      linear::multiply(fc1.format, fc1.path, fc1_in.coded, fc1.w, fc1_out.data, c.stream);
      if (fc1.has_branch())
        lora::branch(fc1.branch, linear::Input::plain, fc1_in.plain.data, n, in_cols, fc1_out.data, fc1_br_ws.data,
                     c.stream, fc1.out_features());
      if (chunk_post_fc1)
        detail::emit_post(hooks.post_fc1_pre_act, hooks.post_ctx, hooks.post_begin, hooks.post_end,
                          chunk_r0, n, fc1_out, nullptr, fc1_in.plain, linear::Input::plain, c.stream);
      if (mlp.act == Activation::swiglu) {
        if (need_sw_strip) {
          lora::swiglu_strip(fc1_out.data, 0, n, fc2.in_features(), act_buf.data, c.stream);
          fc2_plain = act_buf;
        } else {
          fc2_plain = fc1_out;
        }
      } else {
        run_activation_inplace(mlp.act, fc1_out, c.stream);
        fc2_plain = fc1_out;
      }
      if (c.tap.active() && fc2_in_kind == linear::Input::plain)
        c.tap.emit(hooks.tap_fc1_slot + 1, fc2_plain, chunk_r0, c.stream);
      fc2_in = linear::quantize(fc2.format, fc2.path, fc2_in_kind, fc2_plain.data, n,
                                fc2.in_features(), fc2_ws.data, c.stream, &fc2.w);
    }

    detail::finish_linear_out(fc2, c, out_mode, fc2_in, fc2_plain, fc2_in_kind, fc2_br_ws, y_out,
                              h_mut, gate_out, fc2_y_tmp, fuse_fc2_gate,
                              chunk_post_fc2 ? hooks.post_fc2 : nullptr, hooks.post_ctx,
                              hooks.post_begin, hooks.post_end, local, chunk_r0, n);
  }
}

}

void Mlp::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y,
                  const MlpHooks& hooks) const {
  run_mlp(*this, c, detail::NormMode::none, nullptr, nullptr, x, {}, detail::OutMode::write_y, y, nullptr, hooks);
}

void Mlp::forward(Ctx& c, const AdaNorm& norm, Tensor<__nv_bfloat16> h, Tensor<__nv_bfloat16> y,
                  const MlpHooks& hooks) const {
  run_mlp(*this, c, detail::NormMode::ada, nullptr, &norm, {}, h, detail::OutMode::write_y, y, nullptr, hooks);
}

void Mlp::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<__nv_bfloat16> h,
                 const MlpHooks& hooks) const {
  run_mlp(*this, c, detail::NormMode::rms, &norm, nullptr, Tensor<const __nv_bfloat16>(h), h,
          detail::OutMode::add_h, {}, nullptr, hooks);
}

void Mlp::add_to(Ctx& c, const AdaNorm& norm, const Gate& gate, const MlpHooks& hooks) const {
  run_mlp(*this, c, detail::NormMode::ada, nullptr, &norm, {}, gate.h, detail::OutMode::add_gate,
          {}, &gate, hooks);
}

}
