#include "kernels/attn/attn.h"
#include "kernels/attn/cudnn_sdpa.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"

#include "core/math.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::attn {
namespace {

void attend_routed(const Args& args, const Plan& plan, const Source& src, cudaStream_t stream) {
  if (args.path != Path::mma_int8 && args.path != Path::mma_fp8 && args.path != Path::mma_fp4)
    throw std::runtime_error("attend: Spark plans run on mma_int8, mma_fp8, or mma_fp4 only");
  const std::size_t need = spark_bytes(args.rows, args.heads);
  if (args.workspace_bytes < need) throw std::runtime_error("attend: workspace smaller than workspace_bytes()");
  const std::size_t qkv_bytes = std::size_t(args.rows) * 3 * args.heads * head_dim * 2;
  const std::size_t out_bytes = std::size_t(args.rows) * args.heads * head_dim * 2;
  if (overlaps(args.workspace, need, args.qkv, qkv_bytes))
    throw std::runtime_error("attend: routed workspace overlaps qkv");
  if (overlaps(args.out, out_bytes, args.qkv, qkv_bytes) || overlaps(args.out, out_bytes, args.workspace, need))
    throw std::runtime_error("attend: routed out overlaps qkv or workspace");
  const SparkArgs spark{.rows = args.rows, .heads = args.heads, .video_tokens = plan.sparse_rows, .topk = plan.topk,
                        .query_permutation = plan.query_permutation, .key_permutation = plan.key_permutation};
  spark::run_spark_ordered(src, spark, plan.order, args.workspace, args.out, args.path, stream);
}

}

Source source(const Args& args, int queries) {
  const long long width = 1LL * args.heads * head_dim;
  return {.q = args.qkv, .k = args.qkv + width, .v = args.qkv + 2 * width, .row_stride = 3 * width, .head_stride = head_dim,
          .input = Input::qkv, .q_norm = args.q_norm, .k_norm = args.k_norm, .rope = args.rope, .eps = args.eps, .queries = queries};
}

std::size_t workspace_bytes(Path path, int rows, int heads) {
  const std::size_t dense = dense_bytes(path, rows, heads);
  return (path == Path::mma_int8 || path == Path::mma_fp8 || path == Path::mma_fp4)
             ? std::max(dense, spark_bytes(rows, heads))
             : dense;
}

void attend(const Args& args, const Plan& plan, cudaStream_t stream) {
  if (plan.rows.active_rows <= 0 || plan.rows.active_rows > args.rows)
    throw std::runtime_error("attend: active_rows " + std::to_string(plan.rows.active_rows) + " outside [1, " +
                             std::to_string(args.rows) + "]");
  Source src = source(args, plan.rows.active_rows);
  if (plan.rows.reuse == Reuse::load) src.reuse_tail = true;
  switch (plan.keys) {
    case Keys::routed: return attend_routed(args, plan, src, stream);
    case Keys::listed: throw std::runtime_error("attend: listed key tiles are not implemented yet");
    case Keys::all: break;
  }
  const std::size_t need = dense_bytes(args.path, args.rows, args.heads);
  if (args.workspace_bytes < need)
    throw std::runtime_error("attend: workspace smaller than workspace_bytes()");
  const std::size_t qkv_bytes = std::size_t(args.rows) * 3 * args.heads * head_dim * 2;
  const std::size_t out_bytes = std::size_t(args.rows) * args.heads * head_dim * 2;
  if (overlaps(args.workspace, need, args.qkv, qkv_bytes) || overlaps(args.workspace, need, args.out, out_bytes) ||
      overlaps(args.qkv, qkv_bytes, args.out, out_bytes))
    throw std::runtime_error("attend: dense workspace, qkv and out must be disjoint");
  if (try_attend_dense_cudnn(args, src, stream)) return;
  const DenseOperands ops = carve_dense(args.path, args.workspace, args.rows, args.heads);
  prepare_dense(args.path, src, plan.order, args.rows, args.heads, ops, stream);
  run_dense(args.path, src, plan.order, args.rows, args.heads, ops, pick_shape(args.path, args.device), args.out, stream);
}

}
