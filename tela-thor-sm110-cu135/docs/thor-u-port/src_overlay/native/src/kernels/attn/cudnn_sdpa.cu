#include "kernels/attn/cudnn_sdpa.h"
#include "kernels/attn/rows.cuh"

#include "core/check.h"
#include "core/math.h"

#ifdef H3_USE_CUDNN_SDPA
#include <cudnn_frontend.h>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>
#endif

namespace h3::attn {

#ifdef H3_USE_CUDNN_SDPA
namespace {

namespace fe = cudnn_frontend;

constexpr int k_warps = 8;

__global__ void __launch_bounds__(k_warps * 32)
norm_rope_qkv_inplace_kernel(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* q_norm,
                             const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps,
                             int queries, int rows, long long row_stride, long long head_stride) {
  const int h = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int e = blockIdx.y * k_warps + warp;
  if (e >= rows) return;

  if (e < queries) {
    __nv_bfloat16* qp = q + e * row_stride + h * head_stride + 4 * lane;
    float x[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(qp), x);
    apply_norm_rope(x, q_norm, rope, eps, e, lane);
    *reinterpret_cast<uint2*>(qp) = pack_bf16x4(x);
  }
  {
    __nv_bfloat16* kp = k + e * row_stride + h * head_stride + 4 * lane;
    float x[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(kp), x);
    apply_norm_rope(x, k_norm, rope, eps, e, lane);
    *reinterpret_cast<uint2*>(kp) = pack_bf16x4(x);
  }
}

struct CachedGraph {
  std::unique_ptr<fe::graph::Graph> graph;
  int64_t ws_bytes = 0;
  bool ok = false;
};

struct CudnnSdpaState {
  std::mutex mu;
  cudnnHandle_t handle = nullptr;
  bool init_failed = false;
  using Key = std::tuple<int, int, int, long long, long long>;
  std::map<Key, CachedGraph> cache;

  cudnnHandle_t ensure_handle() {
    if (handle) return handle;
    if (init_failed) return nullptr;
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
      init_failed = true;
      handle = nullptr;
    }
    return handle;
  }

  CachedGraph* get_or_build(int queries, int rows, int heads, long long row_stride, long long head_stride,
                            bool is_capturing) {
    const Key key{queries, rows, heads, row_stride, head_stride};
    auto it = cache.find(key);
    if (it != cache.end()) return it->second.ok ? &it->second : nullptr;
    if (is_capturing) return nullptr;

    cudnnHandle_t h = ensure_handle();
    if (!h) return nullptr;

    CachedGraph entry;
    auto g = std::make_unique<fe::graph::Graph>();
    g->set_io_data_type(fe::DataType_t::BFLOAT16)
        .set_intermediate_data_type(fe::DataType_t::FLOAT)
        .set_compute_data_type(fe::DataType_t::FLOAT);

    const int64_t B = 1, H = heads, Sq = queries, Skv = rows, D = head_dim;
    const int64_t out_row_stride = H * D;

    auto Q = g->tensor(fe::graph::Tensor_attributes()
                           .set_name("Q")
                           .set_uid(1)
                           .set_dim({B, H, Sq, D})
                           .set_stride({Sq * row_stride, head_stride, row_stride, 1}));
    auto K = g->tensor(fe::graph::Tensor_attributes()
                           .set_name("K")
                           .set_uid(2)
                           .set_dim({B, H, Skv, D})
                           .set_stride({Skv * row_stride, head_stride, row_stride, 1}));
    auto V = g->tensor(fe::graph::Tensor_attributes()
                           .set_name("V")
                           .set_uid(3)
                           .set_dim({B, H, Skv, D})
                           .set_stride({Skv * row_stride, head_stride, row_stride, 1}));

    auto sdpa_opts = fe::graph::SDPA_attributes()
                         .set_name("sdpa")
                         .set_generate_stats(false)
                         .set_attn_scale(0.08838834764831845f);
    auto [O, Stats] = g->sdpa(Q, K, V, sdpa_opts);
    O->set_output(true)
        .set_uid(4)
        .set_dim({B, H, Sq, D})
        .set_stride({Sq * out_row_stride, D, out_row_stride, 1});

    bool ok = !g->validate().is_bad() && !g->build_operation_graph(h).is_bad() &&
              !g->create_execution_plans({fe::HeurMode_t::A}).is_bad() && !g->check_support(h).is_bad() &&
              !g->build_plans(h).is_bad();
    int64_t ws = 0;
    if (ok) ok = !g->get_workspace_size(ws).is_bad();
    entry.ok = ok;
    entry.ws_bytes = ws;
    if (ok) entry.graph = std::move(g);
    auto [ins, _] = cache.emplace(key, std::move(entry));
    return ins->second.ok ? &ins->second : nullptr;
  }
};

CudnnSdpaState& sdpa_state() {
  static CudnnSdpaState state;
  return state;
}

}  // namespace

bool try_attend_dense_cudnn(const Args& args, const Source& src, cudaStream_t stream) {
  if (src.reuse_tail || args.rows <= 0 || src.queries <= 0 || args.heads <= 0) return false;
  if (args.qkv == nullptr || args.out == nullptr) return false;

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool is_capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                             cap_status != cudaStreamCaptureStatusNone);

  auto& st = sdpa_state();
  std::lock_guard<std::mutex> lock(st.mu);
  CachedGraph* cg = st.get_or_build(src.queries, args.rows, args.heads, src.row_stride, src.head_stride, is_capturing);
  if (!cg || !cg->graph) return false;
  if (cg->ws_bytes > 0 && static_cast<std::size_t>(cg->ws_bytes) > args.workspace_bytes) return false;

  if (src.input == Input::qkv) {
    dim3 grid(args.heads, div_up(args.rows, k_warps));
    norm_rope_qkv_inplace_kernel<<<grid, k_warps * 32, 0, stream>>>(
        const_cast<__nv_bfloat16*>(src.q), const_cast<__nv_bfloat16*>(src.k), src.q_norm, src.k_norm, src.rope,
        src.eps, src.queries, args.rows, src.row_stride, src.head_stride);
    CUDA_CHECK(cudaGetLastError());
  }

  if (cudnnSetStream(st.handle, stream) != CUDNN_STATUS_SUCCESS) return false;
  std::unordered_map<int64_t, void*> vpack = {
      {1, const_cast<__nv_bfloat16*>(src.q)},
      {2, const_cast<__nv_bfloat16*>(src.k)},
      {3, const_cast<__nv_bfloat16*>(src.v)},
      {4, args.out},
  };
  void* ws = cg->ws_bytes > 0 ? args.workspace : nullptr;
  return !cg->graph->execute(st.handle, vpack, ws).is_bad();
}

#else

bool try_attend_dense_cudnn(const Args&, const Source&, cudaStream_t) { return false; }

#endif

}  // namespace h3::attn
