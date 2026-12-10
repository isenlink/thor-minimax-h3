#pragma once

#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"

#include <cuda_runtime.h>

namespace h3::attn {

// Fast Blackwell sm_110 tcgen05 BF16 full dense SDPA via cuDNN 9.x.
// Returns true if executed; returns false to fall back to mma.sync dense path.
bool try_attend_dense_cudnn(const Args& args, const Source& src, cudaStream_t stream);

}  // namespace h3::attn
