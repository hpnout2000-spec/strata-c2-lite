// ncx_c2_ablate.hpp - Runtime orthogonal-projection ablation kernels & GPU state for NemoChonk wide-residual streams.
// Supports both delta-mode (Project Maya math: FP32 projection of mixer/FFN updates fused with 3-stream write) and
// stream-mode (in-place FP32 projection of all 3 residual streams at layer end), plus activation mean capture for dump-act.
// Copyright (c) 2026 Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>

#include "ncx_ablate_loader.hpp"

namespace ncx::c2 {

struct AblateState {
    bool active = false;
    bool per_layer = false;
    AblateMode mode = AblateMode::DELTA;
    int n_layers = 0;
    int hidden_size = 0;
    int rank = 0;
    uint64_t layer_mask = 0;
    float* d_dirs = nullptr;    // [per_layer ? n_layers : 1, rank, hidden_size] FP32 in VRAM
    float* d_scales = nullptr;  // [rank] FP32 in VRAM

    bool layer_on(int li) const {
        return active && li >= 0 && li < n_layers && ((layer_mask & (uint64_t{1} << li)) != 0);
    }

    const float* layer_dirs(int li) const {
        if (!d_dirs) return nullptr;
        const size_t slice = per_layer ? static_cast<size_t>(li) : 0u;
        return d_dirs + slice * static_cast<size_t>(rank) * static_cast<size_t>(hidden_size);
    }

    bool load(const std::string& path,
              int model_layers,
              int model_hidden,
              const std::string& scale_spec,
              const std::string& layers_spec,
              const std::string& mode_spec,
              std::string& err);

    void free();
};

// Delta-mode (Project Maya exact math):
//   u = float(update) + (extra_update ? float(extra_update) : 0)
//   u' = u - sum_{k=0}^{K-1} scales[k] * (u . dirs[k]) * dirs[k]   (FP32 dot & update)
//   streams[t, r, :] = streams[t, r, :] * ret[r] + write[r] * u'   for r in 0..R-1
void launch_wide_write_ablate(float* streams,
                              const __nv_bfloat16* update,
                              const __nv_bfloat16* extra_update,
                              const float* write_param,
                              const float* ret_param,
                              float max_forget,
                              int T, int H, int R,
                              bool prebaked,
                              const float* dirs,
                              const float* scales,
                              int K,
                              cudaStream_t st);

// Stream-mode: projects every residual stream r in 0..R-1 of streams[T, R, H] in-place in FP32:
//   s <- s - sum_{k=0}^{K-1} scales[k] * (s . dirs[k]) * dirs[k]
void launch_ablate_streams(float* streams,
                           int T, int H, int R,
                           const float* dirs,
                           const float* scales,
                           int K,
                           cudaStream_t st);

// Activation dump helper: averages the R streams of the last row (t = T - 1) of streams[T, R, H] into out[H] (FP32).
void launch_stream_mean_last(const float* streams,
                             int T, int H, int R,
                             float* out,
                             cudaStream_t st);

}  // namespace ncx::c2
