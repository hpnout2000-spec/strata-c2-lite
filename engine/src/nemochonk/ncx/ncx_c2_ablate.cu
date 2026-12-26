// ncx_c2_ablate.cu - CUDA kernels & GPU memory management for runtime orthogonal-projection ablation.
// Uses ncpdl::launch + strict ncpdl::wait() before reading/writing streams so it is PDL-safe on sm_90/sm_120a (RTX 50)
// and fully compatible with CUDA Graph capture/replay (all vectors and scales live in VRAM; zero host branches per token).
// Copyright (c) 2026 Strata contributors, SPDX-License-Identifier: MIT.

#include "ncx_c2_ablate.hpp"
#include "nc_pdl.cuh"

#include <cstdio>
#include <cstdlib>

namespace ncx::c2 {
namespace {

__device__ __forceinline__ float ab_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float2 ab_bf162_to_f32x2(uint32_t raw) {
    return make_float2(__uint_as_float(raw << 16), __uint_as_float(raw & 0xFFFF0000u));
}

__device__ __forceinline__ float ab_bf16_to_f32(__nv_bfloat16 v) {
    uint16_t raw = 0;
    memcpy(&raw, &v, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

// Fast path for NemoChonk: H == 3072 (H4 = 768 = 3 * 256), R == 3 wide residual streams.
// One CTA of 256 threads per token row; each thread keeps its 12 floats of u in registers (3 x float4).
__global__ void k_wide_write_ablate_h3072(float* __restrict__ streams,
                                          const __nv_bfloat16* __restrict__ update,
                                          const __nv_bfloat16* __restrict__ extra_update,
                                          const float* __restrict__ write_param,
                                          const float* __restrict__ ret_param,
                                          float max_forget,
                                          bool prebaked,
                                          const float* __restrict__ dirs,
                                          const float* __restrict__ scales,
                                          int K) {
    constexpr int H = 3072;
    constexpr int H4 = H >> 2;  // 768
    constexpr int K4 = 3;       // 768 / 256
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // Prologue before PDL wait: load constant parameters (never modified by preceding kernels).
    const float w0 = prebaked ? write_param[0] : (2.0f * ab_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * ab_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * ab_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * ab_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * ab_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * ab_sigmoid(ret_param[2]));

    __shared__ float s_scales[NCAB_MAX_RANK];
    __shared__ float s_dot[NCAB_MAX_RANK][8];
    if (tid < K) s_scales[tid] = scales[tid];
    __syncthreads();

    // Strict PDL barrier before reading update, extra_update, or streams written by earlier kernels.
    ncpdl::wait();

    float4 u[K4];
    const uint2* up_row = reinterpret_cast<const uint2*>(update + static_cast<size_t>(t) * H);
    const uint2* ex_row = extra_update ? reinterpret_cast<const uint2*>(extra_update + static_cast<size_t>(t) * H) : nullptr;
    #pragma unroll
    for (int c = 0; c < K4; ++c) {
        const int i = tid + c * 256;
        const uint2 raw_u = up_row[i];
        float2 p = ab_bf162_to_f32x2(raw_u.x);
        float2 q = ab_bf162_to_f32x2(raw_u.y);
        if (ex_row) {
            const uint2 raw_e = ex_row[i];
            const float2 ep = ab_bf162_to_f32x2(raw_e.x);
            const float2 eq = ab_bf162_to_f32x2(raw_e.y);
            p.x += ep.x; p.y += ep.y;
            q.x += eq.x; q.y += eq.y;
        }
        u[c] = make_float4(p.x, p.y, q.x, q.y);
    }

    // Compute all K dot products against the original u in FP32.
    for (int k = 0; k < K; ++k) {
        const float4* v_ptr = reinterpret_cast<const float4*>(dirs + static_cast<size_t>(k) * H);
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < K4; ++c) {
            const float4 v = v_ptr[tid + c * 256];
            acc = fmaf(u[c].x, v.x, fmaf(u[c].y, v.y, fmaf(u[c].z, v.z, fmaf(u[c].w, v.w, acc))));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, d);
        if (lane == 0) s_dot[k][warp] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        for (int k = 0; k < K; ++k) {
            float v = (lane < 8) ? s_dot[k][lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            if (lane == 0) s_dot[k][0] = v * s_scales[k];
        }
    }
    __syncthreads();

    // Simultaneous multi-rank subtraction: u <- u - sum_k (alpha_k * (u . v_k)) * v_k.
    for (int k = 0; k < K; ++k) {
        const float coeff = s_dot[k][0];
        const float4* v_ptr = reinterpret_cast<const float4*>(dirs + static_cast<size_t>(k) * H);
        #pragma unroll
        for (int c = 0; c < K4; ++c) {
            const float4 v = v_ptr[tid + c * 256];
            u[c].x = fmaf(-coeff, v.x, u[c].x);
            u[c].y = fmaf(-coeff, v.y, u[c].y);
            u[c].z = fmaf(-coeff, v.z, u[c].z);
            u[c].w = fmaf(-coeff, v.w, u[c].w);
        }
    }

    // Write projected delta into all 3 residual streams (matching k_wide_write_v4).
    float4* st0 = reinterpret_cast<float4*>(streams + static_cast<size_t>(t) * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    #pragma unroll
    for (int c = 0; c < K4; ++c) {
        const int i = tid + c * 256;
        const float4 uc = u[c];
        auto upd = [&](float4* ptr, float rf, float wf) {
            float4 s = ptr[i];
            s.x = fmaf(s.x, rf, wf * uc.x);
            s.y = fmaf(s.y, rf, wf * uc.y);
            s.z = fmaf(s.z, rf, wf * uc.z);
            s.w = fmaf(s.w, rf, wf * uc.w);
            ptr[i] = s;
        };
        upd(st0, r0, w0);
        upd(st1, r1, w1);
        upd(st2, r2, w2);
    }
}

// Generic fallback for any H and R (e.g., unit tests or future shapes).
__global__ void k_wide_write_ablate_generic(float* __restrict__ streams,
                                            const __nv_bfloat16* __restrict__ update,
                                            const __nv_bfloat16* __restrict__ extra_update,
                                            const float* __restrict__ write_param,
                                            const float* __restrict__ ret_param,
                                            float max_forget,
                                            int H, int R,
                                            bool prebaked,
                                            const float* __restrict__ dirs,
                                            const float* __restrict__ scales,
                                            int K) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_wf[8];
    __shared__ float s_rf[8];
    __shared__ float s_scales[NCAB_MAX_RANK];
    __shared__ float s_dot[NCAB_MAX_RANK][8];

    if (tid < R) {
        s_wf[tid] = prebaked ? write_param[tid] : (2.0f * ab_sigmoid(write_param[tid]));
        s_rf[tid] = prebaked ? ret_param[tid] : (1.0f - max_forget + max_forget * ab_sigmoid(ret_param[tid]));
    }
    if (tid < K) s_scales[tid] = scales[tid];
    __syncthreads();

    ncpdl::wait();

    const __nv_bfloat16* up_row = update + static_cast<size_t>(t) * H;
    const __nv_bfloat16* ex_row = extra_update ? (extra_update + static_cast<size_t>(t) * H) : nullptr;

    float pdot[NCAB_MAX_RANK];
    for (int k = 0; k < K; ++k) pdot[k] = 0.0f;

    for (int h = tid; h < H; h += 256) {
        float u = ab_bf16_to_f32(up_row[h]);
        if (ex_row) u += ab_bf16_to_f32(ex_row[h]);
        for (int k = 0; k < K; ++k) {
            pdot[k] = fmaf(u, dirs[static_cast<size_t>(k) * H + h], pdot[k]);
        }
    }
    for (int k = 0; k < K; ++k) {
        float acc = pdot[k];
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, d);
        if (lane == 0) s_dot[k][warp] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        for (int k = 0; k < K; ++k) {
            float v = (lane < 8) ? s_dot[k][lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            if (lane == 0) s_dot[k][0] = v * s_scales[k];
        }
    }
    __syncthreads();

    float* st_base = streams + static_cast<size_t>(t) * R * H;
    for (int h = tid; h < H; h += 256) {
        float u = ab_bf16_to_f32(up_row[h]);
        if (ex_row) u += ab_bf16_to_f32(ex_row[h]);
        for (int k = 0; k < K; ++k) {
            u = fmaf(-s_dot[k][0], dirs[static_cast<size_t>(k) * H + h], u);
        }
        for (int r = 0; r < R; ++r) {
            float& dst = st_base[static_cast<size_t>(r) * H + h];
            dst = fmaf(dst, s_rf[r], s_wf[r] * u);
        }
    }
}

// Stream-mode fast path: H == 3072, R == 3. Grid = dim3(3, T), Block = dim3(256).
__global__ void k_ablate_streams_h3072(float* __restrict__ streams,
                                       const float* __restrict__ dirs,
                                       const float* __restrict__ scales,
                                       int K) {
    constexpr int H = 3072;
    constexpr int K4 = 3;
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_scales[NCAB_MAX_RANK];
    __shared__ float s_dot[NCAB_MAX_RANK][8];
    if (tid < K) s_scales[tid] = scales[tid];
    __syncthreads();

    ncpdl::wait();

    float4* row = reinterpret_cast<float4*>(streams + (static_cast<size_t>(t) * 3 + r) * H);
    float4 x[K4];
    #pragma unroll
    for (int c = 0; c < K4; ++c) x[c] = row[tid + c * 256];

    for (int k = 0; k < K; ++k) {
        const float4* v_ptr = reinterpret_cast<const float4*>(dirs + static_cast<size_t>(k) * H);
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < K4; ++c) {
            const float4 v = v_ptr[tid + c * 256];
            acc = fmaf(x[c].x, v.x, fmaf(x[c].y, v.y, fmaf(x[c].z, v.z, fmaf(x[c].w, v.w, acc))));
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, d);
        if (lane == 0) s_dot[k][warp] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        for (int k = 0; k < K; ++k) {
            float v = (lane < 8) ? s_dot[k][lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            if (lane == 0) s_dot[k][0] = v * s_scales[k];
        }
    }
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        const float coeff = s_dot[k][0];
        const float4* v_ptr = reinterpret_cast<const float4*>(dirs + static_cast<size_t>(k) * H);
        #pragma unroll
        for (int c = 0; c < K4; ++c) {
            const float4 v = v_ptr[tid + c * 256];
            x[c].x = fmaf(-coeff, v.x, x[c].x);
            x[c].y = fmaf(-coeff, v.y, x[c].y);
            x[c].z = fmaf(-coeff, v.z, x[c].z);
            x[c].w = fmaf(-coeff, v.w, x[c].w);
        }
    }

    #pragma unroll
    for (int c = 0; c < K4; ++c) row[tid + c * 256] = x[c];
}

__global__ void k_ablate_streams_generic(float* __restrict__ streams,
                                         int H, int R,
                                         const float* __restrict__ dirs,
                                         const float* __restrict__ scales,
                                         int K) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_scales[NCAB_MAX_RANK];
    __shared__ float s_dot[NCAB_MAX_RANK][8];
    if (tid < K) s_scales[tid] = scales[tid];
    __syncthreads();

    ncpdl::wait();

    float* row = streams + (static_cast<size_t>(t) * R + r) * H;
    float pdot[NCAB_MAX_RANK];
    for (int k = 0; k < K; ++k) pdot[k] = 0.0f;

    for (int h = tid; h < H; h += 256) {
        const float xv = row[h];
        for (int k = 0; k < K; ++k) pdot[k] = fmaf(xv, dirs[static_cast<size_t>(k) * H + h], pdot[k]);
    }
    for (int k = 0; k < K; ++k) {
        float acc = pdot[k];
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, d);
        if (lane == 0) s_dot[k][warp] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        for (int k = 0; k < K; ++k) {
            float v = (lane < 8) ? s_dot[k][lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
            if (lane == 0) s_dot[k][0] = v * s_scales[k];
        }
    }
    __syncthreads();

    for (int h = tid; h < H; h += 256) {
        float xv = row[h];
        for (int k = 0; k < K; ++k) xv = fmaf(-s_dot[k][0], dirs[static_cast<size_t>(k) * H + h], xv);
        row[h] = xv;
    }
}

__global__ void k_stream_mean_last(const float* __restrict__ streams, int T, int H, int R, float* __restrict__ out) {
    const int h = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (h >= H) return;
    const float* base = streams + static_cast<size_t>(T - 1) * R * H + h;
    float sum = 0.0f;
    for (int r = 0; r < R; ++r) sum += base[static_cast<size_t>(r) * H];
    out[h] = sum / static_cast<float>(R);
}

}  // namespace

bool AblateState::load(const std::string& path,
                       int model_layers,
                       int model_hidden,
                       const std::string& scale_spec,
                       const std::string& layers_spec,
                       const std::string& mode_spec,
                       std::string& err) {
    free();
    AblateHostData host;
    if (!load_ablate_file(path, model_layers, model_hidden, scale_spec, layers_spec, mode_spec, host, err)) {
        return false;
    }
    n_layers = host.n_layers;
    hidden_size = host.hidden_size;
    per_layer = host.per_layer;
    mode = host.mode;
    layer_mask = host.layer_mask;
    rank = host.rank;
    active = host.active;

    if (!active) {
        std::fprintf(stderr, "[ablate] %s loaded (%s), disabled (all scales 0 or empty layer mask) -> zero-overhead path\n",
                     host.format.c_str(), mode == AblateMode::DELTA ? "delta" : "stream");
        return true;
    }

    const size_t dir_bytes = host.dirs.size() * sizeof(float);
    const size_t sc_bytes = static_cast<size_t>(rank) * sizeof(float);
    cudaError_t e1 = cudaMalloc(&d_dirs, dir_bytes);
    cudaError_t e2 = (e1 == cudaSuccess) ? cudaMalloc(&d_scales, sc_bytes) : e1;
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        free();
        err = std::string("CUDA malloc failed for ablation vectors: ") + cudaGetErrorString(e1 != cudaSuccess ? e1 : e2);
        return false;
    }
    e1 = cudaMemcpy(d_dirs, host.dirs.data(), dir_bytes, cudaMemcpyHostToDevice);
    e2 = (e1 == cudaSuccess) ? cudaMemcpy(d_scales, host.scales.data(), sc_bytes, cudaMemcpyHostToDevice) : e1;
    if (e1 != cudaSuccess || e2 != cudaSuccess) {
        free();
        err = std::string("CUDA memcpy failed for ablation vectors: ") + cudaGetErrorString(e1 != cudaSuccess ? e1 : e2);
        return false;
    }

    std::fprintf(stderr, "[ablate] format=%s mode=%s layout=%s rank=%d/%d layers=%d/%d vram=%.1f KiB scales=[",
                 host.format.c_str(),
                 mode == AblateMode::DELTA ? "delta" : "stream",
                 per_layer ? "per-layer" : "shared",
                 rank, host.original_rank,
                 ablate_popcount64(layer_mask), n_layers,
                 static_cast<double>(dir_bytes + sc_bytes) / 1024.0);
    for (int k = 0; k < rank; ++k) {
        std::fprintf(stderr, "%s%.4g", k ? "," : "", host.scales[static_cast<size_t>(k)]);
    }
    std::fprintf(stderr, "]\n");
    return true;
}

void AblateState::free() {
    if (d_dirs) {
        (void)cudaFree(d_dirs);
        d_dirs = nullptr;
    }
    if (d_scales) {
        (void)cudaFree(d_scales);
        d_scales = nullptr;
    }
    active = false;
    per_layer = false;
    rank = 0;
    layer_mask = 0;
}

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
                              cudaStream_t st) {
    if (T <= 0 || K <= 0 || !dirs || !scales) return;
    if (H == 3072 && R == 3) {
        ncpdl::launch(k_wide_write_ablate_h3072, dim3(T), dim3(256), 0, st,
                      streams, update, extra_update, write_param, ret_param,
                      max_forget, prebaked, dirs, scales, K);
    } else {
        ncpdl::launch(k_wide_write_ablate_generic, dim3(T), dim3(256), 0, st,
                      streams, update, extra_update, write_param, ret_param,
                      max_forget, H, R, prebaked, dirs, scales, K);
    }
}

void launch_ablate_streams(float* streams,
                           int T, int H, int R,
                           const float* dirs,
                           const float* scales,
                           int K,
                           cudaStream_t st) {
    if (T <= 0 || K <= 0 || !dirs || !scales) return;
    if (H == 3072 && R == 3) {
        ncpdl::launch(k_ablate_streams_h3072, dim3(3, T), dim3(256), 0, st,
                      streams, dirs, scales, K);
    } else {
        ncpdl::launch(k_ablate_streams_generic, dim3(R, T), dim3(256), 0, st,
                      streams, H, R, dirs, scales, K);
    }
}

void launch_stream_mean_last(const float* streams,
                             int T, int H, int R,
                             float* out,
                             cudaStream_t st) {
    if (T <= 0 || H <= 0 || R <= 0 || !streams || !out) return;
    const int blocks = (H + 255) / 256;
    k_stream_mean_last<<<blocks, 256, 0, st>>>(streams, T, H, R, out);
}

}  // namespace ncx::c2
