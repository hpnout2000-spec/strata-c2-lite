// ncx_vision.cu - GPU path (resident & dynamic streaming) of the Pixtral vision encoder + NcxVision front end.
// Supports both Strata Vision packs (.strata, S8_K + BF16 + F32) and standard GGUF mmproj files (.gguf, Q8_0 / BF16 / F16 / F32).
// In DynamicGpu mode, 0 bytes of persistent VRAM and ~0.5 MiB of host RAM are held when idle; weights stream over PCIe
// double-buffered on a dedicated copy stream into a temporary workspace borrowed from the caller's VRAM pool.
#include "ncx_vision.hpp"

#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"
#include "ncx_vision_cpu.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP) && defined(hipblasVersionMajor) && (hipblasVersionMajor == 0)
using cublasComputeType_t = rocblas_datatype;
using cudaDataType_t = rocblas_datatype;
#ifndef CUBLAS_COMPUTE_32F_FAST_TF32
#define CUBLAS_COMPUTE_32F_FAST_TF32 CUBLAS_COMPUTE_32F
#endif
static inline rocblas_status cublasGemmStridedBatchedEx(
    rocblas_handle h, rocblas_operation trans_a, rocblas_operation trans_b, int m, int n, int k,
    const void* alpha, const void* a, rocblas_datatype a_type, int lda, long long stride_a,
    const void* b, rocblas_datatype b_type, int ldb, long long stride_b, const void* beta,
    void* c, rocblas_datatype c_type, int ldc, long long stride_c, int batch_count,
    rocblas_datatype compute_type, rocblas_gemm_algo algo) {
    return rocblas_gemm_strided_batched_ex(h, trans_a, trans_b, m, n, k, alpha,
        a, a_type, lda, stride_a, b, b_type, ldb, stride_b, beta,
        c, c_type, ldc, stride_c, c, c_type, ldc, stride_c, batch_count,
        compute_type, algo, 0, 0);
}
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

typedef __nv_bfloat16 bf16;

#define VCK(x)                                                                                           \
    do {                                                                                                 \
        cudaError_t e_ = (x);                                                                            \
        if (e_ != cudaSuccess) {                                                                         \
            err = std::string("CUDA: ") + cudaGetErrorString(e_) + " at " + #x;                          \
            return false;                                                                                \
        }                                                                                                \
    } while (0)
#define VCB(x)                                                                                           \
    do {                                                                                                 \
        cublasStatus_t s_ = (x);                                                                         \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                               \
            err = std::string("cuBLAS status ") + std::to_string((int)s_) + " at " + #x;                 \
            return false;                                                                                \
        }                                                                                                \
    } while (0)

template <typename T> __device__ __forceinline__ float ld(const T* p);
template <> __device__ __forceinline__ float ld<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float ld<bf16>(const bf16* p) { return __bfloat162float(*p); }
template <typename T> __device__ __forceinline__ T cv(float v);
template <> __device__ __forceinline__ float cv<float>(float v) { return v; }
template <> __device__ __forceinline__ bf16 cv<bf16>(float v) { return __float2bfloat16_rn(v); }
// value as stored in T (bf16 rounding in bf16 mode)
template <typename T> __device__ __forceinline__ float rt(float v);
template <> __device__ __forceinline__ float rt<float>(float v) { return v; }
template <> __device__ __forceinline__ float rt<bf16>(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// patches [n, 588]: element c*196 + ky*14 + kx of patch (py, px)
template <typename T>
__global__ void k_im2col(const float* __restrict__ img, int h, int w, int wp, T* __restrict__ out) {
    const int p = blockIdx.x;
    const int py = p / wp, px = p % wp;
    for (int e = threadIdx.x; e < 588; e += blockDim.x) {
        const int c = e / 196, r = e % 196, ky = r / 14, kx = r % 14;
        out[(size_t)p * 588 + e] = cv<T>(img[((size_t)c * h + py * 14 + ky) * w + px * 14 + kx]);
    }
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -__int_as_float(0x7f800000);
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

// y = x * rsqrt(mean(x^2) + eps) * w, one block (256) per row
template <typename T>
__global__ void k_rmsnorm(const T* __restrict__ x, const float* __restrict__ w, int D, float eps, T* __restrict__ y) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    const T* xr = x + r * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = ld<T>(xr + i);
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[r * D + i] = cv<T>(ld<T>(xr + i) * inv * w[i]);
}

// 2D RoPE in place on [n, 16*128]: pair i < 32 uses row * f[2i], i >= 32 uses col * f[2(i-32)+1]
template <typename T>
__global__ void k_rope(T* __restrict__ t, int n, int wp, const float* __restrict__ fr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over n * 16 * 64
    if (idx >= n * 1024) return;
    const int p = idx >> 10, hh = (idx >> 6) & 15, i = idx & 63;
    const float pos = i < 32 ? (float)(p / wp) : (float)(p % wp);
    const float ang = pos * (i < 32 ? fr[2 * i] : fr[2 * (i - 32) + 1]);
    float s, c;
    sincosf(ang, &s, &c);
    T* e = t + (size_t)p * 2048 + hh * 128 + 2 * i;
    const float a = ld<T>(e), b = ld<T>(e + 1);
    e[0] = cv<T>(a * c - b * s);
    e[1] = cv<T>(a * s + b * c);
}

// P[row] = softmax(scale * S[row]), one block (256) per row of length n
template <typename T>
__global__ void k_softmax(const float* __restrict__ S, int n, float scale, T* __restrict__ P) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    const float* s = S + r * n;
    float mx = -__int_as_float(0x7f800000);
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, s[j] * scale);
    mx = block_max(mx, red);
    float l = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) l += expf(s[j] * scale - mx);
    l = block_sum(l, red);
    const float il = 1.0f / l;
    for (int j = threadIdx.x; j < n; j += blockDim.x) P[r * n + j] = cv<T>(expf(s[j] * scale - mx) * il);
}

template <typename T>
__global__ void k_add(T* __restrict__ h, const T* __restrict__ y, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        h[i] = cv<T>(ld<T>(h + i) + ld<T>(y + i));
}

template <typename T>
__global__ void k_swiglu(T* __restrict__ a, const T* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x) {
        const float x = ld<T>(a + i);
        const float sl = rt<T>(x / (1.0f + expf(-x)));
        a[i] = cv<T>(sl * ld<T>(b + i));
    }
}

template <typename T>
__global__ void k_gelu(T* __restrict__ a, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x) {
        const float x = ld<T>(a + i);
        a[i] = cv<T>(0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))));
    }
}

// F.unfold(kernel 2, stride 2) of [hp, wp, D] -> [gh*gw, 4D], column c*4 + ky*2 + kx
template <typename T>
__global__ void k_unfold(const T* __restrict__ x, int wp, int gw, int D, T* __restrict__ out) {
    const int l = blockIdx.x;
    const int i = l / gw, j = l % gw;
    for (int e = threadIdx.x; e < 4 * D; e += blockDim.x) {
        const int c = e >> 2, ky = (e >> 1) & 1, kx = e & 1;
        out[(size_t)l * 4 * D + e] = x[((size_t)(2 * i + ky) * wp + 2 * j + kx) * D + c];
    }
}

__global__ void k_bf16_to_f32(const bf16* __restrict__ a, float* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        b[i] = __bfloat162float(a[i]);
}

__global__ void k_f32_to_bf16(const float* __restrict__ a, bf16* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        b[i] = __float2bfloat16_rn(a[i]);
}

template <typename T>
__global__ void k_f16_to_t(const __half* __restrict__ a, T* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        b[i] = cv<T>(__half2float(a[i]));
}

// Q8_0 block (34 bytes per 32 weights): [fp16 scale d (2 B)][int8 qs[32] (32 B)].
// Byte loads avoid any 4-byte alignment assumption on stride-34 blocks.
template <typename T>
__global__ void k_q8_0_to_t(const uint8_t* __restrict__ raw, T* __restrict__ out, size_t nblocks) {
    const size_t total = nblocks * 32;
    for (size_t elem = blockIdx.x * (size_t)blockDim.x + threadIdx.x; elem < total; elem += (size_t)gridDim.x * blockDim.x) {
        const size_t b = elem >> 5;
        const int j = (int)(elem & 31);
        const uint8_t* p = raw + b * 34;
        const uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        const float d = __half2float(__ushort_as_half(bits));
        out[elem] = cv<T>(d * (float)(int8_t)p[2 + j]);
    }
}

inline unsigned grid_for(size_t cnt) { return (unsigned)std::min<size_t>((cnt + 255) / 256, 65535 * 4); }
inline size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename T> struct DT;
template <> struct DT<bf16> { static constexpr cudaDataType_t v = CUDA_R_16BF; };
template <> struct DT<float> { static constexpr cudaDataType_t v = CUDA_R_32F; };

}  // namespace

// ------------------------------------------------------------------------------------------------
// GPU encoder (supports both persistent resident mode and 0-idle-VRAM dynamic streaming mode)
// ------------------------------------------------------------------------------------------------
struct GpuVision {
    struct WMat {
        int code = 0;  // C_S8_K, C_Q8_0, C_BF16, C_F16, C_F32
        int N = 0, K = 0;
        bool fwht = false;
        size_t bytes = 0;
        const uint8_t* host_ptr = nullptr;  // in Pack mmap (DynamicGpu)
        uint8_t* dev_ptr = nullptr;         // in VRAM (resident Gpu)
    };
    struct Layer {
        size_t attn_norm_off = 0, ffn_norm_off = 0;  // float offset in norms blob (62 * 2048 floats)
        WMat wq, wk, wv, wo, w1, w2, w3;
    };

    int dev = 0;
    bool dynamic = false;
    bool fp32 = false, tf32 = false;
    cublasComputeType_t ctype() const { return (fp32 && tf32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F; }

    // Resident mode persistent CUDA resources (all null in dynamic mode)
    cudaStream_t st_own = nullptr;
    cublasHandle_t cb_own = nullptr;
    std::vector<void*> allocs;
    size_t weight_bytes = 0;
    float* d_norms_res = nullptr;
    float* d_fr_res = nullptr;
    void* wscr_res = nullptr;
    void* act_res = nullptr;
    size_t act_res_bytes = 0;

    // Pack kept open for DynamicGpu streaming (0 VRAM, working-set pages released between encodes)
    ncx::Pack dyn_pk;
    std::vector<float> h_norms;  // [62 * 2048] contiguous F32 norms (~508 KiB)
    float h_fr[64] = {};

    WMat patch, merger, w_in, w_out;
    size_t ln_pre_off = 0, pre_mm_off = 0;
    std::vector<Layer> layers;
    size_t wscr_elems = 0;
    size_t max_all_bytes = 0;
    size_t max_blk_bytes = 0;

    ~GpuVision() {
        if (!allocs.empty() || act_res || cb_own || st_own) {
            cudaSetDevice(dev);
            for (void* p : allocs) cudaFree(p);
            if (act_res) cudaFree(act_res);
            if (cb_own) cublasDestroy(cb_own);
            if (st_own) cudaStreamDestroy(st_own);
        }
        dyn_pk.close();
    }

    bool dalloc(void** p, size_t bytes, std::string& err) {
        VCK(cudaMalloc(p, bytes));
        allocs.push_back(*p);
        weight_bytes += bytes;
        return true;
    }

    bool parse_pack(const ncx::Pack& pk, bool is_dyn, std::string& err) {
        dynamic = is_dyn;
        for (int j = 0; j < 64; ++j) h_fr[j] = 1.0f / std::pow(10000.0f, (float)(2 * j) / 128.0f);

        h_norms.clear();
        h_norms.reserve(62 * 2048);
        auto add_norm = [&](const std::string& name, size_t& out_off) -> bool {
            const ncx::Tensor* t = pk.find(name);
            if (!t) { err = "vision pack: missing tensor " + name; return false; }
            if (t->code != ncx::C_F32 || t->numel() != 2048) {
                err = "vision pack: " + name + " expected F32[2048], got " + t->fmt;
                return false;
            }
            out_off = h_norms.size();
            const float* src = reinterpret_cast<const float*>(pk.ptr(*t));
            h_norms.insert(h_norms.end(), src, src + 2048);
            return true;
        };
        auto add_wmat = [&](const std::string& name, WMat& m, bool in_blk) -> bool {
            const ncx::Tensor* t = pk.find(name);
            if (!t) { err = "vision pack: missing tensor " + name; return false; }
            if (t->code != ncx::C_S8_K && t->code != ncx::C_Q8_0 && t->code != ncx::C_BF16 &&
                t->code != ncx::C_F16 && t->code != ncx::C_F32) {
                err = "vision pack: " + name + " has unsupported format " + t->fmt;
                return false;
            }
            m.code = t->code;
            m.N = (int)t->shape[0];
            m.K = (int)(t->numel() / m.N);
            m.fwht = t->fwht;
            m.bytes = (size_t)t->bytes;
            const size_t n = (size_t)m.N * m.K;
            if (m.code == ncx::C_S8_K && (n % 256 || m.K % 128 || m.bytes != n / 256 * 262)) {
                err = "vision pack: " + name + " has an unexpected S8_K size";
                return false;
            }
            if (m.code == ncx::C_Q8_0 && (n % 32 || m.bytes != n / 32 * 34)) {
                err = "vision pack: " + name + " has an unexpected Q8_0 size";
                return false;
            }
            wscr_elems = std::max(wscr_elems, n);
            max_all_bytes = std::max(max_all_bytes, m.bytes);
            if (in_blk) max_blk_bytes = std::max(max_blk_bytes, m.bytes);
            if (is_dyn) {
                m.host_ptr = pk.ptr(*t);
                m.dev_ptr = nullptr;
                return true;
            } else {
                if (!dalloc((void**)&m.dev_ptr, m.bytes, err)) return false;
                VCK(cudaMemcpy(m.dev_ptr, pk.ptr(*t), m.bytes, cudaMemcpyHostToDevice));
                return true;
            }
        };

        if (!is_dyn) {
            VCK(cudaSetDevice(dev));
            VCK(cudaStreamCreateWithFlags(&st_own, cudaStreamNonBlocking));
            VCB(cublasCreate(&cb_own));
            VCB(cublasSetStream(cb_own, st_own));
        }

        bool ok = add_wmat("vision_encoder.patch_conv.weight", patch, false) &&
                  add_norm("vision_encoder.ln_pre.weight", ln_pre_off);
        layers.resize(30);
        for (int l = 0; ok && l < 30; ++l) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            Layer& L = layers[(size_t)l];
            ok = add_norm(p + "attention_norm.weight", L.attn_norm_off) &&
                 add_norm(p + "ffn_norm.weight", L.ffn_norm_off) &&
                 add_wmat(p + "attention.wq.weight", L.wq, true) &&
                 add_wmat(p + "attention.wk.weight", L.wk, true) &&
                 add_wmat(p + "attention.wv.weight", L.wv, true) &&
                 add_wmat(p + "attention.wo.weight", L.wo, true) &&
                 add_wmat(p + "feed_forward.w1.weight", L.w1, true) &&
                 add_wmat(p + "feed_forward.w2.weight", L.w2, true) &&
                 add_wmat(p + "feed_forward.w3.weight", L.w3, true);
        }
        ok = ok && add_norm("pre_mm_projector_norm.weight", pre_mm_off) &&
             add_wmat("patch_merger.merging_layer.weight", merger, false) &&
             add_wmat("vision_language_adapter.w_in.weight", w_in, false) &&
             add_wmat("vision_language_adapter.w_out.weight", w_out, false);
        if (!ok) return false;
        if (patch.N != 2048 || patch.K != 588 || merger.K != 8192 || w_in.N != 3072 || w_out.N != 3072) {
            err = "vision pack: unexpected projector shapes";
            return false;
        }
        if (!is_dyn) {
            if (!dalloc((void**)&d_norms_res, h_norms.size() * 4, err)) return false;
            VCK(cudaMemcpy(d_norms_res, h_norms.data(), h_norms.size() * 4, cudaMemcpyHostToDevice));
            h_norms.clear();
            h_norms.shrink_to_fit();
            if (!dalloc(&wscr_res, wscr_elems * (fp32 ? 4 : 2), err)) return false;
            if (!dalloc((void**)&d_fr_res, sizeof(h_fr), err)) return false;
            VCK(cudaMemcpy(d_fr_res, h_fr, sizeof(h_fr), cudaMemcpyHostToDevice));
            VCK(cudaGetLastError());
        } else {
            pk.release_map_pages();
        }
        return true;
    }

    bool load_resident(const ncx::Pack& pk, std::string& err) { return parse_pack(pk, false, err); }

    bool load_dynamic(const std::string& path, std::string& err) {
        if (!dyn_pk.open(path, err)) return false;
        if (!dyn_pk.find("vision_encoder.patch_conv.weight")) {
            err = "not a Vision pack (no vision_encoder.patch_conv.weight): " + path;
            dyn_pk.close();
            return false;
        }
        if (!parse_pack(dyn_pk, true, err)) {
            dyn_pk.close();
            return false;
        }
        return true;
    }

    struct ArenaLayout {
        int hc = 1;
        int qblk = 64;
        size_t o_norms = 0, o_fr = 0, o_wscr = 0, o_wraw0 = 0, o_wraw1 = 0;
        size_t o_hid = 0, o_xn = 0, o_pool = 0;
        // inside pool (offsets relative to base):
        size_t o_img = 0, o_pt = 0;
        size_t o_q = 0, o_k = 0, o_v = 0, o_ao = 0, o_s = 0, o_p = 0;
        size_t o_a = 0, o_b = 0;
        size_t o_unf = 0, o_mg = 0, o_ai = 0, o_yo = 0, o_ob = 0;
        size_t total_bytes = 0;
    };

    ArenaLayout plan_arena(int h, int w, bool is_dyn, size_t cap_bytes) const {
        ArenaLayout L;
        const int hp = h / 14, wp = w / 14, n = hp * wp, D = 2048, FF = 6144;
        const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
        const size_t E = fp32 ? 4 : 2;
        size_t off = 0;
        auto take = [&](size_t b) {
            size_t o = off;
            off += align256(b);
            return o;
        };
        if (is_dyn) {
            L.o_norms = take(h_norms.size() * 4);
            L.o_fr = take(sizeof(h_fr));
            L.o_wscr = take(wscr_elems * E);
            L.o_wraw0 = take(max_all_bytes);
            L.o_wraw1 = take(max_blk_bytes);
        }
        const size_t nd = align256((size_t)n * D * E);
        const size_t nf = align256((size_t)n * FF * E);
        L.o_hid = take(nd);
        L.o_xn = take(nd);
        L.o_pool = off;

        // Patch stage (inside pool)
        const size_t sz_img = align256((size_t)3 * h * w * 4);
        const size_t sz_pt = align256((size_t)n * 588 * E);
        L.o_img = L.o_pool;
        L.o_pt = L.o_img + sz_img;
        const size_t patch_pool = sz_img + sz_pt;

        // FFN stage (inside pool): a + b = 2 * nf = 6 * nd
        L.o_a = L.o_pool;
        L.o_b = L.o_a + nf;
        const size_t ffn_pool = 2 * nf;

        // Attention stage (inside pool): q, k, v, ao (4 * nd) + Q-tiled S, P
        L.o_q = L.o_pool;
        L.o_k = L.o_q + nd;
        L.o_v = L.o_k + nd;
        L.o_ao = L.o_v + nd;
        const size_t attn_base = 4 * nd;
        // Default S+P budget fits inside the remaining 2*nd of FFN whenever possible (min 64 MiB, max 256 MiB)
        size_t sp_budget = std::min<size_t>(std::max<size_t>(2 * nd, 64ull << 20), 256ull << 20);
        if (cap_bytes > 0 && cap_bytes > L.o_pool + attn_base + (8ull << 20)) {
            const size_t avail_sp = cap_bytes - L.o_pool - attn_base;
            sp_budget = std::min(sp_budget, avail_sp);
        }
        // Choose (hc, qblk) so hc * qblk * n * (4 + E) <= sp_budget
        const size_t row_bytes = (size_t)n * (4 + E);
        if ((size_t)n * row_bytes <= sp_budget) {
            L.qblk = n;
            int hc = (int)std::max<size_t>(1, std::min<size_t>(16, sp_budget / std::max<size_t>(1, (size_t)n * row_bytes)));
            while (hc > 1 && (16 % hc)) --hc;
            L.hc = hc;
        } else {
            static const int hcs[5] = {8, 4, 2, 1, 1};
            L.hc = 1;
            L.qblk = 64;
            for (int i = 0; i < 4; ++i) {
                const int hc = hcs[i];
                const size_t max_q = sp_budget / std::max<size_t>(1, (size_t)hc * row_bytes);
                int qb = (int)std::min<size_t>((size_t)n, (max_q / 64) * 64);
                if (qb >= 256 || hc == 1) {
                    L.hc = hc;
                    L.qblk = std::max(64, std::min(n, qb > 0 ? qb : 64));
                    break;
                }
            }
        }
        const size_t sz_s = align256((size_t)L.hc * L.qblk * n * 4);
        const size_t sz_p = align256((size_t)L.hc * L.qblk * n * E);
        L.o_s = L.o_ao + nd;
        L.o_p = L.o_s + sz_s;
        const size_t attn_pool = attn_base + sz_s + sz_p;

        // Merger + Adapter stage (inside pool)
        const size_t sz_unf = align256((size_t)nt * 4 * D * E);
        const size_t sz_mg = align256((size_t)nt * D * E);
        const size_t sz_ai = align256((size_t)nt * 3072 * E);
        const size_t sz_yo = align256((size_t)nt * 3072 * E);
        const size_t sz_ob = align256((size_t)nt * 3072 * 2);
        L.o_unf = L.o_pool;
        L.o_mg = L.o_unf + sz_unf;
        L.o_ai = L.o_mg + sz_mg;
        L.o_yo = L.o_ai + sz_ai;
        L.o_ob = L.o_yo + sz_yo;
        const size_t merge_pool = sz_unf + sz_mg + sz_ai + sz_yo + sz_ob;

        const size_t pool_sz = std::max({patch_pool, attn_pool, ffn_pool, merge_pool});
        L.total_bytes = align256(L.o_pool + pool_sz);
        return L;
    }

    size_t dynamic_workspace_bytes(int h, int w) const {
        return plan_arena(h, w, true, 0).total_bytes;
    }

    // Y[M, N] = X[M, K] W^T, fp32 accumulate
    template <typename T>
    bool gemm(cublasHandle_t cb, const T* W, int N, int K, const T* X, int M, size_t ldx, T* Y, std::string& err) {
        const float one = 1.f, zero = 0.f;
        VCB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, DT<T>::v, K, X, DT<T>::v, (int)ldx, &zero, Y, DT<T>::v, N,
                         ctype(), CUBLAS_GEMM_DEFAULT));
        return true;
    }

    template <typename T>
    bool linear_dev(cublasHandle_t cb, cudaStream_t st, const WMat& m, const uint8_t* d_raw, void* wscr,
                    const T* X, int M, size_t ldx, T* Y, std::string& err) {
        const size_t cnt = (size_t)m.N * m.K;
        const T* W = nullptr;
        if (m.code == ncx::C_S8_K) {
            if (sizeof(T) == 2) ncx::launch_decode_bf16(ncx::C_S8_K, d_raw, m.N, m.K, m.fwht, nullptr, (bf16*)wscr, st);
            else ncx::launch_decode_f32(ncx::C_S8_K, d_raw, m.N, m.K, m.fwht, nullptr, (float*)wscr, st);
            W = (const T*)wscr;
        } else if (m.code == ncx::C_Q8_0) {
            k_q8_0_to_t<T><<<grid_for(cnt), 256, 0, st>>>(d_raw, (T*)wscr, cnt / 32);
            W = (const T*)wscr;
        } else if (m.code == ncx::C_F16) {
            k_f16_to_t<T><<<grid_for(cnt), 256, 0, st>>>(reinterpret_cast<const __half*>(d_raw), (T*)wscr, cnt);
            W = (const T*)wscr;
        } else if (m.code == ncx::C_BF16) {
            if (sizeof(T) == 2) {
                W = reinterpret_cast<const T*>(d_raw);
            } else {
                k_bf16_to_f32<<<grid_for(cnt), 256, 0, st>>>(reinterpret_cast<const bf16*>(d_raw), (float*)wscr, cnt);
                W = (const T*)wscr;
            }
        } else if (m.code == ncx::C_F32) {
            if (sizeof(T) == 4) {
                W = reinterpret_cast<const T*>(d_raw);
            } else {
                k_f32_to_bf16<<<grid_for(cnt), 256, 0, st>>>(reinterpret_cast<const float*>(d_raw), (bf16*)wscr, cnt);
                W = (const T*)wscr;
            }
        } else {
            err = "vision GPU: unsupported matrix codec";
            return false;
        }
        return gemm<T>(cb, W, m.N, m.K, X, M, ldx, Y, err);
    }

    bool encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4],
                cublasHandle_t ext_cb, cudaStream_t ext_st, void* ext_ws, size_t ext_ws_bytes, std::string& err) {
        return fp32 ? encode_t<float>(chw, h, w, out, ms, ext_cb, ext_st, ext_ws, ext_ws_bytes, err)
                    : encode_t<bf16>(chw, h, w, out, ms, ext_cb, ext_st, ext_ws, ext_ws_bytes, err);
    }

    template <typename T>
    bool encode_t(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4],
                  cublasHandle_t ext_cb, cudaStream_t ext_st, void* ext_ws, size_t ext_ws_bytes, std::string& err) {
        VCK(cudaSetDevice(dev));
        const int hp = h / 14, wp = w / 14, n = hp * wp, D = 2048, FF = 6144;
        const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
        const float eps = 1e-5f;

        // RAII cleanup for all temporary DynamicGpu resources so nothing leaks on early return.
        struct DynGuard {
            bool active = false;
            ncx::Pack* pk = nullptr;
            void* tmp_ws = nullptr;
            cublasHandle_t tmp_cb = nullptr;
            cudaStream_t tmp_st = nullptr;
            cudaStream_t st_copy = nullptr;
            cudaEvent_t ev_copy[2] = {nullptr, nullptr};
            cudaEvent_t ev_comp[2] = {nullptr, nullptr};
            uint8_t* h_stage[2] = {nullptr, nullptr};
            bool h_pinned = false;
            std::vector<uint8_t> h_fallback[2];
            ~DynGuard() {
                if (!active) return;
                if (st_copy) cudaStreamSynchronize(st_copy);
                if (tmp_st) cudaStreamSynchronize(tmp_st);
                for (int i = 0; i < 2; ++i) {
                    if (ev_copy[i]) cudaEventDestroy(ev_copy[i]);
                    if (ev_comp[i]) cudaEventDestroy(ev_comp[i]);
                    if (h_pinned && h_stage[i]) cudaFreeHost(h_stage[i]);
                }
                if (st_copy) cudaStreamDestroy(st_copy);
                if (tmp_cb) cublasDestroy(tmp_cb);
                if (tmp_st) cudaStreamDestroy(tmp_st);
                if (tmp_ws) cudaFree(tmp_ws);
                if (pk) pk->release_map_pages();
            }
        } dg;

        cublasHandle_t cb = cb_own;
        cudaStream_t st = st_own;
        uint8_t* base = nullptr;
        ArenaLayout AL;

        if (dynamic) {
            dg.active = true;
            dg.pk = &dyn_pk;
            AL = plan_arena(h, w, true, ext_ws ? ext_ws_bytes : 0);
            if (ext_ws && ext_ws_bytes >= AL.total_bytes) {
                base = reinterpret_cast<uint8_t*>(ext_ws);
            } else {
                VCK(cudaMalloc(&dg.tmp_ws, AL.total_bytes));
                base = reinterpret_cast<uint8_t*>(dg.tmp_ws);
            }
            if (ext_cb && ext_st) {
                cb = ext_cb;
                st = ext_st;
                VCB(cublasSetStream(cb, st));
            } else {
                VCK(cudaStreamCreateWithFlags(&dg.tmp_st, cudaStreamNonBlocking));
                VCB(cublasCreate(&dg.tmp_cb));
                VCB(cublasSetStream(dg.tmp_cb, dg.tmp_st));
                cb = dg.tmp_cb;
                st = dg.tmp_st;
            }
            VCK(cudaStreamCreateWithFlags(&dg.st_copy, cudaStreamNonBlocking));
            for (int i = 0; i < 2; ++i) {
                VCK(cudaEventCreateWithFlags(&dg.ev_copy[i], cudaEventDisableTiming));
                VCK(cudaEventCreateWithFlags(&dg.ev_comp[i], cudaEventDisableTiming));
            }
            // Temporary pinned double-buffer for async PCIe overlap of the 210 layer matrices.
            bool pin_ok = true;
            for (int i = 0; i < 2; ++i) {
                if (cudaMallocHost((void**)&dg.h_stage[i], max_blk_bytes) != cudaSuccess) {
                    (void)cudaGetLastError();
                    pin_ok = false;
                    break;
                }
            }
            if (pin_ok) {
                dg.h_pinned = true;
            } else {
                for (int i = 0; i < 2; ++i) {
                    if (dg.h_stage[i]) { cudaFreeHost(dg.h_stage[i]); dg.h_stage[i] = nullptr; }
                    dg.h_fallback[i].resize(max_blk_bytes);
                    dg.h_stage[i] = dg.h_fallback[i].data();
                }
            }
        } else {
            AL = plan_arena(h, w, false, 0);
            if (AL.total_bytes > act_res_bytes) {
                if (act_res) cudaFree(act_res);
                act_res = nullptr;
                act_res_bytes = 0;
                VCK(cudaMalloc(&act_res, AL.total_bytes));
                act_res_bytes = AL.total_bytes;
            }
            base = reinterpret_cast<uint8_t*>(act_res);
        }

        float* d_norms = dynamic ? (float*)(base + AL.o_norms) : d_norms_res;
        float* d_fr = dynamic ? (float*)(base + AL.o_fr) : d_fr_res;
        void* wscr = dynamic ? (void*)(base + AL.o_wscr) : wscr_res;
        uint8_t* w_raw[2] = {dynamic ? (base + AL.o_wraw0) : nullptr, dynamic ? (base + AL.o_wraw1) : nullptr};

        float* d_img = (float*)(base + AL.o_img);
        T *pt = (T*)(base + AL.o_pt), *hid = (T*)(base + AL.o_hid), *xn = (T*)(base + AL.o_xn),
          *q = (T*)(base + AL.o_q), *k = (T*)(base + AL.o_k), *v = (T*)(base + AL.o_v), *ao = (T*)(base + AL.o_ao),
          *a = (T*)(base + AL.o_a), *b = (T*)(base + AL.o_b), *P = (T*)(base + AL.o_p),
          *unf = (T*)(base + AL.o_unf), *mg = (T*)(base + AL.o_mg), *ai = (T*)(base + AL.o_ai),
          *yo = (T*)(base + AL.o_yo);
        float* S = (float*)(base + AL.o_s);
        bf16* ob = (bf16*)(base + AL.o_ob);

        // Helpers for direct (non-layer) and async double-buffered (layer) linear ops
        auto run_direct = [&](const WMat& m, const T* X, int M, size_t ldx, T* Y) -> bool {
            const uint8_t* d_raw = m.dev_ptr;
            if (dynamic) {
                VCK(cudaMemcpyAsync(w_raw[0], m.host_ptr, m.bytes, cudaMemcpyHostToDevice, st));
                d_raw = w_raw[0];
            }
            return linear_dev<T>(cb, st, m, d_raw, wscr, X, M, ldx, Y, err);
        };

        bool slot_used[2] = {false, false};
        auto prefetch = [&](const WMat& m, int slot) -> bool {
            if (!dynamic) return true;
            if (slot_used[slot]) VCK(cudaEventSynchronize(dg.ev_comp[slot]));
            std::memcpy(dg.h_stage[slot], m.host_ptr, m.bytes);
            VCK(cudaMemcpyAsync(w_raw[slot], dg.h_stage[slot], m.bytes, cudaMemcpyHostToDevice, dg.st_copy));
            VCK(cudaEventRecord(dg.ev_copy[slot], dg.st_copy));
            slot_used[slot] = true;
            return true;
        };
        auto consume = [&](const WMat& m, int slot, const T* X, int M, size_t ldx, T* Y) -> bool {
            const uint8_t* d_raw = m.dev_ptr;
            if (dynamic) {
                VCK(cudaStreamWaitEvent(st, dg.ev_copy[slot], 0));
                d_raw = w_raw[slot];
            }
            if (!linear_dev<T>(cb, st, m, d_raw, wscr, X, M, ldx, Y, err)) return false;
            if (dynamic) VCK(cudaEventRecord(dg.ev_comp[slot], st));
            return true;
        };

        const double t0 = now_ms();
        if (dynamic) {
            VCK(cudaMemcpyAsync(d_norms, h_norms.data(), h_norms.size() * 4, cudaMemcpyHostToDevice, st));
            VCK(cudaMemcpyAsync(d_fr, h_fr, sizeof(h_fr), cudaMemcpyHostToDevice, st));
        }
        VCK(cudaMemcpyAsync(d_img, chw, (size_t)3 * h * w * 4, cudaMemcpyHostToDevice, st));
        k_im2col<T><<<n, 128, 0, st>>>(d_img, h, w, wp, pt);
        if (!run_direct(patch, pt, n, 588, xn)) return false;
        k_rmsnorm<T><<<n, 256, 0, st>>>(xn, d_norms + ln_pre_off, D, eps, hid);
        // Ensure patch copy using w_raw[0] is complete before st_copy starts writing into w_raw[0].
        if (dynamic) {
            VCK(cudaEventRecord(dg.ev_comp[0], st));
            slot_used[0] = true;
        }
        VCK(cudaGetLastError());
        VCK(cudaStreamSynchronize(st));
        const double t1 = now_ms();

        const float scale = 1.0f / std::sqrt(128.0f), one = 1.f, zero = 0.f;
        const unsigned g_nd = grid_for((size_t)n * D), g_nf = grid_for((size_t)n * FF);
        const cudaDataType_t dt = DT<T>::v;
        int cur = 0;
        if (!layers.empty() && !prefetch(layers[0].wq, cur)) return false;

        for (size_t li = 0; li < layers.size(); ++li) {
            const Layer& L = layers[li];
            k_rmsnorm<T><<<n, 256, 0, st>>>(hid, d_norms + L.attn_norm_off, D, eps, xn);

            if (!prefetch(L.wk, cur ^ 1) || !consume(L.wq, cur, xn, n, D, q)) return false;
            cur ^= 1;
            if (!prefetch(L.wv, cur ^ 1) || !consume(L.wk, cur, xn, n, D, k)) return false;
            cur ^= 1;
            if (!prefetch(L.wo, cur ^ 1) || !consume(L.wv, cur, xn, n, D, v)) return false;
            cur ^= 1;

            k_rope<T><<<(n * 1024 + 255) / 256, 256, 0, st>>>(q, n, wp, d_fr);
            k_rope<T><<<(n * 1024 + 255) / 256, 256, 0, st>>>(k, n, wp, d_fr);
            for (int h0 = 0; h0 < 16; h0 += AL.hc) {
                for (int q0 = 0; q0 < n; q0 += AL.qblk) {
                    const int qm = std::min(AL.qblk, n - q0);
                    const long long sp_stride = (long long)n * qm;
                    VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, qm, 128, &one,
                                                   k + h0 * 128, dt, 2048, 128,
                                                   q + (size_t)q0 * 2048 + h0 * 128, dt, 2048, 128,
                                                   &zero, S, CUDA_R_32F, n, sp_stride, AL.hc, ctype(),
                                                   CUBLAS_GEMM_DEFAULT));
                    k_softmax<T><<<(unsigned)(qm * AL.hc), 256, 0, st>>>(S, n, scale, P);
                    VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, 128, qm, n, &one,
                                                   v + h0 * 128, dt, 2048, 128,
                                                   P, dt, n, sp_stride,
                                                   &zero, ao + (size_t)q0 * 2048 + h0 * 128, dt, 2048, 128, AL.hc, ctype(),
                                                   CUBLAS_GEMM_DEFAULT));
                }
            }

            if (!prefetch(L.w1, cur ^ 1) || !consume(L.wo, cur, ao, n, D, xn)) return false;
            cur ^= 1;
            k_add<T><<<g_nd, 256, 0, st>>>(hid, xn, (size_t)n * D);

            k_rmsnorm<T><<<n, 256, 0, st>>>(hid, d_norms + L.ffn_norm_off, D, eps, xn);
            if (!prefetch(L.w3, cur ^ 1) || !consume(L.w1, cur, xn, n, D, a)) return false;
            cur ^= 1;
            if (!prefetch(L.w2, cur ^ 1) || !consume(L.w3, cur, xn, n, D, b)) return false;
            cur ^= 1;
            k_swiglu<T><<<g_nf, 256, 0, st>>>(a, b, (size_t)n * FF);
            if (li + 1 < layers.size()) {
                if (!prefetch(layers[li + 1].wq, cur ^ 1)) return false;
            }
            if (!consume(L.w2, cur, a, n, FF, xn)) return false;
            cur ^= 1;
            k_add<T><<<g_nd, 256, 0, st>>>(hid, xn, (size_t)n * D);
        }
        VCK(cudaGetLastError());
        VCK(cudaStreamSynchronize(st));
        const double t2 = now_ms();

        k_rmsnorm<T><<<n, 256, 0, st>>>(hid, d_norms + pre_mm_off, D, eps, xn);
        k_unfold<T><<<nt, 256, 0, st>>>(xn, wp, gw, D, unf);
        if (!run_direct(merger, unf, nt, 8192, mg)) return false;
        if (!run_direct(w_in, mg, nt, 2048, ai)) return false;
        k_gelu<T><<<grid_for((size_t)nt * 3072), 256, 0, st>>>(ai, (size_t)nt * 3072);
        if (!run_direct(w_out, ai, nt, 3072, yo)) return false;
        const bf16* res = (const bf16*)yo;
        if (sizeof(T) == 4) {
            k_f32_to_bf16<<<grid_for((size_t)nt * 3072), 256, 0, st>>>((const float*)yo, ob, (size_t)nt * 3072);
            res = ob;
        }
        out.resize((size_t)nt * 3072);
        VCK(cudaMemcpyAsync(out.data(), res, out.size() * 2, cudaMemcpyDeviceToHost, st));
        VCK(cudaStreamSynchronize(st));
        VCK(cudaGetLastError());
        const double t3 = now_ms();
        ms[0] = t1 - t0, ms[1] = t2 - t1, ms[2] = t3 - t2, ms[3] = t3 - t0;
        return true;
    }
};

// ------------------------------------------------------------------------------------------------
// front end
// ------------------------------------------------------------------------------------------------
struct NcxVisionImpl {
    NcxVisionExecMode mode = NcxVisionExecMode::Cpu;
    std::unique_ptr<GpuVision> g;
    std::unique_ptr<ncxv::CpuVision> c;
};

NcxVision::NcxVision() {}
NcxVision::~NcxVision() {}

bool NcxVision::load(const std::string& vision_pack, bool use_gpu, std::string& err) {
    return load_mode(vision_pack, use_gpu ? NcxVisionExecMode::Gpu : NcxVisionExecMode::Cpu, err);
}

bool NcxVision::load_mode(const std::string& vision_pack, NcxVisionExecMode mode, std::string& err) {
    err.clear();
    impl.reset(new NcxVisionImpl());
    impl->mode = mode;
    if (mode == NcxVisionExecMode::DynamicGpu) {
        impl->g.reset(new GpuVision());
        impl->g->dev = cuda_device;
        impl->g->fp32 = fp32_activations;
        impl->g->tf32 = allow_tf32;
        if (!impl->g->load_dynamic(vision_pack, err)) {
            impl.reset();
            return false;
        }
        return true;
    }
    ncx::Pack pk;
    if (!pk.open(vision_pack, err)) {
        impl.reset();
        return false;
    }
    if (!pk.find("vision_encoder.patch_conv.weight")) {
        err = "not a Vision pack (no vision_encoder.patch_conv.weight): " + vision_pack;
        impl.reset();
        return false;
    }
    if (mode == NcxVisionExecMode::Gpu) {
        impl->g.reset(new GpuVision());
        impl->g->dev = cuda_device;
        impl->g->fp32 = fp32_activations;
        impl->g->tf32 = allow_tf32;
        if (!impl->g->load_resident(pk, err)) {
            impl.reset();
            return false;
        }
    } else {
        impl->c.reset(new ncxv::CpuVision());
        impl->c->threads = threads;
        impl->c->round_bf16 = !fp32_activations;
        if (!impl->c->load(pk, err)) {
            impl.reset();
            return false;
        }
    }
    return true;
}

bool NcxVision::encode(const float* chw, int h, int w, std::vector<uint16_t>& out, int& grid_h, int& grid_w, std::string& err) {
    return encode_with_workspace(chw, h, w, out, grid_h, grid_w, nullptr, nullptr, nullptr, 0, err);
}

bool NcxVision::encode_with_workspace(const float* chw, int h, int w, std::vector<uint16_t>& out, int& grid_h, int& grid_w,
                                      void* ext_cublas_handle, void* ext_cuda_stream, void* gpu_workspace,
                                      size_t gpu_workspace_bytes, std::string& err) {
    err.clear();
    if (!impl) {
        err = "vision encoder not loaded";
        return false;
    }
    if (h <= 0 || w <= 0 || h % 28 || w % 28) {
        err = "image size must be a positive multiple of 28 (got " + std::to_string(h) + "x" + std::to_string(w) + ")";
        return false;
    }
    grid_h = h / 28, grid_w = w / 28;
    if (impl->mode == NcxVisionExecMode::Cpu) {
        return impl->c->encode(chw, h, w, out, last_ms, err);
    }
    return impl->g->encode(chw, h, w, out, last_ms,
                           reinterpret_cast<cublasHandle_t>(ext_cublas_handle),
                           reinterpret_cast<cudaStream_t>(ext_cuda_stream),
                           gpu_workspace, gpu_workspace_bytes, err);
}

size_t NcxVision::dynamic_workspace_bytes(int h, int w) const {
    if (!impl || impl->mode != NcxVisionExecMode::DynamicGpu || !impl->g) return 0;
    if (h <= 0 || w <= 0 || h % 28 || w % 28) return 0;
    return impl->g->dynamic_workspace_bytes(h, w);
}

size_t NcxVision::vram_bytes() const {
    if (!impl || impl->mode != NcxVisionExecMode::Gpu || !impl->g) return 0;
    return impl->g->weight_bytes + impl->g->act_res_bytes;
}

size_t NcxVision::ram_bytes() const {
    if (!impl) return 0;
    if (impl->mode == NcxVisionExecMode::Cpu) return impl->c->ram_bytes();
    if (impl->mode == NcxVisionExecMode::DynamicGpu && impl->g) return impl->g->h_norms.size() * 4;
    return 0;
}

bool NcxVision::on_gpu() const {
    return impl && (impl->mode == NcxVisionExecMode::Gpu || impl->mode == NcxVisionExecMode::DynamicGpu);
}

bool NcxVision::is_dynamic() const {
    return impl && impl->mode == NcxVisionExecMode::DynamicGpu;
}

const char* NcxVision::mode_name() const {
    if (!impl) return "none";
    if (impl->mode == NcxVisionExecMode::Gpu) return "gpu";
    if (impl->mode == NcxVisionExecMode::DynamicGpu) return "dynamic";
    return "cpu";
}

NcxVisionExecMode ncx_vision_pick_mode(const std::string& mode, int dev, std::string* why) {
    if (mode == "cpu") {
        if (why) *why = "forced cpu";
        return NcxVisionExecMode::Cpu;
    }
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= dev) {
        cudaGetLastError();
        if (why) *why = "no CUDA device -> cpu";
        return NcxVisionExecMode::Cpu;
    }
    if (mode == "gpu") {
        if (why) *why = "forced gpu";
        return NcxVisionExecMode::Gpu;
    }
    if (mode == "dynamic") {
        if (why) *why = "forced dynamic gpu";
        return NcxVisionExecMode::DynamicGpu;
    }
    cudaDeviceProp pr;
    if (cudaGetDeviceProperties(&pr, dev) != cudaSuccess) {
        if (why) *why = "cannot query device -> cpu";
        return NcxVisionExecMode::Cpu;
    }
    const double gib = (double)pr.totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
    const bool resident = pr.integrated || gib >= 22.0;
    if (why) {
        char b[180];
        std::snprintf(b, sizeof b, "%s %.1f GiB%s -> %s", pr.name, gib,
                      pr.integrated ? " (integrated/UMA)" : "", resident ? "gpu (resident)" : "dynamic gpu (0 idle VRAM)");
        *why = b;
    }
    return resident ? NcxVisionExecMode::Gpu : NcxVisionExecMode::DynamicGpu;
}

bool ncx_vision_pick_gpu(const std::string& mode, int dev, std::string* why) {
    return ncx_vision_pick_mode(mode, dev, why) == NcxVisionExecMode::Gpu;
}

void ncx_vision_image_tokens(int grid_h, int grid_w, std::vector<int>& ids, std::vector<int>& emb_row) {
    ids.clear();
    emb_row.clear();
    for (int r = 0; r < grid_h; ++r) {
        for (int c = 0; c < grid_w; ++c) {
            ids.push_back(10);
            emb_row.push_back(r * grid_w + c);
        }
        ids.push_back(r + 1 == grid_h ? 13 : 12);
        emb_row.push_back(-1);
    }
}
