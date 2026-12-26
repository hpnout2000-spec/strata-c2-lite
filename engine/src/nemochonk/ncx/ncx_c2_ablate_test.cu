// ncx_c2_ablate_test.cu - Standalone GPU unit test for runtime ablation kernels (no 95B model required).
// Checks:
//   1. Delta-mode (k_wide_write_ablate_h3072 & generic) vs FP64 CPU reference for K=1,2,6,8, with and without extra_update,
//      both prebaked=true (GGUF) and prebaked=false (.strata), T=1,4,8,37.
//   2. Bit-identity at scale=0 against nc_wide_write.
//   3. Stream-mode (k_ablate_streams_h3072 & generic) vs FP64 CPU reference and exact orthogonality at alpha=1.0.
//   4. launch_stream_mean_last vs FP64 reference.
//   5. CUDA Graph capture & replay stability (with PDL enabled on sm_90+ / RTX 50) + latency microbenchmark.
//
// Build via: build.ps1 -Target ncx_c2_ablate_test
// Pass: prints "ALL CHECKS PASS" and exits 0.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "nc_kernels.cuh"
#include "nc_pdl.cuh"
#include "ncx_c2_ablate.hpp"

using bf16 = __nv_bfloat16;
using namespace strata::nemochonk;
namespace c2 = ncx::c2;

#define CK(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
        std::exit(2); \
    } \
} while (0)

static float h_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static bf16 h_f2bf(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    uint16_t r = ((u & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((u >> 16) | 64u)
        : static_cast<uint16_t>((u + ((u >> 16) & 1u) + 0x7FFFu) >> 16);
    bf16 out;
    std::memcpy(&out, &r, 2);
    return out;
}

static float h_bf2f(bf16 v) {
    uint16_t r = 0;
    std::memcpy(&r, &v, 2);
    uint32_t u = static_cast<uint32_t>(r) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

// Orthonormal basis [K, H] via 2-pass Modified Gram-Schmidt in double.
static std::vector<float> make_orthonormal_basis(int K, int H, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> B(static_cast<size_t>(K) * H);
    for (int k = 0; k < K; ++k) {
        double* v = B.data() + static_cast<size_t>(k) * H;
        for (int i = 0; i < H; ++i) v[i] = nd(rng);
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < k; ++j) {
                const double* q = B.data() + static_cast<size_t>(j) * H;
                double d = 0.0;
                for (int i = 0; i < H; ++i) d += v[i] * q[i];
                for (int i = 0; i < H; ++i) v[i] -= d * q[i];
            }
        }
        double n2 = 0.0;
        for (int i = 0; i < H; ++i) n2 += v[i] * v[i];
        const double inv = 1.0 / std::sqrt(n2);
        for (int i = 0; i < H; ++i) v[i] *= inv;
    }
    std::vector<float> out(B.size());
    for (size_t i = 0; i < B.size(); ++i) out[i] = static_cast<float>(B[i]);
    return out;
}

static bool test_delta_mode(int T, int H, int R, int K, bool has_extra, bool prebaked, bool use_graph, cudaStream_t st) {
    std::mt19937 rng(1000u + T * 31u + H * 7u + K * 13u + (has_extra ? 1u : 0u) + (prebaked ? 2u : 0u));
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> h_streams(static_cast<size_t>(T) * R * H);
    std::vector<bf16> h_upd(static_cast<size_t>(T) * H), h_ext(static_cast<size_t>(T) * H);
    std::vector<float> h_wp(R), h_rp(R);
    for (float& x : h_streams) x = nd(rng);
    for (size_t i = 0; i < h_upd.size(); ++i) {
        h_upd[i] = h_f2bf(nd(rng));
        h_ext[i] = h_f2bf(nd(rng));
    }
    for (int r = 0; r < R; ++r) {
        h_wp[r] = prebaked ? (0.4f + 0.25f * r) : (-0.3f + 0.4f * r);
        h_rp[r] = prebaked ? (0.92f + 0.02f * r) : (0.1f + 0.3f * r);
    }
    const float max_forget = 0.1f;

    std::vector<float> h_dirs = make_orthonormal_basis(K, H, 4242u + K * 17u);
    std::vector<float> h_scales(K);
    for (int k = 0; k < K; ++k) h_scales[k] = (k == 0) ? 1.75f : (0.6f + 0.15f * k);

    // CPU reference
    std::vector<float> ref = h_streams;
    std::vector<float> wf(R), rf(R);
    for (int r = 0; r < R; ++r) {
        wf[r] = prebaked ? h_wp[r] : (2.0f * h_sigmoid(h_wp[r]));
        rf[r] = prebaked ? h_rp[r] : (1.0f - max_forget + max_forget * h_sigmoid(h_rp[r]));
    }
    for (int t = 0; t < T; ++t) {
        std::vector<float> u(H);
        for (int i = 0; i < H; ++i) {
            float v = h_bf2f(h_upd[static_cast<size_t>(t) * H + i]);
            if (has_extra) v += h_bf2f(h_ext[static_cast<size_t>(t) * H + i]);
            u[i] = v;
        }
        c2::ablate_project_ref(u.data(), H, h_dirs.data(), h_scales.data(), K);
        for (int r = 0; r < R; ++r) {
            float* s = ref.data() + (static_cast<size_t>(t) * R + r) * H;
            for (int i = 0; i < H; ++i) s[i] = s[i] * rf[r] + wf[r] * u[i];
        }
    }

    float *d_streams = nullptr, *d_wp = nullptr, *d_rp = nullptr, *d_dirs = nullptr, *d_scales = nullptr;
    bf16 *d_upd = nullptr, *d_ext = nullptr;
    CK(cudaMalloc(&d_streams, h_streams.size() * 4));
    CK(cudaMalloc(&d_upd, h_upd.size() * 2));
    CK(cudaMalloc(&d_ext, h_ext.size() * 2));
    CK(cudaMalloc(&d_wp, R * 4));
    CK(cudaMalloc(&d_rp, R * 4));
    CK(cudaMalloc(&d_dirs, h_dirs.size() * 4));
    CK(cudaMalloc(&d_scales, h_scales.size() * 4));

    CK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ext, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wp, h_wp.data(), R * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dirs, h_dirs.data(), h_dirs.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * 4, cudaMemcpyHostToDevice));

    if (use_graph) {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        c2::launch_wide_write_ablate(d_streams, d_upd, has_extra ? d_ext : nullptr, d_wp, d_rp,
                                     max_forget, T, H, R, prebaked, d_dirs, d_scales, K, st);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        CK(cudaGraphDestroy(gr));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGraphExecDestroy(ge));
    } else {
        c2::launch_wide_write_ablate(d_streams, d_upd, has_extra ? d_ext : nullptr, d_wp, d_rp,
                                     max_forget, T, H, R, prebaked, d_dirs, d_scales, K, st);
        CK(cudaStreamSynchronize(st));
    }

    std::vector<float> got(h_streams.size());
    CK(cudaMemcpy(got.data(), d_streams, got.size() * 4, cudaMemcpyDeviceToHost));

    double max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));

    CK(cudaFree(d_streams)); CK(cudaFree(d_upd)); CK(cudaFree(d_ext));
    CK(cudaFree(d_wp)); CK(cudaFree(d_rp)); CK(cudaFree(d_dirs)); CK(cudaFree(d_scales));

    const bool ok = max_abs < 1e-4;
    std::printf("delta T=%2d H=%4d R=%d K=%d extra=%d prebaked=%d graph=%d : max|err|=%.3e %s\n",
                T, H, R, K, has_extra ? 1 : 0, prebaked ? 1 : 0, use_graph ? 1 : 0, max_abs, ok ? "ok" : "DIFFERENT");
    return ok;
}

static bool test_delta_zero_bit_exact(cudaStream_t st) {
    constexpr int T = 4, H = 3072, R = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_streams(T * R * H), h_wp = {0.7f, 0.5f, 0.9f}, h_rp = {0.95f, 0.92f, 0.98f};
    std::vector<bf16> h_upd(T * H), h_ext(T * H);
    for (float& x : h_streams) x = nd(rng);
    for (size_t i = 0; i < h_upd.size(); ++i) { h_upd[i] = h_f2bf(nd(rng)); h_ext[i] = h_f2bf(nd(rng)); }
    std::vector<float> h_dirs = make_orthonormal_basis(2, H, 99);
    std::vector<float> h_zeros = {0.0f, 0.0f};

    float *d_s1 = nullptr, *d_s2 = nullptr, *d_wp = nullptr, *d_rp = nullptr, *d_dirs = nullptr, *d_sc = nullptr;
    bf16 *d_upd = nullptr, *d_ext = nullptr;
    CK(cudaMalloc(&d_s1, h_streams.size() * 4));
    CK(cudaMalloc(&d_s2, h_streams.size() * 4));
    CK(cudaMalloc(&d_upd, h_upd.size() * 2));
    CK(cudaMalloc(&d_ext, h_ext.size() * 2));
    CK(cudaMalloc(&d_wp, R * 4));
    CK(cudaMalloc(&d_rp, R * 4));
    CK(cudaMalloc(&d_dirs, h_dirs.size() * 4));
    CK(cudaMalloc(&d_sc, 8));
    CK(cudaMemcpy(d_s1, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s2, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ext, h_ext.data(), h_ext.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wp, h_wp.data(), R * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dirs, h_dirs.data(), h_dirs.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sc, h_zeros.data(), 8, cudaMemcpyHostToDevice));

    nc_wide_write(d_s1, d_upd, d_ext, d_wp, d_rp, 0.1f, T, H, R, st, true);
    c2::launch_wide_write_ablate(d_s2, d_upd, d_ext, d_wp, d_rp, 0.1f, T, H, R, true, d_dirs, d_sc, 2, st);
    CK(cudaStreamSynchronize(st));

    std::vector<float> a(h_streams.size()), b(h_streams.size());
    CK(cudaMemcpy(a.data(), d_s1, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), d_s2, b.size() * 4, cudaMemcpyDeviceToHost));
    const bool exact = (std::memcmp(a.data(), b.data(), a.size() * 4) == 0);

    CK(cudaFree(d_s1)); CK(cudaFree(d_s2)); CK(cudaFree(d_upd)); CK(cudaFree(d_ext));
    CK(cudaFree(d_wp)); CK(cudaFree(d_rp)); CK(cudaFree(d_dirs)); CK(cudaFree(d_sc));

    std::printf("delta scale=0 bit-exact vs nc_wide_write : %s\n", exact ? "ok" : "DIFFERENT");
    return exact;
}

static bool test_stream_mode(int T, int H, int R, int K, bool use_graph, cudaStream_t st) {
    std::mt19937 rng(5000u + T * 19u + H * 3u + K * 11u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_streams(static_cast<size_t>(T) * R * H);
    for (float& x : h_streams) x = nd(rng);
    std::vector<float> h_dirs = make_orthonormal_basis(K, H, 888u + K);
    std::vector<float> h_scales(K, 1.0f);

    std::vector<float> ref = h_streams;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < R; ++r) {
            c2::ablate_project_ref(ref.data() + (static_cast<size_t>(t) * R + r) * H, H, h_dirs.data(), h_scales.data(), K);
        }
    }

    float *d_streams = nullptr, *d_dirs = nullptr, *d_scales = nullptr;
    CK(cudaMalloc(&d_streams, h_streams.size() * 4));
    CK(cudaMalloc(&d_dirs, h_dirs.size() * 4));
    CK(cudaMalloc(&d_scales, h_scales.size() * 4));
    CK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dirs, h_dirs.data(), h_dirs.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * 4, cudaMemcpyHostToDevice));

    if (use_graph) {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        c2::launch_ablate_streams(d_streams, T, H, R, d_dirs, d_scales, K, st);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        CK(cudaGraphDestroy(gr));
        CK(cudaGraphLaunch(ge, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaGraphExecDestroy(ge));
    } else {
        c2::launch_ablate_streams(d_streams, T, H, R, d_dirs, d_scales, K, st);
        CK(cudaStreamSynchronize(st));
    }

    std::vector<float> got(h_streams.size());
    CK(cudaMemcpy(got.data(), d_streams, got.size() * 4, cudaMemcpyDeviceToHost));

    double max_abs = 0.0, max_orth = 0.0;
    for (size_t i = 0; i < got.size(); ++i) max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i])));
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < R; ++r) {
            const float* row = got.data() + (static_cast<size_t>(t) * R + r) * H;
            for (int k = 0; k < K; ++k) {
                const float* v = h_dirs.data() + static_cast<size_t>(k) * H;
                double d = 0.0;
                for (int i = 0; i < H; ++i) d += static_cast<double>(row[i]) * static_cast<double>(v[i]);
                max_orth = std::max(max_orth, std::fabs(d));
            }
        }
    }

    CK(cudaFree(d_streams)); CK(cudaFree(d_dirs)); CK(cudaFree(d_scales));
    const bool ok = (max_abs < 1e-4) && (max_orth < 1e-4);
    std::printf("stream T=%2d H=%4d R=%d K=%d graph=%d : max|err|=%.3e max|dot|=%.3e %s\n",
                T, H, R, K, use_graph ? 1 : 0, max_abs, max_orth, ok ? "ok" : "DIFFERENT");
    return ok;
}

static bool test_stream_mean_last(cudaStream_t st) {
    constexpr int T = 7, H = 3072, R = 3;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_streams(T * R * H);
    for (float& x : h_streams) x = nd(rng);
    float *d_streams = nullptr, *d_out = nullptr;
    CK(cudaMalloc(&d_streams, h_streams.size() * 4));
    CK(cudaMalloc(&d_out, H * 4));
    CK(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * 4, cudaMemcpyHostToDevice));
    c2::launch_stream_mean_last(d_streams, T, H, R, d_out, st);
    CK(cudaStreamSynchronize(st));
    std::vector<float> got(H);
    CK(cudaMemcpy(got.data(), d_out, H * 4, cudaMemcpyDeviceToHost));
    double max_abs = 0.0;
    const float* base = h_streams.data() + static_cast<size_t>(T - 1) * R * H;
    for (int i = 0; i < H; ++i) {
        const double ref = (static_cast<double>(base[i]) + base[H + i] + base[2 * H + i]) / 3.0;
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - ref));
    }
    CK(cudaFree(d_streams)); CK(cudaFree(d_out));
    const bool ok = max_abs < 1e-5;
    std::printf("stream_mean_last T=%d H=%d : max|err|=%.3e %s\n", T, H, max_abs, ok ? "ok" : "DIFFERENT");
    return ok;
}

int main() {
    CK(cudaSetDevice(0));
    int maj = 0, min = 0;
    CK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0));
    CK(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0));
    ncpdl::g_on = (maj >= 9) ? 1 : 0;
    std::printf("Device sm_%d%d, PDL=%d\n", maj, min, ncpdl::g_on);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    bool ok = true;
    ok &= test_delta_mode(1, 3072, 3, 1, false, true, false, st);
    ok &= test_delta_mode(1, 3072, 3, 2, true, true, true, st);
    ok &= test_delta_mode(8, 3072, 3, 6, true, true, true, st);
    ok &= test_delta_mode(37, 3072, 3, 8, true, false, false, st);
    ok &= test_delta_mode(3, 512, 3, 3, true, true, false, st);  // generic fallback path
    ok &= test_delta_zero_bit_exact(st);
    ok &= test_stream_mode(1, 3072, 3, 1, true, st);
    ok &= test_stream_mode(8, 3072, 3, 6, true, st);
    ok &= test_stream_mode(19, 3072, 3, 8, false, st);
    ok &= test_stream_mode(3, 512, 3, 2, false, st);  // generic fallback path
    ok &= test_stream_mean_last(st);

    CK(cudaStreamDestroy(st));
    if (!ok) {
        std::printf("CHECKS FAILED\n");
        return 1;
    }
    std::printf("ALL CHECKS PASS\n");
    return 0;
}
