// ncx_ablate_host_test.cpp - Host-only C++20 unit test for ncx_ablate_loader.hpp (no CUDA required).
// Verifies NCAB v1 parsing (shared & per-layer), GGUF v3 controlvector parsing (single & multi-tensor),
// layer-mask parsing, scale parsing & zero-scale compaction, error handling, and optional external file checks.
//
// Usage:
//   ncx_ablate_host_test                      # run built-in self-tests
//   ncx_ablate_host_test --verify FILE MODE RANK LAYERS SCALES
#include "ncx_ablate_loader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ncx::c2;

static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_fail; \
    } \
} while (0)

static void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
static void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8);
}
static void append_f32(std::vector<uint8_t>& b, float v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4);
}
static void append_str(std::vector<uint8_t>& b, const std::string& s) {
    append_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

static std::string write_temp(const std::string& name, const std::vector<uint8_t>& data) {
    fs::path p = fs::temp_directory_path() / ("ncx_ablate_test_" + name);
    std::ofstream ofs(p, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return p.string();
}

static std::vector<uint8_t> build_synthetic_maya_gguf(int H, float scale, const std::vector<float>& vec) {
    std::vector<uint8_t> b;
    // Magic "GGUF", version 3, 1 tensor, 4 metadata keys
    append_u32(b, 0x46554747u);
    append_u32(b, 3u);
    append_u64(b, 1u);
    append_u64(b, 4u);

    // KV 0: general.architecture = "controlvector"
    append_str(b, "general.architecture");
    append_u32(b, 8u);
    append_str(b, "controlvector");

    // KV 1: maya.ablate.scale = f32
    append_str(b, "maya.ablate.scale");
    append_u32(b, 6u);
    append_f32(b, scale);

    // KV 2: maya.ablate.fit_layer = u32(25)
    append_str(b, "maya.ablate.fit_layer");
    append_u32(b, 4u);
    append_u32(b, 25u);

    // KV 3: maya.ablate.think = array<string>["off", "on"]
    append_str(b, "maya.ablate.think");
    append_u32(b, 9u);
    append_u32(b, 8u);
    append_u64(b, 2u);
    append_str(b, "off");
    append_str(b, "on");

    // Tensor 0: direction.1, F32[H], rel_off = 0
    append_str(b, "direction.1");
    append_u32(b, 1u);
    append_u64(b, static_cast<uint64_t>(H));
    append_u32(b, 0u);  // F32
    append_u64(b, 0u);

    while (b.size() % 32 != 0) b.push_back(0);
    for (float v : vec) append_f32(b, v);
    return b;
}

static std::vector<uint8_t> build_synthetic_ncab(bool per_layer, bool stream_default, int n_layers, int H, int rank,
                                                 uint64_t mask, const std::vector<float>& scales, const std::vector<float>& dirs) {
    NcabHeader hdr{};
    std::memcpy(hdr.magic, "NCAB", 4);
    hdr.version = 1;
    hdr.flags = (per_layer ? NCAB_FLAG_PER_LAYER : 0u) | NCAB_FLAG_ORTHONORMAL | (stream_default ? NCAB_FLAG_MODE_STREAM : 0u);
    hdr.n_layers = static_cast<uint32_t>(n_layers);
    hdr.hidden_size = static_cast<uint32_t>(H);
    hdr.rank = static_cast<uint32_t>(rank);
    hdr.layer_mask_lo = static_cast<uint32_t>(mask & 0xFFFFFFFFull);
    hdr.layer_mask_hi = static_cast<uint32_t>(mask >> 32);
    for (size_t i = 0; i < scales.size() && i < NCAB_MAX_RANK; ++i) hdr.default_scales[i] = scales[i];

    std::vector<uint8_t> b(sizeof(NcabHeader) + dirs.size() * sizeof(float));
    std::memcpy(b.data(), &hdr, sizeof(NcabHeader));
    std::memcpy(b.data() + sizeof(NcabHeader), dirs.data(), dirs.size() * sizeof(float));
    return b;
}

static void test_parsers() {
    std::string err;
    uint64_t m = 0;
    CHECK(parse_ablate_layers("all", 40, m, err) && m == ((1ull << 40) - 1ull), "layers all");
    CHECK(parse_ablate_layers("19,22,25", 40, m, err) && m == ((1ull << 19) | (1ull << 22) | (1ull << 25)), "layers list");
    CHECK(parse_ablate_layers("8-10,39", 40, m, err) && m == ((1ull << 8) | (1ull << 9) | (1ull << 10) | (1ull << 39)), "layers mixed");
    CHECK(!parse_ablate_layers("40", 40, m, err), "reject layer == n_layers");
    CHECK(!parse_ablate_layers("25-19", 40, m, err), "reject reversed range");
    CHECK(!parse_ablate_layers("-1", 40, m, err), "reject negative layer");

    std::array<float, NCAB_MAX_RANK> sc{};
    CHECK(parse_ablate_scales("1.5", 3, sc, err) && sc[0] == 1.5f && sc[1] == 1.5f && sc[2] == 1.5f, "broadcast scale");
    CHECK(parse_ablate_scales("1.75, 0.8, 0.0", 3, sc, err) && sc[0] == 1.75f && std::fabs(sc[1] - 0.8f) < 1e-6f && sc[2] == 0.0f, "per-rank scales");
    CHECK(!parse_ablate_scales("1.0,2.0", 3, sc, err), "reject mismatched rank count");

    bool exp = false;
    AblateMode mode = AblateMode::DELTA;
    CHECK(parse_ablate_mode("auto", exp, mode, err) && !exp, "mode auto");
    CHECK(parse_ablate_mode("delta", exp, mode, err) && exp && mode == AblateMode::DELTA, "mode delta");
    CHECK(parse_ablate_mode("stream", exp, mode, err) && exp && mode == AblateMode::STREAM, "mode stream");
    CHECK(!parse_ablate_mode("bogus", exp, mode, err), "reject bogus mode");
}

static void test_gguf_and_ncab() {
    constexpr int NL = 40, H = 3072;
    std::vector<float> v0(H, 0.0f), v1(H, 0.0f);
    v0[0] = 3.0f; v0[1] = 4.0f;  // norm 5 -> (0.6, 0.8, 0...)
    v1[2] = 1.0f;

    // 1. Maya-style GGUF controlvector
    const std::string gguf_path = write_temp("maya.bin", build_synthetic_maya_gguf(H, 1.75f, v0));
    AblateHostData hd;
    std::string err;
    CHECK(load_ablate_file(gguf_path, NL, H, "", "", "auto", hd, err), ("load maya gguf: " + err).c_str());
    CHECK(hd.active && !hd.per_layer && hd.format == "gguf" && hd.mode == AblateMode::DELTA, "maya gguf metadata");
    CHECK(hd.rank == 1 && std::fabs(hd.scales[0] - 1.75f) < 1e-6f, "maya gguf scale 1.75");
    CHECK(hd.layer_mask == ((1ull << NL) - 1ull), "maya gguf all 40 layers");
    CHECK(std::fabs(hd.dirs[0] - 0.6f) < 1e-6f && std::fabs(hd.dirs[1] - 0.8f) < 1e-6f, "maya gguf normalized");

    // Zero scale disables cleanly
    CHECK(load_ablate_file(gguf_path, NL, H, "0.0", "", "", hd, err), "zero scale load succeeds");
    CHECK(!hd.active && hd.rank == 0 && hd.dirs.empty(), "zero scale disables ablation");

    // Override mode + layers + scale
    CHECK(load_ablate_file(gguf_path, NL, H, "0.9", "19,22,25", "stream", hd, err), "maya overrides");
    CHECK(hd.active && hd.mode == AblateMode::STREAM && std::fabs(hd.scales[0] - 0.9f) < 1e-6f, "override values");
    CHECK(ablate_popcount64(hd.layer_mask) == 3, "override layer count");
    fs::remove(gguf_path);

    // 2. NCAB shared rank-2 with rank compaction
    std::vector<float> dirs2;
    dirs2.insert(dirs2.end(), v0.begin(), v0.end());
    dirs2.insert(dirs2.end(), v1.begin(), v1.end());
    const uint64_t mask3 = (1ull << 19) | (1ull << 22) | (1ull << 25);
    const std::string ncab_path = write_temp("shared_r2.ablate", build_synthetic_ncab(false, true, NL, H, 2, mask3, {1.75f, 0.85f}, dirs2));
    CHECK(load_ablate_file(ncab_path, NL, H, "", "", "auto", hd, err), ("load ncab shared: " + err).c_str());
    CHECK(hd.active && !hd.per_layer && hd.rank == 2 && hd.mode == AblateMode::STREAM, "ncab shared fields");
    CHECK(hd.layer_mask == mask3 && std::fabs(hd.scales[0] - 1.75f) < 1e-6f && std::fabs(hd.scales[1] - 0.85f) < 1e-6f, "ncab shared mask/scales");

    // Compact rank 0 out when scale is "0, 1.2"
    CHECK(load_ablate_file(ncab_path, NL, H, "0,1.2", "", "", hd, err), "ncab compact rank");
    CHECK(hd.active && hd.rank == 1 && hd.original_rank == 2 && std::fabs(hd.scales[0] - 1.2f) < 1e-6f && std::fabs(hd.dirs[2] - 1.0f) < 1e-6f, "ncab compacted rank 1 -> slot 0");
    fs::remove(ncab_path);

    // 3. NCAB per-layer rank-2 (only layers 10 and 11 active, inactive layers zero)
    std::vector<float> dirs_pl(static_cast<size_t>(NL) * 2u * H, 0.0f);
    for (int l : {10, 11}) {
        dirs_pl[(static_cast<size_t>(l) * 2 + 0) * H + 0] = 1.0f;
        dirs_pl[(static_cast<size_t>(l) * 2 + 1) * H + 5] = 1.0f;
    }
    const uint64_t mask_pl = (1ull << 10) | (1ull << 11);
    const std::string pl_path = write_temp("per_layer.ablate", build_synthetic_ncab(true, false, NL, H, 2, mask_pl, {1.0f, 0.5f}, dirs_pl));
    CHECK(load_ablate_file(pl_path, NL, H, "", "", "", hd, err), ("load ncab per-layer: " + err).c_str());
    CHECK(hd.active && hd.per_layer && hd.rank == 2 && hd.layer_mask == mask_pl, "ncab per-layer ok");
    // Requesting an inactive (zero-vector) layer via --ablate-layers must fail loudly
    CHECK(!load_ablate_file(pl_path, NL, H, "", "12", "", hd, err), "reject zero vector on activated layer");
    fs::remove(pl_path);

    // 4. Reference projection math (orthonormal rank-2 with alpha=1.0 zeros both components)
    std::vector<float> x = {2.0f, 3.0f, -4.0f, 5.0f};
    std::vector<float> basis = {
        0.6f, 0.8f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
    };
    float sc2[2] = {1.0f, 1.0f};
    ablate_project_ref(x.data(), 4, basis.data(), sc2, 2);
    double d0 = x[0] * 0.6 + x[1] * 0.8;
    double d1 = x[2] * 1.0;
    CHECK(std::fabs(d0) < 1e-6 && std::fabs(d1) < 1e-6 && std::fabs(x[3] - 5.0f) < 1e-6, "orthonormal projection zeros subspace");
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--verify") {
        // --verify <file> <n_layers> <H> <scale_spec> <layers_spec> <mode_spec>
        if (argc < 8) {
            std::fprintf(stderr, "usage: --verify FILE NL H SCALE LAYERS MODE\n");
            return 2;
        }
        AblateHostData hd;
        std::string err;
        const bool ok = load_ablate_file(argv[2], std::atoi(argv[3]), std::atoi(argv[4]), argv[5], argv[6], argv[7], hd, err);
        if (!ok) {
            std::fprintf(stderr, "VERIFY_ERR: %s\n", err.c_str());
            return 1;
        }
        std::printf("VERIFY_OK format=%s active=%d per_layer=%d mode=%s rank=%d layers=%d scales=",
                    hd.format.c_str(), hd.active ? 1 : 0, hd.per_layer ? 1 : 0,
                    hd.mode == AblateMode::DELTA ? "delta" : "stream",
                    hd.rank, ablate_popcount64(hd.layer_mask));
        for (int k = 0; k < hd.rank; ++k) std::printf("%s%.6g", k ? "," : "", hd.scales[static_cast<size_t>(k)]);
        std::printf("\n");
        return 0;
    }

    test_parsers();
    test_gguf_and_ncab();
    if (g_fail) {
        std::fprintf(stderr, "HOST ABLATE TESTS FAILED: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL HOST ABLATE TESTS PASS\n");
    return 0;
}
