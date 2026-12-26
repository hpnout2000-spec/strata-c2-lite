// ncx_ablate_loader.hpp - Host-only loader and CLI parsers for runtime ablation vectors (NCAB v1 & Maya GGUF controlvector).
// Pure C++20 with zero CUDA dependencies so it can be unit-tested on any host compiler as well as linked into ncx.
// Copyright (c) 2026 Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace ncx::c2 {

static constexpr int NCAB_MAX_RANK = 8;
static constexpr uint32_t NCAB_VERSION = 1;
static constexpr uint32_t NCAB_FLAG_PER_LAYER = 1u << 0;
static constexpr uint32_t NCAB_FLAG_ORTHONORMAL = 1u << 1;
static constexpr uint32_t NCAB_FLAG_MODE_STREAM = 1u << 2;

enum class AblateMode : uint8_t {
    DELTA = 0,   // Project block updates (mixer_out / routed+shared) in FP32 before writing wide streams (Project Maya math)
    STREAM = 1,  // Project all R wide residual streams in-place in FP32 at layer end
};

struct NcabHeader {
    char magic[4];                           // "NCAB"
    uint32_t version;                        // 1
    uint32_t flags;                          // NCAB_FLAG_*
    uint32_t n_layers;                       // model layer count (e.g., 40)
    uint32_t hidden_size;                    // hidden dim (e.g., 3072)
    uint32_t rank;                           // K in [1, NCAB_MAX_RANK]
    uint32_t layer_mask_lo;                  // bitmask for layers 0..31 (lo==0 && hi==0 => all layers)
    uint32_t layer_mask_hi;                  // bitmask for layers 32..63
    float default_scales[NCAB_MAX_RANK];     // default alpha_k per rank
};
static_assert(sizeof(NcabHeader) == 64, "NcabHeader must be exactly 64 bytes");

struct AblateHostData {
    bool active = false;
    bool per_layer = false;
    AblateMode mode = AblateMode::DELTA;
    int n_layers = 0;
    int hidden_size = 0;
    int rank = 0;
    int original_rank = 0;
    uint64_t layer_mask = 0;
    std::array<float, NCAB_MAX_RANK> scales = {};
    std::vector<float> dirs;  // [per_layer ? n_layers : 1, rank, hidden_size], unit-normalized FP32
    std::string format;       // "gguf" or "ncab"
};

inline std::string ablate_trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline uint64_t ablate_all_layers_mask(int n_layers) {
    if (n_layers <= 0) return 0;
    if (n_layers >= 64) return ~uint64_t{0};
    return (uint64_t{1} << n_layers) - 1u;
}

inline int ablate_popcount64(uint64_t m) {
    int c = 0;
    while (m) {
        m &= (m - 1u);
        ++c;
    }
    return c;
}

inline bool parse_ablate_mode(const std::string& raw, bool& explicit_set, AblateMode& out, std::string& err) {
    std::string s = ablate_trim(raw);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s.empty() || s == "auto") {
        explicit_set = false;
        return true;
    }
    if (s == "delta" || s == "maya") {
        explicit_set = true;
        out = AblateMode::DELTA;
        return true;
    }
    if (s == "stream" || s == "residual") {
        explicit_set = true;
        out = AblateMode::STREAM;
        return true;
    }
    err = "unknown --ablate-mode '" + raw + "' (expected auto, delta, or stream)";
    return false;
}

// Parses 0-based blk.N layer specs: "all", "19,22,25", "8-35", "8-15,19,22,25,30-35".
inline bool parse_ablate_layers(const std::string& raw, int n_layers, uint64_t& mask_out, std::string& err) {
    if (n_layers <= 0 || n_layers > 64) {
        err = "ablate layer count out of supported range [1, 64]: " + std::to_string(n_layers);
        return false;
    }
    std::string s = ablate_trim(raw);
    if (s.empty()) {
        mask_out = 0;
        return true;
    }
    std::string low = s;
    for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (low == "all" || low == "*") {
        mask_out = ablate_all_layers_mask(n_layers);
        return true;
    }
    if (low == "none") {
        mask_out = 0;
        return true;
    }
    auto parse_int = [&](const std::string& tok, int& val) -> bool {
        if (tok.empty()) return false;
        for (char ch : tok) {
            if (!std::isdigit(static_cast<unsigned char>(ch))) return false;
        }
        char* end = nullptr;
        long v = std::strtol(tok.c_str(), &end, 10);
        if (!end || *end != '\0' || v < 0 || v >= n_layers) return false;
        val = static_cast<int>(v);
        return true;
    };

    uint64_t mask = 0;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = ablate_trim(item);
        if (item.empty()) {
            err = "empty entry in --ablate-layers '" + raw + "'";
            return false;
        }
        const size_t dash = item.find('-');
        if (dash == std::string::npos) {
            int idx = -1;
            if (!parse_int(item, idx)) {
                err = "invalid layer index '" + item + "' in --ablate-layers (valid 0-based blk.N: 0.." + std::to_string(n_layers - 1) + ")";
                return false;
            }
            mask |= (uint64_t{1} << idx);
        } else {
            if (item.find('-', dash + 1) != std::string::npos) {
                err = "invalid layer range '" + item + "' in --ablate-layers";
                return false;
            }
            int lo = -1, hi = -1;
            if (!parse_int(ablate_trim(item.substr(0, dash)), lo) || !parse_int(ablate_trim(item.substr(dash + 1)), hi) || lo > hi) {
                err = "invalid layer range '" + item + "' in --ablate-layers (valid 0.." + std::to_string(n_layers - 1) + ")";
                return false;
            }
            for (int l = lo; l <= hi; ++l) mask |= (uint64_t{1} << l);
        }
    }
    mask_out = mask;
    return true;
}

inline bool parse_ablate_scales(const std::string& raw, int rank, std::array<float, NCAB_MAX_RANK>& out, std::string& err) {
    if (rank < 1 || rank > NCAB_MAX_RANK) {
        err = "invalid ablation rank " + std::to_string(rank);
        return false;
    }
    std::vector<float> vals;
    std::stringstream ss(raw);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok = ablate_trim(tok);
        if (tok.empty()) {
            err = "empty value in --ablate-scale '" + raw + "'";
            return false;
        }
        char* end = nullptr;
        const float v = std::strtof(tok.c_str(), &end);
        if (!end || *end != '\0' || !std::isfinite(v)) {
            err = "invalid float '" + tok + "' in --ablate-scale";
            return false;
        }
        vals.push_back(v);
    }
    if (vals.empty()) {
        err = "empty --ablate-scale";
        return false;
    }
    if (static_cast<int>(vals.size()) == 1) {
        out.fill(0.0f);
        for (int k = 0; k < rank; ++k) out[static_cast<size_t>(k)] = vals[0];
        return true;
    }
    if (static_cast<int>(vals.size()) != rank) {
        err = "--ablate-scale gave " + std::to_string(vals.size()) + " values, but vector file has rank " + std::to_string(rank) +
              " (pass either 1 shared scale or " + std::to_string(rank) + " comma-separated scales)";
        return false;
    }
    out.fill(0.0f);
    for (int k = 0; k < rank; ++k) out[static_cast<size_t>(k)] = vals[static_cast<size_t>(k)];
    return true;
}

namespace detail {

inline bool normalize_vec_f32(float* v, int H, bool allow_zero, std::string& err, const char* label) {
    double sq = 0.0;
    for (int i = 0; i < H; ++i) {
        if (!std::isfinite(v[i])) {
            err = std::string("non-finite float in ") + label;
            return false;
        }
        sq += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    }
    const double n = std::sqrt(sq);
    if (n <= 1e-12) {
        if (allow_zero) {
            std::memset(v, 0, static_cast<size_t>(H) * sizeof(float));
            return true;
        }
        err = std::string("zero-norm direction vector in ") + label;
        return false;
    }
    if (std::fabs(n - 1.0) > 1e-6) {
        const double inv = 1.0 / n;
        for (int i = 0; i < H; ++i) v[i] = static_cast<float>(static_cast<double>(v[i]) * inv);
    }
    return true;
}

inline bool load_ncab_bytes(const std::vector<uint8_t>& buf, int model_layers, int model_hidden, AblateHostData& out, std::string& err) {
    if (buf.size() < sizeof(NcabHeader)) {
        err = "NCAB file too small for 64-byte header";
        return false;
    }
    NcabHeader hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(NcabHeader));
    if (std::memcmp(hdr.magic, "NCAB", 4) != 0) {
        err = "bad NCAB magic";
        return false;
    }
    if (hdr.version != NCAB_VERSION) {
        err = "unsupported NCAB version " + std::to_string(hdr.version) + " (expected 1)";
        return false;
    }
    if (static_cast<int>(hdr.hidden_size) != model_hidden) {
        err = "NCAB hidden_size=" + std::to_string(hdr.hidden_size) + " does not match model hidden_size=" + std::to_string(model_hidden);
        return false;
    }
    if (hdr.rank < 1 || hdr.rank > static_cast<uint32_t>(NCAB_MAX_RANK)) {
        err = "NCAB rank=" + std::to_string(hdr.rank) + " out of range [1, " + std::to_string(NCAB_MAX_RANK) + "]";
        return false;
    }
    const bool per_layer = (hdr.flags & NCAB_FLAG_PER_LAYER) != 0;
    if (per_layer) {
        if (static_cast<int>(hdr.n_layers) != model_layers) {
            err = "per-layer NCAB n_layers=" + std::to_string(hdr.n_layers) + " does not match model n_layers=" + std::to_string(model_layers);
            return false;
        }
    } else if (hdr.n_layers != 0 && static_cast<int>(hdr.n_layers) != model_layers) {
        err = "NCAB n_layers=" + std::to_string(hdr.n_layers) + " does not match model n_layers=" + std::to_string(model_layers);
        return false;
    }

    const size_t n_slices = per_layer ? static_cast<size_t>(model_layers) : 1u;
    const size_t n_floats = n_slices * static_cast<size_t>(hdr.rank) * static_cast<size_t>(model_hidden);
    const size_t need_bytes = sizeof(NcabHeader) + n_floats * sizeof(float);
    if (buf.size() != need_bytes) {
        err = "NCAB file size mismatch: got " + std::to_string(buf.size()) + " bytes, expected " + std::to_string(need_bytes);
        return false;
    }

    out = AblateHostData{};
    out.format = "ncab";
    out.per_layer = per_layer;
    out.mode = (hdr.flags & NCAB_FLAG_MODE_STREAM) ? AblateMode::STREAM : AblateMode::DELTA;
    out.n_layers = model_layers;
    out.hidden_size = model_hidden;
    out.rank = static_cast<int>(hdr.rank);
    out.original_rank = static_cast<int>(hdr.rank);
    const uint64_t fmask = static_cast<uint64_t>(hdr.layer_mask_lo) | (static_cast<uint64_t>(hdr.layer_mask_hi) << 32);
    out.layer_mask = fmask ? (fmask & ablate_all_layers_mask(model_layers)) : ablate_all_layers_mask(model_layers);
    for (int k = 0; k < out.rank; ++k) {
        if (!std::isfinite(hdr.default_scales[k])) {
            err = "non-finite default_scale in NCAB header";
            return false;
        }
        out.scales[static_cast<size_t>(k)] = hdr.default_scales[k];
    }
    out.dirs.resize(n_floats);
    std::memcpy(out.dirs.data(), buf.data() + sizeof(NcabHeader), n_floats * sizeof(float));
    return true;
}

inline bool load_gguf_cvec_bytes(const std::vector<uint8_t>& buf, int model_layers, int model_hidden, AblateHostData& out, std::string& err) {
    size_t pos = 0;
    const size_t sz = buf.size();
    auto rbytes = [&](void* dst, size_t n) -> bool {
        if (n > sz - pos) return false;
        std::memcpy(dst, buf.data() + pos, n);
        pos += n;
        return true;
    };
    auto r32 = [&](uint32_t& v) { return rbytes(&v, 4); };
    auto r64 = [&](uint64_t& v) { return rbytes(&v, 8); };
    auto rstr = [&](std::string& s) -> bool {
        uint64_t n = 0;
        if (!r64(n) || n > sz - pos) return false;
        s.assign(reinterpret_cast<const char*>(buf.data() + pos), static_cast<size_t>(n));
        pos += static_cast<size_t>(n);
        return true;
    };
    auto elem_size = [](uint32_t vt) -> size_t {
        switch (vt) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    auto skip_val = [&](uint32_t vt) -> bool {
        if (vt == 8) {
            std::string tmp;
            return rstr(tmp);
        }
        if (vt == 9) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!r32(et) || !r64(cnt)) return false;
            if (et == 8) {
                for (uint64_t i = 0; i < cnt; ++i) {
                    std::string tmp;
                    if (!rstr(tmp)) return false;
                }
                return true;
            }
            const size_t es = elem_size(et);
            if (es == 0 || cnt > (sz - pos) / es) return false;
            pos += static_cast<size_t>(cnt) * es;
            return true;
        }
        const size_t es = elem_size(vt);
        if (es == 0 || es > sz - pos) return false;
        pos += es;
        return true;
    };

    uint32_t magic = 0, version = 0;
    uint64_t ntens = 0, nkv = 0;
    if (!r32(magic) || !r32(version) || !r64(ntens) || !r64(nkv)) {
        err = "truncated GGUF control vector header";
        return false;
    }
    if (magic != 0x46554747u) {
        err = "bad GGUF magic";
        return false;
    }
    if (version != 3) {
        err = "unsupported GGUF version " + std::to_string(version) + " (expected 3)";
        return false;
    }
    if (nkv > 100000 || ntens > 10000) {
        err = "GGUF control vector has unexpectedly large header counts";
        return false;
    }

    std::string arch;
    uint64_t alignment = 32;
    float maya_scale = 1.0f;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k;
        uint32_t vt = 0;
        if (!rstr(k) || !r32(vt)) {
            err = "truncated GGUF metadata entry";
            return false;
        }
        if (k == "general.architecture" && vt == 8) {
            if (!rstr(arch)) { err = "truncated general.architecture"; return false; }
            continue;
        }
        if (k == "general.alignment" && (vt == 4 || vt == 5)) {
            uint32_t v = 0;
            if (!r32(v)) { err = "truncated general.alignment"; return false; }
            if (v > 0 && (v & 7u) == 0) alignment = v;
            continue;
        }
        if (k == "maya.ablate.scale" && (vt == 6 || vt == 12)) {
            if (vt == 6) {
                if (!rbytes(&maya_scale, 4)) { err = "truncated maya.ablate.scale"; return false; }
            } else {
                double dv = 1.0;
                if (!rbytes(&dv, 8)) { err = "truncated maya.ablate.scale"; return false; }
                maya_scale = static_cast<float>(dv);
            }
            if (!std::isfinite(maya_scale)) {
                err = "non-finite maya.ablate.scale in GGUF";
                return false;
            }
            continue;
        }
        if (!skip_val(vt)) {
            err = "failed to parse GGUF metadata value for key '" + k + "'";
            return false;
        }
    }

    if (arch != "controlvector") {
        err = "GGUF file passed to --ablate has general.architecture='" + arch + "' (expected 'controlvector')";
        return false;
    }

    struct DirTensor {
        int idx = -1;
        uint64_t rel_off = 0;
        std::string name;
    };
    std::vector<DirTensor> found;
    for (uint64_t i = 0; i < ntens; ++i) {
        std::string name;
        uint32_t nd = 0;
        if (!rstr(name) || !r32(nd) || nd > 4) {
            err = "truncated or invalid GGUF tensor entry";
            return false;
        }
        uint64_t dims[4] = {1, 1, 1, 1};
        for (uint32_t d = 0; d < nd; ++d) {
            if (!r64(dims[d])) { err = "truncated GGUF tensor dims"; return false; }
        }
        uint32_t gtype = 0;
        uint64_t rel_off = 0;
        if (!r32(gtype) || !r64(rel_off)) {
            err = "truncated GGUF tensor metadata";
            return false;
        }
        if (name.rfind("direction.", 0) != 0) continue;
        std::string suf = name.substr(10);
        if (suf.empty() || !std::all_of(suf.begin(), suf.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) continue;
        if (gtype != 0) {
            err = "GGUF tensor '" + name + "' must be F32 (got ggml_type " + std::to_string(gtype) + ")";
            return false;
        }
        const bool shape_ok = (nd == 1 && dims[0] == static_cast<uint64_t>(model_hidden)) ||
                              (nd == 2 && dims[0] == static_cast<uint64_t>(model_hidden) && dims[1] == 1);
        if (!shape_ok) {
            err = "GGUF tensor '" + name + "' shape does not match hidden_size=" + std::to_string(model_hidden);
            return false;
        }
        found.push_back({std::atoi(suf.c_str()), rel_off, name});
    }

    if (found.empty()) {
        err = "GGUF control vector contains no F32 direction.<N> tensors";
        return false;
    }
    const uint64_t data_start = ((static_cast<uint64_t>(pos) + alignment - 1u) / alignment) * alignment;
    const size_t vec_bytes = static_cast<size_t>(model_hidden) * sizeof(float);
    for (const auto& t : found) {
        if (data_start > sz || t.rel_off > sz - data_start || vec_bytes > sz - (data_start + t.rel_off)) {
            err = "GGUF tensor '" + t.name + "' exceeds file size";
            return false;
        }
    }

    out = AblateHostData{};
    out.format = "gguf";
    out.mode = AblateMode::DELTA;
    out.n_layers = model_layers;
    out.hidden_size = model_hidden;
    out.rank = 1;
    out.original_rank = 1;
    out.scales[0] = maya_scale;

    if (found.size() == 1) {
        // Single direction tensor (e.g., Maya's refusal-direction.bin with direction.1): shared across all layers.
        out.per_layer = false;
        out.layer_mask = ablate_all_layers_mask(model_layers);
        out.dirs.resize(static_cast<size_t>(model_hidden));
        std::memcpy(out.dirs.data(), buf.data() + data_start + found[0].rel_off, vec_bytes);
        return true;
    }

    // Multi-tensor GGUF control vector: map direction.<idx> to per-layer slots.
    // Standard llama.cpp / Maya control vectors are 1-based (direction.1..direction.L); accept 0-based if direction.0 is present.
    bool has_zero = false;
    for (const auto& t : found) if (t.idx == 0) has_zero = true;
    out.per_layer = true;
    out.layer_mask = 0;
    out.dirs.assign(static_cast<size_t>(model_layers) * static_cast<size_t>(model_hidden), 0.0f);
    for (const auto& t : found) {
        const int li = has_zero ? t.idx : (t.idx - 1);
        if (li < 0 || li >= model_layers) {
            err = "GGUF tensor '" + t.name + "' maps to out-of-range layer " + std::to_string(li) + " (model has " + std::to_string(model_layers) + " layers)";
            return false;
        }
        std::memcpy(out.dirs.data() + static_cast<size_t>(li) * static_cast<size_t>(model_hidden),
                    buf.data() + data_start + t.rel_off, vec_bytes);
        out.layer_mask |= (uint64_t{1} << li);
    }
    return true;
}

}  // namespace detail

inline bool load_ablate_file(const std::string& path,
                             int model_layers,
                             int model_hidden,
                             const std::string& scale_spec,
                             const std::string& layers_spec,
                             const std::string& mode_spec,
                             AblateHostData& out,
                             std::string& err) {
    if (model_layers <= 0 || model_layers > 64 || model_hidden <= 0) {
        err = "invalid model dimensions for ablation loader";
        return false;
    }
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        err = "cannot open ablation vector file: " + path;
        return false;
    }
    const std::streamoff fsz = ifs.tellg();
    if (fsz < 16 || fsz > (256LL << 20)) {
        err = "ablation vector file size out of expected bounds (16 B .. 256 MiB): " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), fsz)) {
        err = "failed to read ablation vector file: " + path;
        return false;
    }

    if (std::memcmp(buf.data(), "NCAB", 4) == 0) {
        if (!detail::load_ncab_bytes(buf, model_layers, model_hidden, out, err)) return false;
    } else if (std::memcmp(buf.data(), "GGUF", 4) == 0) {
        if (!detail::load_gguf_cvec_bytes(buf, model_layers, model_hidden, out, err)) return false;
    } else {
        err = "unrecognized ablation file format (expected NCAB or GGUF magic): " + path;
        return false;
    }

    bool mode_explicit = false;
    AblateMode parsed_mode = out.mode;
    if (!parse_ablate_mode(mode_spec, mode_explicit, parsed_mode, err)) return false;
    if (mode_explicit) out.mode = parsed_mode;

    if (!ablate_trim(layers_spec).empty()) {
        uint64_t override_mask = 0;
        if (!parse_ablate_layers(layers_spec, model_layers, override_mask, err)) return false;
        out.layer_mask = override_mask;
    }

    if (!ablate_trim(scale_spec).empty()) {
        if (!parse_ablate_scales(scale_spec, out.rank, out.scales, err)) return false;
    }

    // Compact out any ranks whose scale is identically 0.0f so zero-scale vectors cost zero FLOPs.
    std::vector<int> keep_ranks;
    for (int k = 0; k < out.rank; ++k) {
        if (out.scales[static_cast<size_t>(k)] != 0.0f) keep_ranks.push_back(k);
    }
    if (keep_ranks.empty() || out.layer_mask == 0) {
        out.active = false;
        out.rank = 0;
        out.scales.fill(0.0f);
        out.dirs.clear();
        return true;
    }

    const int old_rank = out.rank;
    const int new_rank = static_cast<int>(keep_ranks.size());
    const int n_slices = out.per_layer ? model_layers : 1;
    if (new_rank != old_rank) {
        std::vector<float> compact(static_cast<size_t>(n_slices) * static_cast<size_t>(new_rank) * static_cast<size_t>(model_hidden));
        std::array<float, NCAB_MAX_RANK> new_scales = {};
        for (int nk = 0; nk < new_rank; ++nk) {
            const int ok = keep_ranks[static_cast<size_t>(nk)];
            new_scales[static_cast<size_t>(nk)] = out.scales[static_cast<size_t>(ok)];
            for (int s = 0; s < n_slices; ++s) {
                const float* src = out.dirs.data() + (static_cast<size_t>(s) * static_cast<size_t>(old_rank) + static_cast<size_t>(ok)) * static_cast<size_t>(model_hidden);
                float* dst = compact.data() + (static_cast<size_t>(s) * static_cast<size_t>(new_rank) + static_cast<size_t>(nk)) * static_cast<size_t>(model_hidden);
                std::memcpy(dst, src, static_cast<size_t>(model_hidden) * sizeof(float));
            }
        }
        out.dirs = std::move(compact);
        out.scales = new_scales;
        out.rank = new_rank;
    }

    // Validate & unit-normalize every vector; inactive layers in per-layer files may be zero.
    for (int s = 0; s < n_slices; ++s) {
        const bool slice_active = !out.per_layer || ((out.layer_mask & (uint64_t{1} << s)) != 0);
        for (int k = 0; k < out.rank; ++k) {
            float* v = out.dirs.data() + (static_cast<size_t>(s) * static_cast<size_t>(out.rank) + static_cast<size_t>(k)) * static_cast<size_t>(model_hidden);
            if (!detail::normalize_vec_f32(v, model_hidden, /*allow_zero=*/!slice_active, err,
                                           out.per_layer ? "per-layer ablation vector" : "shared ablation vector")) {
                return false;
            }
        }
    }

    out.active = true;
    return true;
}

// ---- Host FP32/FP64 reference math for unit testing ----
inline void ablate_project_ref(float* x, int H, const float* dirs, const float* scales, int K) {
    double dots[NCAB_MAX_RANK] = {};
    for (int k = 0; k < K; ++k) {
        const float* v = dirs + static_cast<size_t>(k) * static_cast<size_t>(H);
        double d = 0.0;
        for (int i = 0; i < H; ++i) d += static_cast<double>(x[i]) * static_cast<double>(v[i]);
        dots[k] = d * static_cast<double>(scales[k]);
    }
    for (int i = 0; i < H; ++i) {
        double val = static_cast<double>(x[i]);
        for (int k = 0; k < K; ++k) {
            val -= dots[k] * static_cast<double>(dirs[static_cast<size_t>(k) * static_cast<size_t>(H) + static_cast<size_t>(i)]);
        }
        x[i] = static_cast<float>(val);
    }
}

}  // namespace ncx::c2
