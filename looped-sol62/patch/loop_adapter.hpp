// include/strata/core/loop_adapter.hpp - Looped-Qwen4-35B-A3B (Open-Channel v4) sidecar loader & config.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {

inline const char* loop_adapter_path() {
    const char* p = std::getenv("STRATA_LOOP_ADAPTER");
    return (p && p[0]) ? p : nullptr;
}

inline int loop_depth_cfg() {
    if (!loop_adapter_path()) return 1;
    const char* e = std::getenv("STRATA_LOOP_DEPTH");
    if (!e || !e[0]) return 3;
    int d = std::atoi(e);
    if (d < 1) d = 1;
    if (d > 3) d = 3;
    return d;
}

inline bool loop_enabled() {
    return loop_adapter_path() != nullptr && loop_depth_cfg() > 1;
}

inline float loop_cd_omega_cfg() {
    const char* e = std::getenv("STRATA_LOOP_CD_OMEGA");
    if (!e || !e[0]) return 0.0f;
    return (float) std::atof(e);
}

inline bool loop_think_only_cfg() {
    const char* e = std::getenv("STRATA_LOOP_THINK_ONLY");
    return e && e[0] == '1';
}

struct LoopPassRanksCfg {
    bool active = false;
    int lo = 1;
    int hi = 7;
    float margin = 100.0f;
};

inline LoopPassRanksCfg loop_pass_ranks_cfg() {
    LoopPassRanksCfg c;
    const char* e = std::getenv("STRATA_LOOP_PASS_RANKS");
    if (!e || !e[0]) return c;
    if (std::sscanf(e, "%d-%d", &c.lo, &c.hi) == 2 && c.lo >= 0 && c.hi >= c.lo) {
        c.active = true;
        if (const char* m = std::getenv("STRATA_LOOP_PASS_MARGIN"); m && m[0]) c.margin = (float) std::atof(m);
    }
    return c;
}

inline constexpr int kLoopCoreStart = 12;
inline constexpr int kLoopCoreEnd = 28;
inline constexpr int kLoopMaxExtraPasses = 2;   // T_loop up to 3 (pass 1, pass 2)
inline constexpr int kLoopNumMixers = 4;        // L15, L19, L23, L27
inline constexpr int kLoopMixerLayers[kLoopNumMixers] = {15, 19, 23, 27};

inline int loop_mixer_slot(int64_t l) {
    for (int i = 0; i < kLoopNumMixers; ++i)
        if (kLoopMixerLayers[i] == (int) l) return i;
    return -1;
}

inline int64_t loop_extra_gdn_count(int64_t qsa_interval) {
    const int extra_p = loop_depth_cfg() - 1;
    if (extra_p <= 0) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t core_q = kLoopCoreEnd / I - kLoopCoreStart / I;
    const int64_t core_g = (kLoopCoreEnd - kLoopCoreStart) - core_q;
    return (int64_t) extra_p * core_g;
}

inline int64_t loop_extra_qsa_count(int64_t qsa_interval) {
    const int extra_p = loop_depth_cfg() - 1;
    if (extra_p <= 0) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t core_q = kLoopCoreEnd / I - kLoopCoreStart / I;
    return (int64_t) extra_p * core_q;
}

struct LoopAdapterWeights {
    bool loaded = false;
    int depth = 1;           // 1..3
    int hc = 4;
    int hidden = 2048;       // D
    int hc_hidden = 8192;    // HC * D
    int rank = 128;

    // Single contiguous GPU allocation owning all tensors below
    void* dev_buf = nullptr;
    size_t dev_bytes = 0;

    // WorkspaceEntry (L27 -> L12 on pass p >= 1)
    const float* norm_a_w = nullptr;                       // [8192] F32
    const float* norm_s_w = nullptr;                       // [8192] F32
    const uint16_t* entry_a_t = nullptr;                   // [16384, 128] BF16
    const uint16_t* entry_b_t = nullptr;                   // [128, 8192] BF16
    const float* gs_tanh[kLoopMaxExtraPasses] = {};        // [8192] F32
    const float* gm_tanh[kLoopMaxExtraPasses] = {};        // [8192] F32

    // CrossPassMixers (before L15, L19, L23, L27 on pass p >= 1)
    const float* mixer_norm_w[kLoopNumMixers] = {};        // [8192] F32
    const uint16_t* mix_a_t[kLoopNumMixers] = {};          // [8192, 128] BF16
    const uint16_t* mix_b_t[kLoopNumMixers] = {};          // [128, 8192] BF16
    const float* gamma_tanh[kLoopMaxExtraPasses][kLoopNumMixers] = {};
    const float* one_plus_dkappa_tanh[kLoopMaxExtraPasses][kLoopNumMixers] = {};

    void release() {
        if (dev_buf) {
            cudaFree(dev_buf);
            dev_buf = nullptr;
        }
        dev_bytes = 0;
        loaded = false;
    }

    ~LoopAdapterWeights() { release(); }

    bool load(const std::string& path, int want_depth, std::string& err) {
        release();
        depth = std::clamp(want_depth, 1, 3);
        if (depth <= 1) return true;

        std::ifstream f(path, std::ios::binary);
        if (!f) {
            err = "loop_adapter: cannot open " + path;
            return false;
        }
        uint64_t hdr_len = 0;
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (!f || hdr_len == 0 || hdr_len > (64ull << 20)) {
            err = "loop_adapter: invalid safetensors header length";
            return false;
        }
        std::string hdr(hdr_len, '\0');
        f.read(&hdr[0], (std::streamsize) hdr_len);
        if (!f) {
            err = "loop_adapter: truncated safetensors header";
            return false;
        }
        const uint64_t data_base = 8 + hdr_len;

        // Parse tensor entries: "<name>": { ... "data_offsets": [start, end] ... }
        struct Span { uint64_t off, bytes; };
        std::unordered_map<std::string, Span> spans;
        size_t pos = 0;
        while (pos < hdr.size()) {
            size_t q1 = hdr.find('"', pos);
            if (q1 == std::string::npos) break;
            size_t q2 = hdr.find('"', q1 + 1);
            if (q2 == std::string::npos) break;
            std::string key = hdr.substr(q1 + 1, q2 - q1 - 1);
            size_t colon = hdr.find(':', q2 + 1);
            if (colon == std::string::npos) break;
            size_t lb = hdr.find('{', colon);
            if (lb == std::string::npos) break;
            // Find matching '}'
            int depth_b = 1;
            size_t rb = lb + 1;
            while (rb < hdr.size() && depth_b > 0) {
                if (hdr[rb] == '{') ++depth_b;
                else if (hdr[rb] == '}') --depth_b;
                ++rb;
            }
            if (key != "__metadata__") {
                std::string body = hdr.substr(lb, rb - lb);
                size_t doff = body.find("data_offsets");
                if (doff != std::string::npos) {
                    size_t b1 = body.find('[', doff);
                    size_t comma = body.find(',', b1);
                    size_t b2 = body.find(']', comma);
                    if (b1 != std::string::npos && comma != std::string::npos && b2 != std::string::npos) {
                        uint64_t s0 = std::strtoull(body.c_str() + b1 + 1, nullptr, 10);
                        uint64_t s1 = std::strtoull(body.c_str() + comma + 1, nullptr, 10);
                        if (s1 > s0) spans[key] = {s0, s1 - s0};
                    }
                }
            }
            pos = rb;
        }

        // Read entire tensor payload into host buffer
        f.seekg(0, std::ios::end);
        const uint64_t file_size = (uint64_t) f.tellg();
        if (file_size <= data_base) {
            err = "loop_adapter: empty safetensors payload";
            return false;
        }
        const size_t payload_bytes = (size_t) (file_size - data_base);
        std::vector<uint8_t> host(payload_bytes);
        f.seekg((std::streamoff) data_base, std::ios::beg);
        f.read(reinterpret_cast<char*>(host.data()), (std::streamsize) payload_bytes);
        if (!f) {
            err = "loop_adapter: failed reading tensor payload";
            return false;
        }

        auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };

        // Auto-detect bottleneck rank (supports 128 = 22.8 MB or 256 = 45.6 MB Wide-Bridge)
        hc = 4; hidden = 2048; hc_hidden = 8192; rank = 128;
        if (auto it = spans.find("workspace_entry.entry_b_t"); it != spans.end()) {
            const size_t row_bytes = (size_t) hc_hidden * sizeof(uint16_t);
            if (it->second.bytes % row_bytes == 0) {
                const int det_r = (int) (it->second.bytes / row_bytes);
                if (det_r > 0 && det_r <= 256) rank = det_r;
            }
        }

        struct Req {
            std::string name;
            std::string fallback;
            size_t expect_bytes;
            const void** dst_ptr;
            int transpose_rows = 0;   // if > 0, transpose BF16 [transpose_rows, transpose_cols] -> [transpose_cols, transpose_rows]
            int transpose_cols = 0;
        };
        std::vector<Req> reqs;
        const size_t f32_H = (size_t) hc_hidden * sizeof(float);
        const size_t bf16_2HR = (size_t) (2 * hc_hidden) * (size_t) rank * sizeof(uint16_t);
        const size_t bf16_HR = (size_t) hc_hidden * (size_t) rank * sizeof(uint16_t);

        reqs.push_back({"workspace_entry.norm_a.weight", "", f32_H, (const void**) &norm_a_w, 0, 0});
        reqs.push_back({"workspace_entry.norm_s.weight", "", f32_H, (const void**) &norm_s_w, 0, 0});
        reqs.push_back({"workspace_entry.entry_a_t", "", bf16_2HR, (const void**) &entry_a_t, 2 * hc_hidden, rank});
        reqs.push_back({"workspace_entry.entry_b_t", "", bf16_HR, (const void**) &entry_b_t, 0, 0});

        for (int p = 1; p < depth; ++p) {
            const int pi = p - 1;
            const std::string pp = "pass." + std::to_string(p) + ".";
            reqs.push_back({pp + "workspace_entry.gs_tanh", "", f32_H, (const void**) &gs_tanh[pi], 0, 0});
            reqs.push_back({pp + "workspace_entry.gm_tanh", pp + "workspace_entry.gm", f32_H, (const void**) &gm_tanh[pi], 0, 0});
        }
        for (int m = 0; m < kLoopNumMixers; ++m) {
            const std::string mp = "mixer." + std::to_string(kLoopMixerLayers[m]) + ".";
            reqs.push_back({mp + "norm.weight", "", f32_H, (const void**) &mixer_norm_w[m], 0, 0});
            reqs.push_back({mp + "mix_a_t", "", bf16_HR, (const void**) &mix_a_t[m], hc_hidden, rank});
            reqs.push_back({mp + "mix_b_t", "", bf16_HR, (const void**) &mix_b_t[m], 0, 0});
            for (int p = 1; p < depth; ++p) {
                const int pi = p - 1;
                const std::string pmp = "pass." + std::to_string(p) + "." + mp;
                reqs.push_back({pmp + "gamma_tanh", pmp + "gamma", f32_H, (const void**) &gamma_tanh[pi][m], 0, 0});
                reqs.push_back({pmp + "one_plus_dkappa_tanh", pmp + "one_plus_dkappa", f32_H, (const void**) &one_plus_dkappa_tanh[pi][m], 0, 0});
            }
        }

        size_t total = 0;
        std::vector<Span> resolved;
        resolved.reserve(reqs.size());
        for (const auto& r : reqs) {
            auto it = spans.find(r.name);
            if (it == spans.end() && !r.fallback.empty()) it = spans.find(r.fallback);
            if (it == spans.end()) {
                err = "loop_adapter: missing tensor " + r.name;
                return false;
            }
            if (it->second.bytes != r.expect_bytes || it->second.off + it->second.bytes > payload_bytes) {
                err = "loop_adapter: unexpected size for " + r.name + " (got " + std::to_string(it->second.bytes) +
                      ", expected " + std::to_string(r.expect_bytes) + ")";
                return false;
            }
            resolved.push_back(it->second);
            total = align256(total) + r.expect_bytes;
        }
        total = align256(total);

        if (cudaMalloc(&dev_buf, total) != cudaSuccess) {
            err = "loop_adapter: cudaMalloc failed (" + std::to_string(total) + " B)";
            return false;
        }
        dev_bytes = total;
        std::vector<uint8_t> packed(total, 0);
        size_t off = 0;
        for (size_t i = 0; i < reqs.size(); ++i) {
            off = align256(off);
            if (reqs[i].transpose_rows > 0 && reqs[i].transpose_cols > 0) {
                const int R = reqs[i].transpose_rows, C = reqs[i].transpose_cols;
                const uint16_t* src = reinterpret_cast<const uint16_t*>(host.data() + resolved[i].off);
                uint16_t* dst = reinterpret_cast<uint16_t*>(packed.data() + off);
                for (int r = 0; r < R; ++r)
                    for (int c = 0; c < C; ++c)
                        dst[(size_t) c * (size_t) R + (size_t) r] = src[(size_t) r * (size_t) C + (size_t) c];
            } else {
                std::memcpy(packed.data() + off, host.data() + resolved[i].off, resolved[i].bytes);
            }
            *reqs[i].dst_ptr = (const uint8_t*) dev_buf + off;
            off += resolved[i].bytes;
        }
        if (cudaMemcpy(dev_buf, packed.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) {
            release();
            err = "loop_adapter: cudaMemcpy H2D failed";
            return false;
        }
        loaded = true;
        std::fprintf(stderr, "strata: Looped-Qwen4 adapter loaded (%s, T=%d, rank=%d, %.2f MiB VRAM, LoopCD omega=%.3f)\n",
                     path.c_str(), depth, rank, (double) total / 1048576.0, loop_cd_omega_cfg());
        return true;
    }
};

}  // namespace strata::core
