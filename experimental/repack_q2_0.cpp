// Fast multi-threaded UD-IQ4_XS (gu=23, d=12) -> MSE-optimal Q2_0 (gu=42, d=42) expert repacker for Strata.
#include "strata/artifact/dequant.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man = (man | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((man + 0x1000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((man + 0x1000u) >> 13));
}

// MSE-optimal Q2_0 block quantizer: 64 floats -> 18 bytes (fp16 d + 16 bytes of 2-bit codes c in {0..3}, val = (c-1)*d).
// Tries both positive and negative d (allowing {-d, 0, +d, +2d} and {-2|d|, -|d|, 0, +|d|}) and picks the lower L2 error.
inline void quantize_q2_0_block(const float w[64], uint8_t out[18]) {
    float s2 = 0.0f;
    for (int j = 0; j < 64; ++j) s2 += w[j] * w[j];
    if (s2 < 1e-30f) {
        std::memset(out, 0, 18);
        // c = 1 means (1-1)*0 = 0
        std::memset(out + 2, 0x55, 16);
        return;
    }
    const float rms = std::sqrt(s2 / 64.0f);
    float best_err = 1e30f;
    uint16_t best_dh = 0;
    uint8_t best_c[64];

    for (int sgn = 0; sgn < 2; ++sgn) {
        float d = (sgn == 0 ? rms : -rms);
        for (int it = 0; it < 4; ++it) {
            float num = 0.0f, den = 0.0f;
            const float inv = 1.0f / d;
            for (int j = 0; j < 64; ++j) {
                int q = (int)std::lrintf(w[j] * inv);
                if (q < -1) q = -1;
                else if (q > 2) q = 2;
                num += w[j] * (float)q;
                den += (float)(q * q);
            }
            if (den > 0.0f) d = num / den;
            if (std::fabs(d) < 1e-12f) break;
        }
        uint16_t dh = fp32_to_fp16(d);
        float dr = strata::fp16_to_fp32(dh);
        if (std::fabs(dr) < 1e-12f) continue;
        float inv = 1.0f / dr;
        float err = 0.0f;
        uint8_t cur_c[64];
        for (int j = 0; j < 64; ++j) {
            int q = (int)std::lrintf(w[j] * inv);
            if (q < -1) q = -1;
            else if (q > 2) q = 2;
            cur_c[j] = (uint8_t)(q + 1);
            float diff = w[j] - (float)q * dr;
            err += diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_dh = dh;
            std::memcpy(best_c, cur_c, 64);
        }
    }

    out[0] = (uint8_t)(best_dh & 0xFFu);
    out[1] = (uint8_t)(best_dh >> 8);
    for (int i = 0; i < 16; ++i) {
        out[2 + i] = (uint8_t)(
            (best_c[4 * i + 0] & 3u) |
            ((best_c[4 * i + 1] & 3u) << 2) |
            ((best_c[4 * i + 2] & 3u) << 4) |
            ((best_c[4 * i + 3] & 3u) << 6));
    }
}

struct LayerSpec {
    int layer;
    int gu_type;
    int d_type;
    uint64_t gate_off;
    uint64_t up_off;
    uint64_t down_off;
};

void convert_matrix_256(const uint8_t* src, int type, int n_rows, int n_cols, uint8_t* dst) {
    const int nb_src = n_cols / 256;
    const size_t b_src = (type == 23) ? 136u : 144u; // IQ4_XS=136, Q4_K=144
    const int nb_dst = n_cols / 64;
    const size_t b_dst = 18u; // Q2_0=18
    float tmp[256];
    for (int r = 0; r < n_rows; ++r) {
        const uint8_t* srow = src + (size_t)r * (size_t)nb_src * b_src;
        uint8_t* drow = dst + (size_t)r * (size_t)nb_dst * b_dst;
        for (int b = 0; b < nb_src; ++b) {
            if (type == 23) strata::dequantize_iq4_xs(srow + (size_t)b * b_src, tmp);
            else strata::dequantize_q4_K(srow + (size_t)b * b_src, tmp);
            for (int k = 0; k < 4; ++k) {
                quantize_q2_0_block(tmp + k * 64, drow + (size_t)(b * 4 + k) * b_dst);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: repack_q2_0 <gguf_shard1> <src_native_experts.txt> <dst_pack_dir> [threads]\n");
        return 1;
    }
    const std::string gguf_path = argv[1];
    const std::string src_txt = argv[2];
    const std::string dst_dir = argv[3];
    const int n_threads = (argc >= 5) ? std::max(1, std::atoi(argv[4])) : 16;

    std::vector<LayerSpec> layers;
    {
        std::ifstream f(src_txt);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", src_txt.c_str()); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            LayerSpec ls{};
            uint64_t off, blob;
            if (iss >> ls.layer >> ls.gu_type >> ls.d_type >> off >> blob >> ls.gate_off >> ls.up_off >> ls.down_off) {
                layers.push_back(ls);
            }
        }
    }
    constexpr int NE = 256;
    constexpr int N_EMBD = 2048;
    constexpr int N_FF = 512;
    constexpr size_t SRC_GU_EXP = (size_t)N_FF * (N_EMBD / 256) * 136u;   // 557,056
    constexpr size_t SRC_D_EXP  = (size_t)N_EMBD * (N_FF / 256) * 144u;   // 589,824
    constexpr size_t DST_MAT_EXP = (size_t)N_FF * (N_EMBD / 64) * 18u;    // 294,912 (same for gate, up, down!)
    constexpr size_t DST_BLOB = 3u * DST_MAT_EXP;                         // 884,736
    const uint64_t total_bytes = (uint64_t)layers.size() * NE * DST_BLOB;

    std::printf("Repacking %zu layers x %d experts -> Q2_0 (blob=%zu B, total=%.2f GiB) using %d threads...\n",
                layers.size(), NE, DST_BLOB, (double)total_bytes / (1024.0 * 1024.0 * 1024.0), n_threads);
    std::fflush(stdout);

    std::ifstream in_gguf(gguf_path, std::ios::binary);
    if (!in_gguf) { std::fprintf(stderr, "cannot open %s\n", gguf_path.c_str()); return 1; }
    std::ofstream out_bin(dst_dir + "/experts.bin", std::ios::binary);
    if (!out_bin) { std::fprintf(stderr, "cannot create %s/experts.bin\n", dst_dir.c_str()); return 1; }

    std::vector<uint8_t> gate_buf(NE * SRC_GU_EXP);
    std::vector<uint8_t> up_buf(NE * SRC_GU_EXP);
    std::vector<uint8_t> down_buf(NE * SRC_D_EXP);
    std::vector<uint8_t> dst_layer(NE * DST_BLOB);

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t li = 0; li < layers.size(); ++li) {
        const auto& ls = layers[li];
        in_gguf.seekg((std::streamoff)ls.gate_off);
        in_gguf.read((char*)gate_buf.data(), (std::streamsize)gate_buf.size());
        in_gguf.seekg((std::streamoff)ls.up_off);
        in_gguf.read((char*)up_buf.data(), (std::streamsize)up_buf.size());
        in_gguf.seekg((std::streamoff)ls.down_off);
        in_gguf.read((char*)down_buf.data(), (std::streamsize)down_buf.size());

        std::atomic<int> next_e{0};
        std::vector<std::thread> pool;
        pool.reserve((size_t)n_threads);
        for (int t = 0; t < n_threads; ++t) {
            pool.emplace_back([&]() {
                while (true) {
                    int e = next_e.fetch_add(1, std::memory_order_relaxed);
                    if (e >= NE) break;
                    uint8_t* d = dst_layer.data() + (size_t)e * DST_BLOB;
                    convert_matrix_256(gate_buf.data() + (size_t)e * SRC_GU_EXP, ls.gu_type, N_FF, N_EMBD, d);
                    convert_matrix_256(up_buf.data() + (size_t)e * SRC_GU_EXP, ls.gu_type, N_FF, N_EMBD, d + DST_MAT_EXP);
                    convert_matrix_256(down_buf.data() + (size_t)e * SRC_D_EXP, ls.d_type, N_EMBD, N_FF, d + 2 * DST_MAT_EXP);
                }
            });
        }
        for (auto& th : pool) th.join();

        out_bin.write((const char*)dst_layer.data(), (std::streamsize)dst_layer.size());
        if ((li + 1) % 10 == 0 || li + 1 == layers.size()) {
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  layer %zu/%zu done (%.1fs)\n", li + 1, layers.size(), sec);
            std::fflush(stdout);
        }
    }
    out_bin.close();

    // Write native_experts.txt for pack-q2_0 (v3 format; offsets 0 since experts.bin is used directly)
    std::ofstream ntxt(dst_dir + "/native_experts.txt");
    ntxt << "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off (n_expert 256, total "
         << total_bytes << "; MSE-optimal Q2_0 from UD-IQ4_XS)\n";
    for (size_t li = 0; li < layers.size(); ++li) {
        uint64_t layer_off = (uint64_t)li * NE * DST_BLOB;
        ntxt << layers[li].layer << " 42 42 " << layer_off << " " << DST_BLOB << " 0 0 0\n";
    }
    ntxt.close();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("DONE in %.1fs! Wrote %s/experts.bin (%.2f GiB)\n", sec, dst_dir.c_str(), (double)total_bytes / (1024.0 * 1024.0 * 1024.0));
    return 0;
}
