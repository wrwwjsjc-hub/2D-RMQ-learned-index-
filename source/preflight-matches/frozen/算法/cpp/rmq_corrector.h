/**
 * rmq_corrector.h — 邻域修正策略 (Neighborhood Correction Strategies)
 * =======================================================================
 * 在模型预测 (r_pred, c_pred, φ) 之后, 用不同策略找到真正的 argmin。
 *
 *   NoCorrector      — 直接扫描 (2φ+1)² 矩阵, 0 额外存储
 *   SNTCorrector     — SNT 查表, ε=4, n² bytes 存储
 *
 * SNT packing (ε=4):
 *   bits 0-3 = Δr ∈ [-8, 7]   (decode: (b&0x0F) - ((b&0x08)<<1))
 *   bits 4-7 = Δc ∈ [-8, 7]   (decode: (b>>4)  - ((b&0x80)>>3))
 */

#pragma once

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

#include "rmq_common.h"

// ================================================================
// NoCorrector — 直接扫描 (2φ+1)² 矩阵, 零额外存储
// ================================================================
class NoCorrector {
public:
    NoCorrector() = default;

    static const char *name() { return "NoCorrector"; }
    size_t storage_bytes(int /*n*/) const { return 0; }

    /// 在预测点周围 (2φ+1)² 窗口内直接扫描矩阵。
    /// φ 为存储证书 φ_cert (PHI_CERT=1), 已吸收 δq 与取整误差, 不再额外加 margin。
    inline void scan(const float *A, int n,
                     int r_pred, int c_pred, int phi,
                     int r1, int r2, int c1, int c2,
                     int &best_r, int &best_c, float &best_val,
                     int safety_margin = 0) const {
        int radius = phi + safety_margin;
        for (int dro = -radius; dro <= radius; dro++) {
            int rr = r_pred + dro;
            if (rr < r1 || rr >= r2) continue;
            int base = rr * n;
            for (int dco = -radius; dco <= radius; dco++) {
                int cc = c_pred + dco;
                if (cc < c1 || cc >= c2) continue;
                float v = A[base + cc];
                if (better_candidate(v, rr, cc, best_val, best_r, best_c)) {
                    best_val = v; best_r = rr; best_c = cc;
                }
            }
        }
    }
};


// ================================================================
// SNTCorrector — Scanned Neighborhood Table, n² bytes
// ================================================================
class SNTCorrector {
public:
    SNTCorrector() = default;
    ~SNTCorrector() { if (owned_) delete[] table_; }

    // 不可拷贝
    SNTCorrector(const SNTCorrector &) = delete;
    SNTCorrector &operator=(const SNTCorrector &) = delete;

    // 可移动
    SNTCorrector(SNTCorrector &&o) noexcept
        : n_(o.n_), eps_(o.eps_), table_(o.table_), owned_(o.owned_) {
        o.table_ = nullptr; o.owned_ = false;
    }

    static const char *name() { return "SNTCorrector"; }
    bool   active() const { return table_ != nullptr; }
    int    eps()    const { return eps_; }
    size_t storage_bytes(int n) const { return active() ? (size_t)n * n : 0; }

    // ---- 从 .bin 加载 ----
    bool load(const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "SNT: cannot open %s\n", path.c_str()); return false; }
        n_   = read_i32(f);
        eps_ = 4;
        table_ = new uint8_t[(size_t)n_ * n_];
        f.read(reinterpret_cast<char *>(table_), (size_t)n_ * n_);
        owned_ = true;
        std::printf("  SNT: %dx%d loaded (%.1f MB)\n", n_, n_, storage_bytes(n_)/1e6);
        return true;
    }

    // ---- O(1) 单次查表 ----
    inline bool lookup(const float *A,
                       int r_pred, int c_pred,
                       int r1, int r2, int c1, int c2,
                       int &best_r, int &best_c, float &best_val) const {
        if (!table_) return false;
        if (r_pred < 0 || r_pred >= n_) return false;
        if (c_pred < 0 || c_pred >= n_) return false;

        uint8_t packed = table_[r_pred * n_ + c_pred];
        int dr, dc;
        decode(packed, dr, dc);

        int fr = r_pred + dr, fc = c_pred + dc;
        if (fr < 0) fr = 0; if (fr >= n_) fr = n_ - 1;
        if (fc < 0) fc = 0; if (fc >= n_) fc = n_ - 1;
        if (fr < r1 || fr >= r2 || fc < c1 || fc >= c2) return false;

        float v = A[fr * n_ + fc];

        // float16 安全校验: ±1 邻域
        int rnb_min = (fr - 1 >= r1) ? fr - 1 : fr;
        int rnb_max = (fr + 1 < r2)  ? fr + 1 : fr;
        int cnb_min = (fc - 1 >= c1) ? fc - 1 : fc;
        int cnb_max = (fc + 1 < c2)  ? fc + 1 : fc;
        for (int nr = rnb_min; nr <= rnb_max; nr++) {
            int base_nr = nr * n_;
            for (int nc = cnb_min; nc <= cnb_max; nc++) {
                if (A[base_nr + nc] < v) return false;   // SNT 不可靠
            }
        }

        if (better_candidate(v, fr, fc, best_val, best_r, best_c)) {
            best_val = v; best_r = fr; best_c = fc;
        }
        return true;
    }

private:
    int n_ = 0, eps_ = 4;
    uint8_t *table_ = nullptr;
    bool owned_ = false;

    static inline void decode(uint8_t packed, int &dr, int &dc) {
        dr = (packed & 0x0F) - ((packed & 0x08) << 1);
        dc = (packed >> 4)  - ((packed & 0x80) >> 3);
    }
};
