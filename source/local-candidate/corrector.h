#pragma once
/**
 * corrector.h — Neighborhood Correction Strategies for Learned 2D RMQ
 * ====================================================================
 *
 * After the learned model predicts (r_pred, c_pred) with Chebyshev error
 * bound φ, the true argmin is guaranteed to lie within a (2φ+1)² window
 * centered at the prediction.  These classes provide swappable strategies
 * to find that true argmin, trading storage for speed.
 *
 *   Strategy            | Extra Storage | Per-element cost | Best for
 *   --------------------|---------------|------------------|----------
 *   NoCorrector         | 0             | 1 matrix read     | ablation study
 *   SNTCorrector (ε=4)  | n² bytes      | 1 table lookup    | max speed
 *
 * Usage:
 *   #include "corrector.h"
 *
 *   // Option A: no correction table (direct scan)
 *   NoCorrector nc;
 *   nc.query(A, n, r_pred, c_pred, phi, r1, r2, c1, c2,
 *            best_r, best_c, best_val);
 *
 *   // Option B: SNT lookup table
 *   SNTCorrector sc;
 *   sc.build(A, n, 4);              // build in C++
 *   // or
 *   sc.load("data/snt.bin");        // load pre-built binary
 *   sc.query(A, n, r_pred, c_pred, phi, r1, r2, c1, c2,
 *            best_r, best_c, best_val);
 */

#include <cstdint>
#include <string>

// ================================================================
// SNT 路径计数器 (补实验2 E5, env-gated: RMQ_SNT_COUNT=1)
// 统计 SNT 查表命中 / 边界回退 / 验证回退次数。由 scheme_a.cpp 在
// load() 时设置 g_count_snt; 查询程序在每次 query 后聚合。
// ================================================================
struct SntCounters {
    uint64_t n_calls = 0;              // 进入 SNT 查询的次数 (phi ≤ ε-1 且 SNT 激活)
    uint64_t n_hits = 0;               // 查表成功且通过 ±1 验证
    uint64_t n_oob_pred = 0;           // 预测坐标越界 → 回退
    uint64_t n_boundary_fallback = 0;  // 结果点在查询矩形外 → 回退 (边界敏感路径)
    uint64_t n_verify_fallback = 0;    // ±1 邻域验证失败 → 回退
};
inline SntCounters g_snt_counters;
inline bool g_count_snt = false;

// ================================================================
// NoCorrector — direct (2φ+1)² matrix scan, zero extra storage
// ================================================================
class NoCorrector {
public:
    NoCorrector() = default;

    /// All methods are no-ops — nothing to build, load, or store.
    void   build(const float */*A*/, int /*n*/) {}
    bool   load(const std::string &/*path*/) { return true; }
    bool   save(const std::string &/*path*/) const { return true; }
    size_t storage_bytes(int /*n*/) const { return 0; }
    bool   active() const { return false; }  // never "active" — always a no-op identity
    static const char *name() { return "NoCorrector"; }

    /**
     * Scan the (2φ+1)² neighborhood of (r_pred, c_pred), constrained to
     * [r1,r2)×[c1,c2), returning the position and value of the true minimum.
     * φ 为 PHI_CERT 导出的存储证书 φ_cert = ⌈φ_q+0.5⌉, 已吸收 δq 与取整误差;
     * frozen 半径 ρ = φ_cert, 不再额外加 margin。
     */
    inline void query(const float *A, int n,
                      int r_pred, int c_pred, int phi,
                      int r1, int r2, int c1, int c2,
                      int &best_r, int &best_c, float &best_val,
                      int safety_margin = 0) const
    {
        int radius = phi + safety_margin;
        for (int dro = -radius; dro <= radius; dro++) {
            int rr = r_pred + dro;
            if (rr < r1 || rr >= r2) continue;
            int base = rr * n;
            for (int dco = -radius; dco <= radius; dco++) {
                int cc = c_pred + dco;
                if (cc < c1 || cc >= c2) continue;
                float v = A[base + cc];
                // value-lex tie-break, 与 scheme_a_plain.h / 训练标签 (行主序 lex) 一致
                if (v < best_val || (v == best_val && best_r >= 0 &&
                    (rr < best_r || (rr == best_r && cc < best_c)))) {
                    best_val = v; best_r = rr; best_c = cc;
                }
            }
        }
    }
};


// ================================================================
// SNTCorrector — Scanned Neighborhood Table, O(1) lookup
// ================================================================
// Precomputes, for every matrix position (r,c), the offset (Δr,Δc)
// to the true argmin within its ε×ε neighborhood.
//
// ε = 4 fixed (signed 4-bit per axis → 1 byte per position).
// Storage: n² bytes (16.8 MB for n=4096).
//
// Binary format (little-endian):
//   int32   n            matrix dimension
//   uint8[] table        n*n bytes, row-major
//
// SNT packing (ε=4, signed 4-bit offsets):
//   bits 0-3: Δr ∈ [-8, 7]  (decoded: (b&0x0F) - ((b&0x08)<<1))
//   bits 4-7: Δc ∈ [-8, 7]  (decoded: (b>>4)  - ((b&0x80)>>3))
// ================================================================
class SNTCorrector {
public:
    SNTCorrector() = default;
    ~SNTCorrector();

    // Non-copyable, movable
    SNTCorrector(const SNTCorrector &) = delete;
    SNTCorrector &operator=(const SNTCorrector &) = delete;
    SNTCorrector(SNTCorrector &&other) noexcept;
    SNTCorrector &operator=(SNTCorrector &&other) noexcept;

    // ---- Lifecycle ----
    void build(const float *A, int n, int eps = 4);
    bool load(const std::string &path);
    bool save(const std::string &path) const;
    void set_external(const uint8_t *ext_table, int n, int eps = 4);

    // ---- Properties ----
    bool   active() const { return table_ != nullptr; }
    int    eps()    const { return eps_; }
    size_t storage_bytes(int n) const;
    static const char *name() { return "SNTCorrector"; }

    /**
     * Query — single SNT lookup at the predicted position.
     *
     * Design:  the model was trained with θ = ε, so every rectangle
     * satisfies φ ≤ ε.  The true argmin is within ±ε of (r_pred, c_pred).
     * SNT[r_pred][c_pred] stores the precomputed offset to that argmin.
     * One lookup → offset → read matrix → done.  Zero scanning.
     *
     * Float16 safety: model weights are float16 (C++ loads as float32 but
     * values have ~1-2 px lower precision than training φ computation).
     * We verify the SNT result with a ±1 neighbourhood check.  If a
     * neighbour is smaller, float16 noise may have shifted the prediction
     * and the SNT result is unreliable → return false for caller to fall back.
     *
     * Returns true if the SNT result passes verification, false otherwise.
     */
    inline bool query(const float *A, int /*n*/,
                      int r_pred, int c_pred, int /*phi*/,
                      int r1, int r2, int c1, int c2,
                      int &best_r, int &best_c, float &best_val,
                      int /*safety_margin*/ = 0) const
    {
        if (g_count_snt) g_snt_counters.n_calls++;
        if (!table_) return false;

        // Single lookup at the predicted position
        if (r_pred < 0 || r_pred >= n_) { if (g_count_snt) g_snt_counters.n_oob_pred++; return false; }
        if (c_pred < 0 || c_pred >= n_) { if (g_count_snt) g_snt_counters.n_oob_pred++; return false; }

        uint8_t packed = table_[r_pred * n_ + c_pred];
        int dr, dc;  decode(packed, dr, dc);
        int fr = r_pred + dr, fc = c_pred + dc;
        if (fr < 0) fr = 0; if (fr >= n_) fr = n_ - 1;
        if (fc < 0) fc = 0; if (fc >= n_) fc = n_ - 1;
        if (fr < r1 || fr >= r2 || fc < c1 || fc >= c2) {
            if (g_count_snt) g_snt_counters.n_boundary_fallback++;
            return false;
        }

        float v = A[fr * n_ + fc];

        // Float16 verification: check ±1 neighbours of the result.
        // If any neighbour is strictly smaller, the SNT result is unreliable.
        int r_nbr_min = (fr - 1 >= r1) ? fr - 1 : fr;
        int r_nbr_max = (fr + 1 < r2)  ? fr + 1 : fr;
        int c_nbr_min = (fc - 1 >= c1) ? fc - 1 : fc;
        int c_nbr_max = (fc + 1 < c2)  ? fc + 1 : fc;
        for (int nr = r_nbr_min; nr <= r_nbr_max; nr++) {
            int base_nr = nr * n_;
            for (int nc = c_nbr_min; nc <= c_nbr_max; nc++) {
                if (A[base_nr + nc] < v) {
                    if (g_count_snt) g_snt_counters.n_verify_fallback++;
                    return false;   // SNT missed → fallback
                }
            }
        }
        if (g_count_snt) g_snt_counters.n_hits++;

        // value-lex tie-break, 与 scheme_a_plain.h / 训练标签 (行主序 lex) 一致
        if (v < best_val || (v == best_val && best_r >= 0 &&
            (fr < best_r || (fr == best_r && fc < best_c)))) {
            best_val = v; best_r = fr; best_c = fc;
        }
        return true;
    }

private:
    int n_ = 0;
    int eps_ = 4;
    uint8_t *table_ = nullptr;
    bool owned_ = false;

    // 8-bit pack / unpack  (hot path → inline in header)
    static inline uint8_t pack(int dr, int dc) {
        if (dr < -8) dr = -8; if (dr > 7) dr = 7;
        if (dc < -8) dc = -8; if (dc > 7) dc = 7;
        return uint8_t(dr & 0x0F) | uint8_t(dc & 0x0F) << 4;
    }
    static inline void decode(uint8_t packed, int &dr, int &dc) {
        dr = (packed & 0x0F) - ((packed & 0x08) << 1);
        dc = (packed >> 4)  - ((packed & 0x80) >> 3);
    }
};
