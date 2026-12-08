#pragma once
/**
 * scheme_a_plain.h — Learned 2D RMQ (Scheme A, G0 grid, no CDF, no SNT)
 * =========================================================================
 * Minimal self-contained header.  Include this and call query().  That's it.
 *
 * What's inside:
 *   - G0=256 seed-grid greedy piecewise linear-plane models
 *   - direct (2φ+1)² neighbourhood scan for correction (no lookup table)
 *   - no CDF, no SNT, no external dependencies beyond the .bin model file
 *
 * Model file format (little-endian, produced by export_binaries.py):
 *   int32   num_scales
 *   per scale:
 *     int32   s             square size (power of 2)
 *     int32   K             number of rectangles for this scale
 *     int32   G             seed-grid resolution (256)
 *     float32 cell_h        input-space cell height
 *     float32 cell_w        input-space cell width
 *     int16[G*G] W_ptr      rectangle id per grid cell (-1 = poison)
 *     float32[K*3*2] W      model weights (row-major, f32)
 *     uint8[K]  phi         Chebyshev error bound per rectangle
 *     uint8[K*4] bounds     gi_min, gi_max-1, gj_min, gj_max-1
 *
 * Usage:
 *   #include "scheme_a_plain.h"
 *   SchemeAPlain sa;
 *   sa.load("data/models_theta4.bin");
 *   auto r = sa.query(matrix_data, r1, r2, c1, c2);
 *   // r.r, r.c, r.val
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

// ================================================================
// 查询侧计数器 (补实验2 E1/E8/E9, env-gated: RMQ_COUNT_SCAN=1)
// 每次 query() 开头清零, 程序在每次 query() 后拷贝聚合。
// 关闭时仅一个可预测分支, 计时开销 < 1%。
// ================================================================
struct ScanCountersPlain {
    uint64_t n_squares = 0;         // decompose 产生的总方块数
    uint64_t n_learned = 0;         // 走模型预测的方块数
    uint64_t n_poison_scans = 0;    // W_ptr=-1 触发整块扫描的方块数
    uint64_t n_poison_cells = 0;    // poison 整块扫描的像素数
    uint64_t n_residual_cells = 0;  // 残差暴力扫描像素数
    uint64_t n_learned_cells = 0;   // 邻域扫描像素数 (边界裁剪后)
    uint64_t n_fallback_cells = 0;  // best_r<0 兜底全扫描像素数
};
inline ScanCountersPlain g_scan_counters_plain;
inline bool g_count_scan_plain = false;

// ================================================================
// Compressed Scale Model
// ================================================================
struct ScaleModelPlain {
    int s = 0, K = 0, G = 0;
    float cell_h = 0, cell_w = 0;
    std::vector<int16_t> W_ptr;    // [G*G], -1 = poison
    std::vector<float>   W;        // [K*3*2] row-major, f32
    std::vector<uint8_t> phi;      // [K]
    std::vector<uint8_t> bounds;   // [K*4]

    // 禁 FMA 收缩 (见 rmq_scale_model.h 同款注释): 点积必须与 φ 证书计算
    // (export/审计的 torch/numpy f32 逐元素链) 逐位一致, 保住 ⌈φ_q+0.5⌉ 余量。
#pragma STDC FP_CONTRACT OFF
    inline void predict(int sq_r, int sq_c,
                        int &r_pred, int &c_pred, int &out_phi) const {
        int gi = int(float(sq_r) / cell_h);
        int gj = int(float(sq_c) / cell_w);
        gi = std::max(0, std::min(G - 1, gi));
        gj = std::max(0, std::min(G - 1, gj));

        int rid = W_ptr[gi * G + gj];
        if (rid < 0) { out_phi = -1; return; }

        int b0 = bounds[rid * 4 + 0];
        int b1 = bounds[rid * 4 + 1] + 1;
        int b2 = bounds[rid * 4 + 2];
        int b3 = bounds[rid * 4 + 3] + 1;

        float r0 = float(b0) * cell_h;
        float Lr = std::max(float(b1 - b0) * cell_h, 1.0f);
        float c0 = float(b2) * cell_w;
        float Lc = std::max(float(b3 - b2) * cell_w, 1.0f);

        float rn = (float(sq_r) - r0) / Lr;
        float cn = (float(sq_c) - c0) / Lc;

        // 修复 P0: W 磁盘布局为 [K,3,2] C-order interleaved,
        // 每 rect = [r_i,c_i, r_sr,c_sr, r_sc,c_sc] (与 export_binaries.py 一致)
        const float *w = &W[rid * 6];
        r_pred = int(w[0] + w[2] * rn + w[4] * cn + 0.5f);
        c_pred = int(w[1] + w[3] * rn + w[5] * cn + 0.5f);
        out_phi = int(phi[rid]);
    }
};


// ================================================================
// SchemeAPlain — G0 grid, no CDF, no SNT, direct-scan correction
// ================================================================
class SchemeAPlain {
public:
    int n = 0;
    std::map<int, ScaleModelPlain> models;

    SchemeAPlain() = default;

    bool load(const std::string &path) {
        g_count_scan_plain = (std::getenv("RMQ_COUNT_SCAN") != nullptr);
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "SchemeAPlain: cannot open %s\n", path.c_str()); return false; }

        auto read_i32 = [&]() { int32_t v; f.read((char*)&v, 4); return v; };
        auto read_f32 = [&]() { float v; f.read((char*)&v, 4); return v; };

        int num_scales = read_i32();
        for (int i = 0; i < num_scales; i++) {
            ScaleModelPlain m;
            m.s = read_i32(); m.K = read_i32(); m.G = read_i32();
            m.cell_h = read_f32(); m.cell_w = read_f32();

            int G2 = m.G * m.G;
            m.W_ptr.resize(G2);
            for (int j = 0; j < G2; j++) { int16_t v; f.read((char*)&v, 2); m.W_ptr[j] = v; }

            int w_sz = m.K * 6;
            m.W.resize(w_sz);
            f.read((char*)m.W.data(), w_sz * sizeof(float));

            m.phi.resize(m.K);
            f.read((char*)m.phi.data(), m.K);

            m.bounds.resize(m.K * 4);
            f.read((char*)m.bounds.data(), m.K * 4);

            models[m.s] = std::move(m);
        }

        // Auto-detect n from the first scale: cell_h = (n - s + 1) / G
        if (n == 0 && !models.empty()) {
            auto &m = models.begin()->second;
            n = int(float(m.cell_h) * float(m.G) + 0.5f) + m.s - 1;
        }

        std::printf("  SchemeAPlain: %d scales, n=%d\n", (int)models.size(), n);
        return true;
    }

    void set_matrix_size(int n_) { n = n_; }

    size_t index_bytes() const {
        size_t t = 0;
        for (auto &kv : models) {
            auto &m = kv.second;
            t += m.W_ptr.size() * sizeof(int16_t);
            t += m.W.size() * sizeof(float);
            t += m.phi.size() * sizeof(uint8_t);
            t += m.bounds.size() * sizeof(uint8_t);
        }
        return t;
    }

    struct Result { int r, c; float val; };
    Result query(const float *A, int r1, int r2, int c1, int c2) const;

private:
    struct Square { int r, c, s, h, w; };
    // max_s: 本次分解允许的最大尺度 (poison 递归兜底用 — 必须严格小于
    // 触发递归的方块尺度, 保证递归终止; 顶层查询调用用默认 INT_MAX)。
    void decompose(int r1, int r2, int c1, int c2,
                   std::vector<Square> &out,
                   int max_s = std::numeric_limits<int>::max()) const {
        int h = r2 - r1, w = c2 - c1;
        if (h <= 0 || w <= 0) return;
        int best_s = 0;
        for (auto &kv : models) {
            int s = kv.first;
            if (s <= std::min(h, w) && s < max_s && s > best_s) best_s = s;
        }
        if (best_s == 0) { out.push_back({r1, c1, 0, h, w}); return; }
        int s = best_s;
        int nr = h / s, nc = w / s;
        for (int ri = 0; ri < nr; ri++)
            for (int ci = 0; ci < nc; ci++)
                out.push_back({r1 + ri * s, c1 + ci * s, s, s, s});
        int rem_w = w % s;
        if (rem_w > 0) decompose(r1, r1 + nr * s, c1 + nc * s, c2, out, max_s);
        int rem_h = h % s;
        if (rem_h > 0) decompose(r1 + nr * s, r2, c1, c2, out, max_s);
    }
};


// ================================================================
// SchemeAPlain::query  (inline for header-only)
// ================================================================
inline SchemeAPlain::Result SchemeAPlain::query(
    const float *A, int r1, int r2, int c1, int c2) const {

    std::vector<Square> squares;
    decompose(r1, r2, c1, c2, squares);

    g_scan_counters_plain = ScanCountersPlain();  // 每查询清零
    g_scan_counters_plain.n_squares = squares.size();

    float best_val = std::numeric_limits<float>::infinity();
    int best_r = -1, best_c = -1;

    // 索引循环而非 range-for: poison 递归兜底会向 squares 追加方块
    // (vector 在迭代中增长, range-for 的 end 失效是 UB)。
    for (size_t qi = 0; qi < squares.size(); qi++) {
        auto &sq = squares[qi];
        if (sq.s <= 0) {
            if (g_count_scan_plain) g_scan_counters_plain.n_residual_cells += (uint64_t)sq.h * (uint64_t)sq.w;
            for (int r = sq.r; r < sq.r + sq.h; r++) {
                int base = r * n;
                for (int c = sq.c; c < sq.c + sq.w; c++) {
                    float v = A[base + c];
                    if (v < best_val || (v == best_val && best_r >= 0 &&
                        (r < best_r || (r == best_r && c < best_c)))) {
                        best_val = v; best_r = r; best_c = c;
                    }
                }
            }
            continue;
        }

        auto it = models.find(sq.s);
        if (it == models.end()) continue;

        int r_pred, c_pred, phi;
        it->second.predict(sq.r, sq.c, r_pred, c_pred, phi);

        if (phi < 0) {
            // 未覆盖格 (W_ptr=-1, 饱和守卫置 poison): 不再整块 s² 暴力
            // (s=2048 → 4.2M 像素 → ms 级), 递归用更小尺度模型分解 —
            // s≤128 从无饱和, 必有有效模型兜底; 最坏到底 best_s=0 →
            // 暴力该 16×16 残块 (≤256 像素)。覆盖不变式与顶层 decompose
            // 相同 (整除铺满 + 余料递归, 子方块恰为原方块), 不能 skip。
            if (g_count_scan_plain) g_scan_counters_plain.n_poison_scans++;
            decompose(sq.r, sq.r + sq.s, sq.c, sq.c + sq.s, squares, sq.s);
            continue;
        }

        int radius = phi;
        // 证书扫描 vs 整块暴力取小者: (2φ+1)² > s² 时证书扫描反而比暴力贵
        // (如 s=128 且 φ≥64), 直接暴力该 s×s 正方形 — 正确性等价 (正方形
        // ⊆ 查询, 暴力必覆盖其真实 argmin), 且保证每方块 ≤ s² 次访问。
        if ((long long)(2 * radius + 1) * (2 * radius + 1) >
            (long long)sq.s * (long long)sq.s) {
            if (g_count_scan_plain) {
                g_scan_counters_plain.n_poison_scans++;
                g_scan_counters_plain.n_poison_cells += (uint64_t)sq.s * (uint64_t)sq.s;
            }
            for (int r = sq.r; r < sq.r + sq.s; r++) {
                int base = r * n;
                for (int c = sq.c; c < sq.c + sq.s; c++) {
                    float v = A[base + c];
                    if (v < best_val || (v == best_val && best_r >= 0 &&
                        (r < best_r || (r == best_r && c < best_c)))) {
                        best_val = v; best_r = r; best_c = c;
                    }
                }
            }
            continue;
        }

        if (g_count_scan_plain) g_scan_counters_plain.n_learned++;
        for (int dro = -radius; dro <= radius; dro++) {
            int rr = r_pred + dro;
            if (rr < r1 || rr >= r2) continue;
            int base = rr * n;
            for (int dco = -radius; dco <= radius; dco++) {
                int cc = c_pred + dco;
                if (cc < c1 || cc >= c2) continue;
                if (g_count_scan_plain) g_scan_counters_plain.n_learned_cells++;
                float v = A[base + cc];
                if (v < best_val || (v == best_val && best_r >= 0 &&
                    (rr < best_r || (rr == best_r && cc < best_c)))) {
                    best_val = v; best_r = rr; best_c = cc;
                }
            }
        }
    }

    if (best_r < 0) {
        if (g_count_scan_plain)
            g_scan_counters_plain.n_fallback_cells += (uint64_t)(r2 - r1) * (uint64_t)(c2 - c1);
        best_val = std::numeric_limits<float>::infinity();
        for (int r = r1; r < r2; r++) {
            int base = r * n;
            for (int c = c1; c < c2; c++) {
                float v = A[base + c];
                if (v < best_val || (v == best_val && best_r >= 0 &&
                    (r < best_r || (r == best_r && c < best_c)))) {
                    best_val = v; best_r = r; best_c = c;
                }
            }
        }
    }
    return {best_r, best_c, best_val};
}
