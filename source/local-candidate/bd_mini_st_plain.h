#pragma once
/**
 * bd_mini_st_plain.h — Block Decomposition + mini Sparse Table (B=32)
 * =====================================================================
 * Self-contained header-only.  Include + build() + query().  That's it.
 *
 * Algorithm: divide n×n matrix into B×B blocks, store each block's argmin,
 *            build a mini 2D Sparse Table over block minima.  Query splits
 *            the rectangle into partial rows/cols (brute-force scanned) +
 *            full blocks (O(1) ST lookup).
 *
 * Space:  O((n/B)² log(n/B))  (~0.4 MB for n=4096, B=32)
 * Time:   O(B · perimeter + log(blocks))  (practical: 1-100 µs)
 *
 * Usage:
 *   #include "bd_mini_st_plain.h"
 *   BDminiSTPlain bd;
 *   bd.build(matrix, 4096, 32);
 *   auto r = bd.query(matrix, r1, r2, c1, c2);
 */

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

class BDminiSTPlain {
public:
    int n = 0, B = 32, nb = 0;
    std::vector<int32_t> block_min_pos;              // [nb*nb]
    std::vector<std::vector<int32_t>> st_levels;     // ST pyramid

    // ---- Build from matrix ----
    void build(const float *A, int n_, int B_ = 32) {
        n = n_; B = B_;
        nb = (n + B - 1) / B;

        // 1. Block minima
        block_min_pos.resize(nb * nb);
        for (int bi = 0; bi < nb; bi++) {
            int r_start = bi * B;
            int r_end   = std::min(r_start + B, n);
            for (int bj = 0; bj < nb; bj++) {
                int c_start = bj * B;
                int c_end   = std::min(c_start + B, n);
                float best_val = std::numeric_limits<float>::infinity();
                int   best_r = -1, best_c = -1;
                for (int r = r_start; r < r_end; r++) {
                    int base = r * n;
                    for (int c = c_start; c < c_end; c++) {
                        float v = A[base + c];
                        if (v < best_val) { best_val = v; best_r = r; best_c = c; }
                    }
                }
                block_min_pos[bi * nb + bj] = best_r * n + best_c;
            }
        }

        // 2. Mini 2D Sparse Table
        // level k stores argmin for 2^k × 2^k block-ranges
        int max_k = 0;
        while ((1 << (max_k + 1)) <= nb) max_k++;
        st_levels.resize(max_k + 1);

        // Level 0: 1×1 = block_min_pos
        st_levels[0].resize(nb * nb);
        for (int i = 0; i < nb; i++)
            for (int j = 0; j < nb; j++)
                st_levels[0][i * nb + j] = block_min_pos[i * nb + j];

        // Levels 1..max_k: 2×2 merge from previous level
        for (int k = 1; k <= max_k; k++) {
            int size = 1 << k;
            int rows = nb - size + 1, cols = nb - size + 1;
            if (rows <= 0 || cols <= 0) continue;
            st_levels[k].resize(rows * cols);

            int prev_size = 1 << (k - 1);
            int prev_cols = nb - prev_size + 1;
            auto &prev = st_levels[k - 1];

            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                    float best_val = std::numeric_limits<float>::infinity();
                    int   best_pos = -1;
                    for (int di = 0; di < 2; di++) {
                        for (int dj = 0; dj < 2; dj++) {
                            int pi = i + di * prev_size;
                            int pj = j + dj * prev_size;
                            int pos = prev[pi * prev_cols + pj];
                            int gr = pos / n, gc = pos % n;
                            float v = A[gr * n + gc];
                            if (v < best_val) { best_val = v; best_pos = pos; }
                        }
                    }
                    st_levels[k][i * cols + j] = best_pos;
                }
            }
        }

        std::printf("  BDminiSTPlain: n=%d B=%d nb=%d levels=%zu (%.1f KB)\n",
                    n, B, nb, st_levels.size(), index_bytes() / 1e3);
    }

    // ---- Storage (bytes) ----
    size_t index_bytes() const {
        size_t t = block_min_pos.size() * sizeof(int32_t);
        for (auto &lv : st_levels) t += lv.size() * sizeof(int32_t);
        return t;
    }

    // ---- Query ----
    struct Result { int r, c; float val; };
    Result query(const float *A, int r1, int r2, int c1, int c2) const;

private:
    // 1D range into powers of 2
    static void decomp_1d(int l, int r, std::vector<std::pair<int,int>> &out) {
        while (l < r) {
            int k = 0;
            while ((1 << (k + 1)) <= r - l) k++;
            out.push_back({l, k});
            l += (1 << k);
        }
    }

    // ST query over block range
    bool query_blocks_st(const float *A, int br1, int br2, int bc1, int bc2,
                         int r1, int r2, int c1, int c2,
                         int &best_r, int &best_c, float &best_val) const {
        std::vector<std::pair<int,int>> row_ints, col_ints;
        decomp_1d(br1, br2, row_ints);
        decomp_1d(bc1, bc2, col_ints);

        bool found = false;
        for (auto &ri : row_ints) {
            int r_start = ri.first, k_r = ri.second;
            int size_r = 1 << k_r;
            for (auto &ci : col_ints) {
                int c_start = ci.first, k_c = ci.second;
                int size_c = 1 << k_c;
                int k_min = (k_r <= k_c) ? k_r : k_c;
                int size_min = 1 << k_min;
                auto &level = st_levels[k_min];
                int lev_cols = nb - size_min + 1;

                if (k_r <= k_c) {
                    int n_squares = size_c / size_min;
                    for (int si = 0; si < n_squares; si++) {
                        int sq_c = c_start + si * size_min;
                        if (sq_c + size_min <= nb && r_start + size_min <= nb) {
                            int pos = level[r_start * lev_cols + sq_c];
                            int gr = pos / n, gc = pos % n;
                            if (gr >= r1 && gr < r2 && gc >= c1 && gc < c2) {
                                float v = A[pos];
                                if (v < best_val) {
                                    best_val = v; best_r = gr; best_c = gc;
                                    found = true;
                                }
                            }
                        }
                    }
                } else {
                    int n_squares = size_r / size_min;
                    for (int si = 0; si < n_squares; si++) {
                        int sq_r = r_start + si * size_min;
                        if (sq_r + size_min <= nb && c_start + size_min <= nb) {
                            int pos = level[sq_r * lev_cols + c_start];
                            int gr = pos / n, gc = pos % n;
                            if (gr >= r1 && gr < r2 && gc >= c1 && gc < c2) {
                                float v = A[pos];
                                if (v < best_val) {
                                    best_val = v; best_r = gr; best_c = gc;
                                    found = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        return found;
    }
};


// ================================================================
// BDminiSTPlain::query  (inline)
// ================================================================
inline BDminiSTPlain::Result BDminiSTPlain::query(
    const float *A, int r1, int r2, int c1, int c2) const {

    auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    int br1_full = (r1 % B == 0) ? r1 / B : ceil_div(r1, B);
    int br2_full = r2 / B;
    int bc1_full = (c1 % B == 0) ? c1 / B : ceil_div(c1, B);
    int bc2_full = c2 / B;

    float best_val = std::numeric_limits<float>::infinity();
    int best_r = -1, best_c = -1;

    auto check_region = [&](int sr1, int sr2, int sc1, int sc2) {
        if (sr2 <= sr1 || sc2 <= sc1) return;
        for (int r = sr1; r < sr2; r++) {
            int base = r * n;
            for (int c = sc1; c < sc2; c++) {
                float v = A[base + c];
                if (v < best_val) { best_val = v; best_r = r; best_c = c; }
            }
        }
    };

    // Top partial row
    if (r1 < br1_full * B)
        check_region(r1, std::min(br1_full * B, r2), c1, c2);
    // Bottom partial row
    if (r2 > br2_full * B)
        check_region(std::max(br2_full * B, r1), r2, c1, c2);

    // Left/right partial columns (between top and bottom full rows)
    if (br1_full < br2_full) {
        int sr1 = br1_full * B, sr2 = br2_full * B;
        if (c1 < bc1_full * B)
            check_region(sr1, sr2, c1, std::min(bc1_full * B, c2));
        if (c2 > bc2_full * B)
            check_region(sr1, sr2, std::max(bc2_full * B, c1), c2);
    }

    // Full blocks: mini ST
    if (br1_full < br2_full && bc1_full < bc2_full)
        query_blocks_st(A, br1_full, br2_full, bc1_full, bc2_full,
                        r1, r2, c1, c2, best_r, best_c, best_val);

    // Fallback
    if (best_r < 0) {
        for (int r = r1; r < r2; r++) {
            int base = r * n;
            for (int c = c1; c < c2; c++) {
                float v = A[base + c];
                if (v < best_val) { best_val = v; best_r = r; best_c = c; }
            }
        }
    }
    return {best_r, best_c, best_val};
}
