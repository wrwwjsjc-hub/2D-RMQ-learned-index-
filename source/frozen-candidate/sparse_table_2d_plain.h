#pragma once
/**
 * sparse_table_2d_plain.h — Full 2D Sparse Table (classic O(1) RMQ upper bound)
 * ==============================================================================
 * Self-contained header-only.  Include + build() + query().  That's it.
 *
 * Algorithm: precompute argmin for all 2^k × 2^k windows in a pyramid.
 *            Query: 1D power-of-2 decomposition in both dimensions,
 *            then O(1) lookup per decomposed square.
 *
 * Space:  O(n² log n)  (~694 MB for n=4096)
 * Time:   O(log n) decomposed squares, each O(1)
 *
 * Usage:
 *   #include "sparse_table_2d_plain.h"
 *   SparseTable2DPlain st;
 *   st.build(matrix, 4096);
 *   auto r = st.query(matrix, r1, r2, c1, c2);
 */

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

class SparseTable2DPlain {
public:
    int n = 0;

    // levels[k] has shape (n - 2^k + 1) × (n - 2^k + 1)
    // stores packed positions (r*n + c) as int32
    std::vector<std::vector<int32_t>> levels;
    std::vector<int> level_rows;
    std::vector<int> level_cols;

    // ---- Build from matrix ----
    void build(const float *A, int n_) {
        n = n_;
        int num_levels = 0;
        for (int k = 0; ; k++) {
            int sz = n - (1 << k) + 1;
            if (sz <= 0) break;
            num_levels++;
        }

        std::printf("  Building 2D Sparse Table (%d levels, ~%.0f MB)...\n",
                    num_levels, (double)n * n * num_levels * 4 / 1e6 * 0.5);

        levels.resize(num_levels);
        level_rows.resize(num_levels);
        level_cols.resize(num_levels);

        // Level 0: 1×1 windows — each cell is its own argmin
        {
            int sz = n;
            levels[0].resize(sz * sz);
            level_rows[0] = sz;
            level_cols[0] = sz;
            for (int r = 0; r < sz; r++) {
                int base_out = r * sz;
                int base_in  = r * n;
                for (int c = 0; c < sz; c++) {
                    levels[0][base_out + c] = base_in + c;  // r*n + c
                }
            }
        }

        // Higher levels: merge 4 sub-squares from previous level
        for (int k = 1; k < num_levels; k++) {
            int half = 1 << (k - 1);
            int sz = n - (1 << k) + 1;
            auto &prev = levels[k - 1];
            int prev_sz = level_rows[k - 1];

            levels[k].resize(sz * sz);
            level_rows[k] = sz;
            level_cols[k] = sz;

            for (int r = 0; r < sz; r++) {
                int base_out = r * sz;
                int r0 = r, r1 = r + half;
                int base0 = r0 * prev_sz;
                int base1 = r1 * prev_sz;
                for (int c = 0; c < sz; c++) {
                    int c0 = c, c1 = c + half;

                    int p0 = prev[base0 + c0];  // top-left
                    int p1 = prev[base0 + c1];  // top-right
                    int p2 = prev[base1 + c0];  // bottom-left
                    int p3 = prev[base1 + c1];  // bottom-right

                    float v0 = A[p0], v1 = A[p1], v2 = A[p2], v3 = A[p3];

                    int best_pos = p0; float best_val = v0;
                    if (v1 < best_val) { best_val = v1; best_pos = p1; }
                    if (v2 < best_val) { best_val = v2; best_pos = p2; }
                    if (v3 < best_val) { best_val = v3; best_pos = p3; }

                    levels[k][base_out + c] = best_pos;
                }
            }
        }

        std::printf("  SparseTable2DPlain: n=%d levels=%zu (%.1f MB)\n",
                    n, levels.size(), index_bytes() / 1e6);
    }

    // ---- Storage (bytes) ----
    size_t index_bytes() const {
        size_t total = 0;
        for (auto &lev : levels) total += lev.size() * sizeof(int32_t);
        return total;
    }

    // ---- Query ----
    struct Result { int r, c; float val; };
    Result query(const float *A, int r1, int r2, int c1, int c2) const;

private:
    // 1D range decomposition into powers of 2
    static void decomp_1d(int l, int r, std::vector<std::pair<int, int>> &out) {
        while (l < r) {
            int k = 0;
            while ((1 << (k + 1)) <= r - l) k++;
            out.push_back({l, k});
            l += (1 << k);
        }
    }
};

// ================================================================
// SparseTable2DPlain::query  (inline)
// ================================================================
inline SparseTable2DPlain::Result SparseTable2DPlain::query(
    const float *A, int r1, int r2, int c1, int c2) const {

    std::vector<std::pair<int, int>> row_ints, col_ints;
    decomp_1d(r1, r2, row_ints);
    decomp_1d(c1, c2, col_ints);

    float best_val = std::numeric_limits<float>::infinity();
    int best_r = -1, best_c = -1;

    for (auto &ri : row_ints) {
        int r_start = ri.first, k_r = ri.second;
        int size_r = 1 << k_r;
        for (auto &ci : col_ints) {
            int c_start = ci.first, k_c = ci.second;
            int size_c = 1 << k_c;

            // Square with size 2^k × 2^k where k = min(k_r, k_c)
            int k_min = (k_r <= k_c) ? k_r : k_c;
            int size_min = 1 << k_min;
            auto &level = levels[k_min];
            int lev_cols = level_cols[k_min];

            if (k_r <= k_c) {
                // Row determines size: slide in column direction
                int n_squares = size_c / size_min;
                for (int si = 0; si < n_squares; si++) {
                    int sq_c = c_start + si * size_min;
                    if (sq_c + size_min <= n && r_start + size_min <= n) {
                        int pos = level[r_start * lev_cols + sq_c];
                        int gr = pos / n, gc = pos % n;
                        if (gr >= r1 && gr < r2 && gc >= c1 && gc < c2) {
                            float v = A[pos];
                            if (v < best_val) {
                                best_val = v; best_r = gr; best_c = gc;
                            }
                        }
                    }
                }
            } else {
                // Column determines size: slide in row direction
                int n_squares = size_r / size_min;
                for (int si = 0; si < n_squares; si++) {
                    int sq_r = r_start + si * size_min;
                    if (sq_r + size_min <= n && c_start + size_min <= n) {
                        int pos = level[sq_r * lev_cols + c_start];
                        int gr = pos / n, gc = pos % n;
                        if (gr >= r1 && gr < r2 && gc >= c1 && gc < c2) {
                            float v = A[pos];
                            if (v < best_val) {
                                best_val = v; best_r = gr; best_c = gc;
                            }
                        }
                    }
                }
            }
        }
    }

    // Fallback: full brute force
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
