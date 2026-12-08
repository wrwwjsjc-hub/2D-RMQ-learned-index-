#pragma once
/**
 * block_decomp_plain.h — Simple Block Decomposition (B=64)
 * =========================================================
 * Self-contained header-only.  Include + build() + query().  That's it.
 *
 * Algorithm: divide n×n matrix into B×B blocks, store each block's argmin.
 *            Query: partial rows/cols brute-forced, full blocks O(1) lookup.
 *
 * Space:  O((n/B)²)  (~0.26 MB for n=4096, B=64)
 * Time:   O(B · perimeter + #full_blocks)
 *
 * Usage:
 *   #include "block_decomp_plain.h"
 *   BlockDecompPlain bd;
 *   bd.build(matrix, 4096, 64);
 *   auto r = bd.query(matrix, r1, r2, c1, c2);
 */

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

class BlockDecompPlain {
public:
    int n = 0, B = 64, nb = 0;
    std::vector<int32_t> block_min_pos;   // [nb*nb] packed r*n+c
    std::vector<float>   block_min_val;   // [nb*nb] cached min value

    // ---- Build from matrix ----
    void build(const float *A, int n_, int B_ = 64) {
        n = n_; B = B_;
        nb = (n + B - 1) / B;

        block_min_pos.resize(nb * nb);
        block_min_val.resize(nb * nb);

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

                int idx = bi * nb + bj;
                block_min_pos[idx] = best_r * n + best_c;
                block_min_val[idx] = best_val;
            }
        }

        std::printf("  BlockDecompPlain: n=%d B=%d nb=%d (%.1f KB)\n",
                    n, B, nb, index_bytes() / 1e3);
    }

    // ---- Storage (bytes) ----
    size_t index_bytes() const {
        return block_min_pos.size() * sizeof(int32_t)
             + block_min_val.size() * sizeof(float);
    }

    // ---- Query ----
    struct Result { int r, c; float val; };
    Result query(const float *A, int r1, int r2, int c1, int c2) const;
};

// ================================================================
// BlockDecompPlain::query  (inline)
// ================================================================
inline BlockDecompPlain::Result BlockDecompPlain::query(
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

    // Full blocks: O(1) lookup per block
    if (br1_full < br2_full && bc1_full < bc2_full) {
        for (int bi = br1_full; bi < br2_full; bi++) {
            int base_idx = bi * nb;
            for (int bj = bc1_full; bj < bc2_full; bj++) {
                int pos = block_min_pos[base_idx + bj];
                int gr = pos / n, gc = pos % n;
                if (gr >= r1 && gr < r2 && gc >= c1 && gc < c2) {
                    float v = block_min_val[base_idx + bj];
                    if (v < best_val) { best_val = v; best_r = gr; best_c = gc; }
                }
            }
        }
    }

    // Fallback: full brute force
    if (best_r < 0) {
        check_region(r1, r2, c1, c2);
    }

    return {best_r, best_c, best_val};
}
