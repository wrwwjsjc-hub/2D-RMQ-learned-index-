#pragma once
/**
 * tree_float.hpp — 2D Segment Tree (float, returns argmin position)
 * ==================================================================
 * Modified from tree.hpp: stores positions instead of values at tree nodes.
 * Comparison uses original matrix values. Returns {r, c, val}.
 *
 * Storage: O(H*W) ≈ 4 × 4096² int32_positions = ~256 MB
 * Query:   O(log h · log w) tree traversal
 *
 * Usage:
 *   #include "tree_float.hpp"
 *   SegmentTree2DFloat st;
 *   st.build(matrix_float_ptr, 4096);
 *   auto [r, c, val] = st.query(r1, r2, c1, c2);  // half-open [r1,r2)×[c1,c2)
 */

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

class SegmentTree2DFloat {
private:
    int H, W, N;
    std::vector<int32_t> seg;            // stored: packed position r*N + c
    const float *A_ptr = nullptr;        // original matrix for value comparison
    static constexpr int32_t NONE = -1;

    inline int id(int h, int w) const { return h * 2 * W + w; }

    // Compare positions by looking up values in original matrix
    inline int32_t better(int32_t a, int32_t b) const {
        if (a == NONE) return b;
        if (b == NONE) return a;
        return (A_ptr[a] <= A_ptr[b]) ? a : b;
    }

    int32_t _inner_query(int h, int w1, int w2) const {
        int32_t res = NONE;
        for (; w1 < w2; w1 >>= 1, w2 >>= 1) {
            if (w1 & 1) { res = better(res, seg[id(h, w1)]); w1++; }
            if (w2 & 1) { --w2; res = better(res, seg[id(h, w2)]); }
        }
        return res;
    }

public:
    SegmentTree2DFloat() = default;

    void build(const float *A, int n_) {
        N = n_; A_ptr = A;
        H = W = 1;
        while (H < N) H <<= 1;
        while (W < N) W <<= 1;

        seg.assign(4 * H * W, NONE);

        // Leaves: store positions
        for (int h = 0; h < N; ++h) {
            int offset = h * N;
            for (int w = 0; w < N; ++w) {
                seg[id(h + H, w + W)] = offset + w;
            }
        }

        // Build row-wise (column trees for each row)
        for (int w = W; w < 2 * W; w++) {
            for (int h = H - 1; h > 0; h--) {
                seg[id(h, w)] = better(seg[id(2 * h, w)], seg[id(2 * h + 1, w)]);
            }
        }
        // Build column-wise (row trees for each column group)
        for (int h = 0; h < 2 * H; h++) {
            for (int w = W - 1; w > 0; w--) {
                seg[id(h, w)] = better(seg[id(h, 2 * w)], seg[id(h, 2 * w + 1)]);
            }
        }

        std::printf("  SegmentTree2DFloat: N=%d H=%d W=%d (%.1f MB)\n",
                    N, H, W, index_bytes() / 1e6);
    }

    size_t index_bytes() const {
        return seg.size() * sizeof(int32_t);
    }

    struct Result { int r, c; float val; };

    Result query(int r1, int r2, int c1, int c2) const {
        // Input is half-open [r1,r2)×[c1,c2) — segment tree uses half-open natively
        int h1 = r1, h2 = r2;
        int w1 = c1, w2 = c2;

        if (h1 >= h2 || w1 >= w2) {
            return {r1, c1, A_ptr[r1 * N + c1]};
        }

        int32_t best = NONE;
        int h1_t = h1 + H, h2_t = h2 + H;
        int w1_t = w1 + W, w2_t = w2 + W;

        for (; h1_t < h2_t; h1_t >>= 1, h2_t >>= 1) {
            if (h1_t & 1) { best = better(best, _inner_query(h1_t, w1_t, w2_t)); h1_t++; }
            if (h2_t & 1) { --h2_t; best = better(best, _inner_query(h2_t, w1_t, w2_t)); }
        }

        if (best == NONE) {
            float bv = std::numeric_limits<float>::infinity();
            int br = r1, bc = c1;
            for (int r = r1; r < r2; r++) {
                int base = r * N;
                for (int c = c1; c < c2; c++) {
                    if (A_ptr[base + c] < bv) { bv = A_ptr[base + c]; br = r; bc = c; }
                }
            }
            return {br, bc, bv};
        }

        int gr = best / N, gc = best % N;
        return {gr, gc, A_ptr[best]};
    }
};
