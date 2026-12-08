#pragma once
/**
 * scheme_a.h — Learned 2D RMQ query engine
 * =========================================
 * Wraps multi-scale compressed linear-plane models + swappable neighborhood
 * corrector (NoCorrector or SNTCorrector, see corrector.h).
 *
 * Toggle:  sa.use_snt = true/false   selects corrector at query time.
 */

#include "corrector.h"
#include <cstdint>
#include <map>
#include <string>
#include <vector>

// fwd
class CDFTransform;

// ================================================================
// Compressed Scale Model — memory-mapped from binary
// ================================================================
struct ScaleModel {
    int s = 0;           // square size (2^k)
    int K = 0;           // number of rectangles
    int G = 0;           // seed grid resolution
    float cell_h = 0;    // input-space cell height
    float cell_w = 0;    // input-space cell width

    std::vector<int16_t> W_ptr;    // [G*G], poison = -1
    std::vector<float>   W;        // [K*3*2] row-major, f32
    std::vector<uint8_t> phi;      // [K]
    std::vector<uint8_t> bounds;   // [K*4]  gi_min, gi_max-1, gj_min, gj_max-1

    void predict(int sq_r, int sq_c,
                 int &r_pred, int &c_pred, int &out_phi) const;
};


// ================================================================
// Scheme A query engine
// ================================================================
class SchemeA {
public:
    int n = 0;                          // matrix dimension
    std::map<int, ScaleModel> models;   // scale → model

    // ---- Neighborhood correctors ----
    NoCorrector  nocorrect;             // direct (2φ+1)² scan, 0 storage
    SNTCorrector snt;                   // O(1) lookup table, n² bytes

    // ---- Query mode ----
    bool use_snt      = false;          // true → SNTCorrector, false → NoCorrector
    bool use_fallback = true;           // adaptive brute-force fallback

    // ---- CDF (optional, borrowed pointer) ----
    const CDFTransform *cdf = nullptr;

    SchemeA() = default;
    // SNTCorrector manages its own memory → default destructor & move are fine
    ~SchemeA() = default;
    SchemeA(const SchemeA &) = delete;
    SchemeA &operator=(const SchemeA &) = delete;
    SchemeA(SchemeA &&) noexcept = default;
    SchemeA &operator=(SchemeA &&) noexcept = default;

    bool load(const std::string &path);
    bool load_snt(const std::string &path) { return snt.load(path); }
    void set_snt(const uint8_t *ext_table, int eps = 4) { snt.set_external(ext_table, n, eps); }
    void set_cdf(const CDFTransform *cdf_ptr) { cdf = cdf_ptr; }

    // query: (r1,r2,c1,c2) half-open, returns {r,c,val}
    struct Result { int r, c; float val; };
    Result query(const float *A, int r1, int r2, int c1, int c2) const;

    // Storage breakdown (bytes)
    size_t index_bytes() const;

private:
    struct Square { int r, c, s, h, w; };
    // max_s: 允许的最大尺度 (poison 递归兜底用, 严格小于触发递归的方块
    // 尺度以保证终止; 顶层查询用 INT_MAX)。
    void decompose(int r1, int r2, int c1, int c2,
                   std::vector<Square> &out, int max_s) const;
};
