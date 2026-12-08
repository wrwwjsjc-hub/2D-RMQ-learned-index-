/**
 * rmq_scheme_b.h — Our Scheme: 整除铺满 + 余料递归 (header-only)
 * ==============================================================
 * 经典方案。最大正方形整除铺满左上角，右余料 + 下余料各自递归。
 * 无重叠，精确覆盖。尺度逐层递减。底层余料 < 16 时暴力矩形。
 *
 * 用法:
 *   #include "rmq_scheme_b.h"
 *   SchemeB sb;
 *   sb.load("models_theta4.bin");
 *   auto r = sb.query(matrix, r1, r2, c1, c2);
 */

#pragma once

#include "rmq_common.h"
#include "rmq_scale_model.h"
#include "rmq_corrector.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

// ================================================================
// Our Scheme — 整除铺满 + 余料递归
// ================================================================
class SchemeB {
public:
    int n = 0;
    std::map<int, ScaleModel> models;

    // SNT 修正 (可选)
    SNTCorrector snt;
    bool use_snt = false;

    // 消融开关: true 时绕过模型预测, 所有正方形一律走暴力扫描
    // (等价于"仅路由表 + 每格暴力"基线, 用于量化学习层的贡献)
    bool routing_only = false;

    SchemeB() = default;

    // ---- load (从 .bin 文件加载模型) ----
    bool load(const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "SchemeB: cannot open %s\n", path.c_str());
            return false;
        }
        int num_scales = read_i32(f);
        for (int i = 0; i < num_scales; i++) {
            ScaleModel m;
            m.s      = read_i32(f);
            m.K      = read_i32(f);
            m.G      = read_i32(f);
            m.cell_h = read_f32(f);
            m.cell_w = read_f32(f);

            int G2 = m.G * m.G;
            m.W_ptr.resize(G2);
            for (int j = 0; j < G2; j++)
                m.W_ptr[j] = read_i16(f);

            int w_size = m.K * 6;
            m.W.resize(w_size);
            f.read(reinterpret_cast<char *>(m.W.data()), w_size * sizeof(float));

            m.phi.resize(m.K);
            f.read(reinterpret_cast<char *>(m.phi.data()), m.K);

            m.bounds.resize(m.K * 4);
            f.read(reinterpret_cast<char *>(m.bounds.data()), m.K * 4);

            models[m.s] = std::move(m);
        }
        if (n == 0 && !models.empty()) {
            auto &m0 = models.begin()->second;
            n = int(float(m0.cell_h) * float(m0.G) + 0.5f) + m0.s - 1;
        }
        std::printf("  Our Scheme: %d scales, n=%d\n", (int)models.size(), n);
        for (auto &kv : models) {
            int poison = 0;
            for (int16_t v : kv.second.W_ptr) if (v < 0) poison++;
            std::printf("    s=%d: K=%d, poison=%d\n", kv.first, kv.second.K, poison);
        }
        return true;
    }

    bool load_snt(const std::string &path) { return snt.load(path); }
    void set_matrix_size(int n_) { n = n_; }

    size_t index_bytes() const {
        size_t total = 0;
        for (auto &kv : models) total += kv.second.memory_bytes();
        if (snt.active()) total += snt.storage_bytes(n);
        return total;
    }

    RMQResult query(const float *A, int r1, int r2, int c1, int c2) const;

private:
    struct Square { int r, c, s, h, w; };

    // ---- 递归分解: 整除铺满 + 余料递归 ----
    // max_s: 允许的最大尺度 (poison 递归兜底用, 严格小于触发递归的方块
    // 尺度以保证终止; 顶层查询用 INT_MAX)。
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
        if (best_s == 0) {
            out.push_back({r1, c1, 0, h, w});
            return;
        }
        int s = best_s;
        int nr = h / s, nc = w / s;
        for (int ri = 0; ri < nr; ri++)
            for (int ci = 0; ci < nc; ci++)
                out.push_back({r1 + ri * s, c1 + ci * s, s, s, s});

        int rem_w = w % s;
        if (rem_w > 0)
            decompose(r1, r1 + nr * s, c1 + nc * s, c2, out, max_s);

        int rem_h = h % s;
        if (rem_h > 0)
            decompose(r1 + nr * s, r2, c1, c2, out, max_s);
    }
};


// ================================================================
// SchemeB::query
// ================================================================
inline RMQResult SchemeB::query(const float *A,
                                 int r1, int r2, int c1, int c2) const {
    std::vector<Square> squares;
    decompose(r1, r2, c1, c2, squares);

    float best_val = std::numeric_limits<float>::infinity();
    int   best_r   = -1;
    int   best_c   = -1;

    // 索引循环: poison 递归兜底会向 squares 追加方块 (range-for 迭代中
    // vector 增长 = end 失效 UB)。
    for (size_t qi = 0; qi < squares.size(); qi++) {
        auto &sq = squares[qi];
        if (sq.s <= 0) {
            // 暴力矩形
            for (int r = sq.r; r < sq.r + sq.h; r++) {
                int base = r * n;
                for (int c = sq.c; c < sq.c + sq.w; c++) {
                    float v = A[base + c];
                    if (better_candidate(v, r, c, best_val, best_r, best_c)) {
                        best_val = v; best_r = r; best_c = c;
                    }
                }
            }
            continue;
        }

        auto it = models.find(sq.s);
        if (it == models.end()) continue;

        int r_pred, c_pred, phi;
        if (routing_only) { phi = -1; r_pred = sq.r; c_pred = sq.c; }
        else it->second.predict(sq.r, sq.c, r_pred, c_pred, phi);
        if (phi < 0) {
            // 未覆盖格 (W_ptr=-1, 饱和守卫置 poison): 不再整块 s² 暴力
            // (s=2048 → 4.2M 像素 → ms 级), 递归用更小尺度模型分解 —
            // s≤128 从无饱和, 必有有效模型兜底; 最坏到底 best_s=0 →
            // 暴力该 16×16 残块。覆盖不变式与顶层 decompose 相同。
            // 不能 skip! skip 会漏掉该正方形覆盖的区域, 若全局最小值落
            // 在此处而其它正方形又命中了候选 (best_r≥0), 就不会触发
            // 整体暴力兜底 → 值错。
            decompose(sq.r, sq.r + sq.s, sq.c, sq.c + sq.s, squares, sq.s);
            continue;
        }

        // SNT 快速路径: φ ≤ ε-1 时一次查表
        if (use_snt && snt.active() && phi <= snt.eps()) {
            if (snt.lookup(A, r_pred, c_pred, r1, r2, c1, c2, best_r, best_c, best_val))
                continue;
        }

        // 标准路径: (2φ+1)² 邻域扫描; φ 为存储证书 φ_cert (PHI_CERT=1 导出,
        // ⌈φ_q+0.5⌉ 已吸收 δq 与预测取整), 与 paper 引擎 (scheme_a_plain.h) 一致
        int radius = phi;
        // 证书扫描 vs 整块暴力取小者: (2φ+1)² > s² 时暴力更便宜且同样
        // 正确 (正方形 ⊆ 查询)。SNT 路径 φ≤4 (≤81 像素) 恒小于 s²。
        if ((long long)(2 * radius + 1) * (2 * radius + 1) >
            (long long)sq.s * (long long)sq.s) {
            for (int r = sq.r; r < sq.r + sq.s; r++) {
                int base = r * n;
                for (int c = sq.c; c < sq.c + sq.s; c++) {
                    float v = A[base + c];
                    if (better_candidate(v, r, c, best_val, best_r, best_c)) {
                        best_val = v; best_r = r; best_c = c;
                    }
                }
            }
            continue;
        }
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

    if (best_r < 0) {
        best_val = std::numeric_limits<float>::infinity();
        for (int r = r1; r < r2; r++) {
            int base = r * n;
            for (int c = c1; c < c2; c++) {
                float v = A[base + c];
                if (better_candidate(v, r, c, best_val, best_r, best_c)) {
                    best_val = v; best_r = r; best_c = c;
                }
            }
        }
    }

    return {best_r, best_c, best_val};
}
