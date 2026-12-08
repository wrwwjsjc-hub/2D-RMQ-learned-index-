#include "scheme_a.h"
#include "cdf_transform.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>

using namespace std;

// ================================================================
// ScaleModel::predict
// ================================================================
// 禁 FMA 收缩 (见 rmq_scale_model.h 同款注释): 点积必须与 φ 证书计算
// (export/审计的 torch/numpy f32 逐元素链) 逐位一致, 保住 ⌈φ_q+0.5⌉ 余量。
#pragma STDC FP_CONTRACT OFF
void ScaleModel::predict(int sq_r, int sq_c,
                          int &r_pred, int &c_pred, int &out_phi) const {
    int gi = int(float(sq_r) / cell_h);
    int gj = int(float(sq_c) / cell_w);
    gi = max(0, min(G - 1, gi));
    gj = max(0, min(G - 1, gj));

    int rid = W_ptr[gi * G + gj];
    if (rid < 0) {
        out_phi = -1;  // poison
        return;
    }

    int b0 = bounds[rid * 4 + 0];
    int b1 = bounds[rid * 4 + 1] + 1;  // decode: stored as max-1
    int b2 = bounds[rid * 4 + 2];
    int b3 = bounds[rid * 4 + 3] + 1;

    float r0 = float(b0) * cell_h;
    float Lr = max(float(b1 - b0) * cell_h, 1.0f);
    float c0 = float(b2) * cell_w;
    float Lc = max(float(b3 - b2) * cell_w, 1.0f);

    float rn = (float(sq_r) - r0) / Lr;
    float cn = (float(sq_c) - c0) / Lc;

    // 修复 P0: W 磁盘布局为 [K,3,2] C-order interleaved,
    // 每 rect = [r_i,c_i, r_sr,c_sr, r_sc,c_sc] (与 export_binaries.py 一致)
    const float *w = &W[rid * 6];
    float rpf = w[0] + w[2] * rn + w[4] * cn;
    float cpf = w[1] + w[3] * rn + w[5] * cn;

    r_pred = int(rpf + 0.5f);
    c_pred = int(cpf + 0.5f);
    out_phi = int(phi[rid]);
}

// ================================================================
// Helpers
// ================================================================
static inline int read_i32(ifstream &f) {
    int32_t v; f.read(reinterpret_cast<char *>(&v), 4); return v;
}
static inline float read_f32(ifstream &f) {
    float v; f.read(reinterpret_cast<char *>(&v), 4); return v;
}

// ================================================================
// SchemeA::load
// ================================================================
bool SchemeA::load(const string &path) {
    g_count_snt = (getenv("RMQ_SNT_COUNT") != nullptr);
    ifstream f(path, ios::binary);
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path.c_str()); return false; }

    int num_scales = read_i32(f);
    for (int i = 0; i < num_scales; i++) {
        ScaleModel m;
        int s = read_i32(f);
        m.s = s;
        m.K = read_i32(f);
        m.G = read_i32(f);
        m.cell_h = read_f32(f);
        m.cell_w = read_f32(f);

        // W_ptr: int16[G*G]
        int G2 = m.G * m.G;
        m.W_ptr.resize(G2);
        for (int j = 0; j < G2; j++) {
            int16_t v; f.read(reinterpret_cast<char *>(&v), 2);
            m.W_ptr[j] = v;
        }

        // W: float32[K*3*2]
        int w_size = m.K * 6;
        m.W.resize(w_size);
        f.read(reinterpret_cast<char *>(m.W.data()), w_size * sizeof(float));

        // phi: uint8[K]
        m.phi.resize(m.K);
        f.read(reinterpret_cast<char *>(m.phi.data()), m.K);

        // bounds: uint8[K*4]
        m.bounds.resize(m.K * 4);
        f.read(reinterpret_cast<char *>(m.bounds.data()), m.K * 4);

        models[s] = move(m);
    }

    printf("  Loaded Scheme A: %d scales\n", (int)models.size());
    for (auto &kv : models)
        printf("    s=%d: K=%d\n", kv.first, kv.second.K);
    return true;
}

// ================================================================
// SchemeA::index_bytes — storage breakdown
// ================================================================
size_t SchemeA::index_bytes() const {
    size_t total = 0;
    for (auto &kv : models) {
        auto &m = kv.second;
        total += m.W_ptr.size() * sizeof(int16_t);
        total += m.W.size() * sizeof(float);
        total += m.phi.size() * sizeof(uint8_t);
        total += m.bounds.size() * sizeof(uint8_t);
    }
    if (snt.active()) {
        total += snt.storage_bytes(n);
    }
    return total;
}

// ================================================================
// SchemeA::decompose — recursive square decomposition
// ================================================================
void SchemeA::decompose(int r1, int r2, int c1, int c2,
                         vector<Square> &out, int max_s) const {
    int h = r2 - r1, w = c2 - c1;
    if (h <= 0 || w <= 0) return;
    int best_s = 0;
    for (auto &kv : models) {
        int s = kv.first;
        if (s <= min(h, w) && s < max_s && s > best_s) best_s = s;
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

// ================================================================
// SchemeA::query — main entry point
// ================================================================
SchemeA::Result SchemeA::query(const float *A,
                                int r1, int r2, int c1, int c2) const {
    bool have_snt_active = (use_snt && snt.active());
    int  snt_safe_limit  = snt.eps() - 1;   // = 3

    vector<Square> squares;
    decompose(r1, r2, c1, c2, squares, numeric_limits<int>::max());

    float best_val = numeric_limits<float>::infinity();
    int best_r = -1, best_c = -1;

    // 预取主尺度模型
    const ScaleModel *main_model = nullptr;
    int main_scale = 0;
    for (auto &sq : squares) {
        if (sq.s > 0) { auto it = models.find(sq.s);
            if (it != models.end()) { main_model = &it->second; main_scale = sq.s; } break; }
    }

    // 索引循环: poison 递归兜底会向 squares 追加方块 (range-for 迭代中
    // vector 增长 = end 失效 UB)。
    for (size_t qi = 0; qi < squares.size(); qi++) {
        auto &sq = squares[qi];
        if (sq.s <= 0) {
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

        const ScaleModel *md = (sq.s == main_scale) ? main_model : nullptr;
        if (!md) { auto it = models.find(sq.s);
            if (it == models.end()) continue; md = &it->second; }

        int r_pred, c_pred, phi;
        md->predict(sq.r, sq.c, r_pred, c_pred, phi);

        if (phi < 0) {
            // 修复 P0-5: 原路径 r_pred/c_pred 未初始化, phi=-1 会通过
            // phi <= snt_safe_limit 检查 → SNT 用垃圾坐标查表 (UB)。
            // 饱和守卫 poison 格 (W_ptr=-1, s≥256 边界矩形 φ_q>253.5):
            // 不再整块 s² 暴力 (s=2048 → 4.2M 像素 → ms 级), 递归用更小
            // 尺度模型分解 (s≤128 从无饱和, 必有有效模型兜底; 最坏到底
            // best_s=0 → 暴力该 16×16 残块)。覆盖不变式与顶层相同。
            decompose(sq.r, sq.r + sq.s, sq.c, sq.c + sq.s, squares, sq.s);
            continue;
        }

        bool snt_ok = false;
        if (have_snt_active && phi <= snt_safe_limit) {
            snt_ok = snt.query(A, n, r_pred, c_pred, phi,
                               r1, r2, c1, c2, best_r, best_c, best_val);
        }
        if (!snt_ok) {
            // 冻结协议: radius = 存储 φ_cert, 无额外 margin (corrector.h:69-70
            // 已吸收 f16 量化 δq 与 int(pred+0.5) 取整)。旧 margin=2 与
            // scheme_a_plain.h radius=phi 不一致, 终验 D15-residual 修复。
            int margin = 0;
            if (cdf && cdf->active()) margin += cdf->extra_margin();
            // 证书扫描 vs 整块暴力取小者: (2(φ+margin)+1)² > s² 时暴力更
            // 便宜且同样正确 (正方形 ⊆ 查询)。SNT 路径 φ≤3 (≤49 像素)
            // 恒小于 s², 不需要此判断。
            int radius = phi + margin;
            if ((long long)(2 * radius + 1) * (2 * radius + 1) >
                (long long)sq.s * (long long)sq.s) {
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
            nocorrect.query(A, n, r_pred, c_pred, phi,
                            r1, r2, c1, c2, best_r, best_c, best_val, margin);
        }
    }

    if (best_r < 0) {
        // 极端兜底
        best_val = numeric_limits<float>::infinity();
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
