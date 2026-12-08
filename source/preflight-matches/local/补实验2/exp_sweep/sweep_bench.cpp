/**
 * sweep_bench.cpp — 实验13: 查询时间 vs 面积 / 长宽比 扫描 (E13, Figures 4.5/4.6)
 * ==========================================================================
 * 在 NOAA SST (N=4096, θ=4, E4 PHI_CERT=1 after-bins) 上对全部 8 方法做两个
 * 参数扫描 (paper §4.6):
 *
 *   Area sweep (Figure 4.5): 正方形查询, 边长 s ∈ {16, 32, 64, 128, 256,
 *        512, 1024, 2048, 4096} (面积桶 {16²,...,N²} 对数间隔), 每桶 500 条,
 *        位置 U[0, N-s]²。
 *   Aspect sweep (Figure 4.6): 固定短边 h = 48, 长边 w = 48 × ratio,
 *        ratio ∈ {1, 2, 4, 8, 16, 32, 64} → w ∈ {48,...,3072}, 每档 500 条。
 *
 * 方法 = benchmark_7methods 的 8 方法 (Scheme A No SNT / +SNT, Block Decomp,
 * 2D Sparse Table, BD+mini-ST, 2D SegTree, YA-RMQ, Scheme A Full)。
 * Scheme A Full 需要 models_full_theta4.bin, E4 after-bins 不含则自动 skip。
 *
 * 计时: 每查询单独计时 (500-query single-run diagnostic; 主基准为 10^4×5),
 * WARMUP=20, rng mt19937 seed=42。SA No SNT 每桶前 5 条与暴力对照 value。
 *
 * 数据: RMQ_DATA_DIR 下的 matrix.bin + models_theta4.bin + snt.bin
 * 编译: g++ -std=c++17 -O3 -march=native -fopenmp -I <cpp_experiment> \
 *          -o sweep_bench sweep_bench.cpp scheme_a.cpp corrector.cpp cdf_transform.cpp
 * 输出: results/sweep_area.csv / results/sweep_aspect.csv
 */

#include "scheme_a.h"              // (2) Scheme A + SNT (full)
#include "scheme_a_plain.h"        // (1) Scheme A (no SNT)
#include "block_decomp_plain.h"    // (3) Block Decomp (B=64)
#include "sparse_table_2d_plain.h" // (4) 2D Sparse Table
#include "bd_mini_st_plain.h"      // (5) BD + mini ST (B=32)
#include "tree_float.hpp"          // (6) 2D Segment Tree
// (7) YA-RMQ Learned Index — jt.new.hpp 已从仓库移除; 文件存在时自动恢复方法 7
#if __has_include("jt.new.hpp")
#include "jt.new.hpp"
#define HAVE_YA_RMQ 1
#else
#define HAVE_YA_RMQ 0
#endif
#include "scheme_a_full.h"         // (8) Scheme A Full (all shapes)

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace std::chrono;

// θ — 默认 4, 可用 RMQ_THETA 环境变量覆盖 (与 E4 主配置对齐)
const int   THETA     = []() -> int {
    const char *e = getenv("RMQ_THETA");
    return e ? atoi(e) : 4;
}();
const int   BD_B      = 64;
const int   BD_MINI_B = 32;
const int   WARMUP    = 20;
const int   NQ        = 500;   // per-bucket query count (single-run diagnostic)
const int   NR        = 1;

const string DATA_DIR = []() -> string {
    const char *env = getenv("RMQ_DATA_DIR");
    if (env) return string(env);
    ifstream test1("matrix.bin"); if (test1) { test1.close(); return "."; }
    ifstream test2("../matrix.bin"); if (test2) { test2.close(); return ".."; }
    return ".";
}();

struct Query { int r1, r2, c1, c2; };
struct QResult { int r, c; float val; };

QResult brute_force(const float *A, int n, int r1, int r2, int c1, int c2) {
    float best = numeric_limits<float>::infinity();
    int br = -1, bc = -1;
    for (int r = r1; r < r2; r++) {
        int base = r * n;
        for (int c = c1; c < c2; c++) {
            float v = A[base + c];
            if (v < best) { best = v; br = r; bc = c; }
        }
    }
    return {br, bc, best};
}

vector<float> load_matrix_bin(const string &path, int &n) {
    ifstream f(path, ios::binary);
    if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path.c_str()); exit(1); }
    int32_t v; f.read(reinterpret_cast<char*>(&v), 4); n = v;
    vector<float> A(size_t(n) * size_t(n));
    f.read(reinterpret_cast<char*>(A.data()),
           streamsize(size_t(n) * size_t(n) * sizeof(float)));
    printf("Loaded matrix: %dx%d (%.1f MB)\n", n, n, A.size()*4/1e6);
    return A;
}

int main() {
    printf("============================================\n");
    printf(" 实验13 · 面积 / 长宽比扫描 (E13, Figures 4.5/4.6)\n");
    printf("============================================\n\n");

    int n;
    auto A = load_matrix_bin(DATA_DIR + "/matrix.bin", n);
    const float *A_ptr = A.data();
    vector<float> A_vec(A.begin(), A.end());

    // ---- 方法注册 (与 benchmark_7methods 相同) ----
    struct Method {
        string name;
        size_t index_bytes;
        bool   skip;
    };
    vector<Method> methods;
    vector<function<QResult(const Query&)>> query_fns;

    auto add_method = [&](const string &name, size_t ib, bool skip,
                          function<QResult(const Query&)> fn) {
        methods.push_back({name, ib, skip});
        query_fns.push_back(fn);
    };

    {
        printf("[1/8] Scheme A (No SNT, theta=%d) ...\n", THETA);
        SchemeAPlain *sa = new SchemeAPlain();
        string model_path = DATA_DIR + "/models_theta" + to_string(THETA) + ".bin";
        bool ok = sa->load(model_path);
        if (!ok) {
            printf("  FAILED to load %s — skipping\n", model_path.c_str());
            add_method("Scheme A (No SNT)", 0, true, [](const Query&) -> QResult {
                return {0, 0, 0.0f};
            });
        } else {
            sa->set_matrix_size(n);
            size_t ib = sa->index_bytes();
            printf("  OK: %.2f KB\n", ib / 1e3);
            add_method("Scheme A (No SNT)", ib, false, [sa, A_ptr](const Query &q) -> QResult {
                auto res = sa->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
                return {res.r, res.c, res.val};
            });
        }
    }
    {
        printf("[2/8] Scheme A + SNT (theta=%d) ...\n", THETA);
        SchemeA *sa = new SchemeA();
        string model_path = DATA_DIR + "/models_theta" + to_string(THETA) + ".bin";
        string snt_path   = DATA_DIR + "/snt.bin";
        bool ok = sa->load(model_path);
        if (!ok) {
            printf("  FAILED to load model — skipping\n");
            add_method("Scheme A + SNT", 0, true, [](const Query&) -> QResult {
                return {0, 0, 0.0f};
            });
        } else {
            sa->n = n;
            sa->use_snt = true;
            sa->use_fallback = true;
            sa->cdf = nullptr;
            bool snt_ok = sa->load_snt(snt_path);
            printf("  %s\n", snt_ok ? "SNT loaded OK" : "WARNING: SNT not loaded, NoCorrector fallback");
            size_t ib = sa->index_bytes();
            printf("  OK: %.2f KB\n", ib / 1e3);
            add_method("Scheme A + SNT", ib, false, [sa, A_ptr](const Query &q) -> QResult {
                auto res = sa->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
                return {res.r, res.c, res.val};
            });
        }
    }
    {
        printf("[3/8] Block Decomp (B=%d) ...\n", BD_B);
        BlockDecompPlain *bd = new BlockDecompPlain();
        bd->build(A_ptr, n, BD_B);
        size_t ib = bd->index_bytes();
        add_method("Block Decomp (B=64)", ib, false, [bd, A_ptr](const Query &q) -> QResult {
            auto res = bd->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            return {res.r, res.c, res.val};
        });
    }
    {
        printf("[4/8] 2D Sparse Table ...\n");
        SparseTable2DPlain *st = new SparseTable2DPlain();
        st->build(A_ptr, n);
        size_t ib = st->index_bytes();
        add_method("2D Sparse Table", ib, false, [st, A_ptr](const Query &q) -> QResult {
            auto res = st->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            return {res.r, res.c, res.val};
        });
    }
    {
        printf("[5/8] BD + mini ST (B=%d) ...\n", BD_MINI_B);
        BDminiSTPlain *bm = new BDminiSTPlain();
        bm->build(A_ptr, n, BD_MINI_B);
        size_t ib = bm->index_bytes();
        add_method("BD + mini ST (B=32)", ib, false, [bm, A_ptr](const Query &q) -> QResult {
            auto res = bm->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            return {res.r, res.c, res.val};
        });
    }
    {
        printf("[6/8] 2D Segment Tree (float) ...\n");
        SegmentTree2DFloat *seg = new SegmentTree2DFloat();
        seg->build(A_ptr, n);
        size_t ib = seg->index_bytes();
        add_method("2D Segment Tree", ib, false, [seg](const Query &q) -> QResult {
            auto res = seg->query(q.r1, q.r2, q.c1, q.c2);
            return {res.r, res.c, res.val};
        });
    }
#if HAVE_YA_RMQ
    {
        printf("[7/8] YA-RMQ Learned Index ...\n");
        using YARmq = YA_RMQ_MODEL_NO_SNT::TwoDimCompareRMQ<float>;
        auto *ya = new YARmq(256, 64);
        ya->preprocess(A_vec, (size_t)n, 8, 128.0f);
        size_t ib = ya->get_storage_bytes();
        add_method("YA-RMQ Learned Index", ib, false,
                   [ya, A_ptr, n](const Query &q) -> QResult {
            int32_t pos = ya->query_2d((size_t)q.r1, (size_t)(q.r2 - 1),
                                       (size_t)q.c1, (size_t)(q.c2 - 1)).first;
            int gr = (int)(pos / n), gc = (int)(pos % n);
            return {gr, gc, A_ptr[pos]};
        });
#else
    printf("[7/8] YA-RMQ skipped (jt.new.hpp not present)\n");
#endif
    {
        printf("[8/8] Scheme A Full (all shapes, theta=%d) ...\n", THETA);
        auto *sf = new SchemeAFull();
        string full_path = DATA_DIR + "/models_full_theta" + to_string(THETA) + ".bin";
        bool ok = sf->load(full_path);
        if (!ok) {
            printf("  FAILED to load %s — skipping (E4 after-bins 不含 full 模型)\n",
                   full_path.c_str());
            add_method("Scheme A Full", 0, true, [](const Query&) -> QResult {
                return {0, 0, 0.0f};
            });
        } else {
            size_t ib = sf->index_bytes();
            printf("  OK: %.1f KB\n", ib / 1e3);
            add_method("Scheme A Full", ib, false, [sf, A_ptr](const Query &q) -> QResult {
                auto res = sf->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
                return {res.r, res.c, res.val};
            });
        }
    }

    // ---- workloads ----
    mt19937 rng(42);
    auto urand = [&rng](int lo, int hi) {
        return uniform_int_distribution<int>(lo, hi)(rng);
    };

    // Area sweep: 正方形, s ∈ {16,...,4096} (对数间隔面积桶)
    struct Bucket { string label; int s, ratio; vector<Query> qs; };
    vector<Bucket> area_buckets;
    for (int s : {16, 32, 64, 128, 256, 512, 1024, 2048, 4096}) {
        vector<Query> qs;
        for (int i = 0; i < NQ; i++) {
            int r1 = urand(0, n - s), c1 = urand(0, n - s);
            qs.push_back({r1, r1 + s, c1, c1 + s});
        }
        area_buckets.push_back({"s=" + to_string(s), s, 0, qs});
    }
    // Aspect sweep: 固定短边 h=48, w = 48 × ratio
    vector<Bucket> aspect_buckets;
    const int SHORT_H = 48;
    for (int ratio : {1, 2, 4, 8, 16, 32, 64}) {
        int w = SHORT_H * ratio;
        vector<Query> qs;
        for (int i = 0; i < NQ; i++) {
            int r1 = urand(0, n - SHORT_H), c1 = urand(0, n - w);
            qs.push_back({r1, r1 + SHORT_H, c1, c1 + w});
        }
        aspect_buckets.push_back({"ratio=" + to_string(ratio), SHORT_H, ratio, qs});
    }

    // ---- 计时 (每查询单独计时, 单次; 主基准为 10^4×5) ----
    using clk = high_resolution_clock;

    // 每个方法先用第一桶 20 条 warmup
    for (size_t mi = 0; mi < methods.size(); mi++) {
        if (methods[mi].skip) continue;
        for (int i = 0; i < WARMUP; i++) {
            const Query &q = area_buckets[0].qs[i % NQ];
            query_fns[mi](q);
        }
    }

    std::filesystem::create_directories("results");

    auto run_bucket_csv = [&](const char *path, const vector<Bucket> &buckets,
                              bool is_area, ofstream &csv) {
        // SA No SNT 每桶前 5 条暴力对照 (方法 0 为 SA No SNT)
        const int SA_IDX = 0;
        for (auto &b : buckets) {
            for (size_t mi = 0; mi < methods.size(); mi++) {
                if (methods[mi].skip) continue;
                double acc = 0;
                for (const Query &q : b.qs) {
                    auto t0 = clk::now();
                    query_fns[mi](q);
                    auto t1 = clk::now();
                    acc += duration_cast<nanoseconds>(t1 - t0).count();
                }
                double avg_ns = acc / b.qs.size();
                if (is_area) {
                    long long area = (long long)b.s * b.s;
                    csv << methods[mi].name << "," << b.s << "," << area << ","
                        << (long long)avg_ns << "," << methods[mi].index_bytes
                        << "," << NQ << "," << NR << "\n";
                } else {
                    csv << methods[mi].name << "," << b.ratio << "," << SHORT_H
                        << "," << (long long)b.s * b.ratio << ","
                        << (long long)avg_ns << "," << methods[mi].index_bytes
                        << "," << NQ << "," << NR << "\n";
                }

                // 轻量正确性: SA No SNT 前 5 条 vs 暴力
                if ((int)mi == SA_IDX) {
                    for (int k = 0; k < 5; k++) {
                        const Query &q = b.qs[k];
                        auto res = query_fns[mi](q);
                        auto gt = brute_force(A_ptr, n, q.r1, q.r2, q.c1, q.c2);
                        if (res.val != gt.val) {
                            printf("  WARNING: SA No SNT value mismatch on %s #%d\n",
                                   b.label.c_str(), k);
                        }
                    }
                }
            }
            printf("  %-10s done\n", b.label.c_str());
        }
    };

    printf("\n== Area sweep (Figure 4.5) ==\n");
    ofstream a_csv("results/sweep_area.csv");
    a_csv << "method,side_s,area,avg_time_ns,index_bytes,n_queries,runs\n";
    run_bucket_csv("results/sweep_area.csv", area_buckets, true, a_csv);
    a_csv.close();
    printf("CSV -> results/sweep_area.csv\n");

    printf("\n== Aspect sweep (Figure 4.6) ==\n");
    ofstream p_csv("results/sweep_aspect.csv");
    p_csv << "method,ratio,short_h,long_w,avg_time_ns,index_bytes,n_queries,runs\n";
    run_bucket_csv("results/sweep_aspect.csv", aspect_buckets, false, p_csv);
    p_csv.close();
    printf("CSV -> results/sweep_aspect.csv\n");

    printf("\nDone.\n");
    return 0;
}
