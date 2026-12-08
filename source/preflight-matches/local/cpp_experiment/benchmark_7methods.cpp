/**
 * benchmark_7methods.cpp — 8-method RMQ comparison
 * ==================================================
 * Methods:
 *   (1) Scheme A          — learned, no SNT, no CDF  (scheme_a_plain.h)
 *   (2) Scheme A + SNT    — learned, SNT correction   (scheme_a.h + corrector.h)
 *   (3) Block Decomp      — B=64, traditional         (block_decomp_plain.h)
 *   (4) 2D Sparse Table   — classic O(1) upper bound  (sparse_table_2d_plain.h)
 *   (5) BD + mini ST      — B=32, traditional hybrid  (bd_mini_st_plain.h)
 *   (6) 2D Segment Tree   — float, returns position   (tree_float.hpp)
 *   (7) YA-RMQ            — learned index (colleague) (jt.new.hpp)
 *   (8) Scheme A Full     — ALL power-of-2 rect shapes (scheme_a_full.h)
 *
 * Query types:
 *   Regular:  h ∈ [16, 4096], w ∈ [16, 4096], 500 queries
 *   Extreme:  h ∈ [128, 256], w ∈ [2, 8],     500 queries
 *
 * Output: data/benchmark_7methods.csv
 *
 * Compile:
 *   g++ -std=c++17 -O3 -march=native -o benchmark_7methods \
 *       benchmark_7methods.cpp scheme_a.cpp corrector.cpp
 */

#include "scheme_a.h"              // (2) Scheme A + SNT (full)
#include "scheme_a_plain.h"        // (1) Scheme A (no SNT)
#include "block_decomp_plain.h"    // (3) Block Decomp (B=64)
#include "sparse_table_2d_plain.h" // (4) 2D Sparse Table
#include "bd_mini_st_plain.h"      // (5) BD + mini ST (B=32)
#include "tree_float.hpp"          // (6) 2D Segment Tree
// (7) YA-RMQ Learned Index — jt.new.hpp 已从仓库移除 (曾经的尝试, 非冻结协议
// 一部分; 论文仅作实现级对照)。若机器上恢复该文件则自动重新启用方法 7。
#if __has_include("jt.new.hpp")
#include "jt.new.hpp"
#define HAVE_YA_RMQ 1
#else
#define HAVE_YA_RMQ 0
#endif
#include "scheme_a_full.h"         // (8) Scheme A Full (all shapes)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace std::chrono;

// ================================================================
// Config
// ================================================================
const int   N_QUERIES   = 10000;   // frozen protocol: 10^4 queries per workload
const int   N_RUNS      = 5;       // frozen protocol: average of five repeated runs
const int   WARMUP      = 20;
const int   N_MATRIX    = 4096;
// θ for Scheme A — 默认 4, 可用 RMQ_THETA 环境变量覆盖 (θ 扫描/论文主配置用)
const int   THETA       = []() -> int {
    const char *e = getenv("RMQ_THETA");
    return e ? atoi(e) : 4;
}();
const int   BD_B        = 64;         // Block Decomp block size
const int   BD_MINI_B   = 32;         // BD+mini-ST block size
const string DATA_DIR   = "data";

// ================================================================
// Query generators
// ================================================================
struct Query { int r1, r2, c1, c2; };

vector<Query> generate_regular(int n_queries, int n_matrix, mt19937 &rng) {
    uniform_int_distribution<int> dist_h(16, n_matrix);
    uniform_int_distribution<int> dist_w(16, n_matrix);

    vector<Query> qs;
    for (int i = 0; i < n_queries; i++) {
        int h = dist_h(rng), w = dist_w(rng);
        int r1 = uniform_int_distribution<int>(0, n_matrix - h)(rng);
        int c1 = uniform_int_distribution<int>(0, n_matrix - w)(rng);
        qs.push_back({r1, r1 + h, c1, c1 + w});
    }
    return qs;
}

vector<Query> generate_extreme(int n_queries, int n_matrix, mt19937 &rng) {
    uniform_int_distribution<int> dist_h(128, 256);
    uniform_int_distribution<int> dist_w(2, 8);

    vector<Query> qs;
    for (int i = 0; i < n_queries; i++) {
        int h = dist_h(rng), w = dist_w(rng);
        int r1 = uniform_int_distribution<int>(0, n_matrix - h)(rng);
        int c1 = uniform_int_distribution<int>(0, n_matrix - w)(rng);
        qs.push_back({r1, r1 + h, c1, c1 + w});
    }
    return qs;
}

// ================================================================
// Result helpers
// ================================================================
struct QResult { int r, c; float val; };

// Reference: brute-force ground truth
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

// ================================================================
// Matrix I/O
// ================================================================
vector<float> load_matrix_bin(const string &path, int &n) {
    ifstream f(path, ios::binary);
    if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path.c_str()); exit(1); }
    int32_t v; f.read(reinterpret_cast<char*>(&v), 4); n = v;
    vector<float> A(n * n);
    f.read(reinterpret_cast<char*>(A.data()), n * n * sizeof(float));
    printf("Loaded matrix: %dx%d (%.1f MB)\n", n, n, A.size()*4/1e6);
    return A;
}

// ================================================================
// Main
// ================================================================
int main() {
    printf("============================================\n");
    printf("8-Method RMQ Benchmark\n");
    printf("============================================\n\n");

    // ---- Load matrix ----
    int n;
    auto A = load_matrix_bin(DATA_DIR + "/matrix.bin", n);
    if (n != N_MATRIX) {
        fprintf(stderr, "WARNING: matrix is %dx%d, expected %d\n", n, n, N_MATRIX);
    }
    const float *A_ptr = A.data();

    // For YA-RMQ: need std::vector<float>
    vector<float> A_vec(A.begin(), A.end());

    // ---- Generate queries ----
    mt19937 rng(42);
    auto reg_queries  = generate_regular(N_QUERIES, n, rng);
    auto ext_queries  = generate_extreme(N_QUERIES, n, rng);

    printf("\nQueries: %d regular + %d extreme\n", N_QUERIES, N_QUERIES);
    for (int qi=0; qi<5; qi++)
        printf("Q%d: [%d,%d)x[%d,%d) h=%d w=%d\n", qi,
               reg_queries[qi].r1, reg_queries[qi].r2,
               reg_queries[qi].c1, reg_queries[qi].c2,
               reg_queries[qi].r2-reg_queries[qi].r1,
               reg_queries[qi].c2-reg_queries[qi].c1);
    printf("Extreme example: [%d,%d) x [%d,%d)\n",
           ext_queries[0].r1, ext_queries[0].r2,
           ext_queries[0].c1, ext_queries[0].c2);

    // ---- Ground truth (brute force on first query of each type) ----
    auto gt_reg = brute_force(A_ptr, n,
                               reg_queries[0].r1, reg_queries[0].r2,
                               reg_queries[0].c1, reg_queries[0].c2);
    auto gt_ext = brute_force(A_ptr, n,
                               ext_queries[0].r1, ext_queries[0].r2,
                               ext_queries[0].c1, ext_queries[0].c2);
    printf("GT Regular[0]: val=%.4f @ (%d,%d)\n", gt_reg.val, gt_reg.r, gt_reg.c);
    printf("GT Extreme[0]: val=%.4f @ (%d,%d)\n", gt_ext.val, gt_ext.r, gt_ext.c);

    // ================================================================
    // Method descriptors
    // ================================================================
    struct Method {
        string name;
        size_t index_bytes;
        bool   skip;  // set true if init fails
    };
    vector<Method> methods;

    // For storing method-specific objects (using type erasure via lambdas)
    vector<function<QResult(const Query&)>> query_fns;

    auto add_method = [&](const string &name, size_t ib, bool skip,
                          function<QResult(const Query&)> fn) {
        methods.push_back({name, ib, skip});
        query_fns.push_back(fn);
    };

    // ================================================================
    // (1) Scheme A — No SNT
    // ================================================================
    {
        printf("\n[1/8] Scheme A (No SNT, theta=%d) ...\n", THETA);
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

    // ================================================================
    // (2) Scheme A + SNT
    // ================================================================
    {
        printf("\n[2/8] Scheme A + SNT (theta=%d) ...\n", THETA);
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
            if (snt_ok) {
                printf("  SNT loaded OK\n");
            } else {
                printf("  WARNING: SNT not loaded (%s), using NoCorrector fallback\n",
                       snt_path.c_str());
            }
            size_t ib = sa->index_bytes();
            printf("  OK: %.2f KB\n", ib / 1e3);
            add_method("Scheme A + SNT", ib, false, [sa, A_ptr](const Query &q) -> QResult {
                auto res = sa->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
                return {res.r, res.c, res.val};
            });
        }
    }

    // ================================================================
    // (3) Block Decomp (B=64)
    // ================================================================
    {
        printf("\n[3/8] Block Decomp (B=%d) ...\n", BD_B);
        BlockDecompPlain *bd = new BlockDecompPlain();
        bd->build(A_ptr, n, BD_B);
        size_t ib = bd->index_bytes();
        add_method("Block Decomp (B=64)", ib, false, [bd, A_ptr](const Query &q) -> QResult {
            auto res = bd->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            return {res.r, res.c, res.val};
        });
    }

    // (4) 2D Sparse Table
    {
        printf("\n[4/8] 2D Sparse Table ...\n");
        SparseTable2DPlain *st = new SparseTable2DPlain();
        st->build(A_ptr, n);
        size_t ib = st->index_bytes();
        add_method("2D Sparse Table", ib, false, [st, A_ptr](const Query &q) -> QResult {
            auto res = st->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            return {res.r, res.c, res.val};
        });
    }

    // (5) BD + mini ST (B=32)
    {
        printf("\n[5/8] BD + mini ST (B=%d) ...\n", BD_MINI_B);
        BDminiSTPlain *bm = new BDminiSTPlain();
        bm->build(A_ptr, n, BD_MINI_B);
        size_t ib = bm->index_bytes();
        add_method("BD + mini ST (B=32)", ib, false, [bm, A_ptr](const Query &q) -> QResult {
            auto res = bm->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            return {res.r, res.c, res.val};
        });
    }

    // (6) 2D Segment Tree
    {
        printf("\n[6/8] 2D Segment Tree (float) ...\n");
        SegmentTree2DFloat *seg = new SegmentTree2DFloat();
        seg->build(A_ptr, n);
        size_t ib = seg->index_bytes();
        add_method("2D Segment Tree", ib, false, [seg](const Query &q) -> QResult {
            auto res = seg->query(q.r1, q.r2, q.c1, q.c2);
            return {res.r, res.c, res.val};
        });
    }

    // (7) YA-RMQ Learned Index (jt.new.hpp 缺失时自动跳过)
#if HAVE_YA_RMQ
    {
        printf("\n[7/8] YA-RMQ Learned Index ...\n");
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
    }
#else
    printf("\n[7/8] YA-RMQ skipped (jt.new.hpp not present)\n");
#endif

    // (8) Scheme A Full — all power-of-2 rectangle shapes
    {
        printf("\n[8/8] Scheme A Full (all shapes, theta=%d) ...\n", THETA);
        auto *sf = new SchemeAFull();
        string full_path = DATA_DIR + "/models_full_theta" + to_string(THETA) + ".bin";
        bool ok = sf->load(full_path);
        if (!ok) {
            printf("  FAILED to load %s — skipping\n", full_path.c_str());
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

    // ================================================================
    // Benchmark
    // ================================================================
    printf("\n============================================\n");
    printf("Running benchmarks...\n");
    printf("============================================\n\n");

    struct BenchResult {
        string method;
        string query_type;
        double avg_time_ns;
        size_t index_bytes;
    };
    vector<BenchResult> results;

    auto run_bench = [&](const string &qtype, const vector<Query> &queries) {
        printf("  %s:\n", qtype.c_str());

        for (size_t mi = 0; mi < methods.size(); mi++) {
            if (methods[mi].skip) {
                printf("    %-25s  SKIPPED\n", methods[mi].name.c_str());
                results.push_back({methods[mi].name, qtype, 0.0, methods[mi].index_bytes});
                continue;
            }

            printf("    %-25s ... ", methods[mi].name.c_str());
            fflush(stdout);

            // Warmup
            printf(" warmup"); fflush(stdout);
            for (int w = 0; w < WARMUP; w++) {
                query_fns[mi](queries[w % queries.size()]);
            }
            printf(" ok timed"); fflush(stdout);

            // Timed: N_RUNS repeated passes over the same N_QUERIES queries;
            // report the mean of the per-run averages (frozen protocol).
            double run_avgs[N_RUNS];
            for (int rep = 0; rep < N_RUNS; rep++) {
                auto t0 = high_resolution_clock::now();
                for (int i = 0; i < N_QUERIES; i++) {
                    query_fns[mi](queries[i]);
                }
                auto t1 = high_resolution_clock::now();
                run_avgs[rep] =
                    (double)duration_cast<nanoseconds>(t1 - t0).count() / N_QUERIES;
            }
            double avg_ns = 0.0;
            for (int rep = 0; rep < N_RUNS; rep++) avg_ns += run_avgs[rep];
            avg_ns /= N_RUNS;

            printf("    %-25s  %10.1f ns  |  %.2f MB\n",
                   methods[mi].name.c_str(), avg_ns,
                   methods[mi].index_bytes / 1e6);
            results.push_back({methods[mi].name, qtype, avg_ns, methods[mi].index_bytes});
        }
    };

    run_bench("Regular",  reg_queries);
    printf("\n");
    run_bench("Extreme",  ext_queries);

    // ================================================================
    // Correctness: verify all methods return same minimum VALUE
    // (check first 10 queries of each type)
    // ================================================================
    printf("\n============================================\n");
    printf("Correctness check (first 10 queries)...\n");
    printf("============================================\n");

    auto check_correctness = [&](const string &label, const vector<Query> &qs) {
        printf("  %s:\n", label.c_str());
        int n_check = min(10, (int)qs.size());
        bool all_ok = true;
        for (int qi = 0; qi < n_check; qi++) {
            auto gt = brute_force(A_ptr, n, qs[qi].r1, qs[qi].r2,
                                  qs[qi].c1, qs[qi].c2);
            for (size_t mi = 0; mi < methods.size(); mi++) {
                if (methods[mi].skip) continue;
                auto res = query_fns[mi](qs[qi]);
                if (std::abs(res.val - gt.val) > 1e-6f) {
                    printf("    Q%d %-25s: MISMATCH! gt=%.4f@(%d,%d)  got=%.4f@(%d,%d)\n",
                           qi, methods[mi].name.c_str(),
                           gt.val, gt.r, gt.c, res.val, res.r, res.c);
                    all_ok = false;
                }
            }
        }
        if (all_ok) printf("    All %d queries: PASS\n", n_check);
    };

    check_correctness("Regular", reg_queries);
    check_correctness("Extreme", ext_queries);

    // ================================================================
    // Export CSV
    // ================================================================
    string csv_path = DATA_DIR + "/benchmark_7methods.csv";
    ofstream csv(csv_path);
    csv << "method,query_type,avg_time_ns,index_bytes,n_queries,runs\n";
    for (auto &r : results) {
        csv << r.method << "," << r.query_type << ","
            << r.avg_time_ns << "," << r.index_bytes << ","
            << N_QUERIES << "," << N_RUNS << "\n";
    }
    csv.close();
    printf("\nResults written to %s\n", csv_path.c_str());

    printf("\nDone.\n");
    return 0;
}
