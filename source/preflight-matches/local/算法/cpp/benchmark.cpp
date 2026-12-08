/**
 * benchmark.cpp — 2D Learned RMQ (Our Scheme + 4 traditional baselines)
 * ========================================================================
 * Methods:
 *   (1) Our Scheme          — 整除铺满 + 余料递归                  (rmq_scheme_b.h)
 *   (2) Our Scheme + SNT    — 同上 + SNT O(1) 查表修正, 极端查询优化
 *   (3) Block Decomp        — B=64, 传统                          (rmq_block_decomp.h)
 *   (4) 2D Sparse Table     — O(1) 上界, 经典                     (rmq_sparse_table.h)
 *   (5) BD + mini ST        — B=32, 混合                          (rmq_bd_mini_st.h)
 *   (6) 2D Segment Tree     — O(log^2 n)                          (rmq_segtree.h)
 *
 * Query types:
 *   Regular:  h,w in [16, 4096], 500 queries
 *   Extreme:  h in [128,256], w in [2,8], 500 queries
 *
 * Compile:
 *   g++ -std=c++17 -O3 -march=native -o benchmark benchmark.cpp
 *
 * Output: benchmark.csv
 */

#include "rmq_common.h"
#include "rmq_scheme_b.h"
#include "rmq_block_decomp.h"
#include "rmq_sparse_table.h"
#include "rmq_bd_mini_st.h"
#include "rmq_segtree.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace std::chrono;

const int N_QUERIES = 10000;  // frozen protocol: 10^4 queries per workload
const int N_RUNS    = 5;      // frozen protocol: average of five repeated runs
const int WARMUP    = 20;
// N_MATRIX removed — n is read dynamically from matrix.bin
// θ — 默认 4, 可用 RMQ_THETA 环境变量覆盖 (E6 SST 行与 E4 主配置 θ 对齐; GRF 保持默认 4)
const int THETA     = []() -> int {
    const char *e = getenv("RMQ_THETA");
    return e ? atoi(e) : 4;
}();
const int BD_B      = 64;
const int BD_MINI_B = 32;

// ---- cwd 自适应 ----
const string DATA_DIR = []() -> string {
    const char *env = getenv("RMQ_DATA_DIR");
    if (env) return string(env);
    // 尝试常见位置
    ifstream test1("output/matrix.bin");  if (test1) { test1.close(); return "output"; }
    ifstream test2("../output/matrix.bin"); if (test2) { test2.close(); return "../output"; }
    return "output";
}();

// ---- 查询生成 ----
vector<Query> generate_regular(int nq, int n, mt19937 &rng) {
    uniform_int_distribution<int> dh(16, n), dw(16, n);
    vector<Query> qs;
    for (int i = 0; i < nq; i++) {
        int h = dh(rng), w = dw(rng);
        int r1 = uniform_int_distribution<int>(0, n - h)(rng);
        int c1 = uniform_int_distribution<int>(0, n - w)(rng);
        qs.push_back({r1, r1 + h, c1, c1 + w});
    }
    return qs;
}

vector<Query> generate_extreme(int nq, int n, mt19937 &rng) {
    uniform_int_distribution<int> dh(128, 256), dw(2, 8);
    vector<Query> qs;
    for (int i = 0; i < nq; i++) {
        int h = dh(rng), w = dw(rng);
        int r1 = uniform_int_distribution<int>(0, n - h)(rng);
        int c1 = uniform_int_distribution<int>(0, n - w)(rng);
        qs.push_back({r1, r1 + h, c1, c1 + w});
    }
    return qs;
}

// ---- 矩阵加载 ----
vector<float> load_matrix_bin(const string &path, int &n) {
    ifstream f(path, ios::binary);
    if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path.c_str()); exit(1); }
    n = read_i32(f);
    vector<float> A(n * n);
    f.read(reinterpret_cast<char *>(A.data()), n * n * sizeof(float));
    printf("Loaded matrix: %dx%d (%.1f MB)\n", n, n, A.size() * 4 / 1e6);
    return A;
}

int main() {
    printf("============================================\n");
    printf(" 2D Learned RMQ — Benchmark\n");
    printf(" (1) Our Scheme         — 整除铺满+余料递归\n");
    printf(" (2) Our Scheme + SNT   — 同上 + SNT 查表\n");
    printf(" (3) Block Decomp (B=64)\n");
    printf(" (4) 2D Sparse Table\n");
    printf(" (5) BD + mini ST (B=32)\n");
    printf(" (6) 2D Segment Tree\n");
    printf("============================================\n\n");

    // ---- 加载矩阵 ----
    int n;
    auto A = load_matrix_bin(DATA_DIR + "/matrix.bin", n);
    const float *A_ptr = A.data();

    // ---- 生成查询 ----
    mt19937 rng(42);
    auto reg_q = generate_regular(N_QUERIES, n, rng);
    auto ext_q = generate_extreme(N_QUERIES, n, rng);
    printf("\nQueries: %d regular + %d extreme\n\n", N_QUERIES, N_QUERIES);

    // ---- 方法注册 ----
    struct Method { string name; size_t ib; bool skip; };
    vector<Method> methods;
    vector<function<RMQResult(const Query &)>> fns;

    auto add = [&](const string &name, size_t ib, bool skip,
                   function<RMQResult(const Query &)> fn) {
        methods.push_back({name, ib, skip});
        fns.push_back(fn);
    };

    // ---- 加载 SNT ----
    string snt_path = DATA_DIR + "/snt.bin";
    bool snt_ok = false;
    { ifstream t(snt_path, ios::binary); snt_ok = t.good(); }
    printf("SNT: %s\n", snt_ok ? snt_path.c_str() : "not found (Our Scheme+SNT will skip)");

    string model_path = DATA_DIR + "/models_theta" + to_string(THETA) + ".bin";

    // (1) Our Scheme
    {
        printf("\n[1/6] Our Scheme (theta=%d) ...\n", THETA);
        auto *os = new SchemeB();
        if (!os->load(model_path)) { printf("  FAILED\n"); add("Our Scheme", 0, true, [](const Query &){ return RMQResult(); }); }
        else {
            os->set_matrix_size(n);
            printf("  OK: %.1f KB\n", os->index_bytes() / 1e3);
            add("Our Scheme", os->index_bytes(), false, [os, A_ptr](const Query &q){
                return os->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            });
        }
    }

    // (1b) 消融: routing-only (绕过模型, 每个正方形暴力扫描)
    // 量化"学习层"相对于"同空间路由表 + 格内暴力"的贡献。
    if (getenv("RMQ_ROUTING_ONLY_ABLATION")) {
        printf("\n[1b] Our Scheme routing-only ablation ...\n");
        auto *os = new SchemeB();
        if (!os->load(model_path)) { printf("  FAILED\n"); }
        else {
            os->set_matrix_size(n);
            os->routing_only = true;
            add("RoutingOnly", os->index_bytes(), false, [os, A_ptr](const Query &q){
                return os->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            });
        }
    }

    // (2) Our Scheme + SNT
    {
        printf("\n[2/6] Our Scheme + SNT (theta=%d) ...\n", THETA);
        auto *os = new SchemeB();
        if (!os->load(model_path)) { printf("  FAILED\n"); add("Our Scheme+SNT", 0, true, [](const Query &){ return RMQResult(); }); }
        else {
            os->set_matrix_size(n);
            if (snt_ok) { os->use_snt = true; os->load_snt(snt_path); }
            printf("  OK: %.1f KB (SNT=%s)\n", os->index_bytes() / 1e3, os->snt.active() ? "on" : "off");
            add("Our Scheme+SNT", os->index_bytes(), false, [os, A_ptr](const Query &q){
                return os->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            });
        }
    }

    // (3) Block Decomp
    {   printf("\n[3/6] Block Decomp (B=%d) ...\n", BD_B);
        auto *bd = new BlockDecomp(); bd->build(A_ptr, n, BD_B);
        add("Block Decomp", bd->index_bytes(), false, [bd, A_ptr](const Query &q){ return bd->query(A_ptr, q.r1, q.r2, q.c1, q.c2); }); }

    // (4) 2D Sparse Table
    {   printf("\n[4/6] 2D Sparse Table ...\n");
        auto *st = new SparseTable2D(); st->build(A_ptr, n);
        add("2D Sparse Table", st->index_bytes(), false, [st, A_ptr](const Query &q){ return st->query(A_ptr, q.r1, q.r2, q.c1, q.c2); }); }

    // (5) BD + mini ST
    {   printf("\n[5/6] BD + mini ST (B=%d) ...\n", BD_MINI_B);
        auto *bm = new BDminiST(); bm->build(A_ptr, n, BD_MINI_B);
        add("BD+mini-ST", bm->index_bytes(), false, [bm, A_ptr](const Query &q){ return bm->query(A_ptr, q.r1, q.r2, q.c1, q.c2); }); }

    // (6) 2D Segment Tree
    {   printf("\n[6/6] 2D Segment Tree ...\n");
        auto *seg = new SegmentTree2D(); seg->build(A_ptr, n);
        add("2D SegTree", seg->index_bytes(), false, [seg](const Query &q){ return seg->query(q.r1, q.r2, q.c1, q.c2); }); }

    // ============================================================
    // Benchmark
    // ============================================================
    printf("\n============================================\nRunning benchmarks...\n============================================\n\n");

    struct BenchRow { string method, qtype; double ns; size_t ib; };
    vector<BenchRow> results;

    auto run = [&](const string &qtype, const vector<Query> &qs) {
        printf("  %s:\n", qtype.c_str());
        for (size_t mi = 0; mi < methods.size(); mi++) {
            if (methods[mi].skip) { printf("    %-22s SKIPPED\n", methods[mi].name.c_str()); continue; }
            printf("    %-22s ... ", methods[mi].name.c_str()); fflush(stdout);
            for (int w = 0; w < WARMUP; w++) fns[mi](qs[w % qs.size()]);
            // N_RUNS repeated passes over the same N_QUERIES queries;
            // report the mean of the per-run averages (frozen protocol).
            double run_avgs[N_RUNS];
            for (int rep = 0; rep < N_RUNS; rep++) {
                auto t0 = high_resolution_clock::now();
                for (int i = 0; i < N_QUERIES; i++) fns[mi](qs[i]);
                auto t1 = high_resolution_clock::now();
                run_avgs[rep] =
                    (double)duration_cast<nanoseconds>(t1 - t0).count() / N_QUERIES;
            }
            double avg_ns = 0.0;
            for (int rep = 0; rep < N_RUNS; rep++) avg_ns += run_avgs[rep];
            avg_ns /= N_RUNS;
            printf("%10.1f ns | %.2f MB\n", avg_ns, methods[mi].ib / 1e6);
            results.push_back({methods[mi].name, qtype, avg_ns, methods[mi].ib});
        }
    };

    run("Regular", reg_q); printf("\n");
    run("Extreme", ext_q);

    // ---- CSV ----
    ofstream csv("benchmark.csv");
    csv << "method,query_type,avg_time_ns,index_bytes,n_queries,runs\n";
    for (auto &r : results) csv << r.method << "," << r.qtype << "," << r.ns << "," << r.ib
                                 << "," << N_QUERIES << "," << N_RUNS << "\n";
    csv.close();
    printf("\nDone. Results -> benchmark.csv\n");
    return 0;
}
