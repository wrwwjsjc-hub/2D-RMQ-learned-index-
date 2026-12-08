/**
 * verify_correctness.cpp — 实验1: 正确性验证 (position-level argmin)
 * =====================================================================
 * 对每个方法 × 每个查询类型, 与暴力扫描 ground truth 做逐条 (r,c) 位置级比对。
 *
 * Ground truth 约定 (与论文一致): 行主序严格 '<', 返回"左上角优先"的 argmin,
 * 即 rmq_common.h::brute_force() 的实现 (strict <, 先最小行、再最小列)。
 *
 * 每个查询按三类结果分类:
 *   exact      — 位置 (r,c) 与值 (val) 均与 ground truth 一致
 *   tie_break  — 值一致, 但位置不同 (最小值并列, 平局约定差异, 非错误)
 *   error      — 值不一致 (真正的正确性 bug, 应为 0)
 *
 * 关键观察: SegmentTree2D::better() 用 '<=' 平局约定, 其余方法用严格 '<';
 * 在存在并列最小值的数据 (如 int16 的 NOAA SST) 上, SegTree 可能返回不同的
 * (但仍有效) argmin 位置。GRF 为连续 float, 无并列, 所有方法应 100% exact。
 *
 * 编译 (在 $ALGO_DIR/cpp 内, 与 benchmark.cpp 同法):
 *   g++ -std=c++17 -O3 -march=native -fopenmp -o verify verify_correctness.cpp
 *
 * 运行:
 *   RMQ_DATA_DIR=<outdir> ./verify   # 读取 <outdir>/matrix.bin 等
 *
 * 输出:
 *   stdout → verify.log                (人读摘要 + 平局差异样例)
 *   verify_correctness.csv             (逐方法 × 逐类别统计)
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

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;

// ================================================================
// 查询数量 (默认 ≥ 10^4, 覆盖 regular/extreme + 边界/退化/幂次/满矩阵)
// ================================================================
int N_REGULAR  = 3000;   // h,w ∈ [16, n]  (与 benchmark 同分布)
int N_EXTREME  = 3000;   // h ∈ [128,256], w ∈ [2,8]
int N_SMALL    = 3000;   // h,w ∈ [1, 40]   (暴力兜底 / s=0 路径)
int N_BOUNDARY = 600;    // 锚定 0/n 边界
int N_STRIPS   = 600;    // h=1 或 w=1 的退化长条 (长宽比极端)
int N_POW2     = 300;    // h=w=2^k 幂次对齐 (模型路径)
int N_FULL     = 10;     // h=w=n 满矩阵

const int BD_B      = 64;
const int BD_MINI_B = 32;
// θ — 默认 4, 可用 RMQ_THETA 环境变量覆盖 (与 benchmark_7methods.cpp 对齐)
const int THETA     = []() -> int {
    const char *e = getenv("RMQ_THETA");
    return e ? atoi(e) : 4;
}();

// ---- cwd 自适应 (与 benchmark.cpp 一致) ----
const string DATA_DIR = []() -> string {
    const char *env = getenv("RMQ_DATA_DIR");
    if (env) return string(env);
    ifstream test1("output/matrix.bin"); if (test1) { test1.close(); return "output"; }
    ifstream test2("../output/matrix.bin"); if (test2) { test2.close(); return "../output"; }
    return "output";
}();

// ================================================================
// 矩阵加载 (与 benchmark.cpp 一致)
// ================================================================
vector<float> load_matrix_bin(const string &path, int &n) {
    ifstream f(path, ios::binary);
    if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path.c_str()); exit(1); }
    n = read_i32(f);
    vector<float> A(size_t(n) * size_t(n));
    f.read(reinterpret_cast<char *>(A.data()),
           std::streamsize(size_t(n) * size_t(n) * sizeof(float)));
    printf("Loaded matrix: %dx%d (%.1f MB)\n", n, n, A.size() * 4 / 1e6);
    return A;
}

// ================================================================
// 查询生成
// ================================================================
struct Category { string name; vector<Query> qs; };

vector<Query> gen_regular(int nq, int n, mt19937 &rng) {
    uniform_int_distribution<int> dh(16, n), dw(16, n);
    vector<Query> qs; qs.reserve(nq);
    for (int i = 0; i < nq; i++) {
        int h = dh(rng), w = dw(rng);
        int r1 = uniform_int_distribution<int>(0, n - h)(rng);
        int c1 = uniform_int_distribution<int>(0, n - w)(rng);
        qs.push_back({r1, r1 + h, c1, c1 + w});
    }
    return qs;
}

vector<Query> gen_extreme(int nq, int n, mt19937 &rng) {
    uniform_int_distribution<int> dh(128, 256), dw(2, 8);
    vector<Query> qs; qs.reserve(nq);
    for (int i = 0; i < nq; i++) {
        int h = dh(rng), w = dw(rng);
        int r1 = uniform_int_distribution<int>(0, n - h)(rng);
        int c1 = uniform_int_distribution<int>(0, n - w)(rng);
        qs.push_back({r1, r1 + h, c1, c1 + w});
    }
    return qs;
}

vector<Query> gen_small(int nq, int n, mt19937 &rng) {
    uniform_int_distribution<int> d(1, 40);
    vector<Query> qs; qs.reserve(nq);
    for (int i = 0; i < nq; i++) {
        int h = d(rng), w = d(rng);
        int r1 = uniform_int_distribution<int>(0, n - h)(rng);
        int c1 = uniform_int_distribution<int>(0, n - w)(rng);
        qs.push_back({r1, r1 + h, c1, c1 + w});
    }
    return qs;
}

vector<Query> gen_boundary(int nq, int n, mt19937 &rng) {
    // 锚定 0 或 n 边界的查询: 覆盖 r1=0 / c1=0 / r2=n / c2=n 四种, 尺寸混合
    vector<Query> qs; qs.reserve(nq);
    for (int i = 0; i < nq; i++) {
        int kind = i % 4;
        int h = uniform_int_distribution<int>(1, n)(rng);
        int w = uniform_int_distribution<int>(1, n)(rng);
        int r1 = 0, c1 = 0, r2 = h, c2 = w;
        switch (kind) {
            case 0: r1 = 0; c1 = 0;             r2 = h; c2 = w; break; // 左上
            case 1: r1 = 0;             c1 = n - w; r2 = h; c2 = n; break; // 右上
            case 2: r1 = n - h; c1 = 0; r2 = n; c2 = w; break; // 左下
            case 3: r1 = n - h; c1 = n - w; r2 = n; c2 = n; break; // 右下
        }
        qs.push_back({r1, r2, c1, c2});
    }
    return qs;
}

vector<Query> gen_strips(int nq, int n, mt19937 &rng) {
    // 退化长条: 单行 (h=1) 或单列 (w=1), 另一维取较大范围 → 长宽比极端
    vector<Query> qs; qs.reserve(nq);
    for (int i = 0; i < nq; i++) {
        if (i % 2 == 0) {
            int w = uniform_int_distribution<int>(2, n)(rng);
            int r1 = uniform_int_distribution<int>(0, n - 1)(rng);
            int c1 = uniform_int_distribution<int>(0, n - w)(rng);
            qs.push_back({r1, r1 + 1, c1, c1 + w});
        } else {
            int h = uniform_int_distribution<int>(2, n)(rng);
            int r1 = uniform_int_distribution<int>(0, n - h)(rng);
            int c1 = uniform_int_distribution<int>(0, n - 1)(rng);
            qs.push_back({r1, r1 + h, c1, c1 + 1});
        }
    }
    return qs;
}

vector<Query> gen_pow2(int nq, int n, mt19937 &rng) {
    // h=w=2^k, k ∈ [4, log2(n)]: 覆盖每一级训练尺度 (模型路由主路径)
    vector<int> ks;
    for (int k = 4; (1 << k) <= n; k++) ks.push_back(k);
    vector<Query> qs; qs.reserve(nq);
    for (int i = 0; i < nq; i++) {
        int k = ks[i % ks.size()];
        int s = 1 << k;
        int r1 = uniform_int_distribution<int>(0, n - s)(rng);
        int c1 = uniform_int_distribution<int>(0, n - s)(rng);
        qs.push_back({r1, r1 + s, c1, c1 + s});
    }
    return qs;
}

vector<Query> gen_full(int nq, int n, mt19937 &) {
    vector<Query> qs; qs.reserve(nq);
    for (int i = 0; i < nq; i++) qs.push_back({0, n, 0, n});
    return qs;
}

// ================================================================
// 结果分类
// ================================================================
inline bool val_eq(float a, float b) {
    return std::fabs(double(a) - double(b)) <= 1e-6;
}

enum Outcome { EXACT = 0, TIE_BREAK = 1, ERROR = 2 };

Outcome classify(const RMQResult &gt, const RMQResult &res) {
    if (res.r < 0 || res.c < 0) return ERROR;          // 方法未返回有效位置
    if (!val_eq(gt.val, res.val)) return ERROR;        // 值不一致 → 真错误
    if (res.r != gt.r || res.c != gt.c) return TIE_BREAK; // 值一致但位置不同
    return EXACT;
}

// ================================================================
// main
// ================================================================
int main(int argc, char **argv) {
    // 可选: 命令行覆盖查询数量 (仅用于调试, 默认 ≥10^4)
    if (argc >= 2) { N_REGULAR = atoi(argv[1]); N_EXTREME = N_SMALL = N_REGULAR; }
    if (argc >= 3) N_FULL = atoi(argv[2]);

    printf("============================================\n");
    printf(" 实验1 · 正确性验证 (position-level argmin)\n");
    printf("============================================\n\n");

    // ---- 加载矩阵 ----
    int n;
    auto A = load_matrix_bin(DATA_DIR + "/matrix.bin", n);
    const float *A_ptr = A.data();

#ifdef _OPENMP
    int nthreads = 0;
#pragma omp parallel
    { nthreads = omp_get_num_threads(); }
    printf("OpenMP: %d threads\n\n", nthreads);
#else
    printf("OpenMP: disabled (compiled without -fopenmp)\n\n");
#endif

    // ---- 生成查询 ----
    mt19937 rng(42);
    vector<Category> cats;
    cats.push_back({"regular",  gen_regular (N_REGULAR,  n, rng)});
    cats.push_back({"extreme",  gen_extreme (N_EXTREME,  n, rng)});
    cats.push_back({"small",    gen_small   (N_SMALL,    n, rng)});
    cats.push_back({"boundary", gen_boundary(N_BOUNDARY, n, rng)});
    cats.push_back({"strips",   gen_strips  (N_STRIPS,   n, rng)});
    cats.push_back({"pow2",     gen_pow2    (N_POW2,     n, rng)});
    cats.push_back({"full",     gen_full    (N_FULL,     n, rng)});

    size_t total_q = 0;
    printf("Query categories:\n");
    for (auto &c : cats) { total_q += c.qs.size(); printf("  %-9s %zu\n", c.name.c_str(), c.qs.size()); }
    printf("  TOTAL     %zu\n\n", total_q);

    // ---- 方法注册 ----
    struct Method { string name; bool skip; function<RMQResult(const Query &)> fn; };
    vector<Method> methods;

    // SNT 检测
    string snt_path = DATA_DIR + "/snt.bin";
    bool snt_ok = false;
    { ifstream t(snt_path, ios::binary); snt_ok = t.good(); }

    // 默认验证 f32 模型 (消除 f16 权重量化误差; 空间与 f16 相同, 见实验5消融)。
    // 两者均须为 PHI_CERT=1 导出 (存储 φ_cert = ⌈φ_q+0.5⌉, 吸收 δq 与取整),
    // 与 rmq_scheme_b.h 的 radius = φ 语义一致。
    // RMQ_VERIFY_F16=1: 改验 released f16 bins (models_theta{THETA}.bin) —
    // E4 phi_fix 的 after 验证 (paper Table 4.4 修复后行)。
    string model_path = DATA_DIR + "/models_theta" + to_string(THETA) + "_f32.bin";
    if (getenv("RMQ_VERIFY_F16") != nullptr)
        model_path = DATA_DIR + "/models_theta" + to_string(THETA) + ".bin";

    // (1) Our Scheme (No SNT)
    {
        auto *os = new SchemeB();
        if (!os->load(model_path)) {
            methods.push_back({"Our Scheme", true, [](const Query &){ return RMQResult(); }});
        } else {
            os->set_matrix_size(n);
            methods.push_back({"Our Scheme", false, [os, A_ptr](const Query &q){
                return os->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            }});
        }
    }

    // (2) Our Scheme + SNT
    {
        auto *os = new SchemeB();
        if (!os->load(model_path)) {
            methods.push_back({"Our Scheme+SNT", true, [](const Query &){ return RMQResult(); }});
        } else {
            os->set_matrix_size(n);
            if (snt_ok) { os->use_snt = true; os->load_snt(snt_path); }
            methods.push_back({"Our Scheme+SNT", !snt_ok, [os, A_ptr](const Query &q){
                return os->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            }});
        }
    }

    // (3) Block Decomp
    { auto *bd = new BlockDecomp(); bd->build(A_ptr, n, BD_B);
      methods.push_back({"Block Decomp", false, [bd, A_ptr](const Query &q){
          return bd->query(A_ptr, q.r1, q.r2, q.c1, q.c2); } }); }

    // (4) 2D Sparse Table
    { auto *st = new SparseTable2D(); st->build(A_ptr, n);
      methods.push_back({"2D Sparse Table", false, [st, A_ptr](const Query &q){
          return st->query(A_ptr, q.r1, q.r2, q.c1, q.c2); } }); }

    // (5) BD + mini ST
    { auto *bm = new BDminiST(); bm->build(A_ptr, n, BD_MINI_B);
      methods.push_back({"BD+mini-ST", false, [bm, A_ptr](const Query &q){
          return bm->query(A_ptr, q.r1, q.r2, q.c1, q.c2); } }); }

    // (6) 2D Segment Tree (query 无 A 指针, 内部存矩阵引用)
    { auto *seg = new SegmentTree2D(); seg->build(A_ptr, n);
      methods.push_back({"2D SegTree", false, [seg](const Query &q){
          return seg->query(q.r1, q.r2, q.c1, q.c2); } }); }

    // ---- 计算 ground truth (OpenMP 并行, 大查询动态调度) ----
    printf("Computing ground truth (%zu queries) ...\n", total_q);
    vector<vector<RMQResult>> gt(cats.size());
    auto t0 = chrono::high_resolution_clock::now();
    for (size_t ci = 0; ci < cats.size(); ci++) {
        auto &qs = cats[ci].qs;
        gt[ci].resize(qs.size());
#pragma omp parallel for schedule(dynamic, 8)
        for (long i = 0; i < (long)qs.size(); i++)
            gt[ci][i] = brute_force(A_ptr, n, qs[i].r1, qs[i].r2, qs[i].c1, qs[i].c2);
    }
    auto t1 = chrono::high_resolution_clock::now();
    printf("Ground truth done in %.2f s\n\n",
           chrono::duration_cast<chrono::nanoseconds>(t1 - t0).count() / 1e9);

    // ---- 逐方法逐类别比对 ----
    // stats[mi][ci] = {exact, tie_break, error}
    vector<vector<long>> cnt_exact(methods.size(), vector<long>(cats.size(), 0));
    vector<vector<long>> cnt_tie  (methods.size(), vector<long>(cats.size(), 0));
    vector<vector<long>> cnt_err  (methods.size(), vector<long>(cats.size(), 0));

    // 每个方法收集至多 5 个平局差异样例 (诊断用)
    struct Example { string cat; int r1, r2, c1, c2; int gr, gc; int mr, mc; float val; };
    vector<vector<Example>> examples(methods.size());

    // 补实验2 E3: RMQ_DUMP_MISMATCH=1 时完整导出所有不一致查询 (tie-break 审计输入)
    const bool dump_mismatch = getenv("RMQ_DUMP_MISMATCH") != nullptr;
    struct MismatchRow { string method, cat; int r1, r2, c1, c2; int gr, gc; int mr, mc; float val; int kind; };
    vector<MismatchRow> mismatch_all;

    for (size_t mi = 0; mi < methods.size(); mi++) {
        if (methods[mi].skip) continue;
        for (size_t ci = 0; ci < cats.size(); ci++) {
            auto &qs = cats[ci].qs;
            for (size_t i = 0; i < qs.size(); i++) {
                RMQResult res = methods[mi].fn(qs[i]);
                Outcome o = classify(gt[ci][i], res);
                if (o == EXACT)      cnt_exact[mi][ci]++;
                else if (o == TIE_BREAK) {
                    cnt_tie[mi][ci]++;
                    if (examples[mi].size() < 5)
                        examples[mi].push_back({cats[ci].name, qs[i].r1, qs[i].r2, qs[i].c1, qs[i].c2,
                                                gt[ci][i].r, gt[ci][i].c, res.r, res.c, res.val});
                    if (dump_mismatch)
                        mismatch_all.push_back({methods[mi].name, cats[ci].name,
                                                qs[i].r1, qs[i].r2, qs[i].c1, qs[i].c2,
                                                gt[ci][i].r, gt[ci][i].c, res.r, res.c, res.val, 1});
                }
                else {
                    cnt_err[mi][ci]++;
                    if (dump_mismatch)
                        mismatch_all.push_back({methods[mi].name, cats[ci].name,
                                                qs[i].r1, qs[i].r2, qs[i].c1, qs[i].c2,
                                                gt[ci][i].r, gt[ci][i].c, res.r, res.c, res.val, 2});
                }
            }
        }
    }

    if (dump_mismatch) {
        ofstream mf("mismatch_queries.csv");
        mf << "method,category,r1,r2,c1,c2,gt_r,gt_c,got_r,got_c,val,kind\n";
        for (auto &m : mismatch_all)
            mf << m.method << "," << m.cat << "," << m.r1 << "," << m.r2 << ","
               << m.c1 << "," << m.c2 << "," << m.gr << "," << m.gc << ","
               << m.mr << "," << m.mc << "," << m.val << "," << m.kind << "\n";
        mf.close();
        printf("Dumped %zu mismatch queries -> mismatch_queries.csv\n", mismatch_all.size());
    }

    // ---- 输出 ----
    printf("============================================\n");
    printf(" 结果汇总 (exact = 位置+值一致; tie = 值一致位置不同; err = 值不一致)\n");
    printf("============================================\n");
    printf("%-17s", "method");
    for (auto &c : cats) printf(" %11s", c.name.c_str());
    printf(" %11s\n", "TOTAL");
    for (auto &c : cats) printf(" %11s", "e/t/r");
    printf(" %11s\n", "e/t/r");

    for (size_t mi = 0; mi < methods.size(); mi++) {
        if (methods[mi].skip) { printf("%-17s  SKIPPED\n", methods[mi].name.c_str()); continue; }
        printf("%-17s", methods[mi].name.c_str());
        long te = 0, tt = 0, tr = 0;
        for (size_t ci = 0; ci < cats.size(); ci++) {
            long e = cnt_exact[mi][ci], t = cnt_tie[mi][ci], r = cnt_err[mi][ci];
            te += e; tt += t; tr += r;
            printf(" %4ld/%ld/%ld", e, t, r);
        }
        printf(" %4ld/%ld/%ld\n", te, tt, tr);
    }
    printf("\n");

    // ---- 平局差异样例 ----
    printf("============================================\n");
    printf(" 平局差异样例 (值一致但位置不同, 非错误)\n");
    printf("============================================\n");
    bool any_tie = false;
    for (size_t mi = 0; mi < methods.size(); mi++) {
        if (examples[mi].empty()) continue;
        any_tie = true;
        printf("[%s]\n", methods[mi].name.c_str());
        for (auto &e : examples[mi]) {
            printf("  %-9s rect=[%d,%d)x[%d,%d)  gt=(%d,%d)  got=(%d,%d)  val=%.1f\n",
                   e.cat.c_str(), e.r1, e.r2, e.c1, e.c2, e.gr, e.gc, e.mr, e.mc, e.val);
        }
    }
    if (!any_tie) printf("  (无平局差异 — 所有方法在所有查询上位置+值完全一致)\n");
    printf("\n");

    // ---- 总判定 ----
    long total_err = 0;
    for (size_t mi = 0; mi < methods.size(); mi++)
        for (size_t ci = 0; ci < cats.size(); ci++)
            total_err += cnt_err[mi][ci];

    printf("============================================\n");
    if (total_err == 0) {
        printf(" VERDICT: PASS — 所有方法在所有查询上最小值 value 均与 ground truth 一致\n");
    } else {
        printf(" VERDICT: FAIL — %ld 处 value 不一致 (正确性 bug, 需排查)\n", total_err);
    }
    printf(" (平局差异不计入 FAIL, 属并列最小值的 tie-break 约定差异)\n");
    printf("============================================\n");

    // ---- CSV ----
    ofstream csv("verify_correctness.csv");
    csv << "method,category,total,exact,tie_break,error\n";
    for (size_t mi = 0; mi < methods.size(); mi++) {
        if (methods[mi].skip) continue;
        long te = 0, tt = 0, tr = 0;
        for (size_t ci = 0; ci < cats.size(); ci++) {
            long e = cnt_exact[mi][ci], t = cnt_tie[mi][ci], r = cnt_err[mi][ci];
            csv << methods[mi].name << "," << cats[ci].name << "," << cats[ci].qs.size()
                << "," << e << "," << t << "," << r << "\n";
            te += e; tt += t; tr += r;
        }
        csv << methods[mi].name << ",ALL," << total_q << "," << te << "," << tt << "," << tr << "\n";
    }
    csv.close();
    printf("CSV -> verify_correctness.csv\n");

    return total_err == 0 ? 0 : 1;
}
