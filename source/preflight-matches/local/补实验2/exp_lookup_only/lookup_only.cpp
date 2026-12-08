/**
 * lookup_only.cpp — 实验9: lookup-only 消融 (修改计划 E9)
 * ================================================================
 * 同一引擎对象先测 LEARNED (正常路径: 路由 + 预测 + 邻域扫描),
 * 再把所有尺度的 W_ptr 全部置 -1 (全部 poison) 测 LOOKUP-ONLY
 * (纯分解 + 整块暴力扫描, 路由表仅剩寻址开销)。
 * 两者之差 = 学习型部分 (预测 + 邻域扫描替代整块扫描) 的净收益。
 *
 * Workloads (全部 mt19937 seed=42, 各 500 条, WARMUP=20):
 *   Regular:  h,w ∈ U[16,N]   (frozen 分布)
 *   Extreme:  h ∈ U[128,256], w ∈ U[2,8]
 *   Square s: h = w = s, s ∈ {16, 256, 1024, 4096} — 每个查询恰分解为一个
 *             学习方块 (整除铺满, 无余料), 隔离单尺度 learned vs brute 比值
 *             (paper Table 4.7 的 4 行)
 * 每条查询与前 100 条暴力对照 value。
 *
 * 数据: RMQ_DATA_DIR > "." > ".." 的 matrix.bin + models_theta4.bin
 *       (必须为 PHI_CERT=1 导出的 released bins, 与主基准一致)
 * 编译: g++ -std=c++17 -O3 -march=native -I <cpp_experiment> -o lookup_only lookup_only.cpp
 * 输出: results/lookup_only.csv (per-workload learned vs lookup-only)
 *       results/lookup_ratio.csv (整尺度正方形 lookup/learned 比值 → Table 4.7)
 */

#include "scheme_a_plain.h"
#include <cstdlib>  // atoi
#include <cstring>  // strlen (g++11 不再传递声明)

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace std;

const string DATA_DIR = []() -> string {
    const char *env = getenv("RMQ_DATA_DIR");
    if (env) return string(env);
    ifstream test1("matrix.bin"); if (test1) { test1.close(); return "."; }
    ifstream test2("../matrix.bin"); if (test2) { test2.close(); return ".."; }
    return ".";
}();

// θ — 默认 4, 可用 RMQ_THETA 环境变量覆盖 (E9 SST 行的 learned 参照与 E4 主配置 θ 对齐)
const int THETA = []() -> int {
    const char *e = getenv("RMQ_THETA");
    return e ? atoi(e) : 4;
}();

static vector<float> load_matrix_bin(const string &path, int &n) {
    ifstream f(path, ios::binary);
    if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path.c_str()); exit(1); }
    int nn;
    f.read(reinterpret_cast<char *>(&nn), 4);
    vector<float> A(size_t(nn) * size_t(nn));
    f.read(reinterpret_cast<char *>(A.data()),
           streamsize(size_t(nn) * size_t(nn) * sizeof(float)));
    n = nn;
    printf("Loaded matrix: %dx%d (%.1f MB)\n", n, n, A.size() * 4 / 1e6);
    return A;
}

struct Q { int r1, r2, c1, c2; };

static float brute_val(const float *A, int n, const Q &q) {
    float best = numeric_limits<float>::infinity();
    for (int r = q.r1; r < q.r2; r++) {
        const float *row = A + size_t(r) * n;
        for (int c = q.c1; c < q.c2; c++) {
            float v = row[c];
            if (v < best) best = v;
        }
    }
    return best;
}

struct WorkloadResult {
    string name;
    int    scale;            // -1: Regular/Extreme; ≥0: square workload h=w=scale
    double learned_ns, learned_cells;
    double lookup_ns,  lookup_cells;
    long long n_correct_learned, n_correct_lookup;
    long long n_checked;     // 前 100 条暴力对照数
};

// 一次 pass: 对每个 workload 逐查询计时 + 扫描计数 + 前 100 条正确性。
static void measure_pass(const vector<pair<string, vector<Q>>> &workloads,
                         const float *A_ptr, int n,
                         SchemeAPlain &sa, bool lookup_only,
                         vector<WorkloadResult> &out, int &out_scale) {
    using clk = chrono::high_resolution_clock;
    for (auto &[name, qs] : workloads) {
        long long n_correct = 0;
        double acc_time = 0, acc_cells = 0;

        for (size_t qi = 0; qi < qs.size(); qi++) {
            const Q &q = qs[qi];
            auto t0 = clk::now();
            auto res = sa.query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            auto t1 = clk::now();
            acc_time += chrono::duration_cast<chrono::nanoseconds>(t1 - t0).count();

            const ScanCountersPlain &C = g_scan_counters_plain;
            acc_cells += (double)C.n_poison_cells + (double)C.n_residual_cells
                       + (double)C.n_fallback_cells;

            if (qi < 100) {
                float gt = brute_val(A_ptr, n, q);
                if (res.val == gt) n_correct++;
            }
        }

        WorkloadResult r;
        r.name = name;
        r.scale = out_scale;
        r.learned_ns = r.lookup_ns = 0;
        r.learned_cells = r.lookup_cells = 0;
        r.n_correct_learned = r.n_correct_lookup = 0;
        r.n_checked = min<size_t>(100, qs.size());
        if (lookup_only) {
            r.lookup_ns = acc_time / qs.size();
            r.lookup_cells = acc_cells / qs.size();
            r.n_correct_lookup = n_correct;
        } else {
            r.learned_ns = acc_time / qs.size();
            r.learned_cells = acc_cells / qs.size();
            r.n_correct_learned = n_correct;
        }
        out.push_back(r);

        printf("  %-14s [%s]: avg time=%.1f µs, avg scanned cells=%.0f, "
               "correct(first 100)=%lld/100\n",
               name.c_str(), lookup_only ? "lookup-only" : "learned   ",
               acc_time / qs.size() / 1e3, acc_cells / qs.size(), n_correct);
    }
}

int main() {
    printf("============================================\n");
    printf(" 实验9 · lookup-only 消融 (E9)\n");
    printf("============================================\n\n");

    setenv("RMQ_COUNT_SCAN", "1", 1);  // 必须在 SchemeAPlain::load 前

    int n;
    vector<float> A = load_matrix_bin(DATA_DIR + "/matrix.bin", n);
    const float *A_ptr = A.data();

    SchemeAPlain sa;
    string model_path = DATA_DIR + "/models_theta" + to_string(THETA) + ".bin";
    if (!sa.load(model_path)) {
        fprintf(stderr, "FATAL: cannot load %s\n", model_path.c_str());
        return 1;
    }
    sa.set_matrix_size(n);
    size_t ib = sa.index_bytes();
    printf("Index: %.2f MB\n\n", ib / 1e6);

    mt19937 rng(42);
    auto urand = [&rng](int lo, int hi) {
        return uniform_int_distribution<int>(lo, hi)(rng);
    };

    const int NQ = 500;   // 每条 workload 的查询数 (诊断级; 主基准为 10^4)
    const int NR = 1;     // 单次计时 (诊断级; 主基准为 5 次重复均值)

    // ---- workloads: Regular / Extreme / 4 个整尺度正方形 ----
    vector<pair<string, vector<Q>>> workloads;
    {
        vector<Q> qs;
        for (int i = 0; i < NQ; i++) {
            int h = urand(16, n), w = urand(16, n);  // frozen Regular: h,w ∈ U[16,N]
            int r1 = urand(0, n - h), c1 = urand(0, n - w);
            qs.push_back({r1, r1 + h, c1, c1 + w});
        }
        workloads.push_back({"Regular", qs});
    }
    {
        vector<Q> qs;
        for (int i = 0; i < NQ; i++) {
            int h = urand(128, 256), w = urand(2, 8);
            int r1 = urand(0, n - h), c1 = urand(0, n - w);
            qs.push_back({r1, r1 + h, c1, c1 + w});
        }
        workloads.push_back({"Extreme", qs});
    }
    {
        for (int s : {16, 256, 1024, 4096}) {
            vector<Q> qs;
            for (int i = 0; i < NQ; i++) {
                int r1 = urand(0, n - s), c1 = urand(0, n - s);
                qs.push_back({r1, r1 + s, c1, c1 + s});
            }
            workloads.push_back({"Square s=" + to_string(s), qs});
        }
    }

    // ---- warmup (learned) ----
    for (int i = 0; i < 20; i++) {
        Q q = workloads[0].second[urand(0, NQ - 1)];
        sa.query(A_ptr, q.r1, q.r2, q.c1, q.c2);
    }

    vector<WorkloadResult> learned, lookup_only_res;

    printf("== Pass 1: LEARNED (正常引擎) ==\n");
    {
        int dummy = -1;
        // 先填入全部结果, 稍后按 name 合并
        measure_pass(workloads, A_ptr, n, sa, /*lookup_only=*/false, learned, dummy);
    }

    // ---- 全部 W_ptr 置 -1 → 纯分解 + 整块扫描 ----
    for (auto &kv : sa.models) {
        fill(kv.second.W_ptr.begin(), kv.second.W_ptr.end(), int16_t(-1));
    }
    printf("\n已强制 lookup-only: 所有尺度 W_ptr 全为 -1 (纯分解 + 整块暴力扫描)\n");

    // ---- warmup (lookup-only) ----
    for (int i = 0; i < 20; i++) {
        Q q = workloads[0].second[urand(0, NQ - 1)];
        sa.query(A_ptr, q.r1, q.r2, q.c1, q.c2);
    }

    printf("\n== Pass 2: LOOKUP-ONLY (W_ptr = -1) ==\n");
    {
        int dummy = -1;
        measure_pass(workloads, A_ptr, n, sa, /*lookup_only=*/true,
                     lookup_only_res, dummy);
    }

    // ---- 按 name 合并两 pass ----
    vector<WorkloadResult> merged = learned;
    for (auto &r : merged) {
        for (auto &l : lookup_only_res) {
            if (l.name == r.name) {
                r.lookup_ns = l.lookup_ns;
                r.lookup_cells = l.lookup_cells;
                r.n_correct_lookup = l.n_correct_lookup;
            }
        }
    }

    // ---- CSV 1: per-workload learned vs lookup-only ----
    std::filesystem::create_directories("results");
    ofstream csv("results/lookup_only.csv");
    csv << "workload,mode,avg_time_ns,avg_scanned_cells_per_query,"
           "index_bytes,n_correct_first100,n_queries,runs\n";
    for (auto &r : merged) {
        csv << r.name << ",learned," << (long long)r.learned_ns << ","
            << r.learned_cells << "," << ib << "," << r.n_correct_learned
            << "," << NQ << "," << NR << "\n";
        csv << r.name << ",lookup-only," << (long long)r.lookup_ns << ","
            << r.lookup_cells << "," << ib << "," << r.n_correct_lookup
            << "," << NQ << "," << NR << "\n";
    }
    csv.close();
    printf("\nCSV -> results/lookup_only.csv\n");

    // ---- CSV 2: 整尺度正方形 lookup/learned 比值 (Table 4.7) ----
    ofstream rcsv("results/lookup_ratio.csv");
    rcsv << "scale_s,learned_avg_ns,lookup_only_avg_ns,ratio_lookup_over_learned,"
            "learned_scanned_cells,lookup_scanned_cells,index_bytes,n_queries,runs\n";
    for (auto &r : merged) {
        if (r.name.rfind("Square s=", 0) != 0) continue;
        int s = atoi(r.name.c_str() + strlen("Square s="));
        double ratio = (r.learned_ns > 0) ? r.lookup_ns / r.learned_ns : 0.0;
        rcsv << s << "," << (long long)r.learned_ns << ","
             << (long long)r.lookup_ns << "," << ratio << ","
             << r.learned_cells << "," << r.lookup_cells << ","
             << ib << "," << NQ << "," << NR << "\n";
        printf("  %s: ratio lookup/learned = %.2fx (learned %.1f µs, "
               "lookup-only %.1f µs)\n",
               r.name.c_str(), ratio, r.learned_ns / 1e3, r.lookup_ns / 1e3);
    }
    rcsv.close();
    printf("\nCSV -> results/lookup_ratio.csv (Table 4.7 数据源)\n");
    printf("Done.\n");
    return 0;
}
