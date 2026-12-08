/**
 * query_profile.cpp — 实验8: 查询扫描画像 (修改计划 E8)
 * ================================================================
 * SchemeAPlain (No SNT) 在 Regular + Extreme 上逐查询记录扫描计数器
 * (scheme_a_plain.h ScanCountersPlain, RMQ_COUNT_SCAN=1 使能, 每查询自动清零):
 *   n_squares       decompose 方块总数
 *   n_learned       走模型预测的方块数
 *   n_poison_scans  W_ptr=-1 触发整块扫描的方块数
 *   n_poison_cells  poison 整块扫描像素数
 *   n_residual_cells 残差暴力像素数
 *   n_learned_cells 邻域扫描像素数 (边界裁剪后)
 *   n_fallback_cells best_r<0 兜底全扫描像素数
 * 另记每查询耗时 time_ns; 每条查询与暴力 (行主序严格 <) 对照 value 与位置。
 *
 * 数据: RMQ_DATA_DIR > "." > ".." 的 matrix.bin + models_theta4.bin
 * 编译: g++ -std=c++17 -O3 -march=native -I <cpp_experiment> -o query_profile query_profile.cpp
 * 输出: results/query_profile.csv + results/query_profile_summary.csv
 */

#include "scheme_a_plain.h"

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

// θ — 默认 4, 可用 RMQ_THETA 环境变量覆盖 (E8a SST 行与 E4 主配置 θ 对齐; E8b/c GRF 保持默认 4)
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

struct BruteRes { float val; int r, c; };
static BruteRes brute(const float *A, int n, const Q &q) {
    BruteRes b{ numeric_limits<float>::infinity(), -1, -1 };
    for (int r = q.r1; r < q.r2; r++) {
        const float *row = A + size_t(r) * n;
        for (int c = q.c1; c < q.c2; c++) {
            float v = row[c];
            if (v < b.val || (v == b.val &&
                (r < b.r || (r == b.r && c < b.c)))) {
                b = {v, r, c};
            }
        }
    }
    return b;
}

int main() {
    printf("============================================\n");
    printf(" 实验8 · 查询扫描画像 (E8)\n");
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
    printf("Index: %.2f MB\n", sa.index_bytes() / 1e6);

    mt19937 rng(42);
    auto urand = [&rng](int lo, int hi) {
        return uniform_int_distribution<int>(lo, hi)(rng);
    };

    vector<pair<string, vector<Q>>> workloads;
    {
        vector<Q> qs;
        for (int i = 0; i < 500; i++) {
            int h = urand(16, n), w = urand(16, n);  // frozen Regular: h,w ∈ U[16,N]
            int r1 = urand(0, n - h), c1 = urand(0, n - w);
            qs.push_back({r1, r1 + h, c1, c1 + w});
        }
        workloads.push_back({"regular", qs});
    }
    {
        vector<Q> qs;
        for (int i = 0; i < 500; i++) {
            int h = urand(128, 256), w = urand(2, 8);
            int r1 = urand(0, n - h), c1 = urand(0, n - w);
            qs.push_back({r1, r1 + h, c1, c1 + w});
        }
        workloads.push_back({"extreme", qs});
    }

    // warmup (不计时)
    for (int i = 0; i < 20; i++) {
        Q q = workloads[0].second[urand(0, 499)];
        sa.query(A_ptr, q.r1, q.r2, q.c1, q.c2);
    }

    std::filesystem::create_directories("results");
    ofstream csv("results/query_profile.csv");
    csv << "workload,query_id,r1,r2,c1,c2,n_squares,n_learned,n_poison_scans,"
           "n_poison_cells,n_residual_cells,n_learned_cells,n_fallback_cells,"
           "time_ns,correct,pos_match\n";
    ofstream sum("results/query_profile_summary.csv");
    // 500-query single-run diagnostic (主基准为 10^4 查询 × 5 次重复均值)
    sum << "workload,n_queries,n_correct,avg_time_ns,avg_n_squares,avg_n_learned,"
           "avg_poison_scans,avg_poison_cells,avg_residual_cells,"
           "avg_learned_cells,avg_fallback_cells,runs\n";

    using clk = chrono::high_resolution_clock;

    for (auto &[name, qs] : workloads) {
        long long n_correct = 0;
        double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (size_t qi = 0; qi < qs.size(); qi++) {
            const Q &q = qs[qi];
            auto t0 = clk::now();
            auto res = sa.query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            auto t1 = clk::now();
            long long ns = chrono::duration_cast<chrono::nanoseconds>(t1 - t0).count();

            BruteRes b = brute(A_ptr, n, q);
            bool correct = (res.val == b.val);
            bool pos_match = (res.r == b.r && res.c == b.c);
            if (correct) n_correct++;

            const ScanCountersPlain &C = g_scan_counters_plain;
            double v[8] = {(double)C.n_squares, (double)C.n_learned,
                           (double)C.n_poison_scans, (double)C.n_poison_cells,
                           (double)C.n_residual_cells, (double)C.n_learned_cells,
                           (double)C.n_fallback_cells, (double)ns};
            for (int k = 0; k < 8; k++) acc[k] += v[k];

            csv << name << "," << (qi + 1) << "," << q.r1 << "," << q.r2 << ","
                << q.c1 << "," << q.c2 << ","
                << C.n_squares << "," << C.n_learned << "," << C.n_poison_scans << ","
                << C.n_poison_cells << "," << C.n_residual_cells << ","
                << C.n_learned_cells << "," << C.n_fallback_cells << ","
                << ns << "," << (correct ? 1 : 0) << "," << (pos_match ? 1 : 0) << "\n";
        }

        sum << name << "," << qs.size() << "," << n_correct << ","
            << acc[7] / qs.size() << "," << acc[0] / qs.size() << ","
            << acc[1] / qs.size() << "," << acc[2] / qs.size() << ","
            << acc[3] / qs.size() << "," << acc[4] / qs.size() << ","
            << acc[5] / qs.size() << "," << acc[6] / qs.size() << ",1\n";

        printf("  %-10s: correct=%lld/%zu, avg time=%.1f µs, avg squares=%.1f, "
               "learned=%.1f, poison_scans=%.3f, poison_cells=%.0f, "
               "residual_cells=%.0f, learned_cells=%.0f, fallback=%.3f\n",
               name.c_str(), n_correct, qs.size(), acc[7] / qs.size() / 1e3,
               acc[0] / qs.size(), acc[1] / qs.size(), acc[2] / qs.size(),
               acc[3] / qs.size(), acc[4] / qs.size(), acc[5] / qs.size(),
               acc[6] / qs.size());
    }

    csv.close();
    sum.close();
    printf("\nCSV -> results/query_profile.csv, results/query_profile_summary.csv\n");
    printf("Done.\n");
    return 0;
}
