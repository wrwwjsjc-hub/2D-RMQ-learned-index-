/**
 * snt_boundary.cpp — 实验5: SNT 边界敏感路径统计 (修改计划 E5)
 * ================================================================
 * 用 SchemeA (use_snt=true) 在 4 类 workload 上跑查询, 记录 SNT 修正器的
 * 5 个计数器 (corrector.h SntCounters):
 *   n_calls            进入 SNT 查表次数 (phi ≤ eps()-1 = 3 且 SNT 激活)
 *   n_hits             查表成功且通过 ±1 验证
 *   n_oob_pred         预测坐标越界 → 回退
 *   n_boundary_fallback 结果点在查询矩形外 → 回退 (边界敏感路径, 本文重点)
 *   n_verify_fallback   ±1 邻域验证失败 → 回退
 *
 * Workload (n = 矩阵边长, rng seed=42, 与 benchmark_7methods.cpp 同分布):
 *   regular:         500 × (h,w ∈ U[16,4096])
 *   extreme:         500 × (h ∈ U[128,256], w ∈ U[2,8])
 *   boundary_strips: 200 × 贴边条带 — 固定 4 条 ([0,16)x[0,n), [0,n)x[0,16),
 *                    [n-16,n)x[0,n), [0,n)x[n-16,n)) + 4 边 × 49 条随机
 *                    (左边 r1∈{0,1}, 右边 r2∈{n-1,n}, 上边 c1∈{0,1},
 *                     下边 c2∈{n-1,n}, 条宽 U[2,32], 另一维 U[16,n])
 *   narrow_edges:    27 × r1∈{0,1,2} × r2∈{n-2,n-1,n} 全宽窄行 +
 *                    c1∈{0,1,2} × c2∈{n-2,n-1,n} 全高窄列 + 角部组合
 *
 * 正确性: 与暴力 (行主序, 值相等) 对比 value — SNT/NoCorrector 的 value-lex
 * tie-break 与暴力在 value 上必须一致。
 *
 * 每个查询前清零 5 个计数器, 查询后快照 → 每查询一行 CSV。
 *
 * 数据: RMQ_DATA_DIR > "." > ".." 中的 matrix.bin + models_theta4.bin + snt.bin
 * 编译: g++ -std=c++17 -O3 -march=native -fopenmp -I <cpp_experiment> -o snt_boundary \
 *         snt_boundary.cpp scheme_a.cpp corrector.cpp cdf_transform.cpp
 *       (需链入 scheme_a.cpp/corrector.cpp/cdf_transform.cpp — 见 featurize_run_snt_boundary.sh)
 * 输出: results/snt_boundary.csv + results/snt_boundary_summary.csv
 */

#include "scheme_a.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace std;

// ---- cwd 自适应 (RMQ_DATA_DIR > "." > "..", 与 verify_correctness.cpp 一致) ----
const string DATA_DIR = []() -> string {
    const char *env = getenv("RMQ_DATA_DIR");
    if (env) return string(env);
    ifstream test1("matrix.bin"); if (test1) { test1.close(); return "."; }
    ifstream test2("../matrix.bin"); if (test2) { test2.close(); return ".."; }
    return ".";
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

// 暴力 (行主序), 返回最小值 value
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

int main() {
    printf("============================================\n");
    printf(" 实验5 · SNT 边界敏感路径统计 (E5)\n");
    printf("============================================\n\n");

    setenv("RMQ_SNT_COUNT", "1", 1);  // 必须在 SchemeA::load 前

    int n;
    vector<float> A = load_matrix_bin(DATA_DIR + "/matrix.bin", n);
    const float *A_ptr = A.data();

    // θ — 默认 4, 可用 RMQ_THETA 环境变量覆盖 (与 E4 主配置对齐)
    const char *theta_env = getenv("RMQ_THETA");
    int theta = theta_env ? atoi(theta_env) : 4;
    string model_name = DATA_DIR + "/models_theta" + to_string(theta) + ".bin";

    SchemeA sa;
    if (!sa.load(model_name)) {
        fprintf(stderr, "FATAL: cannot load %s\n", model_name.c_str());
        return 1;
    }
    sa.n = n;
    sa.use_snt = true;
    sa.use_fallback = true;
    sa.cdf = nullptr;
    if (!sa.load_snt(DATA_DIR + "/snt.bin")) {
        fprintf(stderr, "FATAL: cannot load snt.bin (SNT 表缺失, 本实验不可用)\n");
        return 1;
    }
    printf("SNT loaded OK, eps=%d, SNT storage: %.1f MB\n",
           sa.snt.eps(), sa.snt.storage_bytes(n) / 1e6);

    // ---- 生成 workload ----
    mt19937 rng(42);
    auto urand = [&rng](int lo, int hi) {
        return uniform_int_distribution<int>(lo, hi)(rng);
    };

    vector<pair<string, vector<Q>>> workloads;

    {   // regular: h,w ∈ U[16,N]
        vector<Q> qs;
        for (int i = 0; i < 500; i++) {
            int h = urand(16, n), w = urand(16, n);
            int r1 = urand(0, n - h), c1 = urand(0, n - w);
            qs.push_back({r1, r1 + h, c1, c1 + w});
        }
        workloads.push_back({"regular", qs});
    }
    {   // extreme: h ∈ U[128,256], w ∈ U[2,8]
        vector<Q> qs;
        for (int i = 0; i < 500; i++) {
            int h = urand(128, 256), w = urand(2, 8);
            int r1 = urand(0, n - h), c1 = urand(0, n - w);
            qs.push_back({r1, r1 + h, c1, c1 + w});
        }
        workloads.push_back({"extreme", qs});
    }
    {   // boundary_strips: 固定 4 条 + 4 边 × 49 条随机
        vector<Q> qs = {
            {0, 16, 0, n}, {0, n, 0, 16}, {n - 16, n, 0, n}, {0, n, n - 16, n},
        };
        for (int i = 0; i < 49; i++) {
            int t = urand(2, 32);
            int r1 = urand(0, 1);
            qs.push_back({r1, r1 + t, urand(0, n - 16), n});          // 上边 (r1∈{0,1})
            qs.push_back({n - t - urand(0, 1), n, urand(0, n - 16), n});  // 下边 (r2∈{n-1,n})
            int c1 = urand(0, 1);
            qs.push_back({urand(0, n - 16), n, c1, c1 + t});          // 左边 (c1∈{0,1})
            qs.push_back({urand(0, n - 16), n, n - t - urand(0, 1), n});  // 右边 (c2∈{n-1,n})
        }
        workloads.push_back({"boundary_strips", qs});
    }
    {   // narrow_edges: 3×3 边距组合
        vector<Q> qs;
        int r1s[3] = {0, 1, 2}, r2s[3] = {n - 2, n - 1, n};
        for (int r1 : r1s)
            for (int r2 : r2s)
                qs.push_back({r1, r2, 0, n});                    // 全宽窄行
        for (int c1 : r1s)
            for (int c2 : r2s)
                qs.push_back({0, n, c1, c2});                    // 全高窄列
        for (int r1 : r1s)
            for (int r2 : r2s)
                for (int c1 : r1s)
                    for (int c2 : r2s)
                        qs.push_back({r1, r2, c1, c2});          // 角部
        workloads.push_back({"narrow_edges", qs});
    }

    std::filesystem::create_directories("results");
    ofstream csv("results/snt_boundary.csv");
    csv << "workload,query_id,r1,r2,c1,c2,correct,"
           "n_calls,n_hits,n_boundary,n_verify,n_oob\n";
    ofstream sum("results/snt_boundary_summary.csv");
    // 500-query single-run diagnostic (主基准为 10^4 查询 × 5 次重复均值)
    sum << "workload,n_queries,n_correct,"
           "calls_total,calls_avg,hits_total,hits_avg,"
           "boundary_total,boundary_avg,verify_total,verify_avg,oob_total,oob_avg,runs\n";

    for (auto &[name, qs] : workloads) {
        long long n_correct = 0;
        unsigned long long tot[5] = {0, 0, 0, 0, 0};

        for (size_t qi = 0; qi < qs.size(); qi++) {
            const Q &q = qs[qi];
            g_snt_counters.n_calls = g_snt_counters.n_hits = g_snt_counters.n_oob_pred =
                g_snt_counters.n_boundary_fallback = g_snt_counters.n_verify_fallback = 0;

            auto res = sa.query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            float gt = brute_val(A_ptr, n, q);
            bool correct = (res.val == gt);
            if (correct) n_correct++;

            unsigned long long c[5] = {g_snt_counters.n_calls, g_snt_counters.n_hits,
                                       g_snt_counters.n_boundary_fallback,
                                       g_snt_counters.n_verify_fallback,
                                       g_snt_counters.n_oob_pred};
            for (int k = 0; k < 5; k++) tot[k] += c[k];

            csv << name << "," << (qi + 1) << "," << q.r1 << "," << q.r2 << ","
                << q.c1 << "," << q.c2 << "," << (correct ? 1 : 0) << ","
                << c[0] << "," << c[1] << "," << c[2] << "," << c[3] << "," << c[4] << "\n";
        }

        sum << name << "," << qs.size() << "," << n_correct << ","
            << tot[0] << "," << double(tot[0]) / qs.size() << ","
            << tot[1] << "," << double(tot[1]) / qs.size() << ","
            << tot[2] << "," << double(tot[2]) / qs.size() << ","
            << tot[3] << "," << double(tot[3]) / qs.size() << ","
            << tot[4] << "," << double(tot[4]) / qs.size() << ",1\n";

        printf("  %-16s: %zu queries, correct=%lld/%zu, calls=%llu, hits=%llu, "
               "boundary_fallback=%llu, verify_fallback=%llu, oob=%llu\n",
               name.c_str(), qs.size(), n_correct, qs.size(),
               tot[0], tot[1], tot[2], tot[3], tot[4]);
    }

    csv.close();
    sum.close();
    printf("\nCSV -> results/snt_boundary.csv, results/snt_boundary_summary.csv\n");
    printf("Done.\n");
    return 0;
}
