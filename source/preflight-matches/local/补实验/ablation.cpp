/**
 * ablation.cpp — 实验5 (E5): 消融 (SNT on/off × f16/f32) → 表 4.9 / Figure 4.8
 *
 * 输入模型为 PHI_CERT=1 认证产物 (SST: E4 after-bins; GRF: featurize_run_ablation.sh 重训)。
 * ========================================================================
 * 4 配置:
 *   (1) Our Scheme, No SNT, f16   ← models_theta4.bin
 *   (2) Our Scheme, No SNT, f32   ← models_theta4_f32.bin
 *   (3) Our Scheme, + SNT,  f16
 *   (4) Our Scheme, + SNT,  f32
 *
 * 指标 (每配置):
 *   - index_bytes   索引空间 (字节, 由 SchemeB::index_bytes() 实测)
 *   - avg_time_ns   Regular + Extreme 查询平均纳秒
 *   - correct/total value 级正确率 (抽样小查询 vs 暴力扫描; 用于暴露 f16 量化误差)
 *
 * Compile:
 *   g++ -std=c++17 -O3 -march=native -fopenmp -I <algo>/cpp -o ablation ablation.cpp
 *
 * Output: ablation.csv (config, index_bytes, regular_ns, extreme_ns, correct, total)
 */
#include "rmq_common.h"
#include "rmq_scheme_b.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace std;
using namespace std::chrono;

const int N_QUERIES  = 10000; // 计时用查询数 (与 benchmark.cpp 冻结协议一致)
const int N_RUNS     = 5;     // 冻结协议: 5 次重复取均值 (与 benchmark.cpp 一致)
const int WARMUP     = 20;
const int N_CORRECT  = 500;   // 正确性抽样数
// θ — 默认 4, 可用 RMQ_THETA 环境变量覆盖 (E5bSST 行与 E4 主配置 θ 对齐; GRF 保持默认 4)
const int THETA      = []() -> int {
    const char *e = getenv("RMQ_THETA");
    return e ? atoi(e) : 4;
}();

// ---- cwd 自适应 (与 benchmark.cpp 一致) ----
const string DATA_DIR = []() -> string {
    const char *env = getenv("RMQ_DATA_DIR");
    if (env) return string(env);
    ifstream t1("matrix.bin");       if (t1) { t1.close(); return "."; }
    ifstream t2("../matrix.bin");    if (t2) { t2.close(); return ".."; }
    return ".";
}();

// ---- 查询生成 (与 benchmark.cpp 一致) ----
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

// 正确性抽样: 中等面积 (h,w ∈ [16,128]), 暴力扫描代价可控
vector<Query> generate_correct(int nq, int n, mt19937 &rng) {
    uniform_int_distribution<int> dh(16, 128), dw(16, 128);
    vector<Query> qs;
    for (int i = 0; i < nq; i++) {
        int h = dh(rng), w = dw(rng);
        int r1 = uniform_int_distribution<int>(0, n - h)(rng);
        int c1 = uniform_int_distribution<int>(0, n - w)(rng);
        qs.push_back({r1, r1 + h, c1, c1 + w});
    }
    return qs;
}

// ---- 矩阵加载 (与 benchmark.cpp 一致) ----
vector<float> load_matrix_bin(const string &path, int &n) {
    ifstream f(path, ios::binary);
    if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path.c_str()); exit(1); }
    n = read_i32(f);
    vector<float> A(n * n);
    f.read(reinterpret_cast<char *>(A.data()), n * n * sizeof(float));
    printf("Loaded matrix: %dx%d (%.1f MB)\n", n, n, A.size() * 4 / 1e6);
    return A;
}

static inline bool val_eq(float a, float b) { return std::fabs(a - b) <= 1e-6f; }

int main() {
    printf("============================================\n");
    printf(" 实验5 (E5) · 消融 — SNT on/off × f16/f32\n");
    printf(" (1) No SNT + f16\n");
    printf(" (2) No SNT + f32\n");
    printf(" (3) + SNT  + f16\n");
    printf(" (4) + SNT  + f32\n");
    printf("============================================\n\n");

    // ---- 加载矩阵 ----
    int n;
    auto A = load_matrix_bin(DATA_DIR + "/matrix.bin", n);
    const float *A_ptr = A.data();

    // ---- 生成查询 ----
    mt19937 rng(42);
    auto reg_q  = generate_regular(N_QUERIES, n, rng);
    auto ext_q  = generate_extreme(N_QUERIES, n, rng);
    auto cor_q  = generate_correct(N_CORRECT, n, rng);
    printf("Queries: %d regular + %d extreme + %d correct\n\n",
           N_QUERIES, N_QUERIES, N_CORRECT);

    // ---- SNT 可用性 ----
    string snt_path = DATA_DIR + "/snt.bin";
    bool snt_ok = false;
    { ifstream t(snt_path, ios::binary); snt_ok = t.good(); }
    printf("SNT: %s\n\n", snt_ok ? snt_path.c_str() : "not found (+SNT 配置将跳过)");

    string f16_path = DATA_DIR + "/models_theta" + to_string(THETA) + ".bin";
    string f32_path = DATA_DIR + "/models_theta" + to_string(THETA) + "_f32.bin";
    bool f32_ok = false;
    { ifstream t(f32_path, ios::binary); f32_ok = t.good(); }
    printf("f16 model: %s\n", f16_path.c_str());
    printf("f32 model: %s (%s)\n\n", f32_path.c_str(), f32_ok ? "ok" : "MISSING");

    // ---- 构建 4 配置 ----
    struct Config {
        string name;      // 显示名
        string tag;       // CSV 标签
        SchemeB *sb;
        bool skip;
        string skip_reason;
    };
    vector<Config> configs;

    auto add_scheme = [&](const string &name, const string &tag,
                          const string &model_path, bool use_snt) {
        auto *sb = new SchemeB();
        if (!sb->load(model_path)) {
            delete sb;
            configs.push_back({name, tag, nullptr, true, "model load failed"});
            return;
        }
        sb->set_matrix_size(n);
        if (use_snt) {
            if (snt_ok) { sb->use_snt = true; sb->load_snt(snt_path); }
            else { delete sb; configs.push_back({name, tag, nullptr, true, "SNT missing"}); return; }
        }
        configs.push_back({name, tag, sb, false, ""});
    };

    add_scheme("No SNT + f16", "NoSNT_f16", f16_path, false);
    add_scheme("No SNT + f32", "NoSNT_f32", f32_path, false);
    add_scheme("+ SNT  + f16", "SNT_f16",   f16_path, true);
    add_scheme("+ SNT  + f32", "SNT_f32",   f32_path, true);

    // ---- 逐配置: 空间 + 时间 + 正确性 ----
    struct Row { string tag; size_t ib; double reg_ns, ext_ns; int correct, total; };
    vector<Row> rows;

    for (auto &cfg : configs) {
        printf("\n--------------------------------------------\n");
        printf("%s\n", cfg.name.c_str());
        if (cfg.skip) {
            printf("  SKIPPED: %s\n", cfg.skip_reason.c_str());
            rows.push_back({cfg.tag, 0, 0.0, 0.0, 0, 0});
            continue;
        }
        SchemeB *sb = cfg.sb;
        size_t ib = sb->index_bytes();
        printf("  index_bytes = %.2f MB\n", ib / 1e6);

        // ---- 计时 ----
        auto time_one = [&](const vector<Query> &qs) -> double {
            for (int w = 0; w < WARMUP; w++) sb->query(A_ptr, qs[w % qs.size()].r1,
                    qs[w % qs.size()].r2, qs[w % qs.size()].c1, qs[w % qs.size()].c2);
            // 冻结协议: N_RUNS 次重复, 报每次均值的平均 (与 benchmark.cpp 一致)
            double run_avgs[N_RUNS];
            for (int rep = 0; rep < N_RUNS; rep++) {
                auto t0 = high_resolution_clock::now();
                for (auto &q : qs) sb->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
                auto t1 = high_resolution_clock::now();
                run_avgs[rep] =
                    (double)duration_cast<nanoseconds>(t1 - t0).count() / qs.size();
            }
            double avg_ns = 0.0;
            for (int rep = 0; rep < N_RUNS; rep++) avg_ns += run_avgs[rep];
            return avg_ns / N_RUNS;
        };
        double reg_ns = time_one(reg_q);
        double ext_ns = time_one(ext_q);
        printf("  regular  = %10.1f ns\n", reg_ns);
        printf("  extreme  = %10.1f ns\n", ext_ns);

        // ---- value 级正确性 (vs 暴力扫描) ----
        int correct = 0;
        for (auto &q : cor_q) {
            RMQResult gt = brute_force(A_ptr, n, q.r1, q.r2, q.c1, q.c2);
            RMQResult got = sb->query(A_ptr, q.r1, q.r2, q.c1, q.c2);
            if (val_eq(gt.val, got.val)) correct++;
        }
        printf("  correct  = %d/%d (value-level)\n", correct, N_CORRECT);

        rows.push_back({cfg.tag, ib, reg_ns, ext_ns, correct, N_CORRECT});
    }

    // ---- CSV ----
    ofstream csv("ablation.csv");
    csv << "config,index_bytes,regular_ns,extreme_ns,correct,total\n";
    for (auto &r : rows)
        csv << r.tag << "," << r.ib << "," << r.reg_ns << "," << r.ext_ns
            << "," << r.correct << "," << r.total << "\n";
    csv.close();

    printf("\n============================================\n");
    printf(" Done. Results -> ablation.csv\n");
    printf("   config        index(MB)  regular(ns)  extreme(ns)  correct\n");
    for (auto &r : rows)
        printf("   %-14s %9.2f %12.1f %12.1f %6d/%d\n",
               r.tag.c_str(), r.ib / 1e6, r.reg_ns, r.ext_ns, r.correct, r.total);
    printf("============================================\n");

    // 清理
    for (auto &cfg : configs) if (cfg.sb) delete cfg.sb;
    return 0;
}
