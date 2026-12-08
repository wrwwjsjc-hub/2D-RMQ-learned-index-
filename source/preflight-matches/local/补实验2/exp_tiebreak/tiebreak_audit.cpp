/**
 * tiebreak_audit.cpp — 实验3: SST tie-break 不一致根因定位 (修改计划 E3 / P0-7)
 * ===========================================================================
 * 输入: mismatch_queries.csv (由 补实验/verify_correctness.cpp 在
 *       RMQ_DUMP_MISMATCH=1 时导出), 只处理 method == "Our Scheme" 的行。
 *
 * 对每个 mismatch 查询, 逐方块重放 SchemeB 的查询路径:
 *   decompose (逐行复刻 rmq_scheme_b.h::SchemeB::decompose) →
 *   每个 s>0 方块: rmq_scale_model.h::ScaleModel::predict → (r_pred,c_pred,phi)
 *     phi<0 (W_ptr=-1): rid=-1, 框=整块
 *     phi≥0: radius = phi (与 rmq_scheme_b.h / paper 引擎一致; φ 为存储证书),
 *            框 = [r_pred−radius, r_pred+radius]×[c_pred−radius, c_pred+radius] ∩ 查询矩形
 *   s=0 残差块: 框=整块
 *   判断 gt (gt_r,gt_c) 是否在框内。
 *
 * 判定逻辑: SchemeB 用 value-lex tie-break (better_candidate), 与行主序严格 '<'
 * 的 ground truth 在"被访问到的位置集合"上结果一致 → 若 gt 落在某个框内, 引擎
 * 必然返回 gt → 真正的 mismatch 必然满足"所有框都不含 gt" (证书失效, 指向
 * φ 截断/训练-查询缓存过期); 反之若存在"任一框包含 gt"的 mismatch, 说明审计
 * 复刻与引擎不一致或存在更深层 bug, 需排查。
 *
 * 加载: 完全照抄 补实验/verify_correctness.cpp 的加载代码
 *       (models_theta4_f32.bin + matrix.bin, RMQ_DATA_DIR 自适应)。
 *
 * 编译: g++ -std=c++17 -O3 -march=native -I <算法>/cpp -o tiebreak_audit tiebreak_audit.cpp
 * 输出: tiebreak_audit.csv (写入 cwd; runner 已在 results/ 下执行)
 */

#include "rmq_common.h"
#include "rmq_scheme_b.h"
#include "rmq_scale_model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

// ---- cwd 自适应 (与 verify_correctness.cpp 完全一致) ----
const string DATA_DIR = []() -> string {
    const char *env = getenv("RMQ_DATA_DIR");
    if (env) return string(env);
    ifstream test1("output/matrix.bin"); if (test1) { test1.close(); return "output"; }
    ifstream test2("../output/matrix.bin"); if (test2) { test2.close(); return "../output"; }
    return "output";
}();

// ---- 矩阵加载 (与 verify_correctness.cpp 完全一致) ----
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
// decompose — 逐行复刻 rmq_scheme_b.h::SchemeB::decompose (private, 故复刻于此)
// ================================================================
struct Sq { int r, c, s, h, w; };

static void decompose_replica(int r1, int r2, int c1, int c2,
                              const map<int, ScaleModel> &models,
                              vector<Sq> &out) {
    int h = r2 - r1, w = c2 - c1;
    if (h <= 0 || w <= 0) return;

    int best_s = 0;
    for (auto &kv : models) {
        int s = kv.first;
        if (s <= std::min(h, w) && s > best_s) best_s = s;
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
        decompose_replica(r1, r1 + nr * s, c1 + nc * s, c2, models, out);

    int rem_h = h % s;
    if (rem_h > 0)
        decompose_replica(r1 + nr * s, r2, c1, c2, models, out);
}

// ================================================================
// mismatch_queries.csv 解析
// 列: method,category,r1,r2,c1,c2,gt_r,gt_c,got_r,got_c,val,kind
// ================================================================
struct Mismatch {
    string category;
    int r1, r2, c1, c2, gt_r, gt_c, kind;
    float val;
};

static vector<Mismatch> parse_mismatches(const string &path) {
    vector<Mismatch> out;
    ifstream f(path);
    if (!f) return out;  // 文件不存在 → 空
    string line;
    getline(f, line);  // header
    while (getline(f, line)) {
        if (line.empty()) continue;
        vector<string> fields;
        stringstream ss(line);
        string tok;
        while (getline(ss, tok, ',')) fields.push_back(tok);
        if (fields.size() < 12) continue;
        // 注意: "Our Scheme+SNT" 也以 "Our Scheme" 开头, 必须整串相等
        if (fields[0] != "Our Scheme") continue;
        Mismatch m;
        m.category = fields[1];
        m.r1 = atoi(fields[2].c_str());  m.r2 = atoi(fields[3].c_str());
        m.c1 = atoi(fields[4].c_str());  m.c2 = atoi(fields[5].c_str());
        m.gt_r = atoi(fields[6].c_str()); m.gt_c = atoi(fields[7].c_str());
        // 12 列: method,cat,r1,r2,c1,c2,gt_r,gt_c,got_r,got_c,val,kind
        m.val = (float)atof(fields[10].c_str());
        m.kind = atoi(fields[11].c_str());
        out.push_back(m);
    }
    return out;
}

int main() {
    printf("============================================\n");
    printf(" 实验3 · tie-break 不一致审计 (E3/P0-7)\n");
    printf("============================================\n\n");

    // ---- 加载矩阵与模型 (照抄 verify_correctness.cpp) ----
    int n;
    auto A = load_matrix_bin(DATA_DIR + "/matrix.bin", n);
    const float *A_ptr = A.data();

    string model_path = DATA_DIR + "/models_theta4_f32.bin";
    SchemeB sb;
    if (!sb.load(model_path)) {
        fprintf(stderr, "FATAL: cannot load %s\n", model_path.c_str());
        return 1;
    }
    sb.set_matrix_size(n);

    // ---- 解析 mismatch ----
    vector<Mismatch> mism = parse_mismatches("mismatch_queries.csv");
    // 写入 cwd (runner 已 cd 到 $OUT=results/); 旧代码写 "results/" 子目录
    // 导致产物落在 results/results/, master 产物检查 (chk E3) 永远找不到
    ofstream csv("tiebreak_audit.csv");
    csv << "mismatch_id,category,sq_idx,sq_r,sq_c,s,rid,phi,r_pred,c_pred,"
           "box_r_lo,box_r_hi,box_c_lo,box_c_hi,box_contains_gt,gt_val,gt_r,gt_c\n";

    if (mism.empty()) {
        printf("NO_MISMATCH — mismatch_queries.csv 不存在或没有 method==\"Our Scheme\" 的行\n");
        printf("(正常退出; 若预期应有 mismatch, 先以 RMQ_DUMP_MISMATCH=1 运行 verify_correctness)\n");
        csv.close();
        printf("CSV -> tiebreak_audit.csv (仅 header)\n");
        return 0;
    }

    printf("共 %zu 条 \"Our Scheme\" mismatch\n\n", mism.size());

    int n_any_box = 0, n_no_box = 0, n_tie = 0, n_err = 0;

    for (size_t mi = 0; mi < mism.size(); mi++) {
        const Mismatch &m = mism[mi];
        if (m.kind == 1) n_tie++; else n_err++;

        vector<Sq> squares;
        decompose_replica(m.r1, m.r2, m.c1, m.c2, sb.models, squares);

        bool query_any_contains = false;

        for (size_t si = 0; si < squares.size(); si++) {
            const Sq &sq = squares[si];
            int rid = -1, phi = -1, r_pred = -1, c_pred = -1;
            int blo = sq.r, bhi = sq.r + (sq.s > 0 ? sq.s : sq.h) - 1;
            int clo = sq.c, chi = sq.c + (sq.s > 0 ? sq.s : sq.w) - 1;

            if (sq.s > 0) {
                auto it = sb.models.find(sq.s);
                if (it != sb.models.end()) {
                    it->second.predict(sq.r, sq.c, r_pred, c_pred, phi);
                    if (phi >= 0) {
                        // 路由格 (与 ScaleModel::predict 的除法+clamp 完全一致)
                        int gi = int(float(sq.r) / it->second.cell_h);
                        int gj = int(float(sq.c) / it->second.cell_w);
                        gi = std::max(0, std::min(it->second.G - 1, gi));
                        gj = std::max(0, std::min(it->second.G - 1, gj));
                        rid = it->second.W_ptr[gi * it->second.G + gj];
                        // radius = phi (与 rmq_scheme_b.h / paper 引擎一致;
                        // φ 为存储证书, PHI_CERT=1 导出时已吸收 δq 与取整)
                        int radius = phi;
                        blo = std::max(r_pred - radius, m.r1);
                        bhi = std::min(r_pred + radius, m.r2 - 1);
                        clo = std::max(c_pred - radius, m.c1);
                        chi = std::min(c_pred + radius, m.c2 - 1);
                    }
                    // phi < 0 (W_ptr=-1): 框 = 整块 (已按 sq 初始化)
                }
            }
            // s == 0 残差块: 框 = 整块

            bool contains = false;
            if (blo <= bhi && clo <= chi)
                contains = (m.gt_r >= blo && m.gt_r <= bhi &&
                            m.gt_c >= clo && m.gt_c <= chi);
            if (contains) query_any_contains = true;

            csv << (mi + 1) << "," << m.category << "," << si << ","
                << sq.r << "," << sq.c << "," << sq.s << "," << rid << "," << phi << ","
                << r_pred << "," << c_pred << ","
                << blo << "," << bhi << "," << clo << "," << chi << ","
                << (contains ? 1 : 0) << ","
                << m.val << "," << m.gt_r << "," << m.gt_c << "\n";
        }

        if (query_any_contains) n_any_box++; else n_no_box++;
        printf("  mismatch %zu [%s, kind=%d]: rect=[%d,%d)x[%d,%d) gt=(%d,%d) — "
               "%s\n",
               mi + 1, m.category.c_str(), m.kind, m.r1, m.r2, m.c1, m.c2,
               m.gt_r, m.gt_c,
               query_any_contains ? "存在框包含 gt (证书有效, 另查原因!)"
                                  : "所有框都不含 gt (证书失效 → φ 截断/缓存过期)");
    }

    csv.close();
    printf("\n============================================\n");
    printf(" 汇总:\n");
    printf("   总 mismatch: %zu (tie_break=%d, error=%d)\n", mism.size(), n_tie, n_err);
    printf("   任一框包含 gt:  %d 个查询 (证书有效 — mismatch 另有原因, 需排查)\n", n_any_box);
    printf("   所有框不含 gt:  %d 个查询 (证书失效 — 指向 φ 截断/缓存过期, P0-7 根因)\n", n_no_box);
    printf("============================================\n");
    printf("CSV -> tiebreak_audit.csv\n");
    return 0;
}
