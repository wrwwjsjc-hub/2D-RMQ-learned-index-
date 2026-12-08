/**
 * rmq_common.h — 公共类型、二进制 I/O、计时器
 * ================================================
 * 所有 2D RMQ 数据结构的共享基础设施。
 *
 * 二进制格式 (小端序, 与 Python export.py 一致):
 *   read_i32 / read_f32 — 对标 Python struct.pack('<i' / '<f')
 *
 * Timer:
 *   Timer t; ...; double ns = t.ns();  // 高精度纳秒计时
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>

// ================================================================
// Binary I/O helpers (little-endian)
// ================================================================
inline int32_t read_i32(std::ifstream &f) {
    int32_t v;
    f.read(reinterpret_cast<char *>(&v), 4);
    return v;
}

inline float read_f32(std::ifstream &f) {
    float v;
    f.read(reinterpret_cast<char *>(&v), 4);
    return v;
}

inline int16_t read_i16(std::ifstream &f) {
    int16_t v;
    f.read(reinterpret_cast<char *>(&v), 2);
    return v;
}

// ================================================================
// Timer — std::chrono::high_resolution_clock 纳秒精度
// ================================================================
struct Timer {
    using Clock = std::chrono::high_resolution_clock;
    using ns    = std::chrono::nanoseconds;

    Clock::time_point t0;

    Timer() : t0(Clock::now()) {}

    void   reset() { t0 = Clock::now(); }
    double ns_elapsed() const {
        return (double)std::chrono::duration_cast<ns>(Clock::now() - t0).count();
    }
    double us_elapsed() const { return ns_elapsed() / 1e3; }
};

// ================================================================
// 查询矩形类型
// ================================================================
struct Query {
    int r1, r2, c1, c2;           // 半开区间 [r1,r2)×[c1,c2)
    int h() const { return r2 - r1; }
    int w() const { return c2 - c1; }
};

// ================================================================
// 查询结果: argmin 位置 + 值
// ================================================================
struct RMQResult {
    int   r, c;                     // argmin 的绝对矩阵坐标
    float val;                      // 对应值

    RMQResult() : r(-1), c(-1), val(std::numeric_limits<float>::infinity()) {}
    RMQResult(int r_, int c_, float v_) : r(r_), c(c_), val(v_) {}
};

// ================================================================
// 平局约定 (tie-break): 与 brute_force 的"行主序严格 <"一致,
// 即在所有最小值中返回字典序最小 (r 最小, 再 c 最小) 的位置。
// 所有候选更新点必须使用本函数, 否则跨正方形聚合时平局位置不确定。
// ================================================================
inline bool better_candidate(float v, int r, int c,
                             float bv, int br, int bc) {
    if (v < bv) return true;
    if (v == bv && br >= 0)
        return (r < br) || (r == br && c < bc);
    return false;
}

// ================================================================
// 暴力扫描 (参考实现 + 兜底)
// ================================================================
inline RMQResult brute_force(const float *A, int n,
                              int r1, int r2, int c1, int c2) {
    float best = std::numeric_limits<float>::infinity();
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
