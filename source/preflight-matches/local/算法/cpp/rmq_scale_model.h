/**
 * rmq_scale_model.h — 压缩尺度模型 (Compressed Scale Model)
 * =============================================================
 * 单一正方形尺度 s 的线性平面模型集合。从一个 .bin 文件加载。
 *
 * 每矩形存储:
 *   W[6]:     float32 — 3×2 线性回归权重 (行预测 + 列预测)
 *   phi:      uint8   — 切比雪夫误差界
 *   bounds:   uint8[4] — gi_min, gi_max-1, gj_min, gj_max-1
 *
 * 路由:
 *   W_ptr[gi*G + gj] = rect_id ∈ [0, K-1]  (int16, -1 = 不可用)
 *
 * 预测:
 *   gi,gj = 除法定位 → W_ptr 查表 → 解码 bounds → 局部归一化
 *   → 线性预测 (r_pred, c_pred) → (2φ+2)² 邻域扫描
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// ================================================================
// ScaleModel — 单一尺度 s 的所有矩形模型
// ================================================================
struct ScaleModel {
    int   s      = 0;              // 正方形边长 (2^k)
    int   K      = 0;              // 矩形数量
    int   G      = 0;              // 种子网格分辨率 (256)
    float cell_h = 0.0f;           // 输入空间格高 R_h / G
    float cell_w = 0.0f;           // 输入空间格宽 R_w / G

    std::vector<int16_t> W_ptr;    // [G*G]  种子格 → rect_id  (-1 = 不可用)
    std::vector<float>   W;        // [K*6]  行优先, float32
    std::vector<uint8_t> phi;      // [K]    切比雪夫误差界
    std::vector<uint8_t> bounds;   // [K*4]  gi_min, gi_max-1, gj_min, gj_max-1

    // =============================================================
    // predict — O(1) 路由 + O(1) 线性预测
    // =============================================================
    // 禁 FMA 收缩: 点积 (w0 + w2*rn + w4*cn) 必须与 φ 证书计算 (export/审计
    // 均为 torch/numpy f32 逐元素链, 无 FMA) 逐位一致, 否则 -march=native 下
    // g++ 会熔合乘加, 预测漂移可吃掉 ⌈φ_q+0.5⌉ 证书余量 (P0-7 值错隐患)。
    // 路由除法与归一化本身无 FMA 点, 不受影响。
#pragma STDC FP_CONTRACT OFF
    inline void predict(int sq_r, int sq_c,
                        int &r_pred, int &c_pred, int &out_phi) const {
        // 除法路由
        int gi = int(float(sq_r) / cell_h);
        int gj = int(float(sq_c) / cell_w);
        gi = std::max(0, std::min(G - 1, gi));
        gj = std::max(0, std::min(G - 1, gj));

        int rid = W_ptr[gi * G + gj];
        if (rid < 0) {
            out_phi = -1;          // 不可用 → 上层暴力兜底
            return;
        }

        // 解码 bounds → 局部归一化参数
        int b0 = bounds[rid * 4 + 0];
        int b1 = bounds[rid * 4 + 1] + 1;  // 存的 max-1
        int b2 = bounds[rid * 4 + 2];
        int b3 = bounds[rid * 4 + 3] + 1;

        float r0 = float(b0) * cell_h;
        float Lr = std::max(float(b1 - b0) * cell_h, 1.0f);
        float c0 = float(b2) * cell_w;
        float Lc = std::max(float(b3 - b2) * cell_w, 1.0f);

        // 局部归一化
        float rn = (float(sq_r) - r0) / Lr;
        float cn = (float(sq_c) - c0) / Lc;

        // 线性预测
        // 存储布局 [K,3,2] 行优先: 每 rect 6 个值 = [W00,W01,W10,W11,W20,W21]
        //   W00=行截距, W01=列截距, W10=行 r-斜率, W11=列 r-斜率,
        //   W20=行 c-斜率, W21=列 c-斜率
        // 行预测 = W00 + W10*rn + W20*cn;  列预测 = W01 + W11*rn + W21*cn
        const float *w = &W[rid * 6];
        float rpf = w[0] + w[2] * rn + w[4] * cn;
        float cpf = w[1] + w[3] * rn + w[5] * cn;

        r_pred   = int(rpf + 0.5f);
        c_pred   = int(cpf + 0.5f);
        out_phi  = int(phi[rid]);
    }

    // =============================================================
    // 存储统计 (bytes)
    // =============================================================
    size_t memory_bytes() const {
        return W_ptr.size() * sizeof(int16_t)
             + W.size()     * sizeof(float)
             + phi.size()   * sizeof(uint8_t)
             + bounds.size()* sizeof(uint8_t);
    }
};
