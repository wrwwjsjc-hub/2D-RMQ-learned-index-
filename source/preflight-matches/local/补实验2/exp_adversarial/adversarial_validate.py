"""
adversarial_validate.py — 实验1: 对抗矩阵验证 (修改计划 E1 / P0-3)
====================================================================
在 N=16384 两极小值对抗矩阵上复现 Θ(N²) 最坏情况:

    A[1000,1000] = -100,  A[9191,1000] = -99,  其余 0

训练尺度 s = N/2 = 8192。三个同列窗口 (999,999), (1000,999), (1001,999)
落同一 seed cell (gi=31, gj=31) 且 argmin 行坐标为 1000, 1000, 9191
→ 二阶差分 8191 → θ=4 不可拟合 → W_ptr[31,31] 必须为 -1
→ 查询 [1001,9193)x[999,9191) 触发 s² = 6.7e7 全扫描。

本脚本**不调用** export_binaries.main() (它会对全部尺度 unfold,
s=8192 在 16384² 上不可行)。只构造单一尺度训练数据, 然后严格按
export_binaries.py main() 的接线顺序复用其函数:
build_seed_grid_stats → greedy_expand_4dir → compress_models
→ export_models / export_matrix (产物写到 cpp_experiment/data/,
export_binaries.py 无 OUTPUT_DIR 机制, DATA_DIR 固定为 SCRIPT_DIR/data)。

注意: 本脚本只在 featurize 云上运行 (本机严禁跑)。预计时长: 分钟级~小时级
(seed-grid 排序 67M 点 + 贪心扩张的区域 φ 验证), 内存 ≥ 16 GB。
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(HERE))       # ~/project
CP_DIR = os.path.join(PROJECT_DIR, "cpp_experiment")

# ---- 在 import export_binaries 之前设置环境变量 (其模块全局在 import 时
#     从 env 读取; main() 还会重读 USE_CDF/TRAIN_MODE) ----
os.environ["MATRIX_N"] = "16384"
os.environ["USE_CDF"] = "0"
os.environ["TRAIN_MODE"] = "continuous"
os.environ["PHI_CERT"] = "1"
os.environ["EXP_INSTRUMENT"] = "0"
os.environ["THETAS"] = "4"
os.environ["DATASET"] = "adversarial_2min"

sys.path.insert(0, CP_DIR)

import numpy as np
import torch

import export_binaries as eb

# ---- 模块属性直设 (与 env 一致; 直接调用函数时不经过 main()) ----
eb.MATRIX_N = 16384
eb.G0 = 256
eb.THETAS = [4]
eb.PHI_CERT = True
eb.EXP_INSTRUMENT = False
eb.USE_CDF = False
eb.TRAIN_MODE = "continuous"
eb.DATASET = "adversarial_2min"
eb.DATA_PATH = None  # 数据已解析生成, 不走文件加载


def build_matrix(n: int) -> np.ndarray:
    """A[1000,1000]=-100, A[9191,1000]=-99, 其余 0 (float32)。"""
    A = np.zeros((n, n), dtype=np.float32)
    A[1000, 1000] = -100.0
    A[9191, 1000] = -99.0
    return A


def build_single_scale_training_data(n: int, s: int):
    """构造单一尺度 s=8192 的解析式标签 (torch, 与 build_square_training_data 同构)。

    窗口 [r,r+s)x[c,c+s) (r,c 为左上角, 各 ∈ [0, n-s] = [0,8192]):
      m100: 含 (1000,1000) ⇔ r<=1000 且 c<=1000  → 值 -100, argmin=(1000,1000)
      m91 : 不含 (1000,1000) 但含 (9191,1000) ⇔ 1001<=r<=9191 且 c<=1000
            → 值 -99, argmin=(9191,1000)
      其余: 全 0 → 行主序 lex-min = (r,c) 自身
    """
    R_h = R_w = n - s + 1  # 8193
    r = torch.arange(R_h, dtype=torch.int64)
    c = torch.arange(R_w, dtype=torch.int64)

    m100 = (r[:, None] <= 1000) & (c[None, :] <= 1000)
    m91 = (r[:, None] >= 1001) & (r[:, None] <= 9191) & (c[None, :] <= 1000)

    r_target = torch.where(m100, torch.full_like(r[:, None], 1000),
                 torch.where(m91, torch.full_like(r[:, None], 9191),
                             r[:, None])).ravel().to(torch.int32)
    c_target = torch.where(m100, torch.full_like(c[None, :], 1000),
                 torch.where(m91, torch.full_like(c[None, :], 1000),
                             c[None, :])).ravel().to(torch.int32)
    return r_target, c_target, R_h, R_w


def main() -> int:
    n = 16384
    s = n // 2  # 8192
    theta = 4
    G = eb.G0

    print(f"=== 对抗矩阵验证 (E1/P0-3): N={n}, s={s}, theta={theta}, G={G} ===")

    # ---- 1. 生成矩阵并落盘 ----
    A = build_matrix(n)
    npy_path = os.path.join(os.getcwd(), "adversarial_2min.npy")
    np.save(npy_path, A)
    print(f"[1] matrix saved: {npy_path} ({A.nbytes/1e9:.2f} GB f32)")

    # ---- 2. 单尺度训练数据 (解析式) ----
    print("[2] building single-scale training data (s=8192, R=8193) ...")
    r_target, c_target, R_h, R_w = build_single_scale_training_data(n, s)
    print(f"    R_h={R_h}, R_w={R_w}, N_points={r_target.numel()}")
    print(f"    label check: (999,999)->r_target={r_target[999*R_w + 999].item()} "
          f"(expect 1000)")
    print(f"    label check: (1000,999)->r_target={r_target[1000*R_w + 999].item()} "
          f"(expect 1000)")
    print(f"    label check: (1001,999)->r_target={r_target[1001*R_w + 999].item()} "
          f"(expect 9191)")

    # ---- 3. seed grid stats (与 export_binaries.build_seed_grid_stats 同签名;
    #         r_in/c_in 是 torch 张量, 与 build_all_seed_grids 的调用方式一致) ----
    print("[3] building seed grid stats ...")
    rr = torch.arange(R_h, device=eb.DEVICE)[:, None].repeat(1, R_w).flatten()
    cc = torch.arange(R_w, device=eb.DEVICE)[None, :].repeat(R_h, 1).flatten()
    X_stats, Y_stats, cell_h, cell_w = eb.build_seed_grid_stats(
        rr, cc, r_target, c_target, R_h, R_w, G)
    print(f"    cell_h={cell_h}, cell_w={cell_w}  (R/G = {R_h/G})")

    # ---- 4. 贪心扩张 (continuous 模式, 无毒药)。
    #         d 结构 = training_data[s] + cell_h/cell_w (与 build_all_greedy_models 一致);
    #         greedy_expand_4dir 返回 dict {W_ptr[G,G] int32, W_pool, K, n_over_theta, ...} ----
    #         先删除可能存在的陈旧贪心缓存 (缓存键只含 DATASET 名, 不含矩阵内容;
    #         本实验的矩阵是解析生成的, 必须保证缓存与之对应) ----
    stale_cache = eb.CACHE_DIR / f"adversarial_2min_greedy_models_v4_s{s}_G{G}_theta{theta}.pt"
    if stale_cache.exists():
        stale_cache.unlink()
        print(f"    [cache] removed stale {stale_cache.name} (rebuild fresh)")
    print("[4] greedy expansion (continuous) ...")
    d = {"s": s, "theta": theta, "G": G, "R_h": R_h, "R_w": R_w,
         "r_target": r_target, "c_target": c_target,
         "cell_h": cell_h, "cell_w": cell_w}
    eb._funnel_begin(theta, s)
    model = eb.greedy_expand_4dir(d, X_stats, Y_stats, s, theta, G=G)
    W_ptr, W_pool, K = model["W_ptr"], model["W_pool"], model["K"]
    print(f"    K={K} rects (theta={theta}), n_over_theta={model.get('n_over_theta', 0)}")

    # ---- 5. 关键断言: seed cell (31,31) 的 W_ptr 必须为 -1 ----
    gi = int(1001 / cell_h)
    gj = int(999 / cell_w)
    print(f"[5] seed cell of windows (999..1001, 999): gi={gi}, gj={gj}")
    rid = int(W_ptr[gi, gj].item())
    if rid < 0:
        print(f"    W_ptr[{gi},{gj}] = {rid}  → POISON (最坏情况成立!)")
        print("    → 查询 [1001,9193)x[999,9191) 将触发 s² 全扫描")
    else:
        r = W_pool[rid]
        print(f"    WARNING: W_ptr[{gi},{gj}] = {rid} >= 0 — 吸收意外成功!")
        print(f"      rect phi={r['phi']}, bounds gi=[{r['gi_min']},{r['gi_max']}], "
              f"gj=[{r['gj_min']},{r['gj_max']}]")
        print(f"      (这是重要发现: 贪心吸收打破了最坏构造; 请如实报告)")

    n_poison = int((W_ptr < 0).sum())
    print(f"    poison cells: {n_poison} / {G*G}  ({n_poison/(G*G)*100:.1f}%)")

    # ---- 5a. 解析对照: cell (31,31) 内三点 (999..1001, 999) 的 argmin 行
    #         为 1000, 1000, 9191 → 二阶差分 D = 8191 → 该 cell 最优线性平面
    #         φ* ≥ 8191/4 = 2047.75。用导出器自身函数实测该 cell 的 best-fit φ*
    #         (paper Table 4.10 "Measured" 列), 并与解析下界交叉验证。 ----
    stats_Xc = X_stats[gi, gj]
    stats_Yc = Y_stats[gi, gj]
    r0c, Lrc, c0c, Lcc = eb._compute_local_params(gi, gi + 1, gj, gj + 1, cell_h, cell_w)
    Wc, r0f, Lrf, c0f, Lcf = eb.fit_linear_from_stats(stats_Xc, stats_Yc, r0c, c0c, Lrc, Lcc)
    rr_c, cc_c, rt_c, ct_c = eb._collect_points_in_region(d, gi, gi + 1, gj, gj + 1, G)
    phi_star = eb.compute_phi_full(Wc, r0f, Lrf, c0f, Lcf, rr_c, cc_c, rt_c, ct_c)
    analytic_lb = 8191.0 / 4.0
    print(f"[5a] cell ({gi},{gj}) best-fit phi* = {phi_star:.2f} "
          f"(analytic LB = {analytic_lb:.2f} = 8191/4, 3-point step; "
          f"{'>= LB OK' if phi_star >= analytic_lb - 1e-6 else 'CHECK: below LB'})")

    # ---- 6. PHI_CERT 压缩 (与 main() 的接线一致: training_data + all_models → compress) ----
    print("[6] PHI_CERT compression ...")
    training_data = {s: {"r_target": r_target, "c_target": c_target,
                         "R_h": R_h, "R_w": R_w, "s": s}}
    all_models = {s: model}   # greedy 返回结构即 all_models[s] 的结构
    compressed = eb.compress_models(all_models, training_data)
    print(f"    compressed: {sum(m['K'] for m in compressed.values())} rects, "
          f"{eb.calc_compressed_storage_mb(compressed):.3f} MB")

    # ---- 7. 导出 bin → cpp_experiment/data/ (export_binaries 无 OUTPUT_DIR 机制) ----
    out_dir = eb.DATA_DIR
    models_path = str(out_dir / "models_theta4.bin")
    matrix_path = str(out_dir / "matrix.bin")
    eb.export_models(compressed, theta, models_path, cdf_data=None)
    eb.export_matrix(torch.from_numpy(A), matrix_path)
    print(f"[7] exported: {models_path} / {matrix_path}")
    print(f"    (DATA_DIR = {out_dir}; 无 OUTPUT_DIR 覆盖机制, 按仓库惯例写入此处)")

    print("=== 对抗验证完成 ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
