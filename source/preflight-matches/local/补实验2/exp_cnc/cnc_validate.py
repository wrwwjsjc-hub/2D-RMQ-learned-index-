"""
cnc_validate.py — 实验12: C_{n,c} 硬实例族验证 (esa10 Definition 1 / P6)
====================================================================
在 N=16384 的 C_{n,c} 矩阵 (c=256) 上验证"密集对抗"退化:

    A[256i, 256j] = 0  (每个 256×256 块左上角恰一个零, i,j ∈ [0,64))
    其余元素 = 1

窗口 [r,r+8192)² 内的 argmin (行主序字典平局) = 窗口内索引最小的零
= (256·⌈r/256⌉, 256·⌈c/256⌉) — 解析式标签, 无需物化 67M 窗口的 argmin 张量。

与 E1 (两极小值矩阵, 单个 poison 格) 的对照: 本实验展示 esa10 硬实例族
的**密集**形态 — 每轴 32 个跳变位置 (256k+1) 使约 1-(7/8)² ≈ 23.4% 的
seed cell 不可拟合 (φ*≈128 ≫ θ=4) 且不可吸收 → 约 1.5 万个 poison 格;
任何左上角落在这些格上的查询都付出 s²=8192² 全扫描。

训练尺度 s = N/2 = 8192 (与 E1 同), G=256, θ=4, continuous 模式, PHI_CERT=1。
接线严格镜像 E1 的 adversarial_validate.py:
build_seed_grid_stats → greedy_expand_4dir → compress_models → export。
本脚本只在 featurize 云上运行 (本机严禁跑)。预计时长与 E1 同量级, 内存 ≥ 16 GB。
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(HERE))       # ~/project
CP_DIR = os.path.join(PROJECT_DIR, "cpp_experiment")

# ---- 在 import export_binaries 之前设置环境变量 ----
os.environ["MATRIX_N"] = "16384"
os.environ["USE_CDF"] = "0"
os.environ["TRAIN_MODE"] = "continuous"
os.environ["PHI_CERT"] = "1"
os.environ["EXP_INSTRUMENT"] = "0"
os.environ["THETAS"] = "4"
os.environ["DATASET"] = "adversarial_cnc256"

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
eb.DATASET = "adversarial_cnc256"
eb.DATA_PATH = None  # 数据已解析生成, 不走文件加载


def build_matrix(n: int, c: int) -> np.ndarray:
    """C_{n,c} 实例: 全 1, 每个 c×c 块左上角 (ci, cj) 一个 0 (float32)。"""
    A = np.ones((n, n), dtype=np.float32)
    for i in range(0, n, c):
        for j in range(0, n, c):
            A[i, j] = 0.0
    return A


def build_single_scale_training_data(n: int, s: int, c: int):
    """单一尺度 s=8192 的解析式标签 (torch, 与 build_square_training_data 同构)。

    窗口 [r,r+s)x[c,c+s), r,c ∈ [0, n-s] = [0,8192]:
      零位置: (256i, 256j)。窗口内索引最小的零 = (256·⌈r/256⌉, 256·⌈c/256⌉)
      (块行列 i0 = ⌈r/256⌉ 满足 256·i0 ≥ r; 且 256·i0 ≤ r+255 < r+s ✓)。
    所有零等值 0 → 行主序字典平局取 (row, col) 最小 → 上式。
    """
    R_h = R_w = n - s + 1  # 8193
    step = c  # block side — 必须先捕获参数 c (256); 下方 c 被 arange 遮蔽,
              # 旧代码此处 step 取到遮蔽后的张量 → step[0]=0 除零 RuntimeError
              # 且标签整体错乱 (E12 秒挂的确定性根因)
    r = torch.arange(R_h, dtype=torch.int64)
    c = torch.arange(R_w, dtype=torch.int64)

    # 256·⌈x/256⌉ = ((x + 255) // 256) * 256
    r_target = (((r[:, None] + (step - 1)) // step) * step).repeat(1, R_w).ravel().to(torch.int32)
    c_target = (((c[None, :] + (step - 1)) // step) * step).repeat(R_h, 1).ravel().to(torch.int32)
    return r_target, c_target, R_h, R_w


def main() -> int:
    n = 16384
    c = 256            # C_{n,c} 块边长 (esa10 Def 1)
    s = n // 2         # 8192
    theta = 4
    G = eb.G0

    print(f"=== C_{{n,c}} 硬实例族验证 (E12/P6): N={n}, c={c}, s={s}, theta={theta}, G={G} ===")

    # ---- 1. 生成矩阵并落盘 ----
    A = build_matrix(n, c)
    npy_path = os.path.join(os.getcwd(), "adversarial_cnc256.npy")
    np.save(npy_path, A)
    print(f"[1] matrix saved: {npy_path} ({A.nbytes/1e9:.2f} GB f32)")
    print(f"    fingerprint: A[256,256]={A[256,256]}, A[257,256]={A[257,256]}, "
          f"A[1000,1000]={A[1000,1000]} (expect 0,1,1)")

    # ---- 2. 单尺度训练数据 (解析式) ----
    print("[2] building single-scale training data (s=8192, R=8193) ...")
    r_target, c_target, R_h, R_w = build_single_scale_training_data(n, s, c)
    print(f"    R_h={R_h}, R_w={R_w}, N_points={r_target.numel()}")
    print(f"    label check: (256,256)->({r_target[256*R_w + 256].item()},"
          f"{c_target[256*R_w + 256].item()}) (expect 256,256)")
    print(f"    label check: (257,257)->({r_target[257*R_w + 257].item()},"
          f"{c_target[257*R_w + 257].item()}) (expect 512,512)")
    print(f"    label check: (8192,8192)->({r_target[8192*R_w + 8192].item()},"
          f"{c_target[8192*R_w + 8192].item()}) (expect 8192,8192)")

    # ---- 3. seed grid stats (与 E1 相同接线) ----
    print("[3] building seed grid stats ...")
    rr = torch.arange(R_h, device=eb.DEVICE)[:, None].repeat(1, R_w).flatten()
    cc = torch.arange(R_w, device=eb.DEVICE)[None, :].repeat(R_h, 1).flatten()
    X_stats, Y_stats, cell_h, cell_w = eb.build_seed_grid_stats(
        rr, cc, r_target, c_target, R_h, R_w, G)
    print(f"    cell_h={cell_h}, cell_w={cell_w}  (R/G = {R_h/G})")

    # ---- 4. 贪心扩张 (continuous)。边界格 φ*≈128 不可吸收 → 保持 poison。
    #         先删除可能存在的陈旧缓存 (缓存键只含 DATASET 名) ----
    stale_cache = eb.CACHE_DIR / f"adversarial_cnc256_greedy_models_v4_s{s}_G{G}_theta{theta}.pt"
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

    # ---- 5. poison 统计 (理论预期 ≈ 1-(7/8)² ≈ 23.4%) ----
    n_poison = int((W_ptr < 0).sum())
    n_total = G * G
    print(f"[5] poison cells: {n_poison} / {n_total}  ({n_poison/n_total*100:.2f}%)")
    print(f"    (理论预期 ≈ 23.4%: 每轴 32 个跳变位置 256k+1 各占 1 格)")
    # 用统计量自检跳变格计数: 每轴应恰有 32 个含跳变的格 (可含两端)
    if not (0.18 <= n_poison / n_total <= 0.30):
        print(f"    WARNING: poison 比例 {n_poison/n_total*100:.1f}% 偏离预期 23.4%±, 如实报告")

    # ---- 6. PHI_CERT 压缩 (与 E1 相同接线) ----
    print("[6] PHI_CERT compression ...")
    training_data = {s: {"r_target": r_target, "c_target": c_target,
                         "R_h": R_h, "R_w": R_w, "s": s}}
    all_models = {s: model}
    compressed = eb.compress_models(all_models, training_data)
    print(f"    compressed: {sum(m['K'] for m in compressed.values())} rects, "
          f"{eb.calc_compressed_storage_mb(compressed):.3f} MB")

    # ---- 7. 导出 bin → cpp_experiment/data/ (覆盖 E1 的 bins; 运行顺序保证 E1 在前) ----
    out_dir = eb.DATA_DIR
    models_path = str(out_dir / "models_theta4.bin")
    matrix_path = str(out_dir / "matrix.bin")
    eb.export_models(compressed, theta, models_path, cdf_data=None)
    eb.export_matrix(torch.from_numpy(A), matrix_path)
    print(f"[7] exported: {models_path} / {matrix_path}")
    print(f"    (DATA_DIR = {out_dir}; 覆盖 E1 产物, 属预期 — E12 必须在 E1 之后运行)")

    print("=== C_{n,c} 验证完成 ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
