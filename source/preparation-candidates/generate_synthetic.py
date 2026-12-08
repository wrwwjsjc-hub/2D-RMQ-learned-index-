"""
generate_synthetic.py -- 高斯随机场 (GRF) 合成数据集生成器
==========================================================
用途: 为 2D Learned RMQ 生成可控平滑度的测试矩阵

方法: 傅里叶谱合成 (spectral synthesis)
  P(k) ∝ k^(-β),  β 越大 → 越平滑 → argmin 越可预测 → 算法表现越好

输出: float32 .npy 到 D:\RMD\datasets\
"""

import numpy as np
from pathlib import Path
import time

OUT_DIR = Path(r"D:\RMD\datasets")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -- 复现性 --
SEED = 42
rng = np.random.default_rng(SEED)


def generate_grf(N, beta, scale=1000.0, offset=0.0):
    """
    用傅里叶谱合成生成 NxN 高斯随机场。

    参数:
      N:      矩阵大小 (方阵)
      beta:   谱指数, 控制平滑度
              β=2.0: 粗糙 (类似山地地形)
              β=2.5: 中等粗糙
              β=3.0: 中等平滑 (类似 NOAA SST 海温)
              β=3.5: 很平滑 (类似深海盆地)
      scale:  输出值缩放因子 (标准差)
      offset: 输出值偏移 (均值)

    返回: float32 [N, N]
    """
    t0 = time.time()

    # -- Step 1: 频域白噪声 --
    # 生成实部和虚部独立的白噪声
    noise_re = rng.standard_normal((N, N), dtype=np.float64)
    noise_im = rng.standard_normal((N, N), dtype=np.float64)
    fft_white = noise_re + 1j * noise_im

    # -- Step 2: 频率网格 --
    freqs = np.fft.fftfreq(N, d=1.0/N)
    kx, ky = np.meshgrid(freqs, freqs)
    k = np.sqrt(kx**2 + ky**2)
    k[0, 0] = 1.0  # 避免除零, DC 分量单独处理

    # -- Step 3: 谱滤波器 P(k)^(1/2) = k^(-β/2) --
    # 功率谱 P(k) ∝ k^(-β), 振幅谱 ∝ k^(-β/2)
    filter_amp = k ** (-beta / 2.0)
    filter_amp[0, 0] = 0.0  # DC = 0

    # -- Step 4: 频域滤波 --
    fft_filtered = fft_white * filter_amp

    # -- Step 5: 逆 FFT → 空间域 --
    field = np.fft.ifft2(fft_filtered).real

    # -- Step 6: 归一化 + 缩放 --
    field -= field.mean()
    std = field.std()
    if std > 0:
        field = field / std * scale
    field += offset

    elapsed = time.time() - t0
    print(f"    GRF {N}x{N} β={beta:.1f}: "
          f"range=[{field.min():.0f}, {field.max():.0f}], "
          f"生成时间 {elapsed:.1f}s")

    return field.astype(np.float32)


def generate_and_save(name, N, beta, scale=1000.0, offset=0.0, desc=""):
    """生成并保存一个数据集"""
    print(f"\n  {name} ({desc})")
    arr = generate_grf(N, beta, scale, offset)
    fname = OUT_DIR / f"{name}_{N}x{N}.npy"
    np.save(str(fname), arr)
    size_mb = fname.stat().st_size / 1024 / 1024
    print(f"    保存: {fname}  ({size_mb:.0f} MB)")
    return {
        "name": f"{name}_{N}x{N}",
        "N": N,
        "beta": beta,
        "min": arr.min(),
        "max": arr.max(),
        "mean": arr.mean(),
        "std": arr.std(),
        "file_mb": size_mb,
        "desc": desc,
    }


def main():
    print("=" * 72)
    print("高斯随机场 (GRF) 合成数据集生成")
    print(f"输出目录: {OUT_DIR}")
    print(f"随机种子: {SEED}")
    print("=" * 72)

    results = []

    # ================================================================
    # 数据集规划
    # ================================================================
    #
    # β (谱指数) 的含义:
    #   β=2.0 → 粗糙, 高频多 → 局部极小值多 → 矩形多 → 难压缩
    #   β=3.5 → 平滑, 低频主导 → 局部极小值少 → 矩形少 → 极易压缩
    #
    # 与 NOAA SST (现有4096²) 对比: NOAA SST 的等效 β 约在 2.5-3.0 之间
    # ================================================================

    configs = [
        # ===== 4096×4096 (对照组, 与现有 NOAA SST 同尺寸) =====
        ("grf_smooth", 4096, 3.5, 1000.0, 0.0,
         "β=3.5 极平滑: 类似深海盆地, 极少的局部极小值, 算法最佳场景"),
        ("grf_moderate", 4096, 2.8, 1000.0, 0.0,
         "β=2.8 中等平滑: 类似海温数据, 与 NOAA SST 对照"),
        ("grf_rough", 4096, 2.2, 1000.0, 500.0,
         "β=2.2 粗糙: 类似丘陵地形, 大量局部极小值, 挑战算法"),

        # ===== 8192×8192 (2倍尺度, 展示空间优势) =====
        ("grf_smooth", 8192, 3.5, 1000.0, 0.0,
         "β=3.5 极平滑 8K: 8192² 下算法优势最大化"),
        ("grf_moderate", 8192, 2.8, 1000.0, 0.0,
         "β=2.8 中等平滑 8K"),
        ("grf_rough", 8192, 2.2, 1000.0, 500.0,
         "β=2.2 粗糙 8K: 大尺度下最坏情况"),

        # ===== 16384×16384 (4倍尺度, 极致展示) =====
        ("grf_smooth", 16384, 3.5, 1000.0, 0.0,
         "β=3.5 极平滑 16K: 与 2D ST 的绝对空间差距最大化 (>1000×)"),
        ("grf_moderate", 16384, 2.8, 1000.0, 0.0,
         "β=2.8 中等平滑 16K"),

        # 注: 16384² rough 会消耗 ~1GB 内存和较长的 FFT 时间, 单独生成
    ]

    for name, N, beta, scale, offset, desc in configs:
        key = f"{name}_{N}x{N}"
        results.append(
            generate_and_save(name, N, beta, scale, offset, desc)
        )

    # ===== 特大粗糙数据集 (单独处理, 避免内存峰值) =====
    print("\n  [大型数据集] grf_rough 16384x16384 β=2.2 (可能需要几分钟)...")
    results.append(
        generate_and_save("grf_rough", 16384, 2.2, 1000.0, 500.0,
                          "β=2.2 粗糙 16K: 最大规模最坏情况")
    )

    # ================================================================
    # 汇总
    # ================================================================
    print("\n" + "=" * 72)
    print("数据集汇总")
    print("=" * 72)

    print(f"{'名称':<30} {'尺寸':>6} {'β':>5} {'范围':>22} {'均值':>8} {'文件':>8}")
    print("-" * 82)
    for r in results:
        range_str = f"[{r['min']:.0f}, {r['max']:.0f}]"
        print(f"{r['name']:<30} {r['N']:>6}^2 {r['beta']:>4.1f} "
              f"{range_str:>22} {r['mean']:>8.0f} {r['file_mb']:>6.0f} MB")

    # 与现有 NOAA SST 对照
    noaa_path = Path(r"D:\RMD\算法\noaa_sst_4096.npy")
    if noaa_path.exists():
        noaa = np.load(noaa_path).astype(np.float32)
        print(f"\n{'NOAA SST (现有参考)':<30} {noaa.shape[0]:>6}^2  "
              f"  --  [{noaa.min():.0f}, {noaa.max():.0f}]  "
              f"均值: {noaa.mean():.0f}  {noaa_path.stat().st_size/1024/1024:.0f} MB")

    # 磁盘占用
    total_mb = sum(r["file_mb"] for r in results)
    print(f"\n总磁盘占用: {total_mb:.0f} MB ({total_mb/1024:.1f} GB)")
    print(f"文件数: {len(results)}")
    print(f"输出目录: {OUT_DIR}")
    print("\n说明: β 越大越平滑, 算法表现越好。")
    print("  β=3.5 → 算法最佳场景 (矩形极少, 索引极小)")
    print("  β=2.2 → 算法挑战场景 (矩形多, 接近最坏情况)")
    print("  NOAA SST 等效 β ≈ 2.5-3.0")


if __name__ == "__main__":
    main()
