"""
train.py — 主训练流水线
============================
串联所有模块: 加载矩阵 → 训练数据 → 种子网格 → 贪心扩张 → 压缩 → 导出.

用法:
    python train.py --dataset noaa_sst --theta 4

环境变量:
    DATASET     — 数据集名 (默认 noaa_sst)
    DATA_PATH   — .npy 文件路径 (直接指定)
    DATADIR     — 数据集目录
    THETAS      — θ 值列表, 逗号分隔 (默认 4)
    TRAIN_MODE  — "continuous" | "grid" (默认 continuous)
    USE_CDF     — "1" | "0" (默认 0)
    MODEL_PREFIX— 输出文件名前缀 (默认 models_theta)
"""

import numpy as np
import torch
import sys
import os
import time
from pathlib import Path

# 确保 python/ 目录在 sys.path 中（支持直接 python train.py 运行）
_script_dir = Path(__file__).resolve().parent
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))

from data import SquareTrainingData
from seed_grid import SeedGridBuilder
from greedy import GreedyExpander
from compress import ModelCompressor
from export import BinaryExporter
from snt import SNTBuilder
from bd_mini_st import BDminiST

# ====================================================================
# Config
# ====================================================================
MATRIX_N = 0          # 0 = auto-detect from .npy shape
G0 = 256
THETAS = [4]
BD_B = 32
USE_CDF = False
TRAIN_MODE = "continuous"
DATASET = "noaa_sst"
MODEL_PREFIX = "models_theta"
OUTPUT_DIR = ""       # 空 = 自动使用 DATA_DIR (算法/output)
COMPRESS_W = "f16"    # "f16" | "f32" — W 权重压缩精度 (消融实验用)

SCRIPT_DIR = Path(__file__).resolve().parent.parent  # D:\RMD\算法
DATA_DIR = SCRIPT_DIR / "output"
CACHE_DIR = SCRIPT_DIR / "output" / "cache"
TRAD_CACHE = SCRIPT_DIR / "output" / "cache_traditional"


def _detect_data_path() -> Path:
    """自动检测数据集 .npy 路径."""
    if "DATA_PATH" in os.environ:
        p = Path(os.environ["DATA_PATH"])
        if p.exists():
            return p
        raise FileNotFoundError(f"DATA_PATH={p} not found")

    datadir = os.environ.get("DATADIR", None)
    if datadir:
        candidate = Path(datadir) / f"{DATASET}_4096.npy"
        if candidate.exists():
            return candidate

    search_dirs = [
        SCRIPT_DIR,
        SCRIPT_DIR.parent,
        SCRIPT_DIR.parent / DATASET,
        SCRIPT_DIR.parent / "noaa_sst",
        SCRIPT_DIR.parent / "synthetic_grf",
        SCRIPT_DIR.parent / "ETOPO1_Data",
        SCRIPT_DIR / "output",
    ]
    for d in search_dirs:
        candidate = d / f"{DATASET}_4096.npy"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Cannot find {DATASET}_4096.npy. Set DATA_PATH or DATADIR.")


def _load_config():
    """从环境变量加载配置."""
    global DATASET, THETAS, USE_CDF, TRAIN_MODE, MODEL_PREFIX, MATRIX_N, OUTPUT_DIR, COMPRESS_W
    DATASET = os.environ.get("DATASET", DATASET)
    if "THETAS" in os.environ:
        THETAS = [int(x) for x in os.environ["THETAS"].split(",")]
    USE_CDF = os.environ.get("USE_CDF", str(int(USE_CDF))).lower() in ("1", "true", "yes")
    TRAIN_MODE = os.environ.get("TRAIN_MODE", TRAIN_MODE)
    MODEL_PREFIX = os.environ.get("MODEL_PREFIX", MODEL_PREFIX)
    COMPRESS_W = os.environ.get("COMPRESS_W", COMPRESS_W).lower()
    if COMPRESS_W not in ("f16", "f32"):
        COMPRESS_W = "f16"
    if "MATRIX_N" in os.environ:
        MATRIX_N = int(os.environ["MATRIX_N"])
    if "OUTPUT_DIR" in os.environ:
        OUTPUT_DIR = os.environ["OUTPUT_DIR"]


# ====================================================================
# Main Pipeline
# ====================================================================
def main():
    _load_config()

    # 输出目录: env OUTPUT_DIR > 算法/output
    if OUTPUT_DIR:
        data_dir = Path(OUTPUT_DIR)
    else:
        data_dir = SCRIPT_DIR / "output"
    cache_dir = data_dir / "cache"
    trad_cache = data_dir / "cache_traditional"

    data_dir.mkdir(exist_ok=True)
    cache_dir.mkdir(exist_ok=True)
    trad_cache.mkdir(exist_ok=True)

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    # ---- [0] 加载矩阵 + 自动检测 N ----
    data_path = _detect_data_path()
    print(f"\n[0/7] Loading matrix from {data_path} ...")
    arr = np.load(str(data_path))
    n_rows, n_cols = arr.shape[0], arr.shape[1]
    if n_rows != n_cols:
        print(f"  WARNING: non-square matrix {n_rows}x{n_cols}, using min dimension")

    if MATRIX_N == 0:
        matrix_n = n_rows
        print(f"  Auto-detected N={matrix_n}")
    else:
        matrix_n = MATRIX_N
        print(f"  Using configured N={matrix_n} (data is {n_rows}x{n_cols})")

    arr = arr[:matrix_n, :matrix_n].copy().astype(np.float32)
    A = torch.from_numpy(arr).to(device)
    print(f"  Shape={A.shape}, range=[{arr.min():.1f}, {arr.max():.1f}]")
    print(f"  Output dir: {data_dir}")

    print("=" * 60)
    print("2D Learned RMQ — Training Pipeline")
    print(f"  Dataset: {DATASET}, Matrix: {matrix_n}×{matrix_n}")
    print(f"  Thetas: {THETAS}, CDF: {USE_CDF}, Mode: {TRAIN_MODE}")
    print(f"  Output: {data_dir}")
    print("=" * 60)

    # ---- [E4] 构建时间打点起点 (矩阵已载入内存, 与 C++ 基线 build() 对齐) ----
    t_stage = time.perf_counter()
    t_total = t_stage

    # ---- [2] 导出矩阵 ----
    print("\n[2/7] Exporting matrix ...")
    BinaryExporter.export_matrix(A, data_dir / "matrix.bin")
    _t = time.perf_counter(); print(f"[BUILD_TIME] stage=matrix seconds={_t - t_stage:.3f}"); t_stage = _t

    # ---- [3] SNT (可选, 备用) ----
    print("\n[3/7] Computing SNT (ε=4) ...")
    snt_packed = SNTBuilder.build(A, eps=4)
    BinaryExporter.export_snt(snt_packed, data_dir / "snt.bin")
    _t = time.perf_counter(); print(f"[BUILD_TIME] stage=snt seconds={_t - t_stage:.3f}"); t_stage = _t

    # ---- [4] BD+mini-ST 传统基线 ----
    print(f"\n[4/7] Building BD+mini-ST (B={BD_B}) ...")
    bd = BDminiST(A, B=BD_B, cache_dir=trad_cache, dataset=DATASET)
    BinaryExporter.export_bd_mini_st(bd, data_dir / "bd_mini_st.bin")
    _t = time.perf_counter(); print(f"[BUILD_TIME] stage=bd_mini_st seconds={_t - t_stage:.3f}"); t_stage = _t

    # ---- [5] 训练数据 + 种子网格 ----
    print("\n[5/7] Building training data + seed grids ...")
    td = SquareTrainingData(matrix_n, cache_dir=cache_dir, dataset=DATASET)
    training_data = td.build(A)
    _t = time.perf_counter(); print(f"[BUILD_TIME] stage=training_data seconds={_t - t_stage:.3f}"); t_stage = _t

    # CDF (可选, 实验性) — 暂未迁移到新模块
    cdf_data = None
    if USE_CDF:
        print("  [WARNING] CDF not yet ported — skipping CDF transform")

    sg = SeedGridBuilder(G=G0, cache_dir=cache_dir, dataset=DATASET, matrix_n=matrix_n)
    X_all, Y_all = sg.build_all(training_data)
    _t = time.perf_counter(); print(f"[BUILD_TIME] stage=seed_grid seconds={_t - t_stage:.3f}"); t_stage = _t

    # ---- [6] 贪心扩张 + 压缩 + 导出 ----
    print(f"\n[6/7] Building models for θ={THETAS} ...")
    for theta in THETAS:
        t_start = time.perf_counter()
        print(f"\n  --- θ={theta} ---")

        expander = GreedyExpander(theta=theta, train_mode=TRAIN_MODE,
                                   G=G0, cache_dir=cache_dir, dataset=DATASET,
                                   device=device)
        all_models = {}
        for s in sorted(training_data.keys()):
            d = training_data[s]
            X_stats_s = X_all[s]["stats"]
            Y_stats_s = Y_all[s]["stats"]
            print(f"  [greedy] s={s}×{s}: {d['R_h']*d['R_w']} pts ...")
            model = expander.expand(d, X_stats_s, Y_stats_s, s)
            all_models[s] = model
            max_phi = max(r["phi"] for r in model["W_pool"]) if model["W_pool"] else 0
            print(f"    K={model['K']}, max_phi={max_phi:.1f}, "
                  f"poison={model.get('n_over_theta', 0)}")

        compressed = ModelCompressor.compress(all_models, w_dtype=COMPRESS_W,
                                              training_data=training_data)
        total_rects = sum(m["K"] for m in compressed.values())
        mb = ModelCompressor.storage_mb(compressed)
        print(f"    Total: {total_rects} rects, {mb:.2f} MB (W={COMPRESS_W})")

        suffix = "_f32" if COMPRESS_W == "f32" else ""
        out_path = data_dir / f"{MODEL_PREFIX}{theta}{suffix}.bin"
        BinaryExporter.export_models(compressed, theta, out_path, cdf_data)

        elapsed = time.perf_counter() - t_start
        print(f"    θ={theta} done in {elapsed:.1f}s")
        print(f"[BUILD_TIME] stage=greedy theta={theta} seconds={elapsed:.3f}")

    # ---- [7] 汇总 ----
    print("\n" + "=" * 60)
    print("Done. Files in", data_dir)
    for f in sorted(data_dir.iterdir()):
        if f.name.endswith('.bin'):
            print(f"  {f.name}: {f.stat().st_size / 1024:.1f} KB")
    _t = time.perf_counter(); print(f"[BUILD_TIME] stage=total seconds={_t - t_total:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
