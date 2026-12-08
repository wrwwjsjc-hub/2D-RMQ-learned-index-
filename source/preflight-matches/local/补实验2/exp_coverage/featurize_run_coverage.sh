#!/bin/bash
# ================================================================
# featurize_run_coverage.sh — 实验8: 覆盖率 + 查询扫描画像 (E8)
# ================================================================
# 1) coverage_from_cache.py: 每尺度 W_ptr 覆盖率 / poison / 有效格覆盖
#    (需要 seed_Y 缓存 — 本机训练后存在 cpp_experiment/cache/)
# 2) query_profile.cpp: Regular+Extreme 逐查询扫描计数 + 耗时
#
# 用法: bash featurize_run_coverage.sh
#       DATASET=grf_beta3p5 MATRIX_N=4096 NPY=... bash featurize_run_coverage.sh
# ================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CP_DIR="$PROJECT_DIR/cpp_experiment"
OUT="$SCRIPT_DIR/results"
mkdir -p "$OUT"

DS="${DATASET:-noaa_sst_4096}"
N="${MATRIX_N:-4096}"
THETAS="${THETA:-4}"   # 主配置 θ — master E8a step 传 env THETA="$ESARUN_THETA"; E8b/c (GRF) 不传 → 保持 4
NPY="${NPY:-}"
if [ -z "$NPY" ]; then
    if [ "$DS" = "noaa_sst_4096" ]; then
        NPY="$PROJECT_DIR/noaa_sst/noaa_sst_4096.npy"
        [ -f "$NPY" ] || NPY="$CP_DIR/noaa_sst_4096.npy"
    else
        NPY="$PROJECT_DIR/datasets/${DS}x${N}.npy"
    fi
fi
SEED_Y="$CP_DIR/cache/${DS}_seed_Y_n${N}_G256.pt"

echo "============================================"
echo " 实验8 · 覆盖率 + 查询扫描画像 (E8)"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo " Dataset: $DS (N=$N)"
echo " Out:     $OUT"
echo "============================================"

if command -v python3 &>/dev/null; then export PY=python3
elif command -v python &>/dev/null; then export PY=python
else echo "ERROR: Python not found"; exit 1; fi
if [ -f "$PROJECT_DIR/experiments/setup_env.sh" ]; then
    bash "$PROJECT_DIR/experiments/setup_env.sh"
elif ! "$PY" -c "import numpy, torch" 2>/dev/null; then
    "$PY" -m pip install --quiet numpy torch 2>/dev/null || "$PY" -m pip install numpy torch
fi
if ! command -v g++ &>/dev/null; then echo "ERROR: g++ not found"; exit 1; fi

# ---- 定位/训练模型 ----
# cpp_experiment/data/ 可能被其他实验覆盖, 复用需显式 REUSE_BINS=1。
if [ "${REUSE_BINS:-0}" != "1" ] || [ ! -f "$CP_DIR/data/models_theta${THETAS}.bin" ] || [ ! -f "$CP_DIR/data/matrix.bin" ]; then
    [ -f "$NPY" ] || { echo "ERROR: .npy not found at $NPY"; exit 1; }
    echo "  [Train] $DS (PHI_CERT=1, theta=$THETAS) ..."
    ( cd "$CP_DIR" && \
      env DATA_PATH="$NPY" DATASET="$DS" MATRIX_N="$N" USE_CDF=0 THETAS="$THETAS" \
          TRAIN_MODE=continuous PHI_CERT=1 "$PY" -u export_binaries.py \
          > "$OUT/train.log" 2>&1 )
else
    echo "  [Data] reuse cpp_experiment/data/ bins (REUSE_BINS=1)"
fi
cp -f "$CP_DIR/data/models_theta${THETAS}.bin" "$CP_DIR/data/matrix.bin" "$OUT/"

# ---- 1) 覆盖率 ----
echo "  [Coverage] ..."
if [ ! -f "$SEED_Y" ]; then
    echo "FATAL: seed cache 缺失: $SEED_Y (需本机训练 export_binaries.py 后存在)"
    exit 1
fi
"$PY" "$SCRIPT_DIR/coverage_from_cache.py" \
    "$OUT/models_theta${THETAS}.bin" "$SEED_Y" "$OUT/coverage.csv" > "$OUT/coverage.log" 2>&1
cat "$OUT/coverage.log"

# ---- 2) 查询画像 ----
echo "  [Compile] query_profile.cpp ..."
g++ -std=c++17 -O3 -march=native -I "$CP_DIR" \
    -o "$OUT/query_profile" "$SCRIPT_DIR/query_profile.cpp"
echo "  Compile OK: $(du -h "$OUT/query_profile" | cut -f1)"
echo "  [Run] ..."
( cd "$OUT" && RMQ_DATA_DIR="$OUT" RMQ_THETA="$THETAS" "$OUT/query_profile" > "$OUT/query_profile.log" 2>&1 ) || true
cat "$OUT/query_profile.log"

echo ""
echo "============================================"
echo " 实验8 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果: results/coverage.csv, results/query_profile.csv, results/query_profile_summary.csv"
echo "============================================"
