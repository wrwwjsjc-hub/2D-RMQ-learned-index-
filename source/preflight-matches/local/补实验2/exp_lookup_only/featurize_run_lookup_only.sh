#!/bin/bash
# ================================================================
# featurize_run_lookup_only.sh — 实验9: lookup-only 消融 (E9)
# ================================================================
# 定位/复用模型 → 编译运行 lookup_only.cpp (所有 W_ptr 置 -1 的退化引擎)。
#
# 用法: bash featurize_run_lookup_only.sh
#       DATASET=grf_beta3p5 MATRIX_N=4096 NPY=... bash featurize_run_lookup_only.sh
# ================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
CP_DIR="$PROJECT_DIR/cpp_experiment"
OUT="$SCRIPT_DIR/results"
mkdir -p "$OUT"

DS="${DATASET:-noaa_sst_4096}"
N="${MATRIX_N:-4096}"
THETAS="${THETA:-4}"   # 主配置 θ — master E9 step 传 env THETA="$ESARUN_THETA"
NPY="${NPY:-}"
if [ -z "$NPY" ]; then
    if [ "$DS" = "noaa_sst_4096" ]; then
        NPY="$PROJECT_DIR/noaa_sst/noaa_sst_4096.npy"
        [ -f "$NPY" ] || NPY="$CP_DIR/noaa_sst_4096.npy"
    else
        NPY="$PROJECT_DIR/datasets/${DS}x${N}.npy"
    fi
fi

echo "============================================"
echo " 实验9 · lookup-only 消融 (E9)"
echo " Date: $(date '+%Y-%m-%d %H:%M:%S')"
echo " Dataset: $DS (N=$N)"
echo " Out:     $OUT"
echo "============================================"

if command -v python3 &>/dev/null; then export PY=python3
elif command -v python &>/dev/null; then export PY=python
else echo "ERROR: Python not found"; exit 1; fi
if [ -f "$PROJECT_DIR/experiments/setup_env.sh" ]; then
    bash "$PROJECT_DIR/experiments/setup_env.sh"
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

# ---- 编译 + 运行 ----
echo "  [Compile] lookup_only.cpp ..."
g++ -std=c++17 -O3 -march=native -I "$CP_DIR" \
    -o "$OUT/lookup_only" "$SCRIPT_DIR/lookup_only.cpp"
echo "  Compile OK: $(du -h "$OUT/lookup_only" | cut -f1)"
echo "  [Run] ..."
( cd "$OUT" && RMQ_DATA_DIR="$OUT" RMQ_THETA="$THETAS" "$OUT/lookup_only" > "$OUT/lookup_only.log" 2>&1 ) || true
cat "$OUT/lookup_only.log"

echo ""
echo "============================================"
echo " 实验9 完成. $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果: results/lookup_only.csv"
echo "============================================"
